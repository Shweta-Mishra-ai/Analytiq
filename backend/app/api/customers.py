"""
api/customers.py — what whoever runs the service does for its customers.

Everything here needs the admin key or an administrator's session; see
services/auth.py.

Until now an operator could create an account, list the names and delete
one. A customer who paid by UPI or bank transfer could not be put on the
plan they had paid for, one who forgot their password could not be let
back in, and deleting an account left Stripe charging for it.
"""
from __future__ import annotations

import calendar
import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.accounts import EMAIL
from app.config import config
from app.services import plans, stripe_billing
from app.services.account_data import has_data, remove_account, storable
from app.services.usage import usage_store
from app.services.user_store import (MIN_PASSWORD_LENGTH, PublicUser,
                                     user_store)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/admin", tags=["customers"])

MOST_MONTHS = 60


class NewCustomer(BaseModel):
    username: str = Field(max_length=256)
    password: str = Field(max_length=256)
    email: str = Field(default="", max_length=254)
    plan: str = Field(default="", max_length=32)
    # The name has data on file and no account. Say so to hand it over.
    give_back_data: bool = False


class PlanByHand(BaseModel):
    # "" takes back a plan that was given by hand.
    plan: str = Field(default="", max_length=32)
    # How long it was paid for. None is until it is taken back.
    months: Optional[int] = Field(default=None, ge=1, le=MOST_MONTHS)
    note: str = Field(default="", max_length=200)


class NewPassword(BaseModel):
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=256)


def _shown(user: PublicUser) -> dict:
    return {
        "username": user.username,
        "created_at": user.created_at,
        "is_admin": user.is_admin,
        "email": user.email,
        "plan": user.plan,
        "plan_label": plans.get(user.plan).label,
        # "granted" by hand, "subscription" through Stripe, or "signup".
        "plan_source": user.plan_source,
        "plan_until": user.plan_until,
        "plan_note": user.plan_note,
        "subscribed": bool(user.open_subscriptions),
        "paying_twice": len(user.open_subscriptions) > 1,
        "past_due": user.past_due,
        "on_hold": user.on_hold,
        "cancels_at": user.cancels_at,
        "reports_this_month": usage_store.used(user.username, "reports"),
    }


def _customer(username: str) -> PublicUser:
    user = user_store.get(username)
    if user is None:
        raise HTTPException(404, "No such user")
    return user


def _plan(key: str) -> str:
    key = key.strip().lower()
    if key and key not in plans.PLANS:
        raise HTTPException(422, "There is no plan called '{}'. The plans are "
                                 "{}.".format(key, ", ".join(plans.PLANS)))
    return key


def months_from(start: float, months: int) -> float:
    """The same day of the month, that many months on. A month bought on
    the 31st ends on the last day of a shorter one."""
    at = datetime.fromtimestamp(start, timezone.utc)
    year, month = divmod(at.year * 12 + at.month - 1 + months, 12)
    month += 1
    day = min(at.day, calendar.monthrange(year, month)[1])
    return at.replace(year=year, month=month, day=day).timestamp()


@router.get("/users")
def list_customers():
    return {
        "users": [_shown(u) for u in user_store.list()],
        "plans": [{"key": p.key, "label": p.label,
                   "price_inr_month": p.price_inr_month}
                  for p in plans.PLANS.values()],
        # Without sign-up nobody is metered, and a plan changes nothing.
        "metered": bool(config.is_metered),
        "min_password_length": MIN_PASSWORD_LENGTH,
    }


@router.post("/users")
def create_customer(req: NewCustomer):
    """Set up an account for somebody."""
    username = req.username.strip().lower()
    email = req.email.strip().lower()
    if not storable(username):
        raise HTTPException(
            422, "A username can be up to 64 characters, without slashes "
                 "or line breaks.")
    if email and not EMAIL.match(email):
        raise HTTPException(422, "That does not look like an email address.")
    plan = _plan(req.plan)
    left_over = not user_store.exists(username) and has_data(username)
    if left_over and not req.give_back_data:
        raise HTTPException(
            409, "There is no account called '{}', but there is data on file "
                 "under that name from an earlier one. Whoever gets this "
                 "account will see it. Use another name, or confirm that it "
                 "belongs to them.".format(username))
    try:
        user = user_store.create(username, req.password, email=email)
        if plan:
            user = user_store.grant_plan(username, plan) or user
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    logger.info("account created by an operator: %s", username)
    return {**_shown(user), "had_data": left_over}


@router.post("/users/{username}/plan")
def set_plan(username: str, req: PlanByHand):
    """Put an account on a plan after a payment that Stripe did not take.

    A renewal starts where the last one ends, so paying early costs
    nobody any days.
    """
    user = _customer(username)
    plan = _plan(req.plan)
    until = 0.0
    if plan and req.months:
        now = datetime.now(timezone.utc).timestamp()
        renewing = (user.plan_source == "granted" and user.plan == plan
                    and user.plan_until > now)
        until = months_from(user.plan_until if renewing else now, req.months)
    after = user_store.grant_plan(user.username, plan, until=until,
                                  note=req.note.strip())
    if after is None:                       # deleted in the meantime
        raise HTTPException(404, "No such user")
    logger.info("plan of %s set by an operator: %s until %s", user.username,
                plan or "taken back", until or "taken back")
    return _shown(after)


@router.post("/users/{username}/password")
def set_password(username: str, req: NewPassword):
    """Let somebody back in who forgot theirs. Signs them out everywhere."""
    user = _customer(username)
    try:
        user_store.set_password(user.username, req.password)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    logger.info("password of %s set by an operator", user.username)
    return {"ok": True}


@router.delete("/users/{username}")
def delete_customer(username: str, request: Request,
                    even_if_billed: bool = False):
    """Offboard a client: the account and everything it owns.

    Also works on a name with no account but with data still on file,
    which is what one closed by an earlier version left behind.

    Stripe is told first. If it cannot be, nothing is deleted: the
    customer would go on being charged for something they can no longer
    sign in to cancel. `even_if_billed` is for when that has been dealt
    with in Stripe's own dashboard.
    """
    username = username.strip().lower()
    if not user_store.exists(username) and not has_data(username):
        raise HTTPException(404, "No such user")
    if (username == getattr(request.state, "username", None)
            and not getattr(request.state, "by_key", False)):
        raise HTTPException(409, "You are signed in with this account. Ask "
                                 "another administrator to remove it.")
    stopped = []
    try:
        stopped = stripe_billing.stop_billing(username)
    except stripe_billing.CannotStopBilling as e:
        if not even_if_billed:
            raise HTTPException(409, "Nothing was deleted. {}".format(e)) \
                from None
        logger.warning("%s deleted although Stripe may still charge them: %s",
                       username, e)
    return {"deleted_user": username, "subscriptions_cancelled": stopped,
            **remove_account(username)}


@router.get("/billing")
def billing_preflight():
    """What would go wrong if somebody paid right now."""
    return stripe_billing.preflight()
