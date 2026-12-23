"""
api/billing.py — changing a plan, and surviving the payment processor.

One rule shapes this module: **a customer is never charged for something
they did not get, and never charged twice.** So checkout is closed unless
a sale made now could be completed. Before it opens, Stripe is asked what
this account is already paying for and what became of the last checkout
it was sent to, because the customer who clicks "Upgrade" a second time
is usually the one whose first payment has not shown up yet. And if
Stripe cannot say, the answer is to wait, not to take the money.

If Stripe is unreachable — misconfigured, down, or simply not set up on
this deployment — every account keeps exactly the plan it already had
and the product keeps working. A customer locked out of their own data
because a webhook was late is a worse outcome than a few days of service
somebody did not pay for.

The webhook verifies its signature and refuses to act without one. An
unsigned endpoint that moves accounts between plans is an endpoint that
lets anyone move any account onto any plan.

What Stripe's events mean, and how they are recorded, is
services/stripe_billing.py.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.config import config
from app.services import plans, stripe_billing
from app.services.auth import current_owner
from app.services.load_control import limited
from app.services.user_store import user_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/billing", tags=["billing"])

NOT_SET_UP = ("Payments are not set up on this deployment. Ask whoever "
              "runs it to move your account.")

# Far more than Stripe sends, and little enough that the one route here
# anybody on the internet can post to cannot be used to fill the memory.
MAX_WEBHOOK_BYTES = 1024 * 1024


class CheckoutRequest(BaseModel):
    plan: str


@router.get("/plans")
def catalogue():
    """The tiers, and whether this deployment can actually sell them.

    Public: it is what a signed-out visitor is deciding on.
    """
    return {
        "plans": plans.public_catalogue(),
        "checkout_available": stripe_billing.can_complete_a_sale(),
        "metered": bool(config.is_metered),
        "currency": "INR",
    }


@router.get("/subscription")
def subscription(owner: str = Depends(current_owner)):
    """What this account is on, and where it came from."""
    from app.services.quota import allowance

    user = user_store.get(owner)
    quota = allowance(owner)
    return {
        "plan": quota.plan,
        "label": quota.label,
        # "granted" is an operator's doing and may carry an end date;
        # "subscription" is Stripe's; "signup" is neither.
        "source": user.plan_source if user else "signup",
        "until": user.plan_until if user else 0.0,
        "since": user.plan_since if user else 0.0,
        "checkout_available": stripe_billing.can_complete_a_sale(),
        # Which door this account should be sent through. A subscribed
        # customer changes plan in the portal; a second checkout would
        # bill them twice.
        "subscribed": bool(user and user.billing_subscription_id),
        "portal_available": bool(user and user.billing_customer_id
                                 and stripe_billing.client()),
        "past_due": bool(user and user.past_due),
        "on_hold": bool(user and user.on_hold),
        "cancels_at": user.cancels_at if user else 0.0,
        "limits": quota.limits,
        "used": quota.used,
        "remaining": quota.remaining,
    }


@router.post("/checkout", dependencies=[Depends(limited("billing"))])
def checkout(req: CheckoutRequest, request: Request,
             owner: str = Depends(current_owner)):
    """A Stripe Checkout URL for moving this account onto a paid plan."""
    if not stripe_billing.can_complete_a_sale():
        raise HTTPException(503, NOT_SET_UP)
    stripe = stripe_billing.client()

    target = str(req.plan or "").strip().lower()
    if target not in plans.PUBLIC_PLANS or target == plans.FALLBACK_PLAN:
        raise HTTPException(422, "That is not a plan you can subscribe to.")
    price_id = config.stripe_price_map.get(target)
    if not price_id:
        raise HTTPException(
            503, "The {} plan has no price configured on this deployment."
                 .format(target))

    user = user_store.get(owner)
    if user is None:
        # Single-user mode has no accounts. Money taken here would be
        # for nobody.
        raise HTTPException(
            409, "There is no customer account behind this sign-in, so "
                 "there is nothing to put on a plan.")

    # One tab at a time. Two of them, each finding no checkout open and
    # opening one, is two subscriptions if both are paid.
    with stripe_billing.checkout_turn(user.username):
        had_one = bool(user.billing_subscription_id)
        try:
            standing = stripe_billing.sync(stripe, user.username)
        except stripe_billing.CannotAsk:
            logger.warning("checkout for %s refused: Stripe did not answer",
                           user.username, exc_info=True)
            raise HTTPException(
                502, "The payment processor is not answering, so there is no "
                     "telling whether you have already paid. Nothing was "
                     "charged. Try again in a minute.") from None
        user = user_store.get(user.username) or user
        _refuse_to_charge_for_nothing(user, standing, target, had_one)
        url = (_pick_up_where_they_left_off(stripe, standing.checkout, target,
                                            price_id)
               or _open_checkout(stripe, user, target, price_id,
                                 str(request.base_url)))
    return {"url": url, "plan": target}


def _refuse_to_charge_for_nothing(user, standing, target: str,
                                  had_one: bool) -> None:
    """Everything that makes another payment the wrong thing to take."""
    current = plans.get(user.plan).label
    if (user.billing_subscription_id and not had_one
            and user.plan_source == "subscription"):
        raise HTTPException(
            409, "Your payment went through, and this account is on the {} "
                 "plan now. Reload the page to see it.".format(current))
    if user.billing_subscription_id:
        # Stripe would create a second one beside it and charge for both,
        # every month, until somebody noticed.
        raise HTTPException(
            409, "This account already has a subscription. Open the billing "
                 "portal to change or cancel it — starting a second "
                 "checkout would bill you twice.")
    if standing.clearing:
        raise HTTPException(
            409, "Your last payment is still being confirmed by the bank. "
                 "The plan switches on by itself once it clears — paying "
                 "again would charge you twice.")
    if plans.rank(target) <= plans.rank(user.plan):
        until = (" until {}".format(time.strftime(
            "%d %B %Y", time.gmtime(user.plan_until)))
            if user.plan_until else "")
        raise HTTPException(
            409, "This account is already on the {} plan{}, which includes "
                 "everything in {}. Subscribing now would charge you for "
                 "nothing.".format(current, until, plans.get(target).label))


def _pick_up_where_they_left_off(stripe, checkout: dict, target: str,
                                 price_id: str) -> str:
    """The last checkout's address, if it is open and for the same thing.

    Closes it if it is for something else. Left open, both could be paid.
    """
    if checkout.get("status") != "open":
        return ""
    asked = checkout.get("metadata") or {}
    if (asked.get("analytiq_plan") == target
            and asked.get("analytiq_price") == price_id
            and checkout.get("url")):
        return str(checkout["url"])
    try:
        stripe.checkout.Session.expire(checkout["id"])
    except Exception:
        # Usually because it has been paid since we looked.
        logger.warning("could not close checkout %s", checkout.get("id"),
                       exc_info=True)
        raise HTTPException(
            409, "You have another checkout open, and it could not be "
                 "closed. If you have just paid there, reload this page to "
                 "see your plan. If not, try again in a minute.") from None
    return ""


def _open_checkout(stripe, user, target: str, price_id: str,
                   fallback: str) -> str:
    """Start a checkout, and remember it before anybody is sent there."""
    home = stripe_billing.return_address(fallback)
    metadata = {"analytiq_owner": user.username, "analytiq_plan": target,
                "analytiq_price": price_id}
    params = {
        "mode": "subscription",
        "line_items": [{"price": price_id, "quantity": 1}],
        "success_url": "{}/account?upgraded={}".format(home, target),
        "cancel_url": "{}/account".format(home),
        # The account this is for, echoed back on the webhook. Email is
        # not enough: a customer may pay with a different address than
        # the one they signed up with.
        "client_reference_id": user.username,
        "metadata": metadata,
        "subscription_data": {"metadata": metadata},
    }
    by_email = {**params, **({"customer_email": user.email}
                             if user.email else {})}
    # Reuse the Stripe customer this account already is, where there is
    # one. Passing only an email makes Stripe create a second customer
    # for the same person, which splits their invoices and their cards
    # across two identities that never get reconciled.
    as_themselves = ({**params, "customer": user.billing_customer_id}
                     if user.billing_customer_id else by_email)

    def create(params: dict):
        return stripe_billing.plain(stripe.checkout.Session.create(
            idempotency_key=_same_click(user, params), **params))

    try:
        try:
            session = create(as_themselves)
        except Exception as e:
            if (as_themselves is by_email
                    or getattr(e, "code", "") != "resource_missing"
                    or getattr(e, "param", "") != "customer"):
                raise
            # Known to Stripe under the test keys and not under the live
            # ones, or removed in the dashboard. Either way it is no
            # reason this person can never buy anything again.
            logger.warning("Stripe no longer has customer %s; starting %s "
                           "afresh", user.billing_customer_id, user.username)
            session = create(by_email)
    except Exception:
        logger.error("could not start a checkout for %s", user.username,
                     exc_info=True)
        raise HTTPException(
            502, "The payment processor could not start a checkout. Nothing "
                 "was charged. Try again in a minute, and if it keeps "
                 "happening tell whoever runs this deployment.") from None

    # Before the customer is sent there, so that whatever happens next
    # this account can find out how it went.
    user_store.note_checkout(user.username, session["id"])
    return str(session["url"])


def _same_click(user, params: dict) -> str:
    """A key that is the same for a double click and for nothing else.

    Stripe answers a repeated key with the first response for 24 hours.
    That is right for two clicks a second apart. Keyed on the account and
    the plan alone it was also the answer for a customer who subscribed,
    cancelled, and came back the same day: they were handed the checkout
    they had already finished, and could not pay. So the key also covers
    which checkout came before this one, and everything being asked for.
    """
    wanted = json.dumps(params, sort_keys=True)
    digest = hashlib.sha256("{}|{}".format(
        user.billing_checkout_id, wanted).encode("utf-8")).hexdigest()
    return "checkout:{}".format(digest)


@router.post("/refresh", dependencies=[Depends(limited("billing"))])
def refresh(owner: str = Depends(current_owner)):
    """What this account is on, having just asked Stripe.

    For the moment a customer comes back from paying or from the portal.
    The webhook that says what they did is usually a second or two
    behind them, and "I paid and it still says Free" is a bad thing to
    be shown in that second.
    """
    checked = stripe_billing.sync_account(owner)
    return {**subscription(owner), **checked}


@router.post("/portal", dependencies=[Depends(limited("billing"))])
def portal(request: Request, owner: str = Depends(current_owner)):
    """A Stripe billing portal session for an existing customer.

    This is where a plan actually changes once somebody is subscribed.
    Sending them back through checkout would open a second subscription
    beside the first and bill them for both; the portal changes the one
    they have, and is also the only place they can cancel or replace a
    card without asking a human.
    """
    stripe = stripe_billing.client()
    if stripe is None:
        raise HTTPException(503, NOT_SET_UP)

    user = user_store.get(owner)
    if not (user and user.billing_customer_id):
        raise HTTPException(
            404, "This account has no billing history to manage yet.")

    home = stripe_billing.return_address(str(request.base_url))
    try:
        session = stripe_billing.plain(stripe.billing_portal.Session.create(
            customer=user.billing_customer_id,
            return_url="{}/account?billing=changed".format(home)))
    except Exception:
        logger.error("could not open the billing portal for %s", owner,
                     exc_info=True)
        raise HTTPException(
            502, "The payment processor could not open the billing portal. "
                 "Try again in a minute, and if it keeps happening tell "
                 "whoever runs this deployment.") from None

    return {"url": session.get("url")}


@router.post("/webhook")
async def webhook(request: Request):
    """Stripe telling us a subscription started, renewed or ended.

    Signature-verified, and refuses outright without a secret: an
    unsigned endpoint that moves accounts between plans lets anybody
    move any account onto any plan.
    """
    stripe = stripe_billing.client()
    if stripe is None or not config.stripe_webhook_secret:
        raise HTTPException(503, "Billing webhooks are not configured.")

    payload = b""
    async for chunk in request.stream():
        payload += chunk
        if len(payload) > MAX_WEBHOOK_BYTES:
            raise HTTPException(413, "That is not a Stripe event.")
    signature = request.headers.get("stripe-signature", "")
    try:
        # For the signature only. What it returns is an SDK object whose
        # shape has changed between releases; what was signed is JSON,
        # so once it is known to be Stripe's it is read as JSON.
        stripe.Webhook.construct_event(
            payload, signature, config.stripe_webhook_secret)
        event = json.loads(payload)
    except Exception:
        logger.warning("rejected a webhook with a bad signature")
        raise HTTPException(400, "Bad signature") from None

    try:
        event_at = float(event.get("created") or 0.0)
    except (TypeError, ValueError):
        event_at = 0.0
    # Off the event loop: it asks Stripe a question and writes to disk.
    # If that fails it is a 500, and Stripe sends the event again.
    await run_in_threadpool(
        stripe_billing.apply_event, str(event.get("type") or ""),
        (event.get("data") or {}).get("object") or {}, event_at)

    # 200 for everything we understood, including events we chose to
    # ignore. A non-2xx makes Stripe retry, and retrying an event this
    # app will never act on is noise for both sides.
    return {"received": True}
