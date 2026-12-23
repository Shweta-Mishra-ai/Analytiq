"""
services/stripe_billing.py — what Stripe says, turned into what we know.

The routes in api/billing.py talk to a customer. This talks to Stripe,
and its whole job is to write down facts about subscriptions so that the
account store can work out which plan each account is on. Nothing here
sets a plan.

Three things it has to get right, each of which was wrong first:

**Stripe's objects are not dictionaries.** They were for years, and the
webhook read them with `.get()`. A release of the SDK stopped that, so
every genuine event raised after its signature had been checked: the
customer was charged, the account was never told, and Stripe retried
into the same error for three days. Everything that comes from Stripe is
turned into plain data at the door, and nothing past it depends on which
SDK is installed.

**An event is a nudge, not the news.** Events arrive late, twice and out
of order, and two from the same second — which is what switching plans in
Stripe's portal produces — have no order to go by. So an event is only
taken to mean "something happened to this subscription". Stripe is then
asked how it stands now, and that answer is what is recorded. The event
itself is believed only when Stripe cannot be asked.

**Webhooks go missing.** An endpoint that was down for a deploy, a
secret that was rotated, an endpoint nobody registered. So Stripe is
also asked without being nudged: when a customer comes back from paying,
before anybody is sent to pay, and on a timer for everyone subscribed.
"""
from __future__ import annotations

import logging
import threading
import zlib
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

from app.config import config
from app.services import plans
from app.services.user_store import ENDED, LIVE, PAST_DUE, SUSPENDED

logger = logging.getLogger(__name__)

# What a subscription's status at Stripe means here.
#
# `incomplete` is missing on purpose. It is the window where a
# subscription exists and its first payment is still being confirmed,
# and it resolves within a day to active or to incomplete_expired.
# Granting on it hands out a plan that may never be paid for, and there
# is nothing to take away, so it is waited out.
STATES = {
    "active": LIVE,
    "trialing": LIVE,        # a promise the operator already made
    "past_due": PAST_DUE,
    "unpaid": SUSPENDED,
    "paused": SUSPENDED,
    "canceled": ENDED,
    "incomplete_expired": ENDED,
}

# The events that can change what an account is entitled to. Anything
# else is acknowledged and ignored — an endpoint that acts on every event
# it receives is one deploy away from acting on one nobody reviewed.
CHECKOUT_DONE = "checkout.session.completed"
SUBSCRIPTION_DELETED = "customer.subscription.deleted"
EVENTS = (CHECKOUT_DONE, "customer.subscription.created",
          "customer.subscription.updated", "customer.subscription.paused",
          "customer.subscription.resumed", SUBSCRIPTION_DELETED)

# The address of the webhook, so the preflight can look for it.
WEBHOOK_PATH = "/api/billing/webhook"

SETTLED = ("paid", "no_payment_required")

# Long enough for Stripe on a bad day. The SDK would wait 80 seconds, and
# by then the customer has given up on the page and clicked again.
TIMEOUT_SECONDS = 20

# What can become of an attempt to record something, beyond what
# user_store.record_subscription answers.
PENDING = "waiting for the payment to clear"
UNKNOWN = "no such subscription"
IGNORED = "ignored"


class CannotAsk(Exception):
    """Stripe did not answer, so nothing new is known."""


class CannotStopBilling(Exception):
    """Stripe may go on charging this account."""


# ── reaching Stripe ──────────────────────────────────────

_said: set = set()


def _say_once(message: str) -> None:
    """For a fault in the settings, which every visitor would repeat."""
    if message not in _said:
        _said.add(message)
        logger.warning(message)


def client():
    """The Stripe SDK with this deployment's key on it, or None."""
    if not config.stripe_configured:
        return None
    try:
        import stripe
    except ImportError:
        _say_once("STRIPE_SECRET_KEY is set but the stripe package is not "
                  "installed — checkout is unavailable")
        return None
    stripe.api_key = config.stripe_secret_key
    # A dropped connection at the till is worth a second try. Safe,
    # because the SDK sends the same idempotency key again.
    stripe.max_network_retries = 2
    if stripe.default_http_client is None:
        stripe.default_http_client = stripe.RequestsClient(
            timeout=TIMEOUT_SECONDS)
    return stripe


def can_complete_a_sale() -> bool:
    """Whether money taken now would buy the customer something.

    Without a webhook secret every event is refused, so nothing here
    would hear about a cancellation or a card that stopped working. And
    where accounts are not metered everybody already has everything, so
    a plan bought there would be paid for and change nothing. A shop in
    either state should not be open.
    """
    if not config.is_metered or client() is None:
        return False
    if not config.stripe_webhook_secret:
        _say_once("STRIPE_WEBHOOK_SECRET is not set, so checkout stays "
                  "closed: accounts would never hear what became of a "
                  "payment")
        return False
    return True


def plain(obj) -> dict:
    """A Stripe object as the plain data it was sent as."""
    if obj is None:
        return {}
    to_dict = getattr(obj, "to_dict", None)
    return to_dict() if callable(to_dict) else dict(obj)


def _call(method, *args, **params) -> dict:
    """What Stripe answers, as plain data. {} if it has no such thing.

    Everything else raises CannotAsk. "There was no earlier payment" and
    "nobody could say" used to be the same empty answer, and only one of
    them makes it safe to take another.
    """
    try:
        return plain(method(*args, **params))
    except Exception as e:
        if getattr(e, "code", "") == "resource_missing":
            return {}
        raise CannotAsk(str(e)) from e


class _Turns:
    """One at a time for each key, without a lock kept for every key."""

    def __init__(self) -> None:
        self._locks = [threading.Lock() for _ in range(64)]

    def __call__(self, key: str):
        return self._locks[zlib.crc32(str(key).encode("utf-8")) % 64]


# Held while an account's checkout is decided, so that two tabs cannot
# each be told that the other does not exist.
checkout_turn = _Turns()

# Held from asking about a subscription to writing down the answer, so
# that the answer written last is the one that was given last. Always
# taken after checkout_turn, never before it.
_subscription_turn = _Turns()


# ── reading what an object is about ──────────────────────

def _id_of(value) -> str:
    """The id in a field Stripe sends either as an id or expanded."""
    if isinstance(value, dict):
        value = value.get("id")
    return str(value or "")


def _owner_of(obj: dict) -> str:
    """Which account a Stripe object is about."""
    from app.services.user_store import user_store

    metadata = obj.get("metadata") or {}
    owner = obj.get("client_reference_id") or metadata.get("analytiq_owner")
    if owner:
        return str(owner).strip().lower()
    # Fall back to the customer, for a subscription somebody created in
    # Stripe's dashboard rather than through checkout here.
    found = user_store.by_customer_id(_id_of(obj.get("customer")))
    return found.username if found else ""


def _plan_by_price(sub: dict) -> str:
    """The plan Stripe is actually charging for, or "".

    Not the plan in the metadata. That is written once, at checkout, and
    never changes, so a customer who moved to Practice in Stripe's own
    portal, and was charged for Practice, was put back onto Solo.
    """
    by_price = {price: plan for plan, price in config.stripe_price_map.items()}
    for item in ((sub.get("items") or {}).get("data") or []):
        plan = by_price.get(_id_of(item.get("price")))
        if plan in plans.PLANS:
            return plan
    return ""


def _plan_asked_for(obj: dict) -> str:
    """The plan this was bought as. A guess, once some time has passed."""
    named = str((obj.get("metadata") or {}).get("analytiq_plan") or "")
    named = named.strip().lower()
    return named if named in plans.PLANS else ""


def _ends_at(sub: dict) -> float:
    """When a cancellation the customer already asked for takes effect.

    Nothing about their plan changes until then, but somebody who
    cancelled and still sees "Practice" with no date on it reasonably
    concludes that it did not work.
    """
    when = sub.get("cancel_at")
    if not when and sub.get("cancel_at_period_end"):
        when = sub.get("current_period_end")
        # Newer API versions keep the period on each item instead.
        for item in ((sub.get("items") or {}).get("data") or []):
            when = when or item.get("current_period_end")
    try:
        return float(when or 0.0)
    except (TypeError, ValueError):
        return 0.0


# ── writing it down ──────────────────────────────────────

def apply_event(kind: str, obj: dict, event_at: float = 0.0) -> str:
    """Act on one verified webhook event. Returns what came of it."""
    if kind not in EVENTS:
        logger.info("ignoring stripe event %s", kind)
        return IGNORED
    if kind == CHECKOUT_DONE:
        if str(obj.get("mode") or "subscription") != "subscription":
            return IGNORED
        subscription_id = _id_of(obj.get("subscription"))
    else:
        subscription_id = _id_of(obj.get("id"))
    if not subscription_id:
        logger.warning("stripe event %s names no subscription", kind)
        return IGNORED

    owner = _owner_of(obj)
    try:
        outcome = _read_and_record(client(), subscription_id, owner)
        if outcome != UNKNOWN:
            return outcome
    except CannotAsk:
        logger.warning("could not ask Stripe about subscription %s, so going "
                       "by the event itself", subscription_id, exc_info=True)
    with _subscription_turn(subscription_id):
        if kind == CHECKOUT_DONE:
            return _believe_checkout(obj, subscription_id, owner, event_at)
        return _record_subscription(obj, owner, said_at=event_at,
                                    deleted=kind == SUBSCRIPTION_DELETED)


def _read_and_record(stripe, subscription_id: str, owner: str = "") -> str:
    """Ask how a subscription stands and write down the answer."""
    with _subscription_turn(subscription_id):
        sub = _call(stripe.Subscription.retrieve, subscription_id)
        if not sub:
            # Never taken as an ending. A key from another Stripe account
            # pasted in by mistake would otherwise take every customer's
            # plan away, and an ending is for good.
            logger.error("Stripe has no subscription %s (%s) under the key "
                         "in use here. Is it the same Stripe account?",
                         subscription_id, owner or "for nobody we know")
            return UNKNOWN
        return _record_subscription(sub, owner)


def _believe_checkout(session: dict, subscription_id: str, owner: str,
                      event_at: float) -> str:
    """Record a purchase from the checkout alone.

    A checkout can complete before the money has moved. Granting on that
    hands out a plan for an invoice that may never be settled.
    """
    payment = str(session.get("payment_status") or "").strip().lower()
    if payment not in SETTLED:
        return PENDING
    return _record(owner, subscription_id, LIVE,
                   asked_for=_plan_asked_for(session),
                   customer=_id_of(session.get("customer")),
                   said_at=event_at,
                   test=not session.get("livemode", True))


def _record_subscription(sub: dict, owner: str = "", *, said_at: float = 0.0,
                         deleted: bool = False) -> str:
    """Record the state one subscription is in."""
    status = str(sub.get("status") or "").strip().lower()
    state = ENDED if deleted else STATES.get(status)
    owner = owner or _owner_of(sub)
    if state is None:
        logger.info("subscription %s for %s is %s — nothing to do until it "
                    "settles", sub.get("id"), owner or "nobody we know",
                    status or "in no stated state")
        return PENDING
    return _record(owner, _id_of(sub.get("id")), state,
                   plan=_plan_by_price(sub), asked_for=_plan_asked_for(sub),
                   customer=_id_of(sub.get("customer")),
                   said_at=said_at, ends_at=_ends_at(sub),
                   test=not sub.get("livemode", True))


def _record(owner: str, subscription_id: str, state: str, *, plan: str = "",
            asked_for: str = "", customer: str = "", said_at: float = 0.0,
            ends_at: float = 0.0, test: bool = False) -> str:
    """Write it to the account, and say so loudly when somebody is being
    charged and it could not be."""
    from app.services.user_store import user_store

    if not owner:
        # Ordinary where one Stripe account sells several things. Not
        # when it is for something sold here.
        if plan and state == LIVE:
            logger.error("somebody is paying for %s with subscription %s, "
                         "and nothing on it says which account it is for",
                         plan, subscription_id)
        else:
            logger.info("subscription %s belongs to no account here",
                        subscription_id)
        return "no such account"

    outcome = user_store.record_subscription(
        owner, subscription_id, state=state, plan=plan, asked_for=asked_for,
        customer_id=customer, said_at=said_at, ends_at=ends_at, test=test)
    if outcome == "no such account" and state == LIVE:
        logger.error("Stripe is charging for subscription %s, and the "
                     "account it names, %r, does not exist here. Refund it "
                     "or restore the account.", subscription_id, owner)
    if outcome != "applied":
        return outcome

    logger.info("subscription %s for %s is now %s", subscription_id, owner,
                state)
    user = user_store.get(owner)
    if user and state == LIVE and (
            subscription_id in user.unpriced_subscriptions):
        logger.error("%s is paying for subscription %s, and its price is not "
                     "in STRIPE_PRICES, so there is no telling which plan it "
                     "buys. Add the price; the account gets the plan at the "
                     "next check.", owner, subscription_id)
    if user and len(user.open_subscriptions) > 1:
        logger.error("%s has %d subscriptions open at once and is being "
                     "charged for each: %s. Cancel all but one in Stripe.",
                     owner, len(user.open_subscriptions),
                     ", ".join(user.open_subscriptions))
    return outcome


# ── asking without being nudged ──────────────────────────

@dataclass
class Standing:
    """Where an account is with Stripe, having just asked."""
    # The last checkout it was sent to, as it is now. Empty if there was
    # none, or if Stripe has never heard of it — the keys have been
    # swapped from test to live since.
    checkout: dict = field(default_factory=dict)
    # That checkout is finished and the money is on its way. Not the same
    # as unpaid: the customer has done their part, and sending them round
    # again would take it a second time.
    clearing: bool = False
    # Subscriptions on record that Stripe says it does not have.
    unknown: List[str] = field(default_factory=list)


def sync(stripe, owner: str) -> Standing:
    """Bring one account up to date. Raises CannotAsk if Stripe is silent."""
    from app.services.user_store import user_store

    standing, asked = Standing(), {}

    def ask(subscription_id: str) -> str:
        if subscription_id not in asked:
            asked[subscription_id] = _read_and_record(
                stripe, subscription_id, owner)
        return asked[subscription_id]

    user = user_store.get(owner)
    if user and user.billing_checkout_id:
        standing.checkout = _call(stripe.checkout.Session.retrieve,
                                  user.billing_checkout_id)
        started = _id_of(standing.checkout.get("subscription"))
        if standing.checkout.get("status") == "complete" and started:
            standing.clearing = ask(started) == PENDING

    user = user_store.get(owner)
    for subscription_id in (user.open_subscriptions if user else ()):
        if ask(subscription_id) == UNKNOWN:
            standing.unknown.append(subscription_id)
    return standing


def sync_account(owner: str) -> dict:
    """The same for a page to show: whether Stripe could be asked at all,
    and whether a payment is on its way but not here yet."""
    stripe = client()
    if stripe is None:
        return {"asked": False, "clearing": False}
    try:
        return {"asked": True, "clearing": sync(stripe, owner).clearing}
    except CannotAsk:
        logger.warning("could not check %s against Stripe", owner,
                       exc_info=True)
        return {"asked": False, "clearing": False}


def _every_subscription(stripe) -> Iterator[dict]:
    """Everything Stripe has not finished with, a page at a time."""
    params: dict = {"limit": 100}
    while True:
        page = _call(stripe.Subscription.list, **params)
        found = page.get("data") or []
        yield from found
        if not page.get("has_more") or not found:
            return
        params["starting_after"] = found[-1]["id"]


def sync_all() -> bool:
    """Check every subscription, on both sides. False if Stripe went quiet.

    The safety net under the webhook. A cancellation missed while the
    service was down would otherwise be a paid plan for ever, and a
    missed purchase a customer who paid for nothing.
    """
    from app.services.user_store import user_store

    stripe = client()
    if stripe is None:
        return True
    before = {u.username: u.plan for u in user_store.list()}
    # Ours that Stripe may have finished with...
    to_ask = {subscription_id: u.username for u in user_store.list()
              for subscription_id in u.open_subscriptions}
    try:
        # ...and Stripe's that we may never have heard of.
        for sub in _every_subscription(stripe):
            if sub["id"] not in to_ask and (_owner_of(sub)
                                            or _plan_by_price(sub)):
                to_ask[sub["id"]] = ""
        for subscription_id, owner in to_ask.items():
            _read_and_record(stripe, subscription_id, owner)
    except CannotAsk:
        logger.warning("could not finish checking subscriptions against "
                       "Stripe; trying again later", exc_info=True)
        return False

    for user in user_store.list():
        was = before.get(user.username, user.plan)
        if was != user.plan:
            logger.warning("%s is on %s and was on %s before subscriptions "
                           "were checked against Stripe. If this keeps "
                           "happening, webhooks are not arriving.",
                           user.username, user.plan or "no plan",
                           was or "no plan")
    return True


# ── stopping ─────────────────────────────────────────────

def stop_billing(owner: str) -> List[str]:
    """Cancel everything Stripe is charging this account for.

    For when the account itself is about to go. Deleting it and leaving
    the subscription is charging somebody every month for a service they
    can no longer sign in to. Raises CannotStopBilling if anything might
    still be charging them afterwards.
    """
    from app.services.user_store import user_store

    user = user_store.get(owner)
    if user is None:
        return []
    stripe = client()
    if stripe is None:
        if user.open_subscriptions:
            raise CannotStopBilling(
                "Stripe is not set up here any more, and {} still has a "
                "subscription with it ({}). Cancel that in the Stripe "
                "dashboard first.".format(
                    owner, ", ".join(user.open_subscriptions)))
        return []

    # Asked first, so that something bought a minute ago is found even
    # though the webhook about it has not arrived.
    with checkout_turn(user.username):
        try:
            standing = sync(stripe, user.username)
            if standing.unknown:
                raise CannotStopBilling(
                    "Stripe has no record of {} under the key in use here. "
                    "If it was started with another Stripe account, cancel "
                    "it there first.".format(", ".join(standing.unknown)))
            to_stop = list(user_store.get(owner).open_subscriptions)
            if standing.clearing:
                to_stop.append(_id_of(standing.checkout["subscription"]))
            for subscription_id in to_stop:
                _call(stripe.Subscription.cancel, subscription_id)
                user_store.record_subscription(owner, subscription_id,
                                               state=ENDED)
            if standing.checkout.get("status") == "open":
                # It could still be paid, for an account that is gone.
                _call(stripe.checkout.Session.expire,
                      standing.checkout["id"])
        except CannotAsk as e:
            raise CannotStopBilling(
                "Stripe could not be told to stop charging {}: {}".format(
                    owner, e)) from e
    return to_stop


# ── before opening the shop ──────────────────────────────

def preflight() -> dict:
    """Everything that would go wrong if somebody paid right now.

    Each of these is invisible until a customer finds it: a webhook
    nobody registered, a price that charges something other than what the
    pricing page says, a portal with switching turned off so that nobody
    can upgrade.
    """
    checks: List[dict] = []

    def note(ok: Optional[bool], what: str, detail: str = "") -> None:
        checks.append({"ok": ok, "what": what, "detail": detail})

    if not config.stripe_secret_key:
        return {"status": "off", "checks": [], "detail": (
            "Stripe is not set up, so nobody can pay online. You can still "
            "put an account on a plan yourself after a bank transfer or a "
            "UPI payment.")}

    paid = [k for k in plans.PUBLIC_PLANS if plans.PLANS[k].price_inr_month]
    prices = config.stripe_price_map
    unknown = sorted(set(prices) - set(plans.PLANS))
    unpriced = [k for k in paid if k not in prices]
    note(not unpriced, "Every paid plan has a price",
         "STRIPE_PRICES has nothing for {}, so it cannot be bought.".format(
             " or ".join(unpriced)) if unpriced else "")
    if unknown:
        note(False, "Every price belongs to a plan",
             "STRIPE_PRICES names {}, which is not a plan.".format(
                 ", ".join(unknown)))

    note(bool(config.stripe_webhook_secret), "Payments can be confirmed",
         "" if config.stripe_webhook_secret else
         "STRIPE_WEBHOOK_SECRET is not set. Checkout stays closed until it "
         "is, because accounts would never hear what became of a payment.")
    note(bool(config.is_metered), "Accounts have limits",
         "" if config.is_metered else
         "SIGNUP_ENABLED is off, so every account is unlimited. Checkout "
         "stays closed, because there would be nothing to buy.")
    address = return_address()
    note(bool(address), "Customers can find their way back",
         "" if address else
         "Neither PUBLIC_BASE_URL nor BILLING_RETURN_URL is set. Behind a "
         "proxy, customers would be returned to an address only the server "
         "can reach.")
    if not config.stripe_live:
        note(None, "These are test keys", "Nobody is really charged.")

    stripe = client()
    if stripe is None:
        note(False, "Stripe can be reached",
             "The stripe package is not installed, or STRIPE_PRICES is empty.")
        return _verdict(checks)

    for key in paid:
        if key in prices:
            _check_price(stripe, plans.PLANS[key], prices[key], note)
    _check_portal(stripe, [prices[k] for k in paid if k in prices], note)
    _check_webhook(stripe, note)
    return _verdict(checks)


def _verdict(checks: List[dict]) -> dict:
    problems = [c for c in checks if c["ok"] is False]
    return {
        "status": "problems" if problems else "ready",
        "checks": checks,
        "detail": ("{} thing{} to fix before taking a payment.".format(
            len(problems), "" if len(problems) == 1 else "s")
            if problems else "Ready to take a payment."),
    }


def _rupees(paise) -> str:
    whole, part = divmod(int(paise), 100)
    return "₹{:,}{}".format(whole, ".{:02d}".format(part) if part else "")


def _check_price(stripe, plan, price_id: str, note) -> None:
    """The price Stripe will charge against the one we advertise."""
    what = "{} charges what the pricing page says".format(plan.label)
    try:
        price = _call(stripe.Price.retrieve, price_id)
    except CannotAsk as e:
        note(False, what, "Stripe did not answer: {}".format(str(e)[:200]))
        return

    says = "{} a month".format(_rupees(plan.price_inr_month * 100))
    recurring = price.get("recurring") or {}
    amount = price.get("unit_amount")
    currency = str(price.get("currency") or "").upper()
    if not price:
        note(False, what, "Stripe has no price {}. Test and live keys each "
                          "have prices of their own.".format(price_id))
    elif not price.get("active", True):
        note(False, what, "That price is archived, so checkout would fail.")
    elif not recurring:
        note(False, what, "That price is a one-off payment, not a "
                          "subscription, so checkout would fail.")
    elif currency != "INR":
        note(False, what, "Stripe charges in {}. The page says {}.".format(
            currency or "an unstated currency", says))
    elif amount is None:
        note(False, what, "That price has no single amount to compare.")
    elif int(amount) != plan.price_inr_month * 100:
        note(False, what, "Stripe charges {}. The page says {}.".format(
            _rupees(amount), says))
    elif (recurring.get("interval") != "month"
          or int(recurring.get("interval_count") or 1) != 1):
        note(False, what, "Stripe charges every {} {}. The page says {}."
             .format(recurring.get("interval_count") or 1,
                     recurring.get("interval"), says))
    else:
        note(True, what)


def _check_portal(stripe, prices: List[str], note) -> None:
    """Whether a subscribed customer can switch, cancel and pay."""
    what = "Customers can change plan and cancel"
    try:
        found = _call(
            stripe.billing_portal.Configuration.list, is_default=True,
            limit=1, expand=["data.features.subscription_update.products"]
        ).get("data") or []
    except CannotAsk as e:
        # A restricted key may not be allowed to look. That is not a
        # fault in the setup, only something this cannot see.
        note(None, what, "Could not check: {}".format(str(e)[:200]))
        return
    if not found:
        note(False, what,
             "The customer portal has never been set up. Save its settings "
             "once in the Stripe dashboard, under Billing.")
        return
    features = found[0].get("features") or {}
    off = [label for key, label in (
        ("subscription_update", "switch plans"),
        ("subscription_cancel", "cancel"),
        ("payment_method_update", "change their card"))
        if not (features.get(key) or {}).get("enabled")]
    if off:
        note(False, what, "In the customer portal settings, customers are "
                          "not allowed to {}.".format(" or ".join(off)))
        return
    products = (features.get("subscription_update") or {}).get("products")
    offered = {price for product in products or []
               for price in product.get("prices") or []}
    missing = [p for p in prices if p not in offered]
    if products is not None and missing:
        note(False, what, "The customer portal does not offer {}, so nobody "
                          "can switch to it. Add it there under the plans "
                          "customers can switch between.".format(
                              " or ".join(missing)))
        return
    note(True, what)


def _check_webhook(stripe, note) -> None:
    """Whether Stripe has been told where to send events."""
    what = "Stripe sends payments here"
    try:
        endpoints = _call(stripe.WebhookEndpoint.list, limit=100).get("data")
    except CannotAsk as e:
        note(None, what, "Could not check: {}".format(str(e)[:200]))
        return
    ours = [e for e in endpoints or []
            if str(e.get("url") or "").rstrip("/").endswith(WEBHOOK_PATH)
            and e.get("status") != "disabled"]
    if not ours:
        note(False, what, "No webhook in Stripe points at {}. Add one, or "
                          "customers pay and their plan never changes."
             .format(WEBHOOK_PATH))
        return
    sent = {event for e in ours for event in (e.get("enabled_events") or [])}
    missing = [] if "*" in sent else [e for e in EVENTS if e not in sent]
    note(not missing, what, "That webhook does not send {}.".format(
        ", ".join(missing)) if missing else "")


def return_address(fallback: str = "") -> str:
    """Where a customer is sent back to, without a trailing slash.

    PUBLIC_BASE_URL is the deployment saying what its outside address is,
    and share links and scheduled emails already use it. Billing read
    only its own variable, so a deployment that had set the general one
    still returned paying customers to the container's internal address.
    """
    import os

    return (config.billing_return_url.strip()
            or (os.environ.get("PUBLIC_BASE_URL") or "").strip()
            or fallback).rstrip("/")
