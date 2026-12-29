"""
Nobody is charged for something they did not get, or charged twice.

This is the money path, and for a while none of it was tested. When it
was, the tests handed the webhook plain dictionaries, which is not what
the Stripe SDK hands it: they passed, and every real payment crashed.
So these go through the real routes and the SDK that is installed, with
only the network replaced (stripe_double.py).

The failures they are here for, each reproduced against the app first:

  * a payment that never completed granted the paid plan
  * a cancellation, or a card that had failed for good, kept it
  * a late duplicate event put a cancelled customer back on it
  * a customer who upgraded in Stripe's portal was charged for the
    larger plan and left on the smaller one
  * an abandoned checkout expiring took the plan off a customer who was
    paying for a different subscription
  * a second click, before the first payment had shown up, sold a second
    subscription beside the first
  * a customer who cancelled and came back the same day could not pay

Most run twice: with Stripe there to be asked, and with nothing to go by
but the event.
"""
from __future__ import annotations

import errno
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import stripe as sdk
from fastapi.testclient import TestClient
from stripe_double import StripeDouble, signed

from app.config import config
from app.services import plans, stripe_billing, tokens
from app.services.load_control import heavy, limiter
from app.services.user_store import GRACE_DAYS, UserStore

SECRET = "whsec_test"
DAY = 86400


class Shop:
    """A deployment that sells plans, and the people it deals with."""

    def __init__(self, client, store, stripe):
        self.client, self.store, self.stripe = client, store, stripe
        # Whether Stripe answers when an event makes us ask.
        self.answers = True

    # ── the customer ─────────────────────────────────────
    def _as(self, name):
        return {"Authorization": "Bearer " + tokens.issue_token(name)}

    def post(self, path, name="amy", **body):
        return self.client.post("/api/billing/" + path, json=body,
                                headers=self._as(name))

    def account(self, name="amy"):
        r = self.client.get("/api/billing/subscription",
                            headers=self._as(name))
        assert r.status_code == 200, r.text
        return r.json()

    def checkout(self, plan="solo", name="amy"):
        """The checkout this account is sent to."""
        r = self.post("checkout", name, plan=plan)
        assert r.status_code == 200, r.text
        return r.json()["url"].rsplit("/", 1)[-1]

    def refusal(self, plan="solo", name="amy", status=409):
        """What they are told instead, having made sure nothing opened."""
        before = len(self.stripe.sessions)
        r = self.post("checkout", name, plan=plan)
        assert r.status_code == status, r.text
        assert len(self.stripe.sessions) == before
        return r.json()["detail"]

    def buy(self, plan="solo", name="amy"):
        """Go through checkout, pay, and have Stripe say so."""
        session = self.checkout(plan, name)
        self.deliver(self.stripe.pay(session))
        assert self.plan(name) == plan
        return self.stripe.sessions[session]["subscription"]

    # ── Stripe's side ────────────────────────────────────
    def deliver(self, event, status=200):
        body, headers = signed(event, SECRET)
        down, self.stripe.unreachable = (
            self.stripe.unreachable, "" if self.answers else ".")
        try:
            r = self.client.post("/api/billing/webhook", content=body,
                                 headers=headers)
        finally:
            self.stripe.unreachable = down
        assert r.status_code == status, r.text

    # ── what is on record ────────────────────────────────
    def plan(self, name="amy"):
        return self.store.get(name).plan

    def reopened(self):
        """The same accounts, as the next process will read them."""
        return UserStore(self.store.path)


@pytest.fixture()
def shop(monkeypatch, tmp_path):
    for name, value in {
            "stripe_secret_key": "sk_test_x",
            "stripe_webhook_secret": SECRET,
            "stripe_prices": "solo=price_solo,practice=price_practice",
            "billing_return_url": "https://analytiq.example.com",
            "signup_enabled": True, "signup_plan": "free",
            "app_admin_key": "operator-key"}.items():
        monkeypatch.setattr(config, name, value, raising=False)

    import app.api.accounts as accounts_api
    import app.api.customers as customers_api
    import app.api.billing as billing_api
    import app.main as main
    import app.services.auth as auth
    import app.services.user_store as us
    store = UserStore(str(tmp_path / "users.json"))
    for module in (us, accounts_api, customers_api, billing_api, auth,
                   main):
        monkeypatch.setattr(module, "user_store", store, raising=False)

    double = StripeDouble()
    monkeypatch.setattr(sdk, "default_http_client", double)
    monkeypatch.setattr(stripe_billing, "_said", set())
    store.create("amy", "a-good-password-1", email="amy@example.com",
                 plan="free")
    limiter.reset()
    yield Shop(TestClient(main.app, raise_server_exceptions=False), store,
               double)
    limiter.reset()


@pytest.fixture(params=["asking Stripe", "from the event alone"])
def either_way(request, shop):
    """The same shop, with Stripe answering and with it silent."""
    shop.answers = request.param == "asking Stripe"
    return shop


# ══════════════════════════════════════════════════════════
#  What each state of a subscription is worth
# ══════════════════════════════════════════════════════════

@pytest.mark.parametrize("status", ["active", "trialing"])
def test_a_paying_customer_gets_their_plan(either_way, status):
    shop = either_way
    shop.deliver(shop.stripe.pay(shop.checkout("practice"), status=status))
    assert shop.plan() == "practice"
    assert shop.account()["source"] == "subscription"


def test_a_payment_grants_nothing_until_it_arrives(either_way):
    """A checkout can complete with the bank still thinking about it."""
    shop = either_way
    session = shop.checkout("practice")
    shop.deliver(shop.stripe.pay(session, status="incomplete"))
    assert shop.plan() == "free"

    sub = shop.stripe.sessions[session]["subscription"]
    shop.deliver(shop.stripe.change(sub, status="active"))
    assert shop.plan() == "practice"


@pytest.mark.parametrize("status", ["canceled", "unpaid", "paused",
                                    "incomplete_expired"])
def test_an_account_that_stopped_paying_loses_the_plan_and_no_more(
        either_way, status):
    """It falls to the free tier, never to no access. The datasets are
    the customer's, and an unpaid bill is no reason to hold them."""
    shop = either_way
    sub = shop.buy("practice")
    shop.deliver(shop.stripe.change(sub, status=status))

    assert shop.plan() == "free"
    account = shop.account()
    assert account["limits"]["datasets"] == plans.PLANS["free"].datasets
    assert account["portal_available"], "they may want to come back"
    # And the page can say why, where there is something to be done.
    assert account["on_hold"] is (status in ("unpaid", "paused"))


def test_a_failed_card_keeps_its_plan_while_stripe_retries(either_way):
    shop = either_way
    sub = shop.buy("practice")
    shop.deliver(shop.stripe.change(sub, status="past_due"))
    assert shop.plan() == "practice"
    assert shop.account()["past_due"] is True
    assert shop.account()["on_hold"] is False

    shop.deliver(shop.stripe.change(sub, status="active"))
    assert shop.account()["past_due"] is False


def test_a_failed_card_does_not_keep_its_plan_for_ever(shop):
    """Stripe can be set to leave a subscription past due for good."""
    sub = shop.buy("practice")
    shop.deliver(shop.stripe.change(sub, status="past_due"))
    record = shop.store._users["amy"].subscriptions[sub]

    record["failing_since"] -= (GRACE_DAYS - 1) * DAY
    assert shop.plan() == "practice"
    record["failing_since"] -= 2 * DAY
    assert shop.plan() == "free"
    assert shop.account()["on_hold"] is True
    # Still charging, or trying to, so still not to be sold another.
    assert "already has a subscription" in shop.refusal("practice")

    # More retries do not start the clock again.
    shop.deliver(shop.stripe.change(sub, status="past_due"))
    assert shop.plan() == "free"


def test_an_upgrade_that_was_not_paid_for_is_not_given(either_way):
    shop = either_way
    sub = shop.buy("solo")
    shop.deliver(shop.stripe.change(sub, price="price_practice",
                                    status="past_due"))
    assert shop.plan() == "solo"


# ══════════════════════════════════════════════════════════
#  The plan Stripe charges for is the plan they get
# ══════════════════════════════════════════════════════════

def test_a_change_of_plan_in_the_portal_reaches_the_account(either_way):
    """The metadata still says what was bought on the first day."""
    shop = either_way
    sub = shop.buy("solo")
    shop.deliver(shop.stripe.change(sub, price="price_practice"))
    assert shop.plan() == "practice"
    shop.deliver(shop.stripe.change(sub, price="price_solo"))
    assert shop.plan() == "solo"


def test_two_changes_in_one_second_end_on_the_last_one(shop):
    """Events are stamped to the second, so two from the same one have
    no order. Only asking can tell which came last."""
    sub = shop.buy("solo")
    up = shop.stripe.change(sub, price="price_practice")
    down = shop.stripe.change(sub, price="price_solo")
    up["created"] = down["created"]
    shop.deliver(down)
    shop.deliver(up)
    assert shop.plan() == "solo"


def test_replacing_a_price_leaves_people_on_their_plan(either_way,
                                                       monkeypatch):
    """Next year's price goes into the settings. This year's customers
    are still paying the old one."""
    shop = either_way
    sub = shop.buy("practice")
    monkeypatch.setattr(config, "stripe_prices",
                        "solo=price_solo,practice=price_practice_2027")
    shop.deliver(shop.stripe.change(sub))
    assert shop.plan() == "practice"


def test_a_price_nobody_told_us_about_is_charged_for_and_said_so(
        shop, monkeypatch, caplog):
    sub = shop.stripe.subscribe("price_new",
                                metadata={"analytiq_owner": "amy"})
    shop.deliver(shop.stripe.event("customer.subscription.created", sub))
    assert shop.plan() == "free"
    assert "not in STRIPE_PRICES" in caplog.text
    assert "already has a subscription" in shop.refusal("solo")

    monkeypatch.setattr(config, "stripe_prices",
                        "solo=price_solo,practice=price_new")
    assert stripe_billing.sync_all()
    assert shop.plan() == "practice"


# ══════════════════════════════════════════════════════════
#  Late, repeated and out of order
# ══════════════════════════════════════════════════════════

def test_nothing_that_arrives_late_undoes_a_cancellation(either_way):
    shop = either_way
    session = shop.checkout("practice")
    paid = shop.stripe.pay(session)
    sub = shop.stripe.sessions[session]["subscription"]
    renewed = shop.stripe.change(sub)
    ended = shop.stripe.end(sub)
    # Cancelling sends both of these, in the same second.
    renewed["created"] = ended["created"]
    shop.deliver(paid)
    for event in (ended, renewed, paid, ended):
        shop.deliver(event)
        assert shop.plan() == "free"
        assert not shop.account()["subscribed"]


def test_an_older_event_does_not_undo_a_newer_one(either_way):
    shop = either_way
    sub = shop.buy("solo")
    up = shop.stripe.change(sub, price="price_practice")
    down = shop.stripe.change(sub, price="price_solo")
    shop.deliver(down)
    shop.deliver(up)
    assert shop.plan() == "solo"


def test_the_same_event_twice_is_harmless(either_way):
    shop = either_way
    event = shop.stripe.pay(shop.checkout("solo"))
    shop.deliver(event)
    before = shop.store.get("amy")
    shop.deliver(event)
    assert shop.store.get("amy") == before


# ══════════════════════════════════════════════════════════
#  More than one subscription
# ══════════════════════════════════════════════════════════

def test_an_abandoned_checkout_expiring_leaves_a_paid_plan_alone(either_way):
    shop = either_way
    session = shop.checkout("practice")
    shop.deliver(shop.stripe.pay(session, status="incomplete"))
    paid_for = shop.stripe.subscribe("price_solo",
                                     metadata={"analytiq_owner": "amy"})
    shop.deliver(shop.stripe.event("customer.subscription.created", paid_for))
    assert shop.plan() == "solo"

    abandoned = shop.stripe.sessions[session]["subscription"]
    shop.deliver(shop.stripe.change(abandoned, status="incomplete_expired"))
    assert shop.plan() == "solo"


def test_an_attempt_that_failed_does_not_become_who_they_are(either_way):
    """Stripe makes up a customer for every first checkout. The one with
    the cards and the invoices is the one who paid."""
    shop = either_way
    session = shop.checkout("practice")
    shop.deliver(shop.stripe.pay(session, status="incomplete"))
    paid_for = shop.stripe.subscribe("price_solo",
                                     metadata={"analytiq_owner": "amy"})
    shop.deliver(shop.stripe.event("customer.subscription.created", paid_for))
    shop.deliver(shop.stripe.end(paid_for["id"]))

    failed = shop.stripe.sessions[session]["subscription"]
    shop.deliver(shop.stripe.change(failed, status="incomplete_expired"))
    assert shop.store.get("amy").billing_customer_id == paid_for["customer"]


def test_paying_twice_is_said_out_loud(either_way, caplog):
    shop = either_way
    first = shop.buy("solo")
    second = shop.stripe.subscribe("price_practice",
                                   metadata={"analytiq_owner": "amy"})
    shop.deliver(shop.stripe.event("customer.subscription.created", second))
    assert shop.plan() == "practice", "the better of what they pay for"
    assert "2 subscriptions open at once" in caplog.text
    assert first in caplog.text and second["id"] in caplog.text

    shop.deliver(shop.stripe.end(second["id"]))
    assert shop.plan() == "solo", "and the other when one ends"


# ══════════════════════════════════════════════════════════
#  Whose payment it is
# ══════════════════════════════════════════════════════════

def test_a_subscription_made_by_hand_finds_its_customer(either_way):
    """Made in Stripe's dashboard, so nothing on it names an account."""
    shop = either_way
    old = shop.buy("solo")
    customer = shop.stripe.subscriptions[old]["customer"]
    shop.deliver(shop.stripe.end(old))
    new = shop.stripe.subscribe("price_practice", customer=customer)
    shop.deliver(shop.stripe.event("customer.subscription.created", new))
    assert shop.plan() == "practice"


def test_money_for_an_account_that_does_not_exist_is_said_out_loud(
        either_way, caplog):
    shop = either_way
    sub = shop.stripe.subscribe(metadata={"analytiq_owner": "nobody"})
    shop.deliver(shop.stripe.event("customer.subscription.created", sub))
    assert "'nobody', does not exist here" in caplog.text
    assert shop.plan() == "free"

    caplog.clear()
    sub = shop.stripe.subscribe()
    shop.deliver(shop.stripe.event("customer.subscription.created", sub))
    assert "which account it is for" in caplog.text


def test_another_product_sold_through_the_same_stripe_is_left_alone(
        either_way, caplog):
    shop = either_way
    sub = shop.stripe.subscribe("price_of_something_else")
    shop.deliver(shop.stripe.event("customer.subscription.created", sub))
    assert shop.plan() == "free"
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


# ══════════════════════════════════════════════════════════
#  Given by hand
# ══════════════════════════════════════════════════════════

def test_a_plan_paid_for_by_bank_transfer_ends_on_its_day(shop):
    shop.store.grant_plan("amy", "practice", until=time.time() + DAY,
                          note="UPI, March")
    account = shop.account()
    assert (account["plan"], account["source"]) == ("practice", "granted")
    assert account["until"] > time.time()

    shop.store.grant_plan("amy", "practice", until=time.time() - 1)
    assert shop.plan() == "free"
    shop.store.grant_plan("amy", "practice")
    assert shop.plan() == "practice"
    shop.store.grant_plan("amy", "")
    assert shop.plan() == "free"


def test_a_grant_never_leaves_a_paying_customer_with_less(shop):
    sub = shop.buy("practice")
    shop.store.grant_plan("amy", "solo")
    assert shop.plan() == "practice"
    shop.deliver(shop.stripe.end(sub))
    assert shop.plan() == "solo"


# ══════════════════════════════════════════════════════════
#  Never charged twice
# ══════════════════════════════════════════════════════════

def test_a_subscribed_account_is_pointed_at_the_portal(shop):
    shop.buy("solo")
    assert "billing portal" in shop.refusal("practice")
    r = shop.post("portal")
    assert r.status_code == 200
    assert r.json()["url"].endswith(shop.store.get("amy").billing_customer_id)
    asked, = shop.stripe.requests("post", "/billing_portal/sessions")
    assert asked["return_url"] == (
        "https://analytiq.example.com/account?billing=changed")


def test_paying_and_clicking_again_is_one_payment(shop):
    """The one that costs the most trust. The webhook is a second late,
    the page still says Free, and the button is still there."""
    shop.stripe.pay(shop.checkout("solo"))
    assert "Your payment went through" in shop.refusal("solo")
    assert shop.plan() == "solo"
    assert len(shop.stripe.being_charged) == 1
    assert shop.stripe.payable == []


def test_a_payment_still_clearing_is_not_taken_again(shop):
    session = shop.checkout("solo")
    shop.stripe.pay(session, status="incomplete")
    assert "still being confirmed" in shop.refusal("solo")
    assert "still being confirmed" in shop.refusal("practice")

    # The bank said no in the end. Now they may.
    sub = shop.stripe.sessions[session]["subscription"]
    shop.stripe.change(sub, status="incomplete_expired")
    assert shop.checkout("solo") != session


def test_clicking_twice_opens_one_checkout(shop):
    assert shop.checkout("solo") == shop.checkout("solo")
    assert len(shop.stripe.sessions) == 1


def test_clicking_twice_at_once_opens_one_checkout(shop):
    with ThreadPoolExecutor(6) as pool:
        opened = set(pool.map(lambda _: shop.checkout("solo"), range(6)))
    assert len(opened) == 1
    assert len(shop.stripe.sessions) == 1


def test_changing_your_mind_leaves_one_checkout_that_can_be_paid(shop):
    shop.checkout("solo")
    practice = shop.checkout("practice")
    assert shop.stripe.payable == [practice]


def test_two_plans_at_once_leave_one_checkout_that_can_be_paid(shop):
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(shop.checkout, ["solo", "practice"] * 3))
    assert len(shop.stripe.payable) == 1


def test_a_checkout_paid_while_we_were_closing_it_is_not_paid_again(shop):
    solo = shop.checkout("solo")
    shop.stripe.meanwhile["post .*/expire"] = lambda: shop.stripe.pay(solo)
    assert "just paid" in shop.refusal("practice")
    assert "went through" in shop.refusal("practice")
    assert len(shop.stripe.being_charged) == 1


def test_no_money_is_taken_while_stripe_cannot_say_what_was_paid(shop):
    session = shop.checkout("solo")
    shop.stripe.pay(session)
    shop.stripe.unreachable = "get "
    detail = shop.refusal("solo", status=502)
    assert "whether you have already paid" in detail
    assert "connection dropped" not in detail


def test_an_account_is_not_sold_what_it_already_has(shop):
    until = time.mktime((2099, 3, 31, 12, 0, 0, 0, 0, 0))
    shop.store.grant_plan("amy", "practice", until=until)
    for plan in ("solo", "practice"):
        detail = shop.refusal(plan)
        assert "already on the Practice plan until 31 March 2099" in detail
    shop.store.grant_plan("amy", "solo")
    assert shop.checkout("practice"), "but it can still move up"


# ══════════════════════════════════════════════════════════
#  And never kept from paying
# ══════════════════════════════════════════════════════════

def test_coming_back_the_day_you_cancelled(shop):
    """Stripe answers a repeated key with the first response for a day,
    and the first response is a checkout already finished."""
    shop.deliver(shop.stripe.end(shop.buy("solo")))
    assert shop.plan() == "free"
    shop.buy("solo")


def test_an_expired_checkout_is_replaced(shop):
    old = shop.checkout("solo")
    shop.stripe.sessions[old].update(status="expired", url=None)
    new = shop.checkout("solo")
    assert shop.stripe.payable == [new]


def test_a_failed_attempt_can_be_made_again(shop):
    shop.stripe.unreachable = "post /checkout/sessions$"
    detail = shop.refusal("solo", status=502)
    assert "Nothing was charged" in detail
    assert "connection dropped" not in detail
    shop.stripe.unreachable = ""
    assert shop.checkout("solo")


def test_the_till_is_open_while_reports_are_being_built(shop):
    with heavy:
        with heavy:
            started = time.monotonic()
            assert shop.checkout("solo")
    assert time.monotonic() - started < 2


def test_who_is_paying_is_on_everything_stripe_is_told(shop):
    """People pay with a different address than they signed up with."""
    session = shop.stripe.sessions[shop.checkout("practice")]
    asked, = shop.stripe.requests("post", "/checkout/sessions")
    assert session["client_reference_id"] == "amy"
    assert session["metadata"]["analytiq_owner"] == "amy"
    assert session["metadata"]["analytiq_plan"] == "practice"
    assert asked["subscription_data"]["metadata"] == session["metadata"]
    assert session["success_url"] == (
        "https://analytiq.example.com/account?upgraded=practice")
    assert session["customer_email"] == "amy@example.com"


def test_a_returning_customer_is_the_same_customer(shop):
    """By email alone Stripe would start a second one, and their cards
    and invoices would be split between the two for good."""
    sub = shop.buy("solo")
    customer = shop.stripe.subscriptions[sub]["customer"]
    shop.deliver(shop.stripe.end(sub))
    session = shop.stripe.sessions[shop.checkout("solo")]
    assert session["customer"] == customer
    assert session["customer_email"] is None


def test_a_customer_stripe_no_longer_has_can_still_buy(shop):
    sub = shop.buy("solo")
    shop.deliver(shop.stripe.end(sub))
    shop.stripe.customers.clear()
    session = shop.stripe.sessions[shop.checkout("solo")]
    assert session["customer"] is None
    assert session["customer_email"] == "amy@example.com"


@pytest.mark.parametrize("plan", ["free", "unlimited", "gold", ""])
def test_only_a_plan_that_is_for_sale_can_be_bought(shop, plan):
    shop.refusal(plan, status=422)


def test_a_plan_with_no_price_is_not_sold(shop, monkeypatch):
    monkeypatch.setattr(config, "stripe_prices", "solo=price_solo")
    assert "no price" in shop.refusal("practice", status=503)


@pytest.mark.parametrize("name, value", [
    ("stripe_webhook_secret", ""),      # we would never hear it ended
    ("signup_enabled", False),          # everybody has everything already
    ("stripe_secret_key", ""),
    ("stripe_prices", ""),
])
def test_a_shop_that_could_not_deliver_is_closed(shop, monkeypatch, name,
                                                 value):
    monkeypatch.setattr(config, name, value)
    catalogue = shop.client.get("/api/billing/plans").json()
    assert catalogue["checkout_available"] is False
    shop.refusal("solo", status=503)
    assert shop.stripe.asked == []


def test_nobody_is_charged_for_an_account_that_does_not_exist(shop,
                                                              monkeypatch):
    """Before the first account, whoever opens the app is let in as the
    single user. There is nothing there to put on a plan."""
    monkeypatch.setattr(config, "app_admin_key", "")
    shop.store.delete("amy")
    r = shop.client.post("/api/billing/checkout", json={"plan": "solo"})
    assert r.status_code == 409
    assert "no customer account" in r.json()["detail"]
    assert shop.stripe.sessions == {}


# ══════════════════════════════════════════════════════════
#  When nobody tells us
# ══════════════════════════════════════════════════════════

def test_coming_back_from_paying_does_not_wait_for_the_webhook(shop):
    shop.stripe.pay(shop.checkout("practice"))
    now = shop.post("refresh").json()
    assert (now["plan"], now["subscribed"]) == ("practice", True)
    assert (now["asked"], now["clearing"]) == (True, False)


def test_a_payment_on_its_way_is_not_shown_as_no_payment(shop):
    shop.stripe.pay(shop.checkout("practice"), status="incomplete")
    now = shop.post("refresh").json()
    assert (now["plan"], now["clearing"]) == ("free", True)


def test_a_cancellation_shows_the_day_it_takes_effect(shop):
    """The plan does not change until then, and a page that still says
    Practice with no date on it looks as though it had not worked."""
    sub = shop.buy("practice")
    shop.stripe.change(sub, cancel_at_period_end=True)
    now = shop.post("refresh").json()
    period = shop.stripe.subscriptions[sub]["items"]["data"][0]
    assert now["plan"] == "practice"
    assert now["cancels_at"] == period["current_period_end"]

    shop.stripe.change(sub, cancel_at_period_end=False)
    assert shop.post("refresh").json()["cancels_at"] == 0


def test_stripe_being_down_takes_nothing_away(shop):
    shop.buy("practice")
    shop.stripe.unreachable = "."
    now = shop.post("refresh").json()
    assert (now["plan"], now["asked"]) == ("practice", False)
    assert stripe_billing.sync_all() is False
    assert shop.plan() == "practice"
    assert shop.post("portal").status_code == 502


def test_what_the_webhook_missed_is_found_on_the_timer(shop, caplog):
    shop.store.create("ben", "a-good-password-1", plan="free")
    cancelled = shop.buy("practice")
    shop.stripe.end(cancelled)
    shop.stripe.subscribe("price_solo", metadata={"analytiq_owner": "ben"})

    assert stripe_billing.sync_all() is True
    assert shop.plan() == "free"
    assert shop.plan("ben") == "solo"
    assert "webhooks are not arriving" in caplog.text


def test_the_timer_reads_past_the_first_page(shop):
    for _ in range(230):
        shop.stripe.subscribe("price_of_something_else")
    shop.stripe.subscribe("price_solo", metadata={"analytiq_owner": "amy"})
    assert stripe_billing.sync_all()
    assert shop.plan() == "solo"


def test_the_timer_checks_at_once_and_then_rarely(monkeypatch):
    """A webhook goes missing while the service is down for a deploy."""
    import asyncio

    import app.main as main
    from app.services import artifacts, jobs, schedules

    checks, ticks = [], []
    answers = iter([False, True, True])
    clock = {"now": 1000.0}

    async def tick(seconds):
        clock["now"] += seconds
        ticks.append(clock["now"])
        if len(ticks) > 200:
            raise asyncio.CancelledError

    monkeypatch.setattr(main.asyncio, "sleep", tick)
    monkeypatch.setattr(main.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(schedules, "run_due", lambda: 0)
    monkeypatch.setattr(jobs, "reap_all", lambda: 0)
    monkeypatch.setattr(artifacts.store, "sweep", lambda: 0)

    async def directly(work, *args):
        return work(*args)

    def check():
        checks.append(clock["now"])
        return next(answers, True)

    monkeypatch.setattr(main.asyncio, "to_thread", directly)
    monkeypatch.setattr(stripe_billing, "sync_all", check)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main.schedule_loop())

    first, second, third = checks[:3]
    assert first == ticks[0], "at the first tick after a start"
    assert second - first <= main.BILLING_RETRY_SECONDS + 300, \
        "soon again when Stripe did not answer"
    assert third - second >= main.BILLING_CHECK_SECONDS, \
        "and rarely once it has"


def test_the_wrong_key_does_not_end_everybody(shop, caplog):
    """An ending is for good. A key from another Stripe account, pasted
    in for a minute, must not be able to cause one."""
    shop.buy("practice")
    kept, shop.stripe.subscriptions = shop.stripe.subscriptions, {}
    stripe_billing.sync_all()
    shop.post("refresh")
    assert shop.plan() == "practice"
    assert "Is it the same Stripe account?" in caplog.text
    assert "amy" in caplog.text

    shop.stripe.subscriptions = kept
    stripe_billing.sync_all()
    assert shop.plan() == "practice"


# ══════════════════════════════════════════════════════════
#  From trying it out to selling it
# ══════════════════════════════════════════════════════════

def _go_live(shop, monkeypatch):
    """New keys, and a Stripe that has never heard of the test data."""
    monkeypatch.setattr(config, "stripe_secret_key", "sk_live_x")
    before = (shop.stripe.sessions, shop.stripe.subscriptions,
              shop.stripe.customers)
    shop.stripe.live = True
    (shop.stripe.sessions, shop.stripe.subscriptions,
     shop.stripe.customers) = {}, {}, {}
    return before


def test_a_plan_bought_with_a_test_card_ends_when_the_shop_opens(
        shop, monkeypatch):
    shop.buy("practice")
    _go_live(shop, monkeypatch)

    account = shop.account()
    assert account["plan"] == "free"
    assert not account["subscribed"]
    assert not account["portal_available"], "it could not be opened"
    assert shop.post("portal").status_code == 404

    shop.buy("practice")                 # and they can pay for it now
    assert stripe_billing.sync_all()
    assert shop.plan() == "practice"


def test_going_back_to_test_keys_takes_nothing_from_who_pays(shop,
                                                             monkeypatch):
    _go_live(shop, monkeypatch)
    shop.buy("practice")
    monkeypatch.setattr(config, "stripe_secret_key", "sk_test_x")
    shop.stripe.subscriptions = {}
    stripe_billing.sync_all()
    assert shop.plan() == "practice"


# ══════════════════════════════════════════════════════════
#  Written down
# ══════════════════════════════════════════════════════════

def test_a_payment_that_cannot_be_written_down_is_sent_again(shop,
                                                             monkeypatch):
    """Answering 200 with it only in memory loses it at the next
    restart, and Stripe has no reason to mention it again."""
    event = shop.stripe.pay(shop.checkout("practice"))

    def full(*_):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(os, "replace", full)
        shop.deliver(event, status=500)
        assert shop.plan() == "free", "what we say is what we have written"

    shop.deliver(event)
    assert shop.plan() == "practice"
    assert shop.reopened().get("amy") == shop.store.get("amy")


def test_a_full_disk_leaves_the_accounts_as_they_were(shop, monkeypatch):
    def full(*_):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", full)
    for attempt in (
            lambda: shop.store.create("ben", "a-good-password-1"),
            lambda: shop.store.delete("amy"),
            lambda: shop.store.set_password("amy", "another-password-1"),
            lambda: shop.store.grant_plan("amy", "practice")):
        with pytest.raises(OSError):
            attempt()
    monkeypatch.undo()
    assert shop.store.get("ben") is None
    assert shop.store.verify("amy", "a-good-password-1")
    assert shop.plan() == "free"


def test_a_restart_remembers_everything(shop):
    sub = shop.buy("practice")
    shop.deliver(shop.stripe.change(sub, status="past_due"))
    shop.store.create("ben", "a-good-password-1", email="ben@example.com")
    shop.store.grant_plan("ben", "solo", until=time.time() + DAY, note="UPI")
    assert shop.reopened().list() == shop.store.list()
    assert shop.reopened()._users == shop.store._users


def test_an_account_file_from_the_version_before_is_understood(shop):
    """It kept one plan and one subscription, and overwrote the plan."""
    old = {"username": "amy", "salt": "c2FsdA==", "password_hash": "aGFzaA==",
           "created_at": 1.0, "is_admin": False, "email": "amy@example.com",
           "plan": "practice", "plan_since": 5.0,
           "billing_customer_id": "cus_9",
           "billing_subscription_id": "sub_9", "billing_event_at": 1000.0}
    signed_up = {**old, "username": "ben", "email": "", "plan": "solo",
                 "billing_customer_id": "", "billing_subscription_id": ""}
    with open(shop.store.path, "w", encoding="utf-8") as f:
        json.dump({"amy": old, "ben": signed_up}, f)

    store = shop.reopened()
    amy, ben = store.get("amy"), store.get("ben")
    assert (amy.plan, amy.plan_source) == ("practice", "subscription")
    assert amy.open_subscriptions == ("sub_9",)
    assert (ben.plan, ben.plan_source) == ("solo", "signup")

    store.record_subscription("amy", "sub_9", state="ended")
    assert store.get("amy").plan == "free"


# ══════════════════════════════════════════════════════════
#  Closing an account
# ══════════════════════════════════════════════════════════

def test_stopping_stops_every_charge(shop):
    """Including the one made a minute ago that no webhook has
    mentioned, and the checkout somebody could still go and pay."""
    known = shop.buy("solo")
    other = shop.stripe.subscribe("price_solo",
                                  metadata={"analytiq_owner": "amy"})
    shop.deliver(shop.stripe.event("customer.subscription.created", other))
    assert sorted(stripe_billing.stop_billing("amy")) == sorted(
        [known, other["id"]])
    assert shop.stripe.being_charged == []
    assert shop.plan() == "free"

    shop.stripe.pay(shop.checkout("solo"))
    assert len(stripe_billing.stop_billing("amy")) == 1
    assert shop.stripe.being_charged == []

    session = shop.checkout("solo")
    shop.stripe.pay(session, status="incomplete")
    assert stripe_billing.stop_billing("amy") == [
        shop.stripe.sessions[session]["subscription"]]

    shop.checkout("solo")
    assert stripe_billing.stop_billing("amy") == []
    assert shop.stripe.payable == []


@pytest.mark.parametrize("trouble", ["silent", "unknown", "unplugged"])
def test_an_account_stripe_may_go_on_charging_is_not_called_stopped(
        shop, monkeypatch, trouble):
    shop.buy("solo")
    if trouble == "silent":
        shop.stripe.unreachable = "."
    elif trouble == "unknown":
        shop.stripe.subscriptions.clear()
    else:
        monkeypatch.setattr(config, "stripe_secret_key", "")
    with pytest.raises(stripe_billing.CannotStopBilling):
        stripe_billing.stop_billing("amy")
    assert shop.plan() == "solo"


def test_an_account_that_never_paid_has_nothing_to_stop(shop, monkeypatch):
    assert stripe_billing.stop_billing("amy") == []
    monkeypatch.setattr(config, "stripe_secret_key", "")
    assert stripe_billing.stop_billing("amy") == []


# ══════════════════════════════════════════════════════════
#  Only Stripe can move an account
# ══════════════════════════════════════════════════════════

def _post_webhook(shop, body, headers):
    return shop.client.post("/api/billing/webhook", content=body,
                            headers=headers).status_code


def test_an_event_that_is_not_from_stripe_is_refused(shop, monkeypatch):
    sub = shop.stripe.subscribe("price_practice",
                                metadata={"analytiq_owner": "amy"})
    event = shop.stripe.event("customer.subscription.created", sub)
    body, headers = signed(event, SECRET)
    signature = headers["stripe-signature"]
    old = str(int(time.time()) - 3600)

    assert _post_webhook(shop, body, {}) == 400
    assert _post_webhook(shop, body.replace(b"practice", b"solo"),
                         headers) == 400
    assert _post_webhook(shop, *signed(event, "whsec_guessed")) == 400
    assert _post_webhook(shop, body, {"stripe-signature": "t={},{}".format(
        old, signature.split(",")[1])}) == 400
    assert _post_webhook(shop, b"x" * (2 << 20), headers) == 413
    monkeypatch.setattr(config, "stripe_webhook_secret", "")
    assert _post_webhook(shop, *signed(event, "")) == 503
    assert shop.plan() == "free"
    assert shop.stripe.asked == []


def test_an_event_of_no_interest_is_acknowledged(shop):
    """Anything but a 200 is sent again, for three days."""
    shop.deliver({"id": "evt", "object": "event", "created": 1,
                  "type": "invoice.created", "data": {"object": {}}})
    shop.deliver({"id": "evt", "object": "event", "created": 1,
                  "type": "checkout.session.completed", "data": {"object": {
                      "object": "checkout.session", "mode": "payment"}}})
    assert shop.stripe.asked == []


def test_an_account_that_never_paid_has_no_portal(shop):
    assert shop.account()["portal_available"] is False
    assert shop.post("portal").status_code == 404


# ══════════════════════════════════════════════════════════
#  Before opening
# ══════════════════════════════════════════════════════════

def _problems():
    found = stripe_billing.preflight()
    return found["status"], " ".join(
        c["what"] + ": " + c["detail"] for c in found["checks"]
        if c["ok"] is False)


def test_a_shop_that_is_ready_says_so(shop):
    assert _problems() == ("ready", "")


@pytest.mark.parametrize("name, value, said", [
    ("stripe_webhook_secret", "", "STRIPE_WEBHOOK_SECRET is not set"),
    ("signup_enabled", False, "SIGNUP_ENABLED is off"),
    ("billing_return_url", "", "PUBLIC_BASE_URL"),
    ("stripe_prices", "solo=price_solo", "nothing for practice"),
    ("stripe_prices", "solo=price_solo,practice=price_practice,pro=price_x",
     "names pro, which is not a plan"),
    ("stripe_prices", "solo=price_solo,practice=price_gone",
     "no price price_gone"),
])
def test_a_wrong_setting_is_found_first(shop, monkeypatch, name, value, said):
    monkeypatch.delenv("PUBLIC_BASE_URL", raising=False)
    monkeypatch.setattr(config, name, value)
    status, problems = _problems()
    assert status == "problems"
    assert said in problems


@pytest.mark.parametrize("change, said", [
    (dict(unit_amount=100000), "Stripe charges ₹1,000. The page says ₹2,400"),
    (dict(currency="usd"), "charges in USD"),
    (dict(active=False), "archived"),
    (dict(recurring=None), "one-off payment"),
    (dict(recurring={"interval": "year", "interval_count": 1}),
     "every 1 year"),
])
def test_a_price_that_differs_from_the_page_is_found_first(shop, change,
                                                           said):
    shop.stripe.prices["price_solo"].update(change)
    assert said in _problems()[1]


def test_a_portal_customers_cannot_use_is_found_first(shop):
    features = shop.stripe.portals[0]["features"]
    features["subscription_update"]["products"][0]["prices"] = ["price_solo"]
    assert "does not offer price_practice" in _problems()[1]
    features["subscription_update"]["enabled"] = False
    features["subscription_cancel"]["enabled"] = False
    assert "not allowed to switch plans or cancel" in _problems()[1]
    shop.stripe.portals.clear()
    assert "never been set up" in _problems()[1]


def test_a_webhook_nobody_registered_is_found_first(shop):
    endpoint = shop.stripe.endpoints[0]
    endpoint["enabled_events"] = ["checkout.session.completed"]
    assert "does not send customer.subscription.created" in _problems()[1]
    endpoint["status"] = "disabled"
    assert "No webhook in Stripe points at" in _problems()[1]


def test_what_a_restricted_key_may_not_see_is_not_called_a_problem(shop):
    shop.stripe.unreachable = "get /(billing_portal|webhook_endpoints)"
    found = stripe_billing.preflight()
    assert found["status"] == "ready"
    assert sum("Could not check" in c["detail"] for c in found["checks"]) == 2


def test_a_deployment_without_stripe_says_how_people_can_pay(shop,
                                                             monkeypatch):
    monkeypatch.setattr(config, "stripe_secret_key", "")
    found = stripe_billing.preflight()
    assert found["status"] == "off"
    assert "UPI" in found["detail"]
