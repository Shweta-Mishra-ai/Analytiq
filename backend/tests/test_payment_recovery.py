"""Payments that do not go straight through: late, under review, refused after
all, confirmed twice at once, for the wrong amount, or cut off half way.

The rule under test: money that arrives is credited once, whatever happened
in between; money that does not arrive is never credited; and what only the
operator can settle is said to the operator, once."""
import hashlib
import hmac
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi import HTTPException

from app.config import config
from app.services import billing, db, emails, invoices
from app.services.credits import SqlCreditStore, credit_store
from app.services.user_store import user_store
from test_billing import ADMIN, FakeProviders, _rzp_sig, world  # noqa: F401  (a fixture)

DAY = 86400


class Providers(FakeProviders):
    """The three providers, each order with an id of its own."""

    def __init__(self):
        super().__init__()
        self.made = 0
        self.captures = {}       # PayPal order -> its capture
        self.refusals = []       # what Razorpay answers to the next captures
        self.down = set()        # providers that do not answer
        self.patience = []       # how long each call would have waited
        self.lock = threading.Lock()

    def __call__(self, method, url, **kw):
        self.patience.append(billing._timeout.get())
        for name in self.down:
            if name in url:
                self.calls.append((method, url))
                raise billing.ProviderDown(502, "no answer")
        req = httpx.Request(method, url)

        def out(data, code=200):
            return httpx.Response(code, json=data, request=req)
        new = {"razorpay.com/v1/orders": "order_{}", "/v1/checkout/sessions": "cs_{}",
               "/v2/checkout/orders": "PP{}"}
        for end, name in new.items():
            if method == "POST" and url.endswith(end):
                self.made += 1
                oid = name.format(self.made)
                return out({"id": oid, "url": "https://pay.test/" + oid,
                            "links": [{"rel": "payer-action", "href": "https://pay.test"}]})
        if url.endswith("/capture") and "razorpay" in url:
            with self.lock:
                pay = self.payments[url.split("/")[-2]]
                self.calls.append(("CAPTURE", kw["json"]["amount"]))
                if self.refusals:
                    self.refusals.pop(0)(pay)
                    return out({"error": {"description": "refused"}}, 400)
                if pay["status"] != "authorized":
                    return out({"error": {"description": "already been captured"}}, 400)
                pay["status"] = "captured"
                return out(pay)
        if "/v2/checkout/orders/" in url:
            self.calls.append((method, url))
            oid = url.split("/")[-2] if url.endswith("/capture") else url.rsplit("/", 1)[1]
            cap = self.captures.get(oid)
            if cap is None:
                return out({"name": "RESOURCE_NOT_FOUND"}, 404)
            if cap["status"].isupper() and "_" in cap["status"]:        # an error's name
                return out({"details": [{"issue": cap["status"]}]}, 422)
            return out({"status": "COMPLETED", "purchase_units": [{"payments": {"captures": [
                {"id": "CAP" + oid, "amount": {"value": "5.00", "currency_code": "USD"}, **cap}]}}]})
        return super().__call__(method, url, **kw)

    def asked(self):
        """The calls since the last time this was asked, without sign-ins."""
        calls, self.calls = self.calls, []
        return [c for c in calls if "oauth2" not in str(c[1])]


@pytest.fixture(params=["files", "database"])
def stores(request, tmp_path, world, monkeypatch):  # noqa: F811
    """Orders, credits and invoices in files, or in a database servers share."""
    if request.param == "files":
        return credit_store
    eng = db.make_engine(f"sqlite:///{tmp_path}/shared.db")
    db.create_schema(eng)
    credits = SqlCreditStore(eng)
    from app.api import billing as routes
    monkeypatch.setattr(billing, "order_book", billing.SqlOrderBook(eng))
    monkeypatch.setattr(billing, "upi_queue", billing.SqlUpiQueue(eng))
    monkeypatch.setattr(invoices, "invoice_book", invoices.SqlInvoiceBook(eng))
    monkeypatch.setattr(billing, "credit_store", credits)
    monkeypatch.setattr(routes, "credit_store", credits)
    return credits


@pytest.fixture
def pay(monkeypatch):
    p = Providers()
    monkeypatch.setattr(billing, "_http", p)
    for name, value in {"razorpay_key_id": "rzp_live_x", "razorpay_key_secret": "rzp-secret",
                        "razorpay_webhook_secret": "rzp-hook", "stripe_secret_key": "sk_live_x",
                        "stripe_webhook_secret": "whsec_x", "stripe_currency": "usd",
                        "paypal_client_id": "id", "paypal_client_secret": "s"}.items():
        monkeypatch.setattr(config, name, value)
    return p


@pytest.fixture
def told(monkeypatch):
    out = []
    monkeypatch.setattr(billing, "_tell_operator", lambda subject, text: out.append(text))
    return out


@pytest.fixture
def shop(client, world, stores, pay, told):  # noqa: F811
    """A buyer, and what they do in the browser."""
    class Shop:
        def __init__(self, name="buyer"):
            self.name, self.h = name, world(name)

        def buy(self, provider, pack="starter"):
            r = client.post("/api/billing/checkout", headers=self.h,
                            json={"provider": provider, "pack": pack})
            assert r.status_code == 200, r.text
            return f"{provider}:" + billing.order_book.for_user(self.name)[0][0].split(":")[1]

        def back(self, key, payment="pay_1"):
            """Back from paying: the browser asks the server to confirm it."""
            provider, ref = key.split(":")
            body = {"paypal": {"order_id": ref}, "stripe": {"session_id": ref},
                    "razorpay": {"order_id": ref, "payment_id": payment,
                                 "signature": _rzp_sig(ref, payment)}}[provider]
            path = {"razorpay": "razorpay/verify"}.get(provider, provider + "/confirm")
            return client.post("/api/billing/" + path, headers=self.h, json=body)

        def page(self):
            r = client.get("/api/billing", headers=self.h)
            assert r.status_code == 200, r.text
            return r.json()

        def bought(self):
            return stores.balance(self.name)["paid"]

        def invoiced(self):
            return [(i["ref"], i["amount"]) for i in invoices.invoice_book.all()]
    s = Shop()
    s.another = Shop
    return s


@pytest.fixture
def later(monkeypatch):
    """later(days): the clock that many days on from the real one."""
    real = time.time
    return lambda days: monkeypatch.setattr(time, "time", lambda: real() + days * DAY)


def _authorised(ref, amount=19900, status="authorized", currency="INR"):
    return {"id": "pay_1", "order_id": ref.split(":")[-1], "status": status, "amount": amount,
            "currency": currency}


def _stripe(kind, key, status, amount=500, currency="usd"):
    """A signed webhook of Stripe's."""
    body = json.dumps({"type": "checkout.session." + kind, "data": {"object": {
        "id": key.split(":")[1], "status": "complete", "payment_status": status,
        "amount_total": amount, "currency": currency}}}).encode()
    t = str(int(time.time()))
    sig = hmac.new(b"whsec_x", t.encode() + b"." + body, hashlib.sha256).hexdigest()
    return billing.stripe_webhook(body, f"t={t},v1={sig}")


def _razorpay(payment):
    body = json.dumps({"event": "payment.captured",
                       "payload": {"payment": {"entity": payment}}}).encode()
    return billing.razorpay_webhook(body, hmac.new(b"rzp-hook", body, hashlib.sha256).hexdigest())


# ── the money comes later, or not at all ──────────────────

def test_a_paypal_payment_under_review_is_credited_when_it_completes(shop, pay, told, later):
    """It was asked about for two days and then forgotten, with the money in
    the operator's account."""
    key = shop.buy("paypal")
    pay.captures["PP1"] = {"status": "PENDING",
                           "status_details": {"reason": "RECEIVING_PREFERENCE_MANDATES_MANUAL_ACTION"}}
    r = shop.back(key)
    assert r.status_code == 200 and r.json()["credited"] == 0
    assert "still processing" in r.json()["processing"]
    assert [(p["status"], p["credits"]) for p in shop.page()["payments"]] == [("processing", 50)]
    assert len(told) == 1 and "receiving preference mandates manual action" in told[0]
    for days in (1, 5, 11):
        later(days)
        assert billing.catch_up() == {"credited": 0, "invoices": 0}
    pay.captures["PP1"] = {"status": "COMPLETED"}
    later(12)
    assert billing.catch_up()["credited"] == 50 and shop.bought() == 50
    assert shop.page()["payments"] == [] and shop.invoiced() == [(key, 500)]
    assert billing.catch_up() == {"credited": 0, "invoices": 0} and len(told) == 1


def test_a_payment_paypal_refuses_is_not_asked_about_again(shop, pay):
    key = shop.buy("paypal")
    pay.captures["PP1"] = {"status": "DECLINED"}
    r = shop.back(key)
    assert r.status_code == 402 and "no credits were added" in r.json()["detail"]
    assert [p["status"] for p in shop.page()["payments"]] == ["failed"]
    pay.asked()
    billing.catch_up()
    assert pay.asked() == [] and shop.bought() == 0


def test_a_declined_card_on_paypal_says_so(shop, pay):
    key = shop.buy("paypal")
    pay.captures["PP1"] = {"status": "INSTRUMENT_DECLINED"}
    r = shop.back(key)
    assert r.status_code == 402 and "took nothing" in r.json()["detail"]
    pay.captures["PP1"] = {"status": "ORDER_NOT_APPROVED"}
    assert "not approved" in shop.back(key).json()["detail"]
    assert shop.page()["payments"] == []


def test_a_bank_debit_through_stripe_is_credited_when_it_arrives(shop, pay, later):
    key = shop.buy("stripe")
    pay.sessions["cs_1"] = {"id": "cs_1", "status": "complete", "payment_status": "unpaid",
                            "amount_total": 500, "currency": "usd"}
    assert "bank is still processing" in shop.back(key).json()["processing"]
    later(9)
    pay.sessions["cs_1"]["payment_status"] = "paid"
    assert billing.catch_up()["credited"] == 50
    assert shop.back(key).json() == {"credited": 0, "already": True} and shop.bought() == 50


def test_stripe_tells_of_a_bank_debit_by_webhook(shop, pay):
    key = shop.buy("stripe")
    assert _stripe("completed", key, "unpaid") == {"credited": False, "status": "processing"}
    assert _stripe("async_payment_succeeded", key, "paid") == {"credited": True}
    # Delivered twice, and the first one late: nothing changes any more.
    assert _stripe("async_payment_succeeded", key, "paid") == {"credited": False}
    _stripe("completed", key, "unpaid")
    assert billing.order_book.get(key)["status"] == "paid" and shop.bought() == 50


def test_a_bank_debit_that_fails_stays_failed(shop, pay):
    key = shop.buy("stripe")
    assert _stripe("async_payment_failed", key, "unpaid")["status"] == "failed"
    _stripe("completed", key, "unpaid")                  # overtaken by the bad news
    pay.sessions["cs_1"] = {"id": "cs_1", "status": "complete", "payment_status": "unpaid"}
    r = shop.back(key)
    assert r.status_code == 402 and "did not make this payment" in r.json()["detail"]
    assert billing.order_book.get(key)["status"] == "failed" and shop.bought() == 0


def test_a_checkout_page_that_has_closed_is_not_asked_about_again(shop, pay):
    key = shop.buy("stripe")
    pay.sessions["cs_1"] = {"id": "cs_1", "status": "expired", "payment_status": "unpaid"}
    billing.catch_up()
    assert billing.order_book.get(key)["status"] == "expired"
    pay.asked()
    billing.catch_up()
    shop.page()
    assert pay.asked() == []


def test_a_late_payment_is_found_within_a_day_without_asking_all_the_time(shop, pay, later):
    """A bank can confirm a UPI or card payment days later. Razorpay is asked
    hourly at first and then ever less often."""
    key, asked = shop.buy("razorpay"), []
    for hour in range(24 * 12):
        later(hour / 24)
        if hour == 24 * 6:
            pay.payments["pay_1"] = _authorised(key)
        billing.catch_up()
        asked += [hour] * len(pay.asked())
        if shop.bought():
            break
    assert shop.bought() == 50 and 24 * 6 <= hour <= 24 * 7
    assert asked[:8] == list(range(8)) and len(asked) < 45, asked

    other = shop.buy("razorpay")
    first = billing.order_book.get(other)["created"]
    for hour in range(24 * 40):
        later(7 + hour / 24)
        billing.catch_up()
        if pay.asked():
            last = (time.time() - first) / DAY
    assert 8 < last < 10, "given up on after ten days"


def test_what_nobody_paid_is_forgotten_and_what_was_paid_is_kept(shop, pay, later):
    paid, never = shop.buy("razorpay"), shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(paid)
    assert shop.back(paid).status_code == 200
    later(89)
    billing.catch_up()
    assert billing.order_book.get(never)
    later(91)
    billing.catch_up()
    assert billing.order_book.get(never) is None
    assert billing.order_book.get(paid)["status"] == "paid"


def test_starting_checkouts_without_end_is_stopped(shop, client, pay, later):
    """Each makes an order at the provider and a record here."""
    for _ in range(billing.MAX_UNPAID_PER_HOUR):
        shop.buy("razorpay")
    body = {"provider": "razorpay", "pack": "starter"}
    r = client.post("/api/billing/checkout", headers=shop.h, json=body)
    assert r.status_code == 429 and "without finishing" in r.json()["detail"]
    assert pay.made == billing.MAX_UNPAID_PER_HOUR
    other = shop.another("someone_else")
    other.buy("razorpay")
    later(0.05)
    shop.buy("razorpay")


# ── several confirmations at once ─────────────────────────

def test_a_capture_somebody_else_was_quicker_with_is_credited(shop, pay):
    """Refused because it had been taken a moment earlier, the payment was
    answered with "the provider refused the request"."""
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(key)
    pay.refusals = [lambda p: p.update(status="captured")]
    r = shop.back(key)
    assert r.status_code == 200 and r.json()["credited"] == 50


def test_the_buyer_and_the_hourly_job_at_the_same_moment(shop, pay):
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(key)
    jobs = [lambda: shop.back(key).json()["credited"], lambda: billing.catch_up()["credited"],
            lambda: shop.back(key).json()["credited"], lambda: billing.reconcile("buyer")]
    with ThreadPoolExecutor(4) as pool:
        added = [f.result(timeout=30) for f in [pool.submit(j) for j in jobs]]
    assert sorted(added) == [0, 0, 0, 50] and shop.bought() == 50
    assert shop.invoiced() == [(key, 19900)]


def test_a_payment_not_taken_yet_is_not_credited(shop, pay):
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(key)
    pay.refusals = [lambda p: None]
    r = shop.back(key)
    assert r.status_code == 402 and shop.bought() == 0
    assert shop.back(key).json()["credited"] == 50       # tried again


# ── the amount ────────────────────────────────────────────

@pytest.mark.parametrize("wanted", [20370, 19900])
def test_a_buyer_who_also_pays_the_fee_gets_the_pack(shop, pay, wanted):
    """Razorpay's "customer pays the fee" makes the payment larger than the
    order. It was refused as a mismatch, after the money was taken."""
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(key, amount=20370)
    if wanted == 19900:
        pay.refusals = [lambda p: None]                  # it wants the order's amount
    assert shop.back(key).json()["credited"] == 50
    assert [a for m, a in pay.asked() if m == "CAPTURE"][-1] == wanted
    assert shop.invoiced() == [(key, 19900)]


@pytest.mark.parametrize("amount,currency", [(19899, "INR"), (19900, "USD")])
def test_a_payment_that_does_not_match_tells_the_operator_once(shop, pay, told, amount, currency):
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = wrong = _authorised(key, amount, "captured", currency)
    # The webhook is not answered with an error: Razorpay would send it again
    # for a day and then switch it off for every payment.
    assert "does not match" in _razorpay(wrong)["ignored"]
    assert "does not match" in _razorpay(wrong)["ignored"]
    r = shop.back(key)
    assert r.status_code == 409 and "pay_1" in r.json()["detail"]
    assert len(told) == 1 and "pay_1" in told[0] and "'buyer'" in told[0]
    assert shop.bought() == 0 and shop.invoiced() == []


def test_too_little_is_not_taken_from_the_buyer(shop, pay):
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(key, amount=100)
    assert shop.back(key).status_code == 409
    assert pay.payments["pay_1"]["status"] == "authorized"


# ── a provider that is slow or down ───────────────────────

def test_the_billing_page_does_not_wait_for_a_provider_that_is_down(shop, pay):
    """It asked about every unfinished order, 20 seconds each."""
    for _ in range(6):
        shop.buy("stripe")
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(key)
    pay.down = {"stripe"}
    pay.asked(), pay.patience.clear()
    assert shop.page()["recovered"] == 50
    assert len([u for m, u in pay.calls if "stripe" in str(u)]) == 1
    assert max(pay.patience) <= billing._PAGE_SEC and len(pay.patience) <= 5
    pay.patience.clear()
    billing.catch_up()
    assert set(pay.patience) == {20.0} and len(pay.patience) == 1
    # Not counted as asked: the next run tries again.
    pay.down = set()
    pay.sessions = {f"cs_{i}": {"id": f"cs_{i}", "payment_status": "paid", "amount_total": 500,
                                "currency": "usd"} for i in range(1, 7)}
    assert billing.catch_up()["credited"] == 300


def test_paypal_is_signed_in_to_once_for_all_its_orders(shop, pay):
    for _ in range(4):
        shop.buy("paypal")
    pay.calls.clear()
    pay.captures = {f"PP{i}": {"status": "COMPLETED"} for i in range(1, 5)}
    assert billing.catch_up()["credited"] == 200
    assert len([u for _m, u in pay.calls if "oauth2" in u]) == 1


def test_a_provider_that_does_not_answer_is_given_up_on():
    """The real call, to an address that takes the connection and says nothing."""
    with socket.create_server(("127.0.0.1", 0)) as quiet:
        token, start = billing._timeout.set(0.3), time.monotonic()
        try:
            with pytest.raises(billing.ProviderDown):
                billing._http("GET", "http://127.0.0.1:%d/" % quiet.getsockname()[1])
        finally:
            billing._timeout.reset(token)
        assert time.monotonic() - start < 5


@pytest.mark.parametrize("code", [429, 500, 503])
def test_a_provider_in_trouble_is_left_alone_until_the_next_run(shop, pay, monkeypatch, code):
    for _ in range(5):
        shop.buy("razorpay")
    seen = []

    def busy(method, url, **kw):
        seen.append(url)
        return httpx.Response(code, text="busy", request=httpx.Request(method, url))
    monkeypatch.setattr(billing, "_http", busy)
    billing.catch_up()
    assert len(seen) == 1


def test_an_order_that_cannot_be_read_does_not_stop_the_others(shop, pay):
    bad, good = shop.buy("stripe"), shop.buy("stripe")
    pay.sessions = {"cs_1": {"id": "cs_1", "payment_status": "paid"},           # no amount
                    "cs_2": {"id": "cs_2", "payment_status": "paid", "amount_total": 500,
                             "currency": "usd"}}
    assert billing.catch_up()["credited"] == 50
    assert billing.order_book.get(bad)["status"] == "pending"
    assert billing.order_book.get(good)["status"] == "paid"


# ── a server that stops half way ──────────────────────────

def test_a_paypal_order_taken_but_never_credited_is_credited(shop, pay):
    """The server stopped between PayPal's answer and the credits."""
    shop.buy("paypal")
    pay.captures["PP1"] = {"status": "COMPLETED"}
    assert shop.page()["recovered"] == 50 and shop.bought() == 50
    assert shop.page()["recovered"] == 0


def test_a_paypal_order_nobody_came_back_from_is_not_taken(shop, pay):
    shop.buy("paypal")                                   # unknown to PayPal by now: 404
    pay.asked()
    billing.catch_up()
    assert [m for m, _u in pay.asked()] == ["GET"]


def test_an_invoice_that_failed_is_issued_later(shop, pay, monkeypatch):
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(key)
    with monkeypatch.context() as m:
        m.setattr(invoices.invoice_book, "issue",
                  lambda **kw: (_ for _ in ()).throw(OSError("disk full")))
        assert shop.back(key).json()["credited"] == 50, "the credits do not wait for the invoice"
    assert shop.invoiced() == []
    assert billing.catch_up() == {"credited": 0, "invoices": 1}
    assert billing.catch_up() == {"credited": 0, "invoices": 0}
    assert shop.invoiced() == [(key, 19900)] and shop.bought() == 50


def test_credits_given_but_not_noted_are_not_given_again(shop, pay, monkeypatch):
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(key)
    with monkeypatch.context() as m:
        m.setattr(billing.order_book, "mark",
                  lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            billing.razorpay_verify("buyer", key.split(":")[1], "pay_1",
                                    _rzp_sig(key.split(":")[1], "pay_1"))
    assert shop.bought() == 50 and billing.order_book.get(key)["status"] == "pending"
    assert billing.catch_up() == {"credited": 0, "invoices": 0}
    assert billing.order_book.get(key)["status"] == "paid"
    assert shop.bought() == 50 and shop.invoiced() == [(key, 19900)]


def test_a_failed_save_leaves_the_orders_as_they_are_on_disk(world, pay, monkeypatch, tmp_path):  # noqa: F811
    book = billing.OrderBook(str(tmp_path / "book"))
    order = dict(user="a", pack="starter", credits=50, provider="stripe", amount=500, currency="USD")
    book.add("stripe:1", **order)
    with monkeypatch.context() as m:
        m.setattr(billing.files, "save_json", lambda *a: (_ for _ in ()).throw(OSError("full")))
        for change in (lambda: book.add("stripe:2", **order), lambda: book.mark("stripe:1", "paid"),
                       lambda: book.checked(["stripe:1"], 5.0)):
            with pytest.raises(OSError):
                change()
    again = billing.OrderBook(str(tmp_path / "book"))
    assert book.all() == again.all() and book.get("stripe:2") is None
    assert book.get("stripe:1")["status"] == "pending"


# ── accounts that are gone ────────────────────────────────

def test_a_payment_for_a_deleted_account_goes_to_nobody(shop, client, pay, told):
    key = shop.buy("stripe")
    assert client.delete("/api/admin/users/buyer", headers=ADMIN).status_code == 200
    user_store.create("buyer", "another-long-pw-1")      # somebody else takes the name
    user_store._users["buyer"].created_at += 120
    pay.sessions["cs_1"] = {"id": "cs_1", "payment_status": "paid", "amount_total": 500,
                            "currency": "usd", "payment_intent": "pi_9"}
    for _ in range(3):
        assert billing.catch_up() == {"credited": 0, "invoices": 0}
    assert _stripe("completed", key, "paid") == {"credited": False}
    assert shop.bought() == 0 and billing.order_book.get(key)["status"] == "refund"
    assert len(told) == 1 and "pi_9" in told[0] and "deleted" in told[0]


def test_an_authorised_payment_of_a_deleted_account_is_not_taken(shop, client, pay, told):
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(key)
    assert client.delete("/api/admin/users/buyer", headers=ADMIN).status_code == 200
    billing.catch_up()
    assert pay.payments["pay_1"]["status"] == "authorized", "Razorpay gives it back by itself"
    assert told == []


def test_one_bad_upi_payment_does_not_stop_the_rest_of_a_statement(shop, client, monkeypatch):
    monkeypatch.setattr(config, "upi_id", "shop@okaxis")
    gone = shop.another("gone_buyer")
    for who, utr in ((gone, "412345670001"), (shop, "412345670002")):
        assert client.post("/api/billing/upi", headers=who.h,
                           json={"pack": "starter", "utr": utr}).status_code == 200
    user_store.delete("gone_buyer")
    out = billing.upi_queue.match_statement([["UPI 412345670001", "199.00"],
                                             ["UPI 412345670002", "199.00"]])
    assert [i["user"] for i in out["approved"]] == ["buyer"] and shop.bought() == 50
    assert [(i["user"], "no longer exists" in i["reason"]) for i in out["problems"]] == \
        [("gone_buyer", True)]


# ── the receipt ───────────────────────────────────────────

def test_paying_does_not_wait_for_the_mail_server(shop, pay, monkeypatch):
    """The buyer waited for it, and so did the provider's webhook, which
    counts an answer that takes more than a few seconds as a failure."""
    go, sent = threading.Event(), []

    def slow(message):
        assert go.wait(20)
        sent.append(message["To"])
    monkeypatch.setattr(emails, "_later", None)
    monkeypatch.setattr(emails, "_deliver", slow)
    monkeypatch.setattr(config, "smtp_host", "smtp.test")
    key = shop.buy("razorpay")
    pay.payments["pay_1"] = _authorised(key)
    start = time.monotonic()
    assert shop.back(key).json()["credited"] == 50
    assert time.monotonic() - start < 5 and sent == []
    go.set()
    emails._later.shutdown(wait=True)                    # as a normal stop does
    assert sent == ["buyer@example.com"]


def test_a_mail_server_that_refuses_is_only_logged(monkeypatch, caplog):
    monkeypatch.setattr(emails, "_later", None)
    emails.send_later("receipt AQ-1", lambda: (_ for _ in ()).throw(HTTPException(502, "no")))
    emails._later.shutdown(wait=True)
    assert "receipt AQ-1: not sent" in caplog.text
