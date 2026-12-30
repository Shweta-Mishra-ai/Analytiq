"""
services/billing.py — buying credits with Razorpay, Stripe or PayPal.

The rule every path follows: the price comes from the server's own pack
list, never from the browser, and credits are added only after the server
itself has confirmed with the provider that the money was taken — for the
order it created, for this account, for the full amount. A confirmation can
arrive more than once (the buyer's return and the provider's webhook); the
credit ledger adds each payment once (credits.grant with a ref).

  Razorpay  cards, UPI, netbanking, wallets (INR). The checkout runs in the
            page; the server checks Razorpay's signature on the result,
            captures the payment if it was only authorised, and checks the
            amount. The order.paid webhook is a second path.
  Stripe    a hosted Checkout page. On return the server fetches the
            session from Stripe and checks it is paid. The
            checkout.session.completed webhook (signature checked) is a
            second path.
  PayPal    an approval page. On return the server captures the order
            itself; until it does, no money moves, so a buyer who never
            returns is not charged.

What an order goes through (its `status`):

  pending     started; nobody has paid as far as is known
  processing  the buyer has paid and the money is on its way: a bank debit,
              a PayPal payment under review
  paid        confirmed and credited. Final: nothing changes it any more
  failed      the provider says the payment will not come
  expired     the provider's page for it has closed
  mismatch    less money, or another currency, than was asked for
  refund      paid for an account that has been deleted

The last two are for the operator to settle, who is told of each once.

A buyer who pays and closes the tab still gets their credits: opening the
Billing page asks the provider about the account's newest unfinished orders
(`reconcile`), and an hourly job asks about everybody's (`catch_up`).

Provider calls go through `_http`, which the tests replace.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
import unicodedata
from contextvars import ContextVar
from functools import lru_cache
from typing import Optional

import httpx
from fastapi import HTTPException

from app.config import config
from app.services import files
from app.services.credits import credit_store

logger = logging.getLogger(__name__)

UNFINISHED = ("pending", "processing")
# How long after an order was started its payment may still arrive: a bank
# can confirm a payment days later, and a bank debit takes up to weeks.
LATE_PAYMENT_SEC = 10 * 86400
PROCESSING_SEC = 30 * 86400
# Orders nobody paid are forgotten after this long.
_ABANDONED_SEC = 90 * 86400
# Checkouts one account may start in an hour without paying for one. Each
# makes an order at the provider and a record here.
MAX_UNPAID_PER_HOUR = 20
# Somebody waits for the Billing page: it asks about this many orders, and
# for no longer than this.
_PAGE_ORDERS, _PAGE_SEC = 3, 6


def packs() -> list[dict]:
    return [{"name": p["id"].title(), **p} for p in config.credit_packs]


def pack(pack_id: str) -> dict:
    for p in packs():
        if p["id"] == pack_id:
            return p
    raise HTTPException(404, "No such credit pack.")


def providers() -> dict[str, bool]:
    return {
        "upi": bool(config.upi_id),
        "razorpay": bool(config.razorpay_key_id and config.razorpay_key_secret),
        "stripe": bool(config.stripe_secret_key),
        "paypal": bool(config.paypal_client_id and config.paypal_client_secret),
    }


def price_for(provider: str, p: dict) -> tuple[int, str]:
    """(amount in the smallest unit, ISO currency) the provider charges."""
    if provider == "razorpay":
        return p["inr"], "INR"
    if provider == "stripe":
        return (p["inr"], "INR") if config.stripe_currency == "inr" else (p["usd"], "USD")
    return p["usd"], "USD"


# ── orders the server created ──────────────────────────────

class OrderBook:
    def __init__(self, root: Optional[str] = None):
        self._lock = threading.RLock()
        self.open(root)

    def open(self, root: Optional[str] = None) -> None:
        self.path = os.path.join(root or os.path.join(config.data_dir, "billing"), "orders.json")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self._lock:
            self._orders: dict = files.load_json(self.path, {})

    def _save(self):
        try:
            files.save_json(self.path, self._orders)
        except BaseException:
            self._orders = files.load_json(self.path, {})   # see CreditStore._save
            raise

    def add(self, key: str, **fields):
        with self._lock:
            self._orders[key] = dict(fields, created=time.time(), status="pending")
            self._save()

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            o = self._orders.get(key)
            return dict(o) if o else None

    @staticmethod
    def _may_become(old: str, new: str) -> bool:
        """Two confirmations can cross, and the one that arrives last may know
        less: what is paid stays paid, and what a provider has decided is not
        on its way again. What the operator has settled is over, unless the
        money still arrives."""
        if new == "refunded":
            return old == "paid"
        if new == "settled":
            return old in ("mismatch", "refund", "processing")
        if old == "settled":
            return new == "paid"
        return old not in ("paid", "refunded", new) and (
            old == "pending" or new not in ("processing", "expired"))

    def mark(self, key: str, status: str, **extra) -> bool:
        """Change an order's status. Whether it changed."""
        with self._lock:
            o = self._orders.get(key)
            if o is None or not self._may_become(o["status"], status):
                return False
            o.update(status=status, **extra)
            self._save()
            return True

    def checked(self, keys: list[str], when: float) -> None:
        """Remember when these orders were last asked about."""
        with self._lock:
            for key in keys:
                if key in self._orders:
                    self._orders[key]["checked"] = when
            self._save()

    def for_user(self, username: str, since: float = 0.0) -> list[tuple[str, dict]]:
        """The account's orders made after `since`, newest first."""
        return [(k, o) for k, o in self.all(since) if o["user"] == username]

    def pending_for(self, username: str) -> list[tuple[str, dict]]:
        """The account's orders whose payment may still arrive, newest first."""
        now = time.time()
        return [(k, o) for k, o in self.for_user(username, now - PROCESSING_SEC)
                if _may_still_be_paid(o, now)]

    def all(self, since: float = 0.0) -> list[tuple[str, dict]]:
        """Every order made after `since`, newest first."""
        with self._lock:
            return sorted(((k, dict(o)) for k, o in self._orders.items()
                           if o.get("created", 0) > since),
                          key=lambda ko: -ko[1].get("created", 0))

    def having(self, statuses: tuple) -> list[tuple[str, dict]]:
        """Every order in one of these states, newest first."""
        return [(k, o) for k, o in self.all() if o["status"] in statuses]

    _NEVER_PAID = ("pending", "expired", "failed")

    def forget_abandoned(self, before: float) -> int:
        """Drop orders started before `before` that nobody paid."""
        with self._lock:
            old = [k for k, o in self._orders.items()
                   if o["status"] in self._NEVER_PAID and o["created"] < before]
            for k in old:
                del self._orders[k]
            if old:
                self._save()
            return len(old)


class SqlOrderBook(OrderBook):
    """The same orders in the database every server shares: the buyer may
    return to a different server than the one that started the checkout,
    and the provider's webhook to a third."""

    def __init__(self, engine=None):
        from app.services import db
        self._db = db
        self._engine = engine
        self._lock = threading.RLock()

    def open(self, root: Optional[str] = None) -> None:
        """Nothing to reopen: the orders are in the database."""

    def _eng(self):
        return self._engine or self._db.engine()

    _COLUMNS = ("user", "pack", "credits", "provider", "amount", "currency", "created",
                "status")

    @staticmethod
    def _order(row) -> dict:
        o = json.loads(row.extra or "{}")
        o.update(user=row.username, pack=row.pack, credits=row.credits,
                 provider=row.provider, amount=row.amount, currency=row.currency,
                 created=row.created, status=row.status)
        return o

    @classmethod
    def row_of(cls, key: str, order: dict) -> dict:
        extra = {k: v for k, v in order.items() if k not in cls._COLUMNS}
        return {"key": key, "username": order["user"], "pack": order["pack"],
                "credits": int(order["credits"]), "provider": order["provider"],
                "amount": int(order["amount"]), "currency": order["currency"],
                "created": float(order["created"]), "status": order["status"],
                "extra": json.dumps(extra)}

    def add(self, key: str, **fields):
        from sqlalchemy import insert
        row = self.row_of(key, {**fields, "created": time.time(), "status": "pending"})
        self._db.atomic(lambda c: c.execute(insert(self._db.orders).values(**row)), self._eng())

    def get(self, key: str) -> Optional[dict]:
        from sqlalchemy import select
        t = self._db.orders
        with self._db.transaction(self._eng()) as c:
            row = c.execute(select(t).where(t.c.key == key)).first()
        return self._order(row) if row is not None else None

    def _change(self, c, key: str, status: Optional[str], extra: dict) -> bool:
        from sqlalchemy import select, update
        t = self._db.orders
        row = c.execute(select(t).where(t.c.key == key).with_for_update()).first()
        if row is None or (status and not self._may_become(row.status, status)):
            return False
        merged = {**json.loads(row.extra or "{}"), **extra}
        c.execute(update(t).where(t.c.key == key)
                  .values(status=status or row.status, extra=json.dumps(merged)))
        return True

    def mark(self, key: str, status: str, **extra) -> bool:
        return self._db.atomic(lambda c: self._change(c, key, status, extra), self._eng())

    def checked(self, keys: list[str], when: float) -> None:
        for key in keys:
            self._db.atomic(lambda c, k=key: self._change(c, k, None, {"checked": when}),
                            self._eng())

    def for_user(self, username: str, since: float = 0.0) -> list[tuple[str, dict]]:
        from sqlalchemy import select
        t = self._db.orders
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.username == username)
                             .where(t.c.created > since)
                             .order_by(t.c.created.desc())).all()
        return [(r.key, self._order(r)) for r in rows]

    def all(self, since: float = 0.0) -> list[tuple[str, dict]]:
        from sqlalchemy import select
        t = self._db.orders
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.created > since)
                             .order_by(t.c.created.desc())).all()
        return [(r.key, self._order(r)) for r in rows]

    def having(self, statuses: tuple) -> list[tuple[str, dict]]:
        from sqlalchemy import select
        t = self._db.orders
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.status.in_(statuses))
                             .order_by(t.c.created.desc())).all()
        return [(r.key, self._order(r)) for r in rows]

    def forget_abandoned(self, before: float) -> int:
        from sqlalchemy import delete
        t = self._db.orders
        return self._db.atomic(
            lambda c: c.execute(delete(t).where(t.c.status.in_(self._NEVER_PAID))
                                .where(t.c.created < before)).rowcount, self._eng())


def _may_still_be_paid(order: dict, now: float) -> bool:
    longest = {"pending": LATE_PAYMENT_SEC, "processing": PROCESSING_SEC}
    return now - order["created"] < longest.get(order["status"], 0)


def _make_order_book() -> OrderBook:
    from app.services import db
    return SqlOrderBook() if db.enabled() else OrderBook()


order_book = _make_order_book()


def _buyer_is_here(username: str, since: float) -> bool:
    """Whether the account that paid at `since` still exists. An account
    opened later under a deleted one's name is somebody else's."""
    from app.services.user_store import user_store
    account = user_store.get(username)
    # A minute's grace: the two times can come from two servers' clocks.
    return account is not None and account.created_at <= since + 60


def _check_amount(key: str, order: dict, amount: int, currency: str, provider_ref: str) -> None:
    """The money must be what the server asked for, or more: with Razorpay's
    "customer pays the fee" a payment is the order plus the fee."""
    if int(amount) >= int(order["amount"]) and currency.upper() == order["currency"].upper():
        return
    if order_book.mark(key, "mismatch", provider_ref=provider_ref,
                       reason="{:,.2f} {}".format(int(amount) / 100, currency.upper())):
        logger.error("payment %s amount mismatch: got %s %s, expected %s %s", key, amount,
                     currency, order["amount"], order["currency"])
        _tell_operator("Payment that does not match its order", (
            "A payment of {:,.2f} {} by '{}' arrived for an order of {:,.2f} {}. Nothing was "
            "credited. Look it up in your {} dashboard (reference {}), then refund it or give "
            "the credits on /admin.").format(
                int(amount) / 100, currency.upper(), order["user"], order["amount"] / 100,
                order["currency"], order["provider"].title(), provider_ref))
    raise HTTPException(409, "The payment does not match the order. Nothing was "
                             "credited; please contact support with reference "
                             f"{provider_ref}.")


def _on_its_way(key: str, order: dict, said: str, reason: str = "") -> dict:
    """The buyer has paid; the money has not arrived. The hourly job asks
    until it has. `reason`: why the provider holds it, which can be something
    only the operator can change."""
    if order_book.mark(key, "processing") and reason:
        _tell_operator("Payment waiting", (
            "The {} payment of {:,.2f} {} by '{}' is waiting ({}). Open your {} account: it may "
            "need you to accept it. The credits are added when it completes.").format(
                order["provider"].title(), order["amount"] / 100, order["currency"],
                order["user"], reason.replace("_", " ").lower(), order["provider"].title()))
    return {"credited": 0, "already": False, "processing": said}


def _fulfil(key: str, order: dict, amount: int, currency: str, provider_ref: str) -> bool:
    """Credit a confirmed payment.

    Each step happens once however often this runs, and the order is not
    marked paid until the credits are given, so a server that stops half way
    leaves nothing a second attempt (the provider's webhook, the buyer's
    next visit, catch_up) does not finish."""
    _check_amount(key, order, amount, currency, provider_ref)
    if order.get("status") != "paid" and not _buyer_is_here(order["user"], order["created"]):
        # Credits for a deleted account would wait for whoever takes the
        # username next.
        if order_book.mark(key, "refund", provider_ref=provider_ref):
            logger.error("payment %s (%s) is for the deleted account %s", key, provider_ref,
                         order["user"])
            _tell_operator("Payment to refund", (
                "A payment of {:,.2f} {} arrived for '{}', an account that has been deleted. "
                "Nothing was credited. Refund it in your {} dashboard: reference {}.").format(
                    order["amount"] / 100, order["currency"], order["user"],
                    order["provider"].title(), provider_ref))
        return False
    added = credit_store.grant(order["user"], order["credits"],
                               "{} pack via {}".format(order["pack"], order["provider"]),
                               ref=key)
    order_book.mark(key, "paid", provider_ref=provider_ref)
    if added:
        logger.info("credited %s credits to %s for %s", order["credits"], order["user"], key)
    _invoice(order["user"], order["pack"], order["credits"], order["amount"],
             order["currency"], order["provider"], key)
    return added


def _invoice(user, pack_id, credits, amount, currency, provider, ref) -> bool:
    """Issue the purchase's invoice, unless it has one. A failure here is
    logged and never undoes the credits: the payment is real either way, and
    catch_up issues the invoice later."""
    try:
        from app.services.invoices import issue_and_send
        name = next((p["name"] for p in packs() if p["id"] == pack_id), str(pack_id))
        issue_and_send(user=user, description="{} credits — {} pack".format(credits, name),
                       credits=credits, amount=amount, currency=currency,
                       provider=provider, ref=ref)
        return True
    except Exception:
        logger.exception("invoice for %s could not be issued", ref)
        return False


# ── HTTP ────────────────────────────────────────────────────

# Seconds a provider has to answer.
_timeout: ContextVar[float] = ContextVar("payment_provider_timeout", default=20.0)


class ProviderDown(HTTPException):
    """The provider cannot be asked right now: this passes, and the next
    question would fare no better."""


def _http(method: str, url: str, **kw) -> httpx.Response:
    try:
        return httpx.request(method, url, timeout=_timeout.get(), **kw)
    except httpx.HTTPError as e:
        logger.warning("payment provider unreachable: %s %s: %s", method, url, e)
        raise ProviderDown(502, "The payment provider could not be reached. "
                               "Please try again in a minute.")


def _ok(r: httpx.Response, what: str) -> dict:
    if r.status_code >= 400:
        logger.error("%s failed: %s %s", what, r.status_code, r.text[:500])
        trouble = ProviderDown if r.status_code >= 500 or r.status_code == 429 else HTTPException
        raise trouble(502, f"The payment provider refused the request ({what}).")
    return r.json()


def _require(provider: str):
    if not providers().get(provider):
        raise HTTPException(400, f"{provider.title()} payments are not switched on.")


# ── checkout ────────────────────────────────────────────────

def require_state(username: str, currency: str) -> None:
    """A tax invoice names the buyer's State, so no purchase that gets one is
    started without it."""
    from app.services.invoices import taxed
    from app.services.user_store import user_store
    account = user_store.get(username) if taxed(currency) else None
    if account is not None and not account.billing.get("state"):
        raise HTTPException(422, "Please choose your State under Billing details first: it has "
                                 "to be on your tax invoice.")


def start_checkout(provider: str, pack_id: str, username: str, email: str,
                   base_url: str) -> dict:
    _require(provider)
    p = pack(pack_id)
    started = order_book.for_user(username, time.time() - 3600)
    if sum(o["status"] != "paid" for _k, o in started) >= MAX_UNPAID_PER_HOUR:
        raise HTTPException(429, "You have started many payments without finishing one. "
                                 "Please try again in an hour, or contact support.")
    amount, currency = price_for(provider, p)
    require_state(username, currency)
    common = dict(user=username, pack=p["id"], credits=p["credits"], provider=provider,
                  amount=amount, currency=currency)
    label = "{} credits ({})".format(p["credits"], p["name"])
    if provider == "razorpay":
        r = _ok(_http("POST", "https://api.razorpay.com/v1/orders",
                      auth=(config.razorpay_key_id, config.razorpay_key_secret),
                      json={"amount": amount, "currency": currency,
                            "receipt": "aq_" + secrets.token_hex(8),
                            "notes": {"user": username, "pack": p["id"]}}),
                "create Razorpay order")
        order_book.add("razorpay:" + r["id"], **common)
        return {"provider": "razorpay", "key_id": config.razorpay_key_id,
                "order_id": r["id"], "amount": amount, "currency": currency,
                "name": config.app_name, "description": label,
                "prefill": {"email": email} if email else {}}
    if provider == "stripe":
        form = {
            "mode": "payment",
            "line_items[0][quantity]": "1",
            "line_items[0][price_data][currency]": currency.lower(),
            "line_items[0][price_data][unit_amount]": str(amount),
            "line_items[0][price_data][product_data][name]": f"{config.app_name} — {label}",
            "success_url": base_url + "/billing?provider=stripe&session_id={CHECKOUT_SESSION_ID}",
            "cancel_url": base_url + "/billing?cancelled=1",
            "client_reference_id": username,
            "metadata[pack]": p["id"],
        }
        if email:
            form["customer_email"] = email
        r = _ok(_http("POST", "https://api.stripe.com/v1/checkout/sessions",
                      auth=(config.stripe_secret_key, ""), data=form),
                "create Stripe checkout")
        order_book.add("stripe:" + r["id"], **common)
        return {"provider": "stripe", "url": r["url"]}
    if provider == "paypal":
        body = {"intent": "CAPTURE",
                "purchase_units": [{"reference_id": p["id"], "custom_id": username,
                                    "description": label,
                                    "amount": {"currency_code": currency,
                                               "value": "{:.2f}".format(amount / 100)}}],
                "payment_source": {"paypal": {"experience_context": {
                    "brand_name": config.app_name, "user_action": "PAY_NOW",
                    "shipping_preference": "NO_SHIPPING",
                    "return_url": base_url + "/billing?provider=paypal",
                    "cancel_url": base_url + "/billing?cancelled=1"}}}}
        r = _ok(_http("POST", _paypal_base() + "/v2/checkout/orders", json=body,
                      headers=_paypal_headers()), "create PayPal order")
        link = next((l["href"] for l in r.get("links", [])
                     if l.get("rel") in ("payer-action", "approve")), None)
        if not link:
            raise HTTPException(502, "PayPal did not return an approval link.")
        order_book.add("paypal:" + r["id"], **common)
        return {"provider": "paypal", "url": link}
    raise HTTPException(400, "Unknown payment provider.")


def _own(key: str, username: str) -> dict:
    order = order_book.get(key)
    if order is None or order["user"] != username:
        raise HTTPException(404, "No such order for this account.")
    return order


# ── Razorpay ────────────────────────────────────────────────

def _rzp_auth():
    return (config.razorpay_key_id, config.razorpay_key_secret)


def razorpay_verify(username: str, order_id: str, payment_id: str, signature: str) -> dict:
    _require("razorpay")
    key = "razorpay:" + order_id
    order = _own(key, username)
    expected = hmac.new(config.razorpay_key_secret.encode(),
                        f"{order_id}|{payment_id}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, str(signature)):
        raise HTTPException(400, "The payment could not be verified.")
    pay = _ok(_http("GET", f"https://api.razorpay.com/v1/payments/{payment_id}",
                    auth=_rzp_auth()), "fetch Razorpay payment")
    return _settle_razorpay_payment(key, order, pay)


def _settle_razorpay_payment(key: str, order: dict, pay: dict) -> dict:
    if pay.get("order_id") != key.split(":", 1)[1]:
        raise HTTPException(400, "That payment belongs to a different order.")
    if pay.get("status") == "authorized":
        pay = _capture(key, order, pay)
    if pay.get("status") != "captured":
        raise HTTPException(402, "The payment has not gone through yet.")
    added = _fulfil(key, order, pay["amount"], pay["currency"], pay["id"])
    return {"credited": order["credits"] if added else 0, "already": not added}


def _capture(key: str, order: dict, pay: dict) -> dict:
    """Take the money of an authorised payment. -> the payment as it is then.

    Several can try at once (the buyer's return, the hourly job, Razorpay
    itself when set to), and all but the first are refused although the money
    was taken. So a refusal is followed by a look at the payment."""
    _check_amount(key, order, pay["amount"], pay["currency"], pay["id"])
    if not _buyer_is_here(order["user"], order["created"]):
        return pay          # not taken: Razorpay gives it back by itself
    url = f"https://api.razorpay.com/v1/payments/{pay['id']}"
    # The amount authorised; or the order's, should Razorpay count the fee a
    # customer pays apart from it.
    for amount in dict.fromkeys((pay["amount"], order["amount"])):
        r = _http("POST", url + "/capture", auth=_rzp_auth(),
                  json={"amount": amount, "currency": order["currency"]})
        if r.status_code < 400:
            return r.json()
        logger.warning("Razorpay did not capture %s: %s %s", pay["id"], r.status_code,
                       r.text[:300])
        now = _ok(_http("GET", url, auth=_rzp_auth()), "fetch Razorpay payment")
        if now.get("status") != "authorized":
            return now
    return pay


def _from_webhook(key: str, order: dict, amount: int, currency: str, ref: str) -> dict:
    """Credit a payment a webhook tells of. One that does not match its order
    is recorded and the operator told; answered with an error, it would be
    sent again for a day, after which Razorpay switches the webhook off."""
    try:
        return {"credited": _fulfil(key, order, amount, currency, ref)}
    except HTTPException as e:
        return {"ignored": e.detail}


def razorpay_webhook(body: bytes, signature: str) -> dict:
    if not config.razorpay_webhook_secret:
        raise HTTPException(400, "Razorpay webhooks are not configured.")
    expected = hmac.new(config.razorpay_webhook_secret.encode(), body,
                        hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature or ""):
        raise HTTPException(400, "Bad signature.")
    event = json.loads(body)
    if event.get("event") not in ("order.paid", "payment.captured"):
        return {"ignored": event.get("event")}
    pay = event.get("payload", {}).get("payment", {}).get("entity", {})
    key = "razorpay:" + str(pay.get("order_id"))
    order = order_book.get(key)
    if order is None:
        return {"ignored": "unknown order"}
    if pay.get("status") != "captured":
        return {"ignored": "not captured"}
    return _from_webhook(key, order, pay["amount"], pay["currency"], pay["id"])


# ── Stripe ──────────────────────────────────────────────────

def stripe_confirm(username: str, session_id: str) -> dict:
    _require("stripe")
    key = "stripe:" + session_id
    return _settle_stripe(key, _own(key, username), _stripe_session(session_id))


def _stripe_session(session_id: str) -> dict:
    return _ok(_http("GET", f"https://api.stripe.com/v1/checkout/sessions/{session_id}",
                     auth=(config.stripe_secret_key, "")), "fetch Stripe session")


def _settle_stripe(key: str, order: dict, s: dict) -> dict:
    if s.get("payment_status") == "paid":
        added = _fulfil(key, order, s["amount_total"], s["currency"],
                        s.get("payment_intent") or s["id"])
        return {"credited": order["credits"] if added else 0, "already": not added}
    if order["status"] == "failed":
        raise HTTPException(402, "Your bank did not make this payment, so no credits were added.")
    if s.get("status") == "complete":
        return _on_its_way(key, order, "Your bank is still processing this payment. Your "
                                       "credits are added when it completes; you need not "
                                       "pay again.")
    if s.get("status") == "expired":
        order_book.mark(key, "expired")
    raise HTTPException(402, "The payment has not gone through yet.")


def stripe_webhook(body: bytes, header: str, now: Optional[float] = None) -> dict:
    if not config.stripe_webhook_secret:
        raise HTTPException(400, "Stripe webhooks are not configured.")
    parts = dict(p.split("=", 1) for p in (header or "").split(",") if "=" in p)
    sigs = [p.split("=", 1)[1] for p in (header or "").split(",") if p.startswith("v1=")]
    t = parts.get("t", "")
    if not t.isdigit() or abs((now or time.time()) - int(t)) > 300:
        raise HTTPException(400, "Bad signature.")
    expected = hmac.new(config.stripe_webhook_secret.encode(), t.encode() + b"." + body,
                        hashlib.sha256).hexdigest()
    if not any(hmac.compare_digest(expected, s) for s in sigs):
        raise HTTPException(400, "Bad signature.")
    event = json.loads(body)
    kind = event.get("type")
    if kind not in ("checkout.session.completed", "checkout.session.async_payment_succeeded",
                    "checkout.session.async_payment_failed"):
        return {"ignored": kind}
    s = event["data"]["object"]
    key = "stripe:" + s["id"]
    order = order_book.get(key)
    if order is None:
        return {"ignored": "unknown order"}
    if s.get("payment_status") == "paid":
        return _from_webhook(key, order, s["amount_total"], s["currency"],
                             s.get("payment_intent") or s["id"])
    # Paid from a bank account: told of now, the money days later, or not.
    status = "failed" if kind.endswith("async_payment_failed") else "processing"
    order_book.mark(key, status)
    return {"credited": False, "status": status}


# ── PayPal ──────────────────────────────────────────────────

def _paypal_base() -> str:
    return ("https://api-m.paypal.com" if config.paypal_mode == "live"
            else "https://api-m.sandbox.paypal.com")


def _paypal_headers() -> dict:
    r = _ok(_http("POST", _paypal_base() + "/v1/oauth2/token",
                  auth=(config.paypal_client_id, config.paypal_client_secret),
                  data={"grant_type": "client_credentials"}), "PayPal sign-in")
    return {"Authorization": "Bearer " + r["access_token"],
            "Content-Type": "application/json"}


def paypal_confirm(username: str, order_id: str) -> dict:
    _require("paypal")
    key = "paypal:" + order_id
    order = _own(key, username)
    headers = _paypal_headers()
    r = _http("POST", f"{_paypal_base()}/v2/checkout/orders/{order_id}/capture",
              headers=dict(headers, **{"PayPal-Request-Id": key}))
    if r.status_code == 422 and "ORDER_ALREADY_CAPTURED" in r.text:
        r = _http("GET", f"{_paypal_base()}/v2/checkout/orders/{order_id}", headers=headers)
    if r.status_code == 422 and "INSTRUMENT_DECLINED" in r.text:
        raise HTTPException(402, "PayPal declined that card or account and took nothing. "
                                 "Please buy the pack again and choose another one.")
    if r.status_code == 422:
        raise HTTPException(402, "The payment was not approved on PayPal.")
    return _settle_paypal(key, order, _ok(r, "capture PayPal order"))


def _settle_paypal(key: str, order: dict, data: dict) -> dict:
    if data.get("status") != "COMPLETED":
        raise HTTPException(402, "The payment has not gone through yet.")
    # A completed order says that the buyer is done; only its capture says
    # whether the money moved.
    captures = [c for unit in data.get("purchase_units", [])
                for c in (unit.get("payments") or {}).get("captures", [])]
    cap = next((c for c in captures if c.get("status") == "COMPLETED"),
               captures[-1] if captures else {})
    if cap.get("status") == "PENDING":
        return _on_its_way(key, order, "PayPal is still processing this payment. Your credits "
                                       "are added when it completes; you need not pay again.",
                           (cap.get("status_details") or {}).get("reason") or "no reason given")
    if cap.get("status") != "COMPLETED":        # DECLINED, FAILED, or given back
        order_book.mark(key, "failed", reason=str(cap.get("status")))
        raise HTTPException(402, "PayPal did not complete this payment, so no credits were "
                                 "added. Please check your PayPal account before you pay again.")
    value = int(round(float(cap["amount"]["value"]) * 100))
    added = _fulfil(key, order, value, cap["amount"]["currency_code"], cap["id"])
    return {"credited": order["credits"] if added else 0, "already": not added}


# ── catching up ─────────────────────────────────────────────

class _Round:
    """One look at several orders: PayPal is signed in to once, and a provider
    that does not answer is left alone until the next."""

    def __init__(self) -> None:
        self.down: set[str] = set()
        self._paypal: dict = {}

    def paypal(self) -> dict:
        if not self._paypal:
            try:
                self._paypal = _paypal_headers()
            except HTTPException as e:
                raise ProviderDown(502, e.detail)
        return self._paypal

    def ask(self, key: str, order: dict) -> int:
        """Credit an unfinished order if it was paid. -> the credits added.

        A PayPal order is only looked at, never captured here: money is not
        taken from a buyer who did not come back. One already captured by a
        server that stopped before crediting it is credited."""
        provider, ref = key.split(":", 1)
        if provider in self.down or not providers().get(provider):
            return 0
        try:
            if provider == "stripe":
                return _settle_stripe(key, order, _stripe_session(ref))["credited"]
            if provider == "razorpay":
                tried = _ok(_http("GET", f"https://api.razorpay.com/v1/orders/{ref}/payments",
                                  auth=_rzp_auth()), "fetch Razorpay payments").get("items", [])
                good = [p for state in ("captured", "authorized") for p in tried
                        if p.get("status") == state]
                return _settle_razorpay_payment(key, order, good[0])["credited"] if good else 0
            if provider == "paypal":
                r = _http("GET", f"{_paypal_base()}/v2/checkout/orders/{ref}",
                          headers=self.paypal())
                if r.status_code == 404:        # PayPal forgets what nobody approved
                    return 0
                data = _ok(r, "fetch PayPal order")
                if data.get("status") == "COMPLETED":
                    return _settle_paypal(key, order, data)["credited"]
        except ProviderDown:
            self.down.add(provider)
        except HTTPException as e:
            logger.info("order %s: %s", key, e.detail)
        except Exception:
            logger.exception("order %s could not be checked", key)
        return 0


def reconcile(username: str) -> int:
    """Credit this account's newest orders that were paid but never confirmed
    (the buyer closed the tab). For a page somebody is waiting for: it gives
    up after a few seconds, and the hourly job finishes."""
    credited, this, until = 0, _Round(), time.monotonic() + _PAGE_SEC
    for key, order in order_book.pending_for(username)[:_PAGE_ORDERS]:
        left = until - time.monotonic()
        if left <= 0:
            break
        token = _timeout.set(left)
        try:
            credited += this.ask(key, order)
        finally:
            _timeout.reset(token)
    return credited


def _due(order: dict, now: float) -> bool:
    """Whether to ask about an order in this run. One nobody paid is asked
    about less and less often: every hour at first, once a day after a week."""
    if not _may_still_be_paid(order, now):
        return False
    age = now - order["created"]
    return order["status"] == "processing" or now - order.get("checked", 0) >= age / 8


# How far back a missing invoice is looked for.
_INVOICE_CATCH_UP_SEC = 30 * 86400


def catch_up() -> dict:
    """Finish what was left unfinished, for every account: credit payments
    completed while nobody was looking, and issue invoices that could not be
    issued at the time. Run hourly (services/jobs.py). Without it a buyer who
    paid, closed the tab and came back after two days was never credited."""
    now = time.time()
    credited = invoices = 0
    this, asked = _Round(), []
    for key, order in order_book.all(now - PROCESSING_SEC):
        if _due(order, now):
            credited += this.ask(key, order)
            if order["provider"] not in this.down:
                asked.append(key)
    if asked:
        order_book.checked(asked, now)
    order_book.forget_abandoned(now - _ABANDONED_SEC)
    from app.services.invoices import invoice_book
    since = now - _INVOICE_CATCH_UP_SEC
    invoiced = {i["ref"] for i in invoice_book.all(since)}
    paid = [(k, o["user"], o["pack"], o["credits"], o["amount"], o["currency"], o["provider"])
            for k, o in order_book.all(since) if o["status"] == "paid"]
    paid += [("upi:" + i["utr"], i["user"], i["pack"], i["credits"], i["amount"], "INR", "upi")
             for i in upi_queue.all(since) if i["status"] == "approved"]
    for ref, *purchase in paid:
        if ref not in invoiced:
            invoices += _invoice(*purchase, ref)
    if credited or invoices:
        logger.info("payments catch-up: %d credits added, %d invoices issued",
                    credited, invoices)
    return {"credited": credited, "invoices": invoices}


# ── direct UPI transfers, approved by hand ──────────────────────────────

def _ascii_digits(text: str) -> str:
    """Digits of any script as 0-9. A reference typed on a Hindi keyboard
    (४१२…) is the same payment as one typed in 0-9: taken as two, it could be
    reported twice and never matched the bank statement."""
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


class UpiQueue:
    """Payments made straight to the business's UPI ID. The app cannot see
    the bank account, so the buyer gives the transaction reference (UTR)
    and an admin approves it after finding the money in the account."""

    MAX_PENDING = 3

    def __init__(self, root: Optional[str] = None):
        self._lock = threading.RLock()
        self.open(root)

    def open(self, root: Optional[str] = None) -> None:
        self.path = os.path.join(root or os.path.join(config.data_dir, "billing"),
                                 "upi_requests.json")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self._lock:
            self._items: list = files.load_json(self.path, [])

    def _save(self):
        try:
            files.save_json(self.path, self._items)
        except BaseException:
            self._items = files.load_json(self.path, [])    # see CreditStore._save
            raise

    @staticmethod
    def _checked(pack_id: str, utr: str) -> tuple[str, dict]:
        if not config.upi_id:
            raise HTTPException(400, "UPI transfers are not switched on.")
        utr = _ascii_digits("".join(utr.split()))
        if not (utr.isascii() and utr.isdigit() and len(utr) == 12):
            raise HTTPException(422, "The UPI reference (UTR) is the 12-digit number in "
                                     "your UPI app's payment details.")
        return utr, pack(pack_id)

    @staticmethod
    def _new_item(username: str, p: dict, utr: str) -> dict:
        return {"id": secrets.token_hex(6), "user": username, "pack": p["id"],
                "credits": p["credits"], "amount": p["inr"], "utr": utr,
                "created": time.time(), "status": "pending", "note": ""}

    @staticmethod
    def _submitted(username: str, item: dict) -> None:
        logger.info("UPI payment reported by %s: %s credits, UTR ending %s",
                    username, item["credits"], item["utr"][-4:])
        _notify_admin(item)

    @staticmethod
    def _grant_args(item: dict) -> tuple:
        return (item["user"], item["credits"],
                "{} pack via UPI transfer".format(item["pack"]), "upi:" + item["utr"])

    @staticmethod
    def _check_decidable(item: Optional[dict], approve: bool) -> None:
        if item is None:
            raise HTTPException(404, "No such UPI payment.")
        if item["status"] != "pending":
            raise HTTPException(409, "This payment was already {}.".format(item["status"]))
        if approve and not _buyer_is_here(item["user"], item["created"]):
            raise HTTPException(409, "The account '{}' no longer exists. Send the money back "
                                     "and reject this payment.".format(item["user"]))

    @staticmethod
    def _decision(approve: bool, note: str) -> dict:
        return {"status": "approved" if approve else "rejected", "note": note[:200],
                "decided": time.time()}

    def submit(self, username: str, pack_id: str, utr: str) -> dict:
        utr, p = self._checked(pack_id, utr)
        with self._lock:
            if any(i["utr"] == utr for i in self._items if i["status"] != "rejected"):
                raise HTTPException(409, "That UPI reference has already been submitted.")
            pending = [i for i in self._items if i["user"] == username and i["status"] == "pending"]
            if len(pending) >= self.MAX_PENDING:
                raise HTTPException(429, "You have payments waiting to be checked; please "
                                         "wait for them before sending another.")
            item = self._new_item(username, p, utr)
            self._items.append(item)
            self._save()
        self._submitted(username, item)
        return dict(item)

    def match_statement(self, rows: list[list[str]]) -> dict:
        """Approve every pending payment whose UTR appears in a statement
        row together with its exact amount. A UTR in the wrong amount's row
        is left for a person: it may be a different payment."""
        import re
        from app.engines.data_loader import decorated_numbers
        import pandas as pd
        found: dict[str, set] = {}
        for row in rows:
            cells = [str(c) for c in row if c is not None and str(c).strip() not in ("", "nan")]
            utrs = set(re.findall(r"(?<!\d)\d{12}(?!\d)", _ascii_digits(" ".join(cells))))
            if not utrs:
                continue
            nums = decorated_numbers(pd.Series(cells)).dropna()
            amounts = {int(round(float(v) * 100)) for v in nums if 0 < abs(float(v)) < 1e9}
            for u in utrs:
                found.setdefault(u, set()).update(amounts)
        approved, wrong_amount, problems = [], [], []
        for item in self.pending():
            amounts = found.get(item["utr"])
            if amounts is None:
                continue
            if item["amount"] not in amounts:
                wrong_amount.append(item)
                continue
            try:
                approved.append(self.decide(item["id"], True, "matched in bank statement"))
            except HTTPException as e:
                # Decided by somebody else meanwhile, or its account is gone.
                # One such payment used to stop all the others in the file.
                problems.append({**item, "reason": e.detail})
        return {"approved": approved, "wrong_amount": wrong_amount, "problems": problems,
                "still_pending": self.pending()}

    def for_user(self, username: str, since: float = 0.0) -> list:
        """The account's latest reports from `since` on, newest first."""
        with self._lock:
            return [dict(i) for i in self._items
                    if i["user"] == username and i["created"] >= since][-10:][::-1]

    def pending(self) -> list:
        with self._lock:
            return [dict(i) for i in self._items if i["status"] == "pending"]

    def decide(self, item_id: str, approve: bool, note: str = "") -> dict:
        """Approve or reject a reported payment, once."""
        with self._lock:
            item = next((i for i in self._items if i["id"] == item_id), None)
            self._check_decidable(item, approve)
            if approve:
                # The credits before the status: marked approved first, a
                # payment whose credits then could not be saved was settled
                # for good, and the buyer had paid for nothing. This way it
                # stays pending; approving it again credits it once.
                credit_store.grant(*self._grant_args(item))
            item.update(self._decision(approve, note))
            self._save()
            item = dict(item)
        self._decided(item)
        return item

    def sold(self, utr: str) -> Optional[dict]:
        """The approved payment with this reference, refunded since or not."""
        with self._lock:
            return next((dict(i) for i in self._items
                         if i["utr"] == utr and i["status"] in ("approved", "refunded")), None)

    def give_back(self, utr: str) -> bool:
        """Mark an approved payment refunded. Whether it was not yet."""
        with self._lock:
            item = next((i for i in self._items
                         if i["utr"] == utr and i["status"] == "approved"), None)
            if item is None:
                return False
            item["status"] = "refunded"
            self._save()
            return True

    @staticmethod
    def _decided(item: dict) -> None:
        if item["status"] == "approved":
            _invoice(item["user"], item["pack"], item["credits"], item["amount"],
                     "INR", "upi", "upi:" + item["utr"])

    def all(self, since: float = 0.0) -> list:
        """Every payment reported after `since`, newest first."""
        with self._lock:
            return [dict(i) for i in self._items if i["created"] > since][::-1]


class SqlUpiQueue(UpiQueue):
    """The same queue in the database every server shares. A UTR can be
    live once (a unique index), and a payment is decided once: the row is
    locked while its status changes, and the credits are added in the same
    transaction."""

    def __init__(self, engine=None):
        from app.services import db
        from app.services.credits import SqlCreditStore
        self._db = db
        self._engine = engine
        self._lock = threading.RLock()
        self._credits = SqlCreditStore(engine)

    def open(self, root: Optional[str] = None) -> None:
        """Nothing to reopen: the queue is in the database."""

    def _eng(self):
        return self._engine or self._db.engine()

    @staticmethod
    def _item(row) -> dict:
        d = {"id": row.id, "user": row.username, "pack": row.pack, "credits": row.credits,
             "amount": row.amount, "utr": row.utr, "created": row.created,
             "status": row.status, "note": row.note or ""}
        if row.decided is not None:
            d["decided"] = row.decided
        return d

    @staticmethod
    def row_of(item: dict) -> dict:
        return {"id": item["id"], "username": item["user"], "pack": item["pack"],
                "credits": int(item["credits"]), "amount": int(item["amount"]),
                "utr": _ascii_digits(item["utr"]), "created": float(item["created"]),
                "status": item["status"], "note": str(item.get("note") or "")[:200],
                "decided": item.get("decided")}

    def submit(self, username: str, pack_id: str, utr: str) -> dict:
        from sqlalchemy import func, insert, select
        from sqlalchemy.exc import IntegrityError
        utr, p = self._checked(pack_id, utr)
        t = self._db.upi_requests
        item = self._new_item(username, p, utr)

        def run(c):
            # One submission per account at a time, so two sent together
            # cannot both be the last one MAX_PENDING allows.
            self._db.lock_key(c, "upi-user:" + username)
            if c.execute(select(t.c.id).where(t.c.utr == utr)
                         .where(t.c.status != "rejected")).first():
                raise HTTPException(409, "That UPI reference has already been submitted.")
            pending = c.execute(select(func.count()).select_from(t)
                                .where(t.c.username == username)
                                .where(t.c.status == "pending")).scalar_one()
            if pending >= self.MAX_PENDING:
                raise HTTPException(429, "You have payments waiting to be checked; please "
                                         "wait for them before sending another.")
            c.execute(insert(t).values(**self.row_of(item)))
        try:
            self._db.atomic(run, self._eng())
        except IntegrityError:
            # Another account reported the same UTR at the same moment.
            raise HTTPException(409, "That UPI reference has already been submitted.")
        self._submitted(username, item)
        return dict(item)

    def for_user(self, username: str, since: float = 0.0) -> list:
        from sqlalchemy import select
        t = self._db.upi_requests
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.username == username)
                             .where(t.c.created >= since)
                             .order_by(t.c.created.desc()).limit(10)).all()
        return [self._item(r) for r in rows]

    def pending(self) -> list:
        from sqlalchemy import select
        t = self._db.upi_requests
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.status == "pending")
                             .order_by(t.c.created)).all()
        return [self._item(r) for r in rows]

    def all(self, since: float = 0.0) -> list:
        from sqlalchemy import select
        t = self._db.upi_requests
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.created > since)
                             .order_by(t.c.created.desc())).all()
        return [self._item(r) for r in rows]

    def sold(self, utr: str) -> Optional[dict]:
        from sqlalchemy import select
        t = self._db.upi_requests
        with self._db.transaction(self._eng()) as c:
            row = c.execute(select(t).where(t.c.utr == utr)
                            .where(t.c.status.in_(("approved", "refunded")))).first()
        return self._item(row) if row is not None else None

    def give_back(self, utr: str) -> bool:
        from sqlalchemy import update
        t = self._db.upi_requests
        return self._db.atomic(
            lambda c: c.execute(update(t).where(t.c.utr == utr).where(t.c.status == "approved")
                                .values(status="refunded")).rowcount == 1, self._eng())

    def decide(self, item_id: str, approve: bool, note: str = "") -> dict:
        from sqlalchemy import select, update
        t = self._db.upi_requests

        def read(c, lock: bool = False) -> Optional[dict]:
            stmt = select(t).where(t.c.id == item_id)
            row = c.execute(stmt.with_for_update() if lock else stmt).first()
            return self._item(row) if row is not None else None

        # Before the transaction that decides it: this looks the account up,
        # which is a transaction of its own.
        with self._db.transaction(self._eng()) as c:
            item = read(c)
        self._check_decidable(item, approve)

        def run(c):
            item = read(c, lock=True)
            self._check_decidable(item, False)      # still pending?
            if approve:
                self._credits.grant_in(c, *self._grant_args(item))
            values = self._decision(approve, note)
            c.execute(update(t).where(t.c.id == item_id).values(**values))
            return {**item, **values}
        item = self._db.atomic(run, self._eng())
        self._decided(item)
        return item


def _make_upi_queue() -> UpiQueue:
    from app.services import db
    return SqlUpiQueue() if db.enabled() else UpiQueue()


upi_queue = _make_upi_queue()


def _notify_admin(item: dict) -> None:
    """A UPI payment is waiting; it must not be left for days."""
    _tell_operator("UPI payment to check", (
        "UPI payment to check: {} reports Rs {:,.2f} for {} credits, UTR {}. "
        "Approve or reject it on /admin.").format(
            item["user"], item["amount"] / 100, item["credits"], item["utr"]))


def _tell_operator(subject: str, text: str) -> None:
    """Tell whoever runs the server, by email to SUPPORT_EMAIL and at
    ALERT_WEBHOOK_URL, when set. Never fails the buyer's request."""
    from app.services import emails
    if emails.enabled() and config.support_email:
        to = config.support_email
        emails.send_later(f"{subject!r} to the operator", lambda: emails.send(to, subject, text))
    if config.alert_webhook_url:
        import threading as _t
        from app.services.alerts import _post
        _t.Thread(target=_post, args=(config.alert_webhook_url, text), daemon=True).start()


@lru_cache(maxsize=64)
def qr_code(text: str) -> str:
    """`text` as a QR code: an SVG picture, black on white, with the margin
    that scanners need."""
    from reportlab.graphics.barcode import qrencoder
    code = qrencoder.QRCode(None, qrencoder.QRErrorCorrectLevel.M)
    code.addData(qrencoder.QR8bitByte(text))
    code.make()
    size, margin = code.getModuleCount(), 4
    dark = "".join(
        "M{} {}h1v1h-1z".format(x + margin, y + margin)
        for y in range(size) for x in range(size) if code.isDark(y, x))
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {0} {0}" '
            'shape-rendering="crispEdges"><path fill="#fff" d="M0 0h{0}v{0}H0z"/>'
            '<path d="{1}"/></svg>').format(size + 2 * margin, dark)


def upi_link(p: dict) -> str:
    """A upi:// link that opens any UPI app with the payee and amount
    filled in (on a phone)."""
    from urllib.parse import quote
    return "upi://pay?pa={}&pn={}&am={:.2f}&cu=INR&tn={}".format(
        quote(config.upi_id), quote(config.upi_payee_name or config.business_name
                                    or config.app_name),
        p["inr"] / 100, quote("{} credits".format(p["credits"])))
