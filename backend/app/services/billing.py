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

Opening the billing page also re-checks this account's recent unpaid
orders with the provider (`reconcile`), so a buyer who paid and closed the
tab before returning still gets their credits.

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
from typing import Optional

import httpx
from fastapi import HTTPException

from app.config import config
from app.services.credits import credit_store

logger = logging.getLogger(__name__)

PENDING_RECHECK_SEC = 2 * 86400

DEFAULT_PACKS = [
    {"id": "starter", "name": "Starter", "credits": 50, "inr": 19900, "usd": 500},
    {"id": "pro", "name": "Pro", "credits": 150, "inr": 49900, "usd": 1200},
    {"id": "business", "name": "Business", "credits": 600, "inr": 149900, "usd": 3500},
]


def packs() -> list[dict]:
    if config.credit_packs:
        try:
            out = json.loads(config.credit_packs)
            assert isinstance(out, list) and out
            for p in out:
                assert {"id", "credits", "inr", "usd"} <= set(p)
                p.setdefault("name", str(p["id"]).title())
                p["credits"], p["inr"], p["usd"] = int(p["credits"]), int(p["inr"]), int(p["usd"])
            return out
        except Exception:
            logger.error("CREDIT_PACKS is not a valid list of packs; using the defaults")
    return [dict(p) for p in DEFAULT_PACKS]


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
        cur = (config.stripe_currency or "usd").lower()
        return (p["inr"], "INR") if cur == "inr" else (p["usd"], "USD")
    return p["usd"], "USD"


# ── orders the server created ──────────────────────────────

class OrderBook:
    def __init__(self, root: Optional[str] = None):
        self._lock = threading.RLock()
        self.open(root)

    def open(self, root: Optional[str] = None) -> None:
        self.path = os.path.join(root or os.path.join(config.data_dir, "billing"), "orders.json")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._orders: dict = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self._orders = json.load(f)

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._orders, f)
        os.replace(tmp, self.path)

    def add(self, key: str, **fields):
        with self._lock:
            self._orders[key] = dict(fields, created=time.time(), status="pending")
            self._save()

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            o = self._orders.get(key)
            return dict(o) if o else None

    def mark(self, key: str, status: str, **extra):
        with self._lock:
            if key in self._orders:
                self._orders[key].update(status=status, **extra)
                self._save()

    def pending_for(self, username: str) -> list[tuple[str, dict]]:
        now = time.time()
        with self._lock:
            return [(k, dict(o)) for k, o in self._orders.items()
                    if o["user"] == username and o["status"] == "pending"
                    and now - o["created"] < PENDING_RECHECK_SEC]

    def all(self) -> list[tuple[str, dict]]:
        """Every order, newest first (the admin's sales overview)."""
        with self._lock:
            return sorted(((k, dict(o)) for k, o in self._orders.items()),
                          key=lambda ko: -ko[1].get("created", 0))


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

    _COLUMNS = ("user", "pack", "credits", "provider", "amount", "currency")

    @staticmethod
    def _order(row) -> dict:
        o = json.loads(row.extra or "{}")
        o.update(user=row.username, pack=row.pack, credits=row.credits,
                 provider=row.provider, amount=row.amount, currency=row.currency,
                 created=row.created, status=row.status)
        return o

    def add(self, key: str, **fields):
        from sqlalchemy import insert
        extra = {k: v for k, v in fields.items() if k not in self._COLUMNS}
        self._db.atomic(lambda c: c.execute(insert(self._db.orders).values(
            key=key, username=fields["user"], pack=fields["pack"],
            credits=int(fields["credits"]), provider=fields["provider"],
            amount=int(fields["amount"]), currency=fields["currency"],
            created=time.time(), status="pending", extra=json.dumps(extra))), self._eng())

    def get(self, key: str) -> Optional[dict]:
        from sqlalchemy import select
        t = self._db.orders
        with self._db.transaction(self._eng()) as c:
            row = c.execute(select(t).where(t.c.key == key)).first()
        return self._order(row) if row is not None else None

    def mark(self, key: str, status: str, **extra):
        from sqlalchemy import select, update
        t = self._db.orders

        def run(c):
            row = c.execute(select(t).where(t.c.key == key).with_for_update()).first()
            if row is None:
                return
            merged = json.loads(row.extra or "{}")
            merged.update(extra)
            c.execute(update(t).where(t.c.key == key)
                      .values(status=status, extra=json.dumps(merged)))
        self._db.atomic(run, self._eng())

    def pending_for(self, username: str) -> list[tuple[str, dict]]:
        from sqlalchemy import select
        t = self._db.orders
        since = time.time() - PENDING_RECHECK_SEC
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.username == username)
                             .where(t.c.status == "pending")
                             .where(t.c.created > since)).all()
        return [(r.key, self._order(r)) for r in rows]

    def all(self) -> list[tuple[str, dict]]:
        from sqlalchemy import select
        t = self._db.orders
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).order_by(t.c.created.desc())).all()
        return [(r.key, self._order(r)) for r in rows]


def _make_order_book() -> OrderBook:
    from app.services import db
    return SqlOrderBook() if db.enabled() else OrderBook()


order_book = _make_order_book()


def _fulfil(key: str, order: dict, amount: int, currency: str, provider_ref: str) -> bool:
    """Credit a confirmed payment. The amount and currency the provider
    reports must be what the server asked for."""
    if int(amount) != int(order["amount"]) or currency.upper() != order["currency"].upper():
        logger.error("payment %s amount mismatch: got %s %s, expected %s %s", key, amount,
                     currency, order["amount"], order["currency"])
        order_book.mark(key, "mismatch")
        raise HTTPException(409, "The payment does not match the order. Nothing was "
                                 "credited; please contact support with reference "
                                 f"{provider_ref}.")
    added = credit_store.grant(order["user"], order["credits"],
                               "{} pack via {}".format(order["pack"], order["provider"]),
                               ref=key)
    order_book.mark(key, "paid", provider_ref=provider_ref)
    if added:
        logger.info("credited %s credits to %s for %s", order["credits"], order["user"], key)
        _invoice(order["user"], order["pack"], order["credits"], order["amount"],
                 order["currency"], order["provider"], key)
    return added


def _invoice(user, pack_id, credits, amount, currency, provider, ref):
    """Issue the purchase's invoice. A failure here is logged, never undoes
    the credits: the payment is real either way."""
    try:
        from app.services.invoices import issue_and_send
        name = next((p["name"] for p in packs() if p["id"] == pack_id), str(pack_id))
        issue_and_send(user=user, description="{} credits — {} pack".format(credits, name),
                       credits=credits, amount=amount, currency=currency,
                       provider=provider, ref=ref)
    except Exception:
        logger.exception("invoice for %s could not be issued", ref)


# ── HTTP ────────────────────────────────────────────────────

def _http(method: str, url: str, **kw) -> httpx.Response:
    try:
        return httpx.request(method, url, timeout=20, **kw)
    except httpx.HTTPError as e:
        logger.warning("payment provider unreachable: %s %s: %s", method, url, e)
        raise HTTPException(502, "The payment provider could not be reached. "
                                 "Please try again in a minute.")


def _ok(r: httpx.Response, what: str) -> dict:
    if r.status_code >= 400:
        logger.error("%s failed: %s %s", what, r.status_code, r.text[:500])
        raise HTTPException(502, f"The payment provider refused the request ({what}).")
    return r.json()


def _require(provider: str):
    if not providers().get(provider):
        raise HTTPException(400, f"{provider.title()} payments are not switched on.")


# ── checkout ────────────────────────────────────────────────

def start_checkout(provider: str, pack_id: str, username: str, email: str,
                   base_url: str) -> dict:
    _require(provider)
    p = pack(pack_id)
    amount, currency = price_for(provider, p)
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
        pay = _ok(_http("POST", f"https://api.razorpay.com/v1/payments/{pay['id']}/capture",
                        auth=_rzp_auth(),
                        json={"amount": order["amount"], "currency": order["currency"]}),
                  "capture Razorpay payment")
    if pay.get("status") != "captured":
        raise HTTPException(402, "The payment has not gone through yet.")
    added = _fulfil(key, order, pay["amount"], pay["currency"], pay["id"])
    return {"credited": order["credits"] if added else 0, "already": not added}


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
    added = _fulfil(key, order, pay["amount"], pay["currency"], pay["id"])
    return {"credited": added}


# ── Stripe ──────────────────────────────────────────────────

def stripe_confirm(username: str, session_id: str) -> dict:
    _require("stripe")
    key = "stripe:" + session_id
    order = _own(key, username)
    s = _ok(_http("GET", f"https://api.stripe.com/v1/checkout/sessions/{session_id}",
                  auth=(config.stripe_secret_key, "")), "fetch Stripe session")
    if s.get("payment_status") != "paid":
        raise HTTPException(402, "The payment has not gone through yet.")
    added = _fulfil(key, order, s["amount_total"], s["currency"], s.get("payment_intent") or s["id"])
    return {"credited": order["credits"] if added else 0, "already": not added}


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
    if event.get("type") not in ("checkout.session.completed",
                                 "checkout.session.async_payment_succeeded"):
        return {"ignored": event.get("type")}
    s = event["data"]["object"]
    key = "stripe:" + s["id"]
    order = order_book.get(key)
    if order is None or s.get("payment_status") != "paid":
        return {"ignored": "unknown or unpaid"}
    added = _fulfil(key, order, s["amount_total"], s["currency"], s.get("payment_intent") or s["id"])
    return {"credited": added}


# ── PayPal ──────────────────────────────────────────────────

def _paypal_base() -> str:
    return ("https://api-m.paypal.com" if config.paypal_mode.lower() == "live"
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
    if r.status_code == 422:
        raise HTTPException(402, "The payment was not approved on PayPal.")
    data = _ok(r, "capture PayPal order")
    if data.get("status") != "COMPLETED":
        raise HTTPException(402, "The payment has not gone through yet.")
    cap = data["purchase_units"][0]["payments"]["captures"][0]
    if cap.get("status") != "COMPLETED":
        raise HTTPException(402, "PayPal is still processing this payment; your credits "
                                 "will be added when it completes.")
    value = int(round(float(cap["amount"]["value"]) * 100))
    added = _fulfil(key, order, value, cap["amount"]["currency_code"], cap["id"])
    return {"credited": order["credits"] if added else 0, "already": not added}


# ── catching up ─────────────────────────────────────────────

def reconcile(username: str) -> int:
    """Credit this account's recent orders that were paid but never
    confirmed (the buyer closed the tab). PayPal orders are not captured
    here: an order the buyer did not come back to approve is not taken."""
    credited = 0
    for key, order in order_book.pending_for(username):
        provider, ref = key.split(":", 1)
        try:
            if provider == "stripe" and providers()["stripe"]:
                credited += stripe_confirm(username, ref)["credited"]
            elif provider == "razorpay" and providers()["razorpay"]:
                r = _http("GET", f"https://api.razorpay.com/v1/orders/{ref}/payments",
                          auth=_rzp_auth())
                if r.status_code < 400:
                    for pay in r.json().get("items", []):
                        if pay.get("status") in ("captured", "authorized"):
                            credited += _settle_razorpay_payment(key, order, pay)["credited"]
                            break
        except HTTPException:
            continue
    return credited


# ── direct UPI transfers, approved by hand ──────────────────────────────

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
            self._items: list = []
            if os.path.exists(self.path):
                with open(self.path, encoding="utf-8") as f:
                    self._items = json.load(f)

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._items, f)
        os.replace(tmp, self.path)

    @staticmethod
    def _checked(pack_id: str, utr: str) -> tuple[str, dict]:
        if not config.upi_id:
            raise HTTPException(400, "UPI transfers are not switched on.")
        utr = "".join(utr.split())
        if not (utr.isdigit() and len(utr) == 12):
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
    def _credit_approved(item: dict) -> None:
        ref = "upi:" + item["utr"]
        if credit_store.grant(item["user"], item["credits"],
                              "{} pack via UPI transfer".format(item["pack"]), ref=ref):
            _invoice(item["user"], item["pack"], item["credits"], item["amount"],
                     "INR", "upi", ref)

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
            text = " ".join(cells)
            utrs = set(re.findall(r"(?<!\d)\d{12}(?!\d)", text))
            if not utrs:
                continue
            nums = decorated_numbers(pd.Series(cells)).dropna()
            amounts = {int(round(float(v) * 100)) for v in nums if 0 < abs(float(v)) < 1e9}
            for u in utrs:
                found.setdefault(u, set()).update(amounts)
        approved, wrong_amount = [], []
        for item in self.pending():
            amounts = found.get(item["utr"])
            if amounts is None:
                continue
            if item["amount"] in amounts:
                approved.append(self.decide(item["id"], True, "matched in bank statement"))
            else:
                wrong_amount.append(item)
        return {"approved": approved, "wrong_amount": wrong_amount,
                "still_pending": self.pending()}

    def for_user(self, username: str) -> list:
        with self._lock:
            return [dict(i) for i in self._items if i["user"] == username][-10:][::-1]

    def pending(self) -> list:
        with self._lock:
            return [dict(i) for i in self._items if i["status"] == "pending"]

    def decide(self, item_id: str, approve: bool, note: str = "") -> dict:
        with self._lock:
            item = next((i for i in self._items if i["id"] == item_id), None)
            if item is None:
                raise HTTPException(404, "No such UPI payment.")
            if item["status"] != "pending":
                raise HTTPException(409, "This payment was already {}.".format(item["status"]))
            item["status"] = "approved" if approve else "rejected"
            item["note"] = note[:200]
            item["decided"] = time.time()
            self._save()
        if approve:
            self._credit_approved(item)
        return dict(item)

    def all(self) -> list:
        """Every report, newest first (the admin's sales overview)."""
        with self._lock:
            return [dict(i) for i in self._items][::-1]


class SqlUpiQueue(UpiQueue):
    """The same queue in the database every server shares. A UTR can be
    live once (a unique index), and an approval is decided once: the row is
    locked while its status changes."""

    def __init__(self, engine=None):
        from app.services import db
        self._db = db
        self._engine = engine
        self._lock = threading.RLock()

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

    def submit(self, username: str, pack_id: str, utr: str) -> dict:
        from sqlalchemy import func, insert, select
        from sqlalchemy.exc import IntegrityError
        utr, p = self._checked(pack_id, utr)
        t = self._db.upi_requests
        item = self._new_item(username, p, utr)

        def run(c):
            # One submission per account at a time: lock the account's
            # credit row, which every account has once it has been charged.
            self._db.insert_ignore(c, self._db.credit_accounts,
                                   {"username": username, "paid": 0, "free_day": "",
                                    "free_used": 0, "unlimited": False, "net": ""},
                                   ["username"])
            c.execute(select(self._db.credit_accounts.c.username)
                      .where(self._db.credit_accounts.c.username == username)
                      .with_for_update())
            if c.execute(select(t.c.id).where(t.c.utr == utr)
                         .where(t.c.status != "rejected")).first():
                raise HTTPException(409, "That UPI reference has already been submitted.")
            pending = c.execute(select(func.count()).select_from(t)
                                .where(t.c.username == username)
                                .where(t.c.status == "pending")).scalar_one()
            if pending >= self.MAX_PENDING:
                raise HTTPException(429, "You have payments waiting to be checked; please "
                                         "wait for them before sending another.")
            c.execute(insert(t).values(
                id=item["id"], username=username, pack=item["pack"], credits=item["credits"],
                amount=item["amount"], utr=utr, created=item["created"], status="pending",
                note=""))
        try:
            self._db.atomic(run, self._eng())
        except IntegrityError:
            # Another account reported the same UTR at the same moment.
            raise HTTPException(409, "That UPI reference has already been submitted.")
        self._submitted(username, item)
        return dict(item)

    def for_user(self, username: str) -> list:
        from sqlalchemy import select
        t = self._db.upi_requests
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.username == username)
                             .order_by(t.c.created.desc()).limit(10)).all()
        return [self._item(r) for r in rows]

    def pending(self) -> list:
        from sqlalchemy import select
        t = self._db.upi_requests
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.status == "pending")
                             .order_by(t.c.created)).all()
        return [self._item(r) for r in rows]

    def all(self) -> list:
        from sqlalchemy import select
        t = self._db.upi_requests
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).order_by(t.c.created.desc())).all()
        return [self._item(r) for r in rows]

    def decide(self, item_id: str, approve: bool, note: str = "") -> dict:
        from sqlalchemy import select, update
        t = self._db.upi_requests

        def run(c):
            row = c.execute(select(t).where(t.c.id == item_id).with_for_update()).first()
            if row is None:
                raise HTTPException(404, "No such UPI payment.")
            if row.status != "pending":
                raise HTTPException(409, "This payment was already {}.".format(row.status))
            values = {"status": "approved" if approve else "rejected",
                      "note": note[:200], "decided": time.time()}
            c.execute(update(t).where(t.c.id == item_id).values(**values))
            item = self._item(row)
            item.update(values)
            return item
        item = self._db.atomic(run, self._eng())
        if approve:
            self._credit_approved(item)
        return item


def _make_upi_queue() -> UpiQueue:
    from app.services import db
    return SqlUpiQueue() if db.enabled() else UpiQueue()


upi_queue = _make_upi_queue()


def _notify_admin(item: dict) -> None:
    """Tell the operator a UPI payment is waiting, so it is not left for
    days: by email to SUPPORT_EMAIL and by ALERT_WEBHOOK_URL, when set.
    Never fails the buyer's request."""
    text = ("UPI payment to check: {} reports Rs {:,.2f} for {} credits, UTR {}. "
            "Approve or reject it on /admin.").format(
                item["user"], item["amount"] / 100, item["credits"], item["utr"])
    try:
        from app.services import emails
        if emails.enabled() and config.support_email:
            emails.send(config.support_email, "UPI payment to check", text)
    except Exception:
        logger.warning("UPI notification email not sent", exc_info=True)
    if config.alert_webhook_url:
        import threading as _t
        from app.services.alerts import _post
        _t.Thread(target=_post, args=(config.alert_webhook_url, text), daemon=True).start()


def upi_link(p: dict) -> str:
    """A upi:// link that opens any UPI app with the payee and amount
    filled in (on a phone)."""
    from urllib.parse import quote
    return "upi://pay?pa={}&pn={}&am={:.2f}&cu=INR&tn={}".format(
        quote(config.upi_id), quote(config.upi_payee_name or config.business_name
                                    or config.app_name),
        p["inr"] / 100, quote("{} credits".format(p["credits"])))
