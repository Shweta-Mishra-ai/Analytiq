"""
A Stripe to test against.

The app talks to it through the SDK that is actually installed: its
request encoding, its objects, its errors, its retries. Only the network
is replaced. That matters because the webhook once crashed on every
genuine payment while its tests passed — they handed the code plain
dictionaries, and the SDK hands it something else.

It keeps the few pieces of Stripe a subscription passes through, and
behaves as Stripe does where that has cost somebody money: a repeated
idempotency key is answered with the first response, a finished checkout
cannot be closed, a cancelled subscription cannot be cancelled again.

What a customer does on Stripe's own pages — paying, switching plan in
the portal — is a method here. Each returns the event Stripe would send
about it, for the test to deliver late, twice, out of order, or never.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import re
import time
from urllib.parse import parse_qsl, urlsplit

import stripe

PRICES = {"price_solo": 2400, "price_practice": 8000}


class Refused(Exception):
    def __init__(self, status, message, **error):
        super().__init__(message)
        self.status = status
        self.body = {"error": {"type": "invalid_request_error",
                               "message": message, **error}}


def missing(kind, id_, param="id"):
    return Refused(404, "No such {}: '{}'".format(kind, id_),
                   code="resource_missing", param=param)


def _nested(encoded: str) -> dict:
    """a[b][0]=c as {"a": {"b": {"0": "c"}}}."""
    out: dict = {}
    for key, value in parse_qsl(encoded or "", keep_blank_values=True):
        *path, last = re.findall(r"[^\[\]]+", key)
        at = out
        for part in path:
            at = at.setdefault(part, {})
        at[last] = value
    return out


class StripeDouble(stripe.HTTPClient):
    name = "double"

    def __init__(self):
        super().__init__()
        self.live = False
        self.now = int(time.time()) - 3600
        self.sessions: dict = {}
        self._bought: dict = {}          # session: (price, metadata)
        self.subscriptions: dict = {}
        self.customers: dict = {}
        self.prices = {
            id_: {"id": id_, "object": "price", "active": True,
                  "currency": "inr", "unit_amount": rupees * 100,
                  "recurring": {"interval": "month", "interval_count": 1}}
            for id_, rupees in PRICES.items()}
        self.endpoints = [{
            "id": "we_1", "object": "webhook_endpoint", "status": "enabled",
            "url": "https://analytiq.example.com/api/billing/webhook",
            "enabled_events": ["*"]}]
        on = {"enabled": True}
        self.portals = [{
            "id": "bpc_1", "object": "billing_portal.configuration",
            "features": {
                "subscription_update": {**on, "products": [
                    {"product": "prod_1", "prices": list(PRICES)}]},
                "subscription_cancel": dict(on),
                "payment_method_update": dict(on)}}]
        # Set to make every request, or every one matching, fail the way
        # a dropped connection does.
        self.unreachable = ""
        # {"post /checkout/sessions/.*/expire": something to do first}. For
        # what a customer does between our looking and our acting.
        self.meanwhile: dict = {}
        self.asked: list = []            # (method, path, params)
        self._answers: dict = {}
        self._made = 0

    # ── being Stripe ─────────────────────────────────────
    def _sleep_time_seconds(self, *_args, **_kwargs):
        return 0                         # between the SDK's own retries

    def close(self):
        pass

    def request(self, method, url, headers, post_data=None, **_):
        parts = urlsplit(url)
        path = parts.path.replace("/v1", "", 1)
        params = _nested(post_data if method == "post" else parts.query)
        request = "{} {}".format(method, path)
        for pattern in [p for p in self.meanwhile if re.search(p, request)]:
            self.meanwhile.pop(pattern)()
        if self.unreachable and re.search(self.unreachable, request):
            raise stripe.APIConnectionError("connection dropped")
        self.asked.append((method, path, params))

        key = headers.get("Idempotency-Key") if method == "post" else None
        if key in self._answers:
            asked, answer = self._answers[key]
            if asked != (path, params):
                return self._send(400, {"error": {
                    "type": "idempotency_error",
                    "message": "Keys for idempotent requests can only be "
                               "used with the same parameters"}})
            return self._send(200, answer)
        try:
            body = self._answer(method, path, params)
        except Refused as no:
            return self._send(no.status, no.body)
        body = copy.deepcopy(body)
        if key:
            self._answers[key] = ((path, params), body)
        return self._send(200, body)

    def _send(self, status, body):
        return json.dumps(body), status, {"Request-Id": "req_1"}

    def _answer(self, method, path, params):
        _, *parts = path.split("/")
        route = (method, *parts)
        if route == ("post", "checkout", "sessions"):
            return self._open_session(params)
        if route[:3] == ("get", "checkout", "sessions"):
            return self._find(self.sessions, "checkout.session", parts[2])
        if route[:3] == ("post", "checkout", "sessions"):
            session = self._find(self.sessions, "checkout.session", parts[2])
            if session["status"] != "open":
                raise Refused(400, "Only Checkout Sessions with a status in "
                                   "['open'] can be expired.")
            session.update(status="expired", url=None)
            return session
        if route == ("get", "subscriptions"):
            return self._page([s for s in self.subscriptions.values()
                               if s["status"] != "canceled"], params, path)
        if route[:2] == ("get", "subscriptions"):
            return self._find(self.subscriptions, "subscription", parts[1])
        if route[:2] == ("delete", "subscriptions"):
            sub = self._find(self.subscriptions, "subscription", parts[1])
            if sub["status"] == "canceled":
                raise missing("subscription", parts[1])
            self.end(sub["id"])
            return sub
        if route == ("post", "billing_portal", "sessions"):
            self._customer(params["customer"])
            return {"id": "bps_1", "object": "billing_portal.session",
                    "url": "https://billing.stripe.test/" + params["customer"],
                    "return_url": params["return_url"]}
        if route == ("get", "billing_portal", "configurations"):
            return self._page(self.portals, params, path)
        if route[:2] == ("get", "prices"):
            return self._find(self.prices, "price", parts[1])
        if route == ("get", "webhook_endpoints"):
            return self._page(self.endpoints, params, path)
        raise AssertionError("the double has no {} {}".format(method, path))

    def _find(self, shelf, kind, id_):
        if id_ not in shelf:
            raise missing(kind, id_)
        return shelf[id_]

    def _customer(self, id_):
        if id_ not in self.customers:
            raise missing("customer", id_, param="customer")

    @staticmethod
    def _page(rows, params, path):
        after = params.get("starting_after")
        start = ([r["id"] for r in rows].index(after) + 1) if after else 0
        size = int(params.get("limit", 10))
        return {"object": "list", "url": "/v1" + path,
                "data": rows[start:start + size],
                "has_more": len(rows) > start + size}

    def _id(self, prefix):
        self._made += 1
        return "{}_{}{}".format(prefix, "" if self.live else "test_",
                                self._made)

    def _open_session(self, params):
        price = params["line_items"]["0"]["price"]
        if price not in self.prices:
            raise missing("price", price, param="line_items[0][price]")
        if "customer" in params:
            self._customer(params["customer"])
        id_ = self._id("cs")
        self.sessions[id_] = {
            "id": id_, "object": "checkout.session", "livemode": self.live,
            "mode": params["mode"], "status": "open",
            "payment_status": "unpaid", "subscription": None,
            "url": "https://checkout.stripe.test/" + id_,
            "customer": params.get("customer"),
            "customer_email": params.get("customer_email"),
            "client_reference_id": params.get("client_reference_id"),
            "metadata": params.get("metadata", {}),
            "success_url": params["success_url"],
            "cancel_url": params["cancel_url"]}
        self._bought[id_] = (
            price, params.get("subscription_data", {}).get("metadata", {}))
        return self.sessions[id_]

    # ── being a customer, on Stripe's own pages ──────────
    def pay(self, session_id, status="active"):
        """Finish a checkout. `incomplete` is one whose bank is thinking."""
        session = self.sessions[session_id]
        assert session["status"] == "open", "that checkout is closed"
        price, metadata = self._bought[session_id]
        customer = session["customer"] or self._id("cus")
        self.customers[customer] = {"id": customer}
        sub = self.subscribe(price, customer=customer, status=status,
                             metadata=metadata)
        session.update(
            status="complete", url=None, customer=customer,
            subscription=sub["id"],
            payment_status={"incomplete": "unpaid",
                            "trialing": "no_payment_required"}.get(
                                status, "paid"))
        return self.event("checkout.session.completed", session)

    def subscribe(self, price="price_solo", *, customer="", status="active",
                  metadata=None):
        """A subscription, however it came about."""
        customer = customer or self._id("cus")
        self.customers[customer] = {"id": customer}
        id_ = self._id("sub")
        self.subscriptions[id_] = {
            "id": id_, "object": "subscription", "livemode": self.live,
            "status": status, "customer": customer,
            "metadata": dict(metadata or {}), "cancel_at": None,
            "cancel_at_period_end": False,
            "items": {"object": "list", "data": [
                {"id": self._id("si"), "object": "subscription_item",
                 "current_period_end": self.now + 30 * 86400,
                 "price": {"id": price, "object": "price"}}]}}
        return self.subscriptions[id_]

    def change(self, sub_id, *, price="", **facts):
        """Anything that happens to a subscription. Returns the event."""
        sub = self.subscriptions[sub_id]
        assert sub["status"] != "canceled", "Stripe never revives one"
        if price:
            sub["items"]["data"][0]["price"]["id"] = price
        sub.update(facts)
        return self.event("customer.subscription.updated", sub)

    def end(self, sub_id):
        self.subscriptions[sub_id]["status"] = "canceled"
        return self.event("customer.subscription.deleted",
                          self.subscriptions[sub_id])

    def event(self, kind, obj):
        """What Stripe would send now. Stamped to the second, as it is."""
        self.now += 1
        return {"id": self._id("evt"), "object": "event", "type": kind,
                "created": self.now, "livemode": self.live,
                "data": {"object": copy.deepcopy(obj)}}

    # ── for the test to look at ──────────────────────────
    def requests(self, method, path):
        return [params for m, p, params in self.asked
                if m == method and re.fullmatch(path, p)]

    @property
    def being_charged(self):
        """Subscriptions Stripe is taking money for."""
        return [s["id"] for s in self.subscriptions.values()
                if s["status"] in ("active", "past_due", "trialing")]

    @property
    def payable(self):
        """Checkouts somebody could still pay."""
        return [s["id"] for s in self.sessions.values()
                if s["status"] == "open"]


def signed(event, secret):
    """The body and headers Stripe would post this event with."""
    body = json.dumps(event).encode()
    at = str(int(time.time()))
    signature = hmac.new(secret.encode(), at.encode() + b"." + body,
                         hashlib.sha256).hexdigest()
    return body, {"stripe-signature": "t={},v1={}".format(at, signature)}
