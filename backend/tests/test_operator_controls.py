"""
What whoever runs the service can do for a customer.

An operator could create an account, list the names and delete one. A
payment by UPI or bank transfer could not be turned into the plan it was
for; a forgotten password was final, although the page said to ask; and
deleting an account left Stripe charging for it.
"""
import calendar
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.api import customers
from app.config import config
from app.main import app
from app.services import stripe_billing
from app.services.account_data import remove_account
from app.services.load_control import limiter
from app.services.user_store import user_store

KEY = "operator-key-0123456789"
ADMIN = {"Authorization": "Bearer " + KEY}
NAMES = ("op-amy", "op-bob", "op-boss")


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(config, "app_admin_key", KEY)
    monkeypatch.setattr(config, "signup_enabled", True)
    monkeypatch.setattr(config, "stripe_secret_key", "")
    limiter.reset()
    for name in NAMES:
        remove_account(name)
    with_customer = TestClient(app)
    user_store.create("op-amy", "correct-horse", email="op-amy@example.com",
                      plan="free")
    yield with_customer
    for name in NAMES:
        remove_account(name)


def _sign_in(client, name="op-amy", password="correct-horse"):
    return client.post("/api/auth/login",
                       json={"username": name, "password": password})


def _bearer(client, **who):
    return {"Authorization": "Bearer " + _sign_in(client, **who).json()["token"]}


def _row(client, name="op-amy"):
    rows = client.get("/api/admin/users", headers=ADMIN).json()["users"]
    return next(r for r in rows if r["username"] == name)


# ── a plan paid for some other way ───────────────────────

def test_a_bank_transfer_puts_the_customer_on_the_plan(client):
    mine = _bearer(client)
    assert client.get("/api/account", headers=mine).json()["plan"] == "free"
    r = client.post("/api/admin/users/op-amy/plan", headers=ADMIN,
                   json={"plan": "solo", "months": 1, "note": "UPI 4411"})
    assert r.status_code == 200, r.text
    assert client.get("/api/account", headers=mine).json()["plan"] == "solo"
    row = _row(client)
    assert (row["plan"], row["plan_source"], row["plan_note"]) == (
        "solo", "granted", "UPI 4411")
    days = (row["plan_until"] - datetime.now(timezone.utc).timestamp()) / 86400
    assert 27.9 < days < 31.1


def test_paying_early_costs_no_days(client):
    def give(months):
        return client.post("/api/admin/users/op-amy/plan", headers=ADMIN,
                          json={"plan": "solo", "months": months}
                          ).json()["plan_until"]
    first = give(1)
    assert give(1) == customers.months_from(first, 1)


def test_a_different_plan_starts_today(client):
    put = client.post
    put("/api/admin/users/op-amy/plan", headers=ADMIN,
        json={"plan": "solo", "months": 12})
    until = put("/api/admin/users/op-amy/plan", headers=ADMIN,
                json={"plan": "practice", "months": 1}).json()["plan_until"]
    assert until < datetime.now(timezone.utc).timestamp() + 32 * 86400


def test_a_plan_can_be_taken_back(client):
    client.post("/api/admin/users/op-amy/plan", headers=ADMIN,
               json={"plan": "solo"})
    assert _row(client)["plan_until"] == 0
    r = client.post("/api/admin/users/op-amy/plan", headers=ADMIN,
                   json={"plan": ""})
    assert r.json()["plan"] == "free"


@pytest.mark.parametrize("start, months, end", [
    ((2026, 1, 31), 1, (2026, 2, 28)),
    ((2026, 12, 29), 1, (2027, 1, 29)),
    ((2028, 1, 31), 1, (2028, 2, 29)),
    ((2026, 3, 15), 12, (2027, 3, 15)),
])
def test_a_month_is_a_calendar_month(start, months, end):
    def at(day):
        return calendar.timegm((*day, 10, 30, 0))
    assert customers.months_from(at(start), months) == at(end)


@pytest.mark.parametrize("body, status", [
    ({"plan": "gold"}, 422), ({"plan": "solo", "months": 0}, 422),
    ({"plan": "solo", "months": 1000}, 422),
])
def test_what_is_not_a_plan_changes_nothing(client, body, status):
    r = client.post("/api/admin/users/op-amy/plan", headers=ADMIN, json=body)
    assert r.status_code == status
    assert _row(client)["plan"] == "free"


# ── who may ──────────────────────────────────────────────

@pytest.mark.parametrize("method, path, body", [
    ("GET", "/api/admin/users", None),
    ("POST", "/api/admin/users/op-amy/plan", {"plan": "practice"}),
    ("POST", "/api/admin/users/op-amy/password", {"password": "another-one"}),
    ("DELETE", "/api/admin/users/op-amy", None),
    ("GET", "/api/admin/billing", None),
])
def test_a_customer_cannot_do_any_of_it(client, method, path, body):
    r = client.request(method, path, headers=_bearer(client), json=body)
    assert r.status_code == 403
    assert user_store.get("op-amy").plan == "free"


# ── passwords ────────────────────────────────────────────

def test_a_forgotten_password_is_not_the_end(client):
    old = _bearer(client)
    r = client.post("/api/admin/users/op-amy/password", headers=ADMIN,
                   json={"password": "a-new-password"})
    assert r.status_code == 200
    assert _sign_in(client).status_code == 401
    assert _sign_in(client, password="a-new-password").status_code == 200
    assert client.get("/api/account", headers=old).status_code == 401


def test_changing_a_password_ends_every_other_session(client):
    stolen, mine = _bearer(client), _bearer(client)
    r = client.post("/api/account/password", headers=mine, json={
        "current_password": "correct-horse", "new_password": "a-new-password"})
    assert client.get("/api/account", headers=stolen).status_code == 401
    fresh = {"Authorization": "Bearer " + r.json()["token"]}
    assert client.get("/api/account", headers=fresh).status_code == 200


def test_it_stays_that_way_after_a_restart(client):
    from app.services.user_store import UserStore
    user_store.set_password("op-amy", "a-new-password")
    assert (UserStore().get("op-amy").sessions_from
            == user_store.get("op-amy").sessions_from
            > user_store.get("op-amy").created_at)


# ── new accounts ─────────────────────────────────────────

def test_an_account_can_be_set_up_with_its_plan(client):
    r = client.post("/api/admin/users", headers=ADMIN, json={
        "username": "op-bob", "password": "correct-horse",
        "email": "bob@example.com", "plan": "practice"})
    assert r.status_code == 200, r.text
    assert _row(client, "op-bob")["plan"] == "practice"
    assert _row(client, "op-bob")["email"] == "bob@example.com"


@pytest.mark.parametrize("change", [{"plan": "gold"}, {"email": "nonsense"},
                                    {"password": "short"}])
def test_a_mistake_leaves_no_half_made_account(client, change):
    r = client.post("/api/admin/users", headers=ADMIN, json={
        "username": "op-bob", "password": "correct-horse", **change})
    assert r.status_code == 422
    assert not user_store.exists("op-bob")


def test_somebody_else_s_data_is_not_handed_over_unasked(client, monkeypatch):
    monkeypatch.setattr(customers, "has_data", lambda name: True)
    body = {"username": "op-bob", "password": "correct-horse"}
    r = client.post("/api/admin/users", headers=ADMIN, json=body)
    assert r.status_code == 409 and "data on file" in r.json()["detail"]
    assert not user_store.exists("op-bob")
    r = client.post("/api/admin/users", headers=ADMIN,
                    json={**body, "give_back_data": True})
    assert r.status_code == 200 and r.json()["had_data"] is True


# ── closing one ──────────────────────────────────────────

def test_stripe_stops_charging_before_the_account_goes(client, monkeypatch):
    order = []
    monkeypatch.setattr(stripe_billing, "stop_billing",
                        lambda name: order.append("stripe") or ["sub_1"])
    real = customers.remove_account
    monkeypatch.setattr(customers, "remove_account",
                        lambda name: order.append("account") or real(name))
    r = client.delete("/api/admin/users/op-amy", headers=ADMIN)
    assert r.json()["subscriptions_cancelled"] == ["sub_1"]
    assert order == ["stripe", "account"]


def test_an_account_still_being_charged_is_not_deleted(client):
    """Stripe's key was taken out, and the subscription goes on."""
    user_store.record_subscription("op-amy", "sub_1", state="live",
                                   plan="solo", said_at=1.0)
    r = client.delete("/api/admin/users/op-amy", headers=ADMIN)
    assert r.status_code == 409 and "Nothing was deleted" in r.json()["detail"]
    assert user_store.exists("op-amy")
    r = client.delete("/api/admin/users/op-amy?even_if_billed=true",
                      headers=ADMIN)
    assert r.status_code == 200 and not user_store.exists("op-amy")


def test_an_administrator_cannot_remove_themselves(client):
    user_store.create("op-boss", "correct-horse", is_admin=True)
    r = client.delete("/api/admin/users/op-boss",
                      headers=_bearer(client, name="op-boss"))
    assert r.status_code == 409 and user_store.exists("op-boss")


def test_a_customer_paying_twice_is_shown(client):
    for sub in ("sub_1", "sub_2"):
        user_store.record_subscription("op-amy", sub, state="live",
                                       plan="solo", said_at=1.0)
    assert _row(client)["paying_twice"] is True


def test_the_operator_can_see_whether_billing_works(client):
    said = client.get("/api/admin/billing", headers=ADMIN).json()
    assert said["status"] == "off" and "bank transfer" in said["detail"]
