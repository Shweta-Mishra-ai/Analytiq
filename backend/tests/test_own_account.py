"""What clients do with their own account: accept the terms, change the email
address, delete everything. And that nobody can lock them out of it."""
import io
import time

import pytest
from fastapi.testclient import TestClient

from app.config import config
from app.rag.vector_store import rag_store
from app.services import auth, invoices
from app.services.credits import credit_store
from app.services.dataset_store import store
from app.services.user_store import SqlUserStore, UserStore, user_store
from test_email_and_accounts import PASSWORD, _link_token, _signup, mail  # noqa: F401  (a fixture)


@pytest.fixture
def me(client, mail):  # noqa: F811
    """A signed-in client with a confirmed address, and what they are sent."""
    outbox, names = mail

    class Me:
        name = "asha"

        def __init__(self):
            token = _signup(client, names, self.name, "asha@example.com").json()["token"]
            self.h = {"Authorization": "Bearer " + token}
            user_store.set_email_verified(self.name)
            outbox.clear()
            self.outbox = outbox

        def change(self, email, password=PASSWORD):
            return client.post("/api/account/email", headers=self.h,
                               json={"email": email, "password": password})

        def open_link(self, msg):
            return client.post("/api/auth/verify-email",
                               json={"token": _link_token(msg, "verify-email")})

        def address(self):
            return client.get("/api/account", headers=self.h).json()["email"]

        def delete(self, password=PASSWORD):
            return client.post("/api/account/delete", headers=self.h, json={"password": password})
    return Me()


# ── the terms ─────────────────────────────────────────────

def test_an_account_is_opened_only_by_accepting_the_terms(client, mail):  # noqa: F811
    _, names = mail
    names.append("signer")
    body = {"username": "signer", "password": PASSWORD, "email": "signer@example.com"}
    for refusal in ({}, {"accept_terms": False}):
        r = client.post("/api/auth/signup", json={**body, **refusal})
        assert r.status_code == 422 and "accept the Terms" in r.json()["detail"]
    assert user_store.get("signer") is None
    assert client.post("/api/auth/signup", json={**body, "accept_terms": True}).status_code == 200
    when = user_store.get("signer").terms_accepted_at
    assert abs(when - time.time()) < 60
    listed = client.get("/api/admin/users?find=signer",
                        headers={"Authorization": "Bearer email-admin-key"}).json()["users"]
    assert listed[0]["terms_accepted_at"] == when


# ── another address ───────────────────────────────────────

def test_a_new_address_counts_once_its_link_is_opened(client, me):
    r = me.change("  Asha.New@example.com ")
    assert r.json() == {"changed": False, "sent_to": "Asha.New@example.com"}
    assert me.address()["address"] == "asha@example.com", "until the link is opened"
    link = me.outbox.pop()
    assert link["To"] == "Asha.New@example.com" and not me.outbox
    assert me.open_link(link).status_code == 200
    assert me.address() == {"address": "Asha.New@example.com", "verified": True, "can_send": True}
    told = me.outbox.pop()
    assert told["To"] == "asha@example.com" and "Asha.New@example.com" in told.get_content()
    again = me.open_link(link)
    assert again.status_code == 400 and "already used" in again.json()["detail"]


def test_a_mistyped_address_at_sign_up_can_be_put_right(client, mail):  # noqa: F811
    """The free credits wait for a confirmed address: one with a typing
    mistake could never be confirmed, nor changed."""
    outbox, names = mail
    h = {"Authorization": "Bearer " + _signup(client, names, "typo", "tpyo@example.com").json()["token"]}
    outbox.clear()
    assert client.post("/api/account/email", headers=h, json={
        "email": "typo@example.com", "password": PASSWORD}).status_code == 200
    client.post("/api/auth/verify-email", json={"token": _link_token(outbox[0], "verify-email")})
    now = client.get("/api/account", headers=h).json()
    assert now["email"]["verified"] and now["credits"]["free_left"] == 5


def test_an_old_link_does_not_undo_a_later_change(client, me):
    me.change("first@example.com")
    first = me.outbox.pop()
    me.change("second@example.com")
    assert me.open_link(me.outbox.pop()).status_code == 200
    assert me.open_link(first).status_code == 400
    assert me.address()["address"] == "second@example.com"


def test_the_link_does_not_open_a_later_account_of_that_name(client, me):
    me.change("new@example.com")
    link = me.outbox.pop()
    user_store.delete(me.name)
    user_store.create(me.name, PASSWORD, email="asha@example.com")
    assert me.open_link(link).status_code == 400
    assert user_store.get(me.name).email == "asha@example.com"


@pytest.mark.parametrize("email,password,code,said", [
    ("nonsense", PASSWORD, 422, "does not look right"), ("x@example.com", "wrong-one-1", 403, "not right"),
    ("ASHA@example.com".lower(), PASSWORD, 422, "has now"),
    ("Neigh.Bour@gmail.com", PASSWORD, 422, "already exists")])
def test_an_address_is_not_changed_to_just_any(client, me, mail, email, password, code, said):  # noqa: F811
    _signup(client, mail[1], "neighbour", "neighbour@gmail.com")
    me.outbox.clear()
    r = me.change(email, password)
    assert r.status_code == code and said in r.json()["detail"], r.text
    assert not me.outbox and me.address()["address"] == "asha@example.com"


def test_an_address_taken_before_the_link_is_opened_stays_with_its_owner(client, me, mail):  # noqa: F811
    me.change("wanted@example.com")
    link = me.outbox.pop()
    _signup(client, mail[1], "quicker", "wanted@example.com")
    r = me.open_link(link)
    assert r.status_code == 422 and me.address()["address"] == "asha@example.com"


def test_without_mail_the_address_changes_at_once(client, me, monkeypatch):
    monkeypatch.setattr(config, "smtp_host", "")
    assert me.change("now@example.com").json() == {"changed": True, "email": "now@example.com"}
    assert me.address()["address"] == "now@example.com" and me.address()["verified"]


def test_nobody_is_sent_a_flood_of_links(client, me, monkeypatch):
    from app import main
    from app.services.limits import WindowLimiter
    monkeypatch.setattr(main, "signup_limiter", WindowLimiter(3, 3600))
    codes = [me.change(f"victim{i}@example.com").status_code for i in range(5)]
    assert codes == [200] * 3 + [429] * 2 and len(me.outbox) == 3


# ── leaving ───────────────────────────────────────────────

def test_an_account_is_deleted_with_all_it_holds_by_its_password(client, me, tmp_path):
    ds = client.post("/api/datasets/upload", headers=me.h, files={
        "file": ("a.csv", io.BytesIO(b"Region,Sales\nNorth,10\nSouth,20\n"), "text/csv")})
    assert ds.status_code == 200
    kb = client.post("/api/rag/kb", headers=me.h, json={"name": "Handbook"})
    assert kb.status_code == 200
    credit_store.grant(me.name, 50, "bought")
    invoices.invoice_book.open(str(tmp_path / "inv"))
    try:
        invoices.invoice_book.issue(user=me.name, email="", description="d", credits=50, amount=1,
                                    currency="INR", provider="upi", ref="upi:gone")
        assert me.delete("a-wrong-one-9").status_code == 403 and user_store.exists(me.name)
        assert me.delete().json() == {"deleted": True}
        assert not user_store.exists(me.name)
        assert store.list_meta(me.name) == [] and rag_store.list(me.name) == []
        assert credit_store.balance(me.name)["paid"] == 0
        assert invoices.invoice_book.for_user(me.name), "tax records are kept"
    finally:
        invoices.invoice_book.open()
    assert client.get("/api/account", headers=me.h).status_code == 401
    notice, = me.outbox
    assert notice["To"] == "asha@example.com" and "is deleted" in notice.get_content()
    assert client.post("/api/auth/login", json={"username": me.name,
                                                "password": PASSWORD}).status_code == 401


def test_open_mode_has_no_account_to_delete(client):
    r = client.post("/api/account/delete", json={"password": "x"})
    assert r.status_code == 400


# ── guessing passwords ────────────────────────────────────

@pytest.fixture
def door(client, mail, monkeypatch):  # noqa: F811
    _, names = mail
    monkeypatch.setattr(auth, "login_throttle", auth.LoginThrottle(10))
    monkeypatch.setattr(auth, "account_throttle", auth.LoginThrottle(100))
    names.append("owner")
    user_store.create("owner", PASSWORD)

    def knock(password, ip, name="owner"):
        return TestClient(client.app, client=(ip, 1)).post(
            "/api/auth/login", json={"username": name, "password": password}).status_code
    return knock


def test_a_stranger_who_guesses_does_not_lock_the_owner_out(door):
    """Anybody who knew a username could keep its owner out for ever, ten
    wrong passwords at a time."""
    assert [door("wrong", "203.0.113.7") for _ in range(12)] == [401] * 10 + [429] * 2
    assert door(PASSWORD, "198.51.100.9") == 200
    assert door(PASSWORD, "203.0.113.7") == 429


def test_guesses_from_many_addresses_meet_a_limit_too(door):
    codes = [door("wrong", f"203.0.113.{i // 5}") for i in range(105)]
    assert codes == [401] * 100 + [429] * 5


def test_a_very_long_name_is_not_kept_whole(door):
    assert door("wrong", "203.0.113.8", "n" * 5000) == 401
    assert max(map(len, auth.login_throttle._failures)) < 200


# ── the account record ────────────────────────────────────

@pytest.mark.parametrize("kind", ["files", "database"])
def test_the_new_fields_are_kept_with_the_account(tmp_path, kind):
    def users():
        if kind == "files":
            return UserStore(str(tmp_path / "users.pkl"))
        from app.services import db
        eng = db.make_engine(f"sqlite:///{tmp_path}/shared.db")
        db.create_schema(eng)
        return SqlUserStore(eng)
    first = users()
    first.create("asha", PASSWORD, terms_accepted_at=123.0)
    assert first.get("asha").billing == {}
    details = {"name": "श्री", "address": "a\nb", "state": "27", "gstin": ""}
    first.set_billing("ASHA", details)
    assert (users().get("asha").billing, users().get("asha").terms_accepted_at) == (details, 123.0)
    with pytest.raises(ValueError):
        first.set_billing("nobody", details)
