"""The operator's screen: the client list, with the accounts and credits in
files and in a shared database."""
import time

import pytest

from app.config import config
from app.services import credits, limits
from app.services.credits import CreditStore, SqlCreditStore
from app.services.user_store import SqlUserStore, UserStore

ADMIN = {"Authorization": "Bearer admin-screen-test-key"}


@pytest.fixture(params=["files", "database"])
def people(request, client, tmp_path, monkeypatch):
    """The user store and the credit store the routes use."""
    if request.param == "files":
        users, money = UserStore(str(tmp_path / "users.pkl")), CreditStore(str(tmp_path / "billing"))
    else:
        from app.services import db
        eng = db.make_engine(f"sqlite:///{tmp_path}/shared.db")
        db.create_schema(eng)
        users, money = SqlUserStore(eng), SqlCreditStore(eng)
    from app.api import admin
    from app.services import user_store
    for module in (admin, user_store):
        monkeypatch.setattr(module, "user_store", users)
    monkeypatch.setattr(credits, "credit_store", money)
    monkeypatch.setattr(config, "app_admin_key", ADMIN["Authorization"][7:])
    return users, money


def _list(client, **params):
    r = client.get("/api/admin/users", headers=ADMIN, params=params)
    assert r.status_code == 200, r.text
    return r.json()


def test_clients_are_listed_a_page_at_a_time_newest_first(client, people, monkeypatch):
    users, _ = people
    clock = [time.time()]
    monkeypatch.setattr("app.services.user_store.time.time", lambda: clock[0])
    monkeypatch.setattr("app.services.user_store._PBKDF2_ITERATIONS", 1)
    for i in range(1, 121):
        clock[0] += 1
        users.create(f"shop{i}", "long-enough-pw", email=f"owner{i}@example.com")
    first = _list(client)
    assert first["total"] == 120 and len(first["users"]) == 50
    assert [u["username"] for u in first["users"][:3]] == ["shop120", "shop119", "shop118"]
    last = _list(client, offset=100)
    assert [u["username"] for u in last["users"]] == [f"shop{i}" for i in range(20, 0, -1)]
    assert _list(client, offset=500) == {"total": 120, "users": []}
    assert client.get("/api/admin/users?limit=100000", headers=ADMIN).status_code == 422


@pytest.mark.parametrize("find,names", [
    ("acme", ["acme_two", "acme"]), (" ACME ", ["acme_two", "acme"]), ("Boss@", ["acme"]),
    ("_", ["acme_two"]), ("%", []), ("nobody", [])])
def test_a_client_is_found_by_name_or_email(client, people, find, names):
    users, _ = people
    users.create("acme", "long-enough-pw", email="Boss@Acme.example")
    time.sleep(0.01)
    users.create("acme_two", "long-enough-pw")
    users.create("globex", "long-enough-pw", email="it@globex.example")
    found = _list(client, find=find)
    assert ([u["username"] for u in found["users"]], found["total"]) == (names, len(names))


def test_each_client_is_shown_with_their_own_balance(client, people, monkeypatch):
    """Asked for together; the same figures each client sees."""
    users, money = people
    monkeypatch.setattr(config, "free_credits_per_network", 8)
    monkeypatch.setattr(config, "free_users", "partner")
    for name in ("new", "buyer", "spender", "neighbour", "unconfirmed", "partner", "never_charged"):
        users.create(name, "long-enough-pw", email=f"{name}@example.com",
                     email_verified=False if name == "unconfirmed" else None)
    users.create("colleague", "long-enough-pw", is_admin=True)
    money.grant("buyer", 50, "bought")
    money.set_unlimited("never_charged", True)
    for name in ("spender", "neighbour"):
        money.set_network(name, "net:203.0.113.0")
    for _ in range(4):
        money.spend("spender", "chat")
    shown = {u["username"]: u["credits"] for u in _list(client)["users"]}
    assert shown == {u.username: money.balance(u.username, u.is_admin) for u in users.list()}
    assert shown["buyer"]["paid"] == 50 and shown["spender"]["free_left"] == 1
    assert shown["neighbour"]["free_left"] == 4 and shown["neighbour"]["network_limited"]
    assert shown["unconfirmed"]["free_left"] == 0 and shown["unconfirmed"]["needs_verification"]
    assert [n for n in sorted(shown) if shown[n]["unlimited"]] == ["colleague", "never_charged", "partner"]


def test_what_clients_store_is_known_without_asking_the_storage(engines, tmp_path, monkeypatch):
    """Two listings of the bucket for each client made the page slower with
    every client, and an upload or the account page failed with the bucket."""
    import numpy as np
    import pandas as pd
    from app.rag import vector_store
    from app.rag.shared_store import SharedRagStore
    from app.services import blobs, dataset_store
    from app.services.dataset_store import SharedDatasetStore
    from test_shared_storage import _passage
    disk = blobs.LocalBlobStore(str(tmp_path / "disk"))
    data = SharedDatasetStore(engines[0], blobs.Prefixed(disk, "datasets"))
    kbs = SharedRagStore(engines[0], blobs.Prefixed(disk, "rag"))
    monkeypatch.setattr(dataset_store, "store", data)
    monkeypatch.setattr(vector_store, "rag_store", kbs)
    df = pd.DataFrame({"a": np.arange(40_000), "b": np.random.default_rng(1).normal(size=40_000)})
    one, two = (data.create("acme", df, name, 1.0).dataset_id for name in ("a.csv", "b.csv"))
    data.create("globex", df, "c.csv", 1.0)
    data.update_active("acme", one, df.head(100))
    data.cache_set("acme", two, "eda", {"x": list(range(5000))})
    kb = kbs.create("acme", "Notes")
    kb.add_chunks(_passage("claims over 400 rupees", "n.txt"), "n.txt", "document")
    data.delete("globex", data.list_meta("globex")[0].dataset_id)

    held = sum(b.size for b in disk.list("") if "/acme/" in b.key and "cache_" not in b.key)
    assert data.bytes_stored("acme") + kbs.bytes_stored("acme") == held > 1_000_000
    monkeypatch.setattr(disk, "list", lambda *a: pytest.fail("the storage was listed"))
    use = limits.usage_of(["acme", "globex", "nobody"])
    assert use["acme"] == limits.owner_usage("acme")
    assert use["acme"]["used_mb"] == round(held / 2**20, 1) and use["acme"]["datasets"] == 2
    assert use["globex"]["used_mb"] == use["nobody"]["used_mb"] == 0 == use["globex"]["datasets"]
    limits.check_storage("acme", 1000)
