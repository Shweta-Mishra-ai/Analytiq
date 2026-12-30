"""
python -m app.migrate: moving a single server's data to a database several
servers share, and putting backups back (app/migrate.py).

The old server's folder is made by the code a single server runs, and what
arrives is read with the code several servers run.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import shutil

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from app import migrate
from app.config import config
from app.services import blobs, db

PASSWORD = "plenty-long-pw-9"


def _sales(n=60):
    rng = np.random.default_rng(4)
    return pd.DataFrame({"region": rng.choice(["North", "South"], n),
                         "when": pd.date_range("2026-01-01", periods=n),
                         "amount": rng.normal(500, 80, n).round(2)})


class Old:
    """A single server's DATA_DIR and what was put into it."""

    def __init__(self, root):
        from app.rag.vector_store import RagStore
        from app.services.billing import OrderBook, UpiQueue
        from app.services.credits import CreditStore
        from app.services.dataset_store import DatasetStore
        from app.services.invoices import InvoiceBook
        from app.services.user_store import UserStore
        self.root = root
        money = str(root / "billing")
        self.users = UserStore(str(root / "users.pkl"))
        self.credits, self.orders = CreditStore(money), OrderBook(money)
        self.upi, self.invoices = UpiQueue(money), InvoiceBook(money)
        self.datasets = DatasetStore(str(root / "datasets"))
        self.rag = RagStore(str(root / "rag"))

    def buy(self, user, order, pay, credits=50, amount=19900):
        self.orders.add(order, user=user, pack="starter", credits=credits, provider="razorpay",
                        amount=amount, currency="INR")
        self.credits.grant(user, credits, "starter pack", pay)
        self.orders.mark(order, "paid", provider_ref=pay)
        return self.invoices.issue(user=user, email=f"{user}@example.com",
                                   description="50 credits", credits=credits, amount=amount,
                                   currency="INR", provider="razorpay", ref=order)[0]

    def report_upi(self, user, utr, status="pending"):
        item = self.upi._new_item(user, {"id": "pro", "credits": 150, "inr": 49900}, utr)
        item["status"] = status
        self.upi._items.append(item)
        self.upi._save()
        return item

    def fingerprint(self):
        out = {}
        for folder, _dirs, names in os.walk(self.root):
            for name in names:
                path = os.path.join(folder, name)
                with open(path, "rb") as f:
                    out[os.path.relpath(path, self.root)] = hashlib.sha256(f.read()).hexdigest()
        return out


@pytest.fixture()
def old(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "free_daily_credits", 0)
    monkeypatch.setattr(config, "credit_costs", {})
    monkeypatch.setattr(config, "free_users", "")
    o = Old(tmp_path / "old")
    o.users.create("asha", PASSWORD, email="Asha.K@gmail.com", email_verified=True,
                   terms_accepted_at=1700000000.0)
    o.users.create("ravi", PASSWORD)           # made by an admin: no address
    o.users.create("meera", PASSWORD)          # nor has this one
    o.key = o.users.new_connector_key("asha")
    o.invoice = o.buy("asha", "razorpay:order_1", "razorpay:pay_1")
    o.credits.spend("asha", "pdf_report")
    o.credits.set_unlimited("ravi", True)
    o.credits.set_network("meera", "203.0.113.0/24")
    o.upi_item = o.report_upi("ravi", "412356789012")
    o.ds = o.datasets.create("asha", _sales(), "sales.csv", 0.1).dataset_id
    o.datasets.update_active("asha", o.ds, _sales().head(40))
    o.datasets.set_column_roles("asha", o.ds, {"region": {"role": "category", "direction": 0}})
    o.ds2 = o.datasets.create("ravi", _sales(20), "other.csv", 0.1).dataset_id
    kb = o.rag.create("asha", "Policies")
    kb.add_chunks([{"text": "Refunds are paid within 14 days of the return.", "source": "p.txt",
                    "locator": "p. 1", "kind": "text"}], "p.txt", "text")
    o.kb = kb.kb_id
    o.secret = os.urandom(32)
    (o.root / ".secret_key").write_bytes(o.secret)
    return o


def _run(*args):
    """The command, as (exit code, what it printed)."""
    said = []
    code = migrate.main([str(a) for a in args], said.append)
    return code, "\n".join(said)


def _rows(eng, table):
    with db.transaction(eng) as c:
        return c.execute(select(func.count()).select_from(table)).scalar_one()


class Now:
    """What the servers on the shared database see."""

    def __init__(self, eng):
        from app.rag.shared_store import SharedRagStore
        from app.services.billing import SqlOrderBook, SqlUpiQueue
        from app.services.credits import SqlCreditStore
        from app.services.dataset_store import SharedDatasetStore
        from app.services.invoices import SqlInvoiceBook
        from app.services.user_store import SqlUserStore
        self.users, self.credits = SqlUserStore(eng), SqlCreditStore(eng)
        self.orders, self.upi = SqlOrderBook(eng), SqlUpiQueue(eng)
        self.invoices, self.datasets = SqlInvoiceBook(eng), SharedDatasetStore(eng)
        self.rag = SharedRagStore(eng)


def _check_all_there(old, eng):
    now = Now(eng)
    # Accounts: same password, connector key, address and terms.
    assert now.users.verify("asha", PASSWORD) and now.users.verify("ravi", PASSWORD)
    assert now.users.user_for_connector_key(old.key).username == "asha"
    assert now.users.find_by_email("ashak@gmail.com").username == "asha"
    assert now.users.get_full("asha").terms_accepted_at == 1700000000.0
    assert now.users.get("asha").created_at == old.users.get("asha").created_at
    # Money: the balance and its story, and a payment message that is
    # repeated after the move adds nothing.
    assert now.credits.balance("asha")["paid"] == 48
    assert now.credits.history("asha") == old.credits.history("asha")
    assert now.credits.is_unlimited("ravi") and not now.credits.is_unlimited("asha")
    assert now.credits._peek("meera")["net"] == "203.0.113.0/24"
    assert now.credits.grant("asha", 50, "again", "razorpay:pay_1") is False
    assert now.orders.get("razorpay:order_1") == old.orders.get("razorpay:order_1")
    assert now.upi.pending() == [old.upi_item]
    assert now.invoices.all() == old.invoices.all()
    # Data: the upload, the cleaned copy, the confirmed roles, the documents.
    pd.testing.assert_frame_equal(now.datasets.get_df("asha", old.ds), _sales().head(40),
                                  check_freq=False)
    pd.testing.assert_frame_equal(now.datasets.get_raw_df("asha", old.ds), _sales(),
                                  check_freq=False)
    meta = now.datasets.get_meta("asha", old.ds)
    assert (meta.filename, meta.rows, meta.column_roles["region"]["role"]) == \
        ("sales.csv", 40, "category")
    assert now.datasets.get_meta("ravi", old.ds2).rows == 20
    hits = now.rag.get("asha", old.kb).search("when are refunds paid?")
    assert "14 days" in hits[0]["text"]
    return now


# ── moving ────────────────────────────────────────────────

def test_everything_a_single_server_has_arrives(old, shared_mode):
    before = old.fingerprint()
    code, said = _run("--from", old.root)
    assert code == 0, said
    assert "3 accounts" in said and "2 datasets" in said and "1 knowledge base." in said
    now = _check_all_there(old, shared_mode)
    # The next invoice follows the last one, and sign-ins stay valid.
    n = now.invoices.issue(user="ravi", email="", description="x", credits=1, amount=100,
                           currency="INR", provider="upi", ref="upi:1")[0]["number"]
    assert int(n[-5:]) == int(old.invoice["number"][-5:]) + 1
    assert db.setting("token_secret", lambda: b"", shared_mode) == old.secret
    assert old.fingerprint() == before, "the old server's folder was changed"


def test_moving_twice_is_refused_and_when_forced_copies_nothing_twice(old, shared_mode):
    assert _run("--from", old.root)[0] == 0
    code, said = _run("--from", old.root)
    assert code == 2 and "bring back what clients have deleted" in said
    counts = {t.name: _rows(shared_mode, t) for t in db.metadata.sorted_tables}
    code, said = _run("--from", old.root, "--again")
    assert code == 0 and said.startswith("Copied: nothing.")
    assert "In the database already: 3 accounts" in said
    assert {t.name: _rows(shared_mode, t) for t in db.metadata.sorted_tables
            if t.name != "named_locks"} == {k: v for k, v in counts.items() if k != "named_locks"}
    _check_all_there(old, shared_mode)


def test_credits_of_work_the_old_server_died_at_are_given_back(old, shared_mode, monkeypatch):
    from app.services import credits
    monkeypatch.setattr(config, "credit_costs", {"pdf_report": 7})
    old.credits.spend("asha", "pdf_report", hold=True)
    assert _run("--from", str(old.root))[0] == 0
    assert _run("--from", str(old.root), "--again")[0] == 0
    now = credits.SqlCreditStore(shared_mode)
    before = now.balance("asha")["paid"]
    at = credits.time.time() + credits.HELD_SEC + 1
    monkeypatch.setattr(credits.time, "time", lambda: at)
    assert now.give_back_lost() == 1
    assert now.balance("asha")["paid"] == before + 7


def test_a_dry_run_says_the_same_and_stores_nothing(old, shared_mode, tmp_path):
    code, planned = _run("--from", old.root, "--dry-run")
    assert code == 0 and planned.startswith("Would be copied: 3 accounts")
    for t in (db.users, db.credit_accounts, db.credit_refs, db.credit_ledger, db.orders,
              db.upi_requests, db.invoices, db.invoice_counters, db.datasets, db.knowledge_bases):
        assert _rows(shared_mode, t) == 0, t.name
    assert not (tmp_path / "disk" / "shared").exists()
    assert _run("--from", old.root)[1] == planned.replace("Would be copied", "Copied")


@pytest.mark.parametrize("stops_at", ["credits", "files"])
def test_a_move_cut_short_is_finished_by_the_next_run(old, shared_mode, monkeypatch, stops_at):
    from app.services.dataset_store import SharedDatasetStore
    real_put, real_refs = SharedDatasetStore.put, migrate._Copy._copy_refs
    done = []

    def put(self, owner, *a):
        if stops_at == "files" and done:
            raise db.Unavailable("the network is down")
        done.append(owner)
        return real_put(self, owner, *a)

    def refs(self, *a):
        if stops_at == "credits":
            raise db.Unavailable("the network is down")
        return real_refs(self, *a)
    monkeypatch.setattr(SharedDatasetStore, "put", put)
    monkeypatch.setattr(migrate._Copy, "_copy_refs", refs)
    code, said = _run("--from", old.root)
    assert code == 2 and "Stopped part way: the network is down" in said
    monkeypatch.setattr(SharedDatasetStore, "put", real_put)
    monkeypatch.setattr(migrate._Copy, "_copy_refs", real_refs)
    code, said = _run("--from", old.root)
    assert code == 0, said
    _check_all_there(old, shared_mode)


def test_a_damaged_file_is_reported_and_the_rest_arrives(old, shared_mode):
    ds3 = old.datasets.create("ravi", _sales(9), "third.csv", 0.1).dataset_id
    cut = old.root / "datasets" / "asha" / old.ds / "active.pkl"
    cut.write_bytes(cut.read_bytes()[:200])                     # the upload is whole
    for name in ("raw.pkl", "active.pkl"):
        (old.root / "datasets" / "ravi" / ds3 / name).write_bytes(b"\x80garbage")
    (old.root / "rag" / "asha" / f"{old.kb}.pkl").write_bytes(b"")
    code, said = _run("--from", old.root)
    assert code == 1 and "3 things need your attention" in said
    assert f"Dataset {old.ds} of 'asha': the working copy cannot be read" in said
    assert f"Dataset {ds3} of 'ravi': not copied. Neither the uploaded file" in said
    assert f"Knowledge base {old.kb} of 'asha': not copied" in said
    now = Now(shared_mode)
    assert now.datasets.get_meta("asha", old.ds) and len(now.datasets.get_df("asha", old.ds)) == 60
    assert now.datasets.get_meta("ravi", ds3) is None
    assert now.datasets.get_meta("ravi", old.ds2)
    assert now.credits.balance("asha")["paid"] == 48
    # It may be run again without being told so: it was not finished.
    assert _run("--from", old.root)[0] == 1


def test_accounts_that_cannot_be_read_stop_the_move(old, shared_mode):
    (old.root / "users.pkl").write_bytes(b"not accounts")
    code, said = _run("--from", old.root)
    assert code == 2 and said.startswith("Nothing was changed. The accounts in")
    assert _rows(shared_mode, db.users) == _rows(shared_mode, db.datasets) == 0


def test_orders_wait_for_the_invoices_they_need(old, shared_mode):
    """Orders without their invoices would get second ones, from number 1."""
    (old.root / "billing" / "invoices.json").write_text('{"invoices": [')
    code, said = _run("--from", old.root)
    assert code == 1
    assert "Invoices: not copied. Billing/invoices.json cannot be read" in said
    assert "Payment orders, UPI payments: not copied, because they need the invoices." in said
    assert _rows(shared_mode, db.orders) == 0 and _rows(shared_mode, db.upi_requests) == 0
    assert _rows(shared_mode, db.datasets) == 2


def test_two_clients_of_one_name_are_never_mixed(old, shared_mode):
    """Another "asha" is on the new servers. Neither may see the other's."""
    now = Now(shared_mode)
    now.users.create("asha", "another-person-1")
    code, said = _run("--from", old.root)
    assert code == 1 and "another account called 'asha'" in said and said.count("'asha'") == 2
    assert now.users.verify("asha", "another-person-1") and not now.users.verify("asha", PASSWORD)
    assert now.datasets.list_meta("asha") == [] and now.rag.list("asha") == []
    assert now.invoices.for_user("asha") == [] and now.credits.history("asha") == []
    assert now.credits.balance("asha")["paid"] == 0 and now.orders.get("razorpay:order_1") is None
    assert now.users.verify("ravi", PASSWORD) and now.datasets.get_meta("ravi", old.ds2)


def test_records_of_a_deleted_account_do_not_go_to_a_new_one_of_its_name(old, shared_mode):
    old.users.delete("asha")
    now = Now(shared_mode)
    now.users.create("asha", "another-person-1")
    code, said = _run("--from", old.root)
    assert code == 1 and "payment records of a deleted account 'asha'" in said
    assert now.invoices.for_user("asha") == [] and now.datasets.list_meta("asha") == []
    # Her files stayed behind without an account: left where they are.
    assert "datasets/asha: not copied. There is no account 'asha'" in said


def test_a_client_who_was_on_a_new_server_first_keeps_both_balances(old, shared_mode):
    now = Now(shared_mode)
    now.credits.grant("asha", 7, "a gift")
    assert _run("--from", old.root)[0] == 0
    assert now.credits.balance("asha")["paid"] == 7 + 48
    assert _run("--from", old.root, "--again")[0] == 0
    assert now.credits.balance("asha")["paid"] == 7 + 48
    assert now.credits.history("asha")[0]["note"] == "a gift", "the newest entry is not first"


def test_a_upi_reference_reported_twice_in_two_scripts_is_pointed_out(old, shared_mode):
    """Earlier releases took ४१२३… and 4123… for two payments."""
    old.report_upi("asha", "४१२३५६७८९०१२")
    old.report_upi("meera", "412356789012", status="rejected")
    code, said = _run("--from", old.root)
    assert code == 1 and "ending 9012 was reported by 'asha'" in said
    assert "credited twice" in said
    assert _rows(shared_mode, db.upi_requests) == 2


def test_two_old_accounts_with_one_mailbox(old, shared_mode):
    now = Now(shared_mode)
    now.users.create("newcomer", PASSWORD, email="a.shak+x@googlemail.com", email_verified=True)
    code, said = _run("--from", old.root)
    assert code == 1 and "Account 'asha': not copied. The account 'newcomer' has the same" in said
    assert now.users.get("ravi") and now.users.get("asha") is None


def test_what_does_not_fit_on_the_disk_is_refused_before_it_is_copied(old, shared_mode,
                                                                     monkeypatch):
    monkeypatch.setattr(config, "min_free_disk_mb", 10**9)
    code, said = _run("--from", old.root)
    assert code == 2 and "MIN_FREE_DISK_MB" in said
    assert _rows(shared_mode, db.datasets) == 0


def test_the_command_explains_what_is_missing(old, tmp_path, shared_mode, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _run("--from", empty) == (2, "Nothing was changed. {} does not hold a server's data "
                                        "(DATA_DIR of the old server).".format(empty))
    blobs.mark_storage("another-installation")
    code, said = _run("--from", old.root)
    assert code == 2 and "used with another database" in said
    assert _run("--from", old.root, "--take-over-storage")[0] == 0
    assert blobs.storage_state() == "ours"
    monkeypatch.setattr(config, "database_url", "")
    assert "DATABASE_URL is not set" in _run("--from", old.root)[1]


# ── restoring ─────────────────────────────────────────────

def _backup(path, files=True):
    from app.services import backups
    with open(path, "wb") as f:
        backups.write_archive(f, files)
    return path


@pytest.fixture()
def single_backup(old, tmp_path, monkeypatch):
    """A backup a single server made of itself."""
    from app.services import dataset_store
    monkeypatch.setattr(config, "database_url", "")
    monkeypatch.setattr(config, "data_dir", str(old.root))
    monkeypatch.setattr(dataset_store, "store", old.datasets)
    return _backup(tmp_path / "single.tar.gz")


def test_a_single_servers_backup_is_restored(old, single_backup, new_database, as_server,
                                             tmp_path, monkeypatch):
    from app.services.dataset_store import SharedDatasetStore
    eng = as_server(new_database(), tmp_path / "disk")
    assert _run("--restore", single_backup, "--dry-run")[1].startswith("Would be restored: 3 acc")
    assert _rows(eng, db.users) == 0
    # Cut short the first time: the same command finishes it.
    with monkeypatch.context() as m:
        def down(*a):
            raise db.Unavailable("the network is down")
        m.setattr(SharedDatasetStore, "put", down)
        assert _run("--restore", single_backup)[0] == 2
    assert _rows(eng, db.users) == 3
    code, said = _run("--restore", single_backup)
    assert code == 0, said
    _check_all_there(old, eng)
    code, said = _run("--restore", single_backup)
    assert code == 2 and "already holds accounts" in said


@pytest.fixture()
def running(old, new_database, as_server, tmp_path):
    """Servers on a shared database, with the data of `old`."""
    eng = as_server(new_database(), tmp_path / "disk")
    assert _run("--from", old.root)[0] == 0
    return eng


def test_a_backup_of_several_servers_is_restored(old, running, new_database, as_server, tmp_path):
    first = blobs.installation_id()
    path = _backup(tmp_path / "shared.tar.gz")
    code, said = _run("--restore", path)
    assert code == 2 and "already holds accounts" in said
    eng = as_server(new_database(), tmp_path / "disk2")
    code, said = _run("--restore", path)
    assert code == 0, said
    assert "3 accounts" in said and "2 datasets" in said
    _check_all_there(old, eng)
    # An installation of its own: neither cleans up after the other.
    assert blobs.installation_id() not in ("", first) and blobs.storage_state() == "ours"
    # What was moved once is not moved again.
    assert "bring back" in _run("--from", old.root)[1]


def test_records_alone_are_put_back_beside_storage_that_went_on(old, running, new_database,
                                                                as_server, tmp_path):
    """The database is lost; the clients' files are not (they are in S3, say).
    Since the last backup one dataset was cleaned, one deleted and one
    uploaded, and a document was added."""
    now = Now(running)
    path = _backup(tmp_path / "records.tar.gz", files=False)
    now.datasets.update_active("asha", old.ds, _sales().head(25))
    now.datasets.delete("ravi", old.ds2)
    late = now.datasets.create("ravi", _sales(5), "late.csv", 0.1).dataset_id
    now.rag.get("asha", old.kb).add_chunks(
        [{"text": "Leave is 24 days a year.", "source": "l.txt", "locator": "p. 1",
          "kind": "text"}], "l.txt", "text")

    eng = as_server(new_database(), tmp_path / "disk")
    code, said = _run("--restore", path)
    assert code == 2 and "used with another database" in said
    code, said = _run("--restore", path, "--take-over-storage")
    assert code == 1, said
    assert f"Dataset {old.ds2} of 'ravi': its files are not in the storage" in said
    assert "files of 1 dataset or knowledge base that the database has no record of" in said
    now = Now(eng)
    assert len(now.datasets.get_df("asha", old.ds)) == 25, "the latest cleaning was lost"
    assert now.datasets.get_meta("asha", old.ds).rows == 25
    assert len(now.datasets.get_raw_df("asha", old.ds)) == 60
    kb = now.rag.get("asha", old.kb)
    assert "24 days" in kb.search("how many days of leave?")[0]["text"]
    assert now.rag.list("asha")[0]["files"] == 2
    assert now.datasets.get_meta("ravi", late) is None
    # The next change replaces files as always, and never the upload.
    now.datasets.update_active("asha", old.ds, _sales().head(3))
    assert len(now.datasets.reset_active("asha", old.ds)) == 60


def test_only_the_upload_is_left_in_storage(old, running, new_database, as_server, tmp_path):
    path = _backup(tmp_path / "records.tar.gz", files=False)
    for b in blobs.folder("datasets").list(f"asha/{old.ds}/active-"):
        blobs.folder("datasets").delete(b.key)
    eng = as_server(new_database(), tmp_path / "disk")
    code, said = _run("--restore", path, "--take-over-storage")
    assert code == 0, said
    now = Now(eng)
    assert len(now.datasets.get_df("asha", old.ds)) == 60
    now.datasets.update_active("asha", old.ds, _sales().head(3))
    assert len(now.datasets.get_raw_df("asha", old.ds)) == 60, "a change deleted the upload"


def test_a_restore_cut_short_after_the_records_is_finished(old, running, new_database, as_server,
                                                           tmp_path, monkeypatch):
    path = _backup(tmp_path / "shared.tar.gz")
    eng = as_server(new_database(), tmp_path / "disk2")
    with monkeypatch.context() as m:
        def down(*a):
            raise db.Unavailable("the network is down")
        m.setattr(migrate, "_find_files", down)
        assert _run("--restore", path)[0] == 2
    assert _rows(eng, db.users) == 3
    code, said = _run("--restore", path)
    assert code == 0, said
    _check_all_there(old, eng)
    assert _run("--restore", path)[0] == 2


@pytest.mark.parametrize("damage", ["cut short", "one byte", "no backup", "no database in it"])
def test_a_damaged_backup_changes_nothing(old, running, new_database, as_server, tmp_path, damage):
    path = _backup(tmp_path / "shared.tar.gz")
    data = path.read_bytes()
    if damage == "cut short":
        path.write_bytes(data[:len(data) * 2 // 3])
    elif damage == "one byte":
        i = len(data) // 2
        path.write_bytes(data[:i] + bytes([data[i] ^ 0xFF]) + data[i + 1:])
    elif damage == "no backup":
        path.write_bytes(b"PK\x03\x04 something else")
    else:
        import tarfile
        with tarfile.open(path, "w:gz") as tar:
            tar.add(old.root / ".secret_key", "photos/holiday.jpg")
    eng = as_server(new_database(), tmp_path / "disk2")
    code, said = _run("--restore", path)
    assert code == 2 and said.startswith("Nothing was changed."), said
    assert _rows(eng, db.users) == 0 and not (tmp_path / "disk2" / "shared").exists()


def test_a_backup_cannot_write_outside_its_folder(new_database, as_server, tmp_path):
    import io
    import tarfile
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as tar:
        for name in ("data/users.pkl", "data/../../escaped.txt"):
            body = pickle.dumps({})
            ti = tarfile.TarInfo(name)
            ti.size = len(body)
            tar.addfile(ti, io.BytesIO(body))
    as_server(new_database(), tmp_path / "disk")
    code, said = _run("--restore", evil)
    assert code == 2, said
    assert not list(tmp_path.rglob("escaped.txt"))


# ── storage that was lost, replaced or put back by itself ─

def test_a_move_into_storage_the_servers_do_not_use_is_refused(old, shared_mode, tmp_path):
    assert blobs.storage_state() == "ours"                       # the servers have started
    blobs.set_store(blobs.LocalBlobStore(str(tmp_path / "somewhere-else")))
    code, said = _run("--from", old.root)
    assert code == 2 and "have kept their files somewhere else so far" in said
    assert _rows(shared_mode, db.users) == 0


def test_storage_put_back_from_an_older_copy_is_used_again(old, running, tmp_path):
    """The bucket or disk was restored to yesterday's state; the database
    was not touched. Records name files made since."""
    now = Now(running)
    yesterday = tmp_path / "yesterday"
    shutil.copytree(tmp_path / "disk", yesterday)
    now.datasets.update_active("asha", old.ds, _sales().head(25))
    late = now.datasets.create("ravi", _sales(5), "late.csv", 0.1).dataset_id
    now.rag.get("asha", old.kb).add_chunks(
        [{"text": "Leave is 24 days.", "source": "l.txt", "locator": "p. 1", "kind": "text"}],
        "l.txt", "text")
    blobs.set_store(blobs.LocalBlobStore(str(yesterday)))

    code, said = _run("--check-storage")
    assert code == 1 and said.startswith("Checked: 3 datasets, 1 knowledge base.")
    assert f"Dataset {late} of 'ravi': its files are not in the storage" in said
    assert said.count("Dataset ") == 1
    now = Now(running)
    assert len(now.datasets.get_df("asha", old.ds)) == 40       # as it was yesterday
    assert now.rag.get("asha", old.kb).search("when are refunds paid?")
    assert _run("--check-storage")[1].count("Dataset ") == 1


def test_going_on_after_all_files_were_lost(old, running, tmp_path):
    from app.services import status
    blobs.set_store(blobs.LocalBlobStore(str(tmp_path / "new-disk")))
    assert "is not the one this database's servers have used" in " ".join(status.problems())
    code, said = _run("--check-storage")
    assert code == 1 and said.count("its files are not in the storage") == 3
    assert not [p for p in status.problems() if "storage" in p]
    now = Now(running)
    assert now.users.verify("asha", PASSWORD) and now.credits.balance("asha")["paid"] == 48
