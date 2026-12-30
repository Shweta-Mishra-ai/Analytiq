"""
tests/conftest.py — shared pytest fixtures for the backend test suite.

Forces single-user open dev mode (no admin key / password) so these tests
don't depend on whichever machine or .env they happen to run on — see
multi_tenant_test.py for the auth-enforced path, which manages its own
env vars per-test.

The suite runs as a single server keeps its data, in files. Two settings
widen it:
  TEST_POSTGRES_URL=postgresql://...   the tests of several servers on one
                                       database run on Postgres as well as
                                       on SQLite (CI does this)
  DATABASE_URL=...                     the whole suite runs against a shared
                                       database, one of its own: it is
                                       emptied between tests
"""
from __future__ import annotations

import io
import os
import sys
import uuid

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DATA_DIR", "/tmp/analytiq-pytest-data")
os.environ["APP_ADMIN_KEY"] = ""
os.environ["APP_PASSWORD"] = ""
# The suite sends thousands of requests a minute as one caller; the
# request-rate limit has its own tests (test_production_limits.py).
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"
os.environ["BACKUP_EVERY_HOURS"] = "0"


def _make_hr_df(seed: int = 42, n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "employee_id": range(1, n + 1),
        "department": rng.choice(["Sales", "Engineering", "HR", "Marketing"], n),
        "salary": rng.normal(60000, 15000, n).round(0),
        "age": rng.integers(22, 60, n),
        "tenure_years": rng.integers(0, 20, n),
        "satisfaction": rng.uniform(1, 5, n).round(1),
        "attrition": rng.choice(["Yes", "No"], n, p=[0.2, 0.8]),
        "hire_date": pd.date_range("2015-01-01", periods=n, freq="3D"),
    })


@pytest.fixture()
def hr_df() -> pd.DataFrame:
    """Synthetic HR dataset: good for survival (tenure_years/attrition)
    and A/B testing (department/salary, department/attrition)."""
    return _make_hr_df()


@pytest.fixture()
def hr_csv_bytes() -> bytes:
    return _make_hr_df().to_csv(index=False).encode()


@pytest.fixture()
def transactions_df() -> pd.DataFrame:
    """Synthetic ecommerce transaction log: good for RFM."""
    rng = np.random.default_rng(7)
    n = 800
    n_customers = 120
    return pd.DataFrame({
        "customer_id": rng.integers(1, n_customers + 1, n),
        "order_date": pd.to_datetime("2025-01-01") + pd.to_timedelta(
            rng.integers(0, 365, n), unit="D"),
        "amount": rng.gamma(shape=2.0, scale=40.0, size=n).round(2),
    })


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


@pytest.fixture()
def uploaded_dataset_id(client, hr_csv_bytes):
    """Uploads the synthetic HR dataset and returns its dataset_id."""
    r = client.post(
        "/api/datasets/upload",
        files={"file": ("hr_test.csv", io.BytesIO(hr_csv_bytes), "text/csv")},
    )
    assert r.status_code == 200, r.text
    return r.json()["meta"]["dataset_id"]


@pytest.fixture(autouse=True)
def _fresh_billing_state(tmp_path_factory):
    """Each test starts with empty credit, order, invoice and UPI stores.

    They are saved under DATA_DIR, which outlives a test run: an account
    that used its free credits in one test (or an earlier run the same day)
    had none left in the next, and a test about something else failed with
    "This needs 2 credits"."""
    from app.services import billing, db
    from app.services.credits import credit_store
    from app.services.invoices import invoice_book
    if db.enabled():
        with db.transaction() as c:
            for t in (db.credit_accounts, db.credit_refs, db.credit_ledger, db.credit_networks,
                      db.orders, db.upi_requests, db.invoices, db.invoice_counters,
                      db.throttle_events, db.rate_windows):
                c.execute(t.delete())
        yield
        return
    root = str(tmp_path_factory.mktemp("billing"))
    for store in (credit_store, billing.order_book, billing.upi_queue, invoice_book):
        store.open(root)
    yield
    for store in (credit_store, billing.order_book, billing.upi_queue, invoice_book):
        store.open(root)


class AtOnce:
    """In place of the thread that sends the emails nobody waits for."""

    @staticmethod
    def submit(job):
        job()


@pytest.fixture(autouse=True)
def _nothing_remembered(monkeypatch):
    """What one server remembers for a while (wrong admin keys by address,
    the AI failures it has reported, the questions it did not charge for)
    starts empty in each test."""
    from app.ai import replies
    from app.services import auth, credits, emails
    getattr(auth.admin_throttle, "_failures", {}).clear()
    getattr(credits._without_answer, "_seen", {}).clear()
    replies._reported.clear()
    monkeypatch.setattr(emails, "_later", AtOnce)
    yield


# ── several servers on one database ──────────────────────

_POSTGRES = os.environ.get("TEST_POSTGRES_URL", "").strip()


@pytest.fixture(params=["sqlite", "postgresql"] if _POSTGRES else ["sqlite"])
def new_database(request, tmp_path):
    """new_database(): the address of an empty database, a SQLite file or a
    schema of its own on the Postgres server TEST_POSTGRES_URL names."""
    if request.param == "sqlite":
        yield lambda: f"sqlite:///{tmp_path}/shared-{uuid.uuid4().hex[:6]}.db"
        return
    from sqlalchemy import create_engine, text
    from app.services import db
    admin = create_engine(db.normalize_url(_POSTGRES), isolation_level="AUTOCOMMIT")
    schemas = []

    def make() -> str:
        schemas.append("t_" + uuid.uuid4().hex[:12])
        with admin.connect() as c:
            c.execute(text(f"CREATE SCHEMA {schemas[-1]}"))
        return "{}{}options=-csearch_path%3D{}".format(
            _POSTGRES, "&" if "?" in _POSTGRES else "?", schemas[-1])
    yield make
    with admin.connect() as c:
        for schema in schemas:
            c.execute(text(f"DROP SCHEMA {schema} CASCADE"))
    admin.dispose()


@pytest.fixture()
def shared_url(new_database):
    return new_database()


@pytest.fixture()
def engines(shared_url):
    """Two connection pools on that database, as two servers have."""
    from app.services import db
    pair = [db.make_engine(shared_url) for _ in range(2)]
    db.create_schema(pair[0])
    yield pair
    for eng in pair:
        eng.dispose()


@pytest.fixture()
def as_server(monkeypatch):
    """as_server(url, disk): this process as a server on that database, its
    files under the folder `disk`. Returns the engine. (The stores that
    modules create when they are imported stay as they were; a test that
    needs them shared makes its own.)"""
    from app.config import config
    from app.services import blobs, db
    before = (db._engine, blobs._store)
    made = []

    def become(url: str, disk, eng=None):
        monkeypatch.setattr(config, "database_url", url)
        monkeypatch.setattr(config, "data_dir", str(disk))
        monkeypatch.setattr(config, "s3_bucket", "")
        blobs.set_store(blobs.LocalBlobStore(str(disk)))
        if eng is None:
            eng = db.make_engine(url)
            db.create_schema(eng)
            made.append(eng)
        db.set_engine(eng)
        return eng
    yield become
    for eng in made:
        eng.dispose()
    db.set_engine(before[0])
    blobs.set_store(before[1])


@pytest.fixture()
def shared_mode(engines, shared_url, tmp_path, as_server):
    """This process as one of the servers of `engines`, its files under
    tmp_path/disk."""
    return as_server(shared_url, tmp_path / "disk", engines[0])


@pytest.fixture()
def together():
    """together(job, job, ...): start them at the same moment on threads of
    their own. Returns what each returned, or the exception it raised."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    def run(*jobs):
        ready = threading.Barrier(len(jobs))

        def one(job):
            ready.wait()
            try:
                return job()
            except Exception as e:
                return e
        with ThreadPoolExecutor(len(jobs)) as pool:
            return [f.result() for f in [pool.submit(one, job) for job in jobs]]
    return run
