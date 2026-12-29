"""
What the service cannot do without has to outlive the container.

With a bucket configured, reports and datasets went to it. The accounts,
what each one pays for, the key that signs sessions, the schedules, the
knowledge bases and the usage count stayed on the container's own disk.
A deploy on a platform without a volume kept the reports and lost every
customer, and offered the next visitor the administrator's account.

Each test writes from one container and reads from another: an empty disk
and the same bucket.
"""
import json
import os

import numpy as np
import pytest

from app.config import config
from app.services import kept, tokens
from app.services.blobstore import LocalBlobStore, StoreUnavailable


class Bucket(LocalBlobStore):
    """The bucket, which can be out of reach."""
    down = False
    durable = True

    def _ask(self):
        if self.down:
            raise StoreUnavailable("the bucket did not answer")

    def put(self, key, data):
        self._ask()
        super().put(key, data)

    def read(self, key):
        self._ask()
        return super().read(key)

    def version(self, key):
        self._ask()
        return super().version(key)

    def delete(self, key):
        self._ask()
        super().delete(key)

    def listing(self, prefix):
        self._ask()
        return super().listing(prefix)

    def delete_prefix(self, prefix):
        self._ask()
        return super().delete_prefix(prefix)


@pytest.fixture()
def bucket(tmp_path, monkeypatch):
    made = Bucket(str(tmp_path / "bucket"))
    monkeypatch.setattr(kept, "_bucket", made)
    monkeypatch.setattr(kept, "_made", True)
    monkeypatch.setattr(kept, "_waiting", {})
    monkeypatch.setattr(kept, "SETTLE_SECONDS", 0)
    return made


@pytest.fixture()
def container(tmp_path, monkeypatch, bucket):
    """Start one: a disk nobody has written to."""
    def start(name):
        disk = tmp_path / name
        disk.mkdir(exist_ok=True)
        monkeypatch.setattr(config, "data_dir", str(disk))
        return str(disk)
    start("first")
    return start


def _accounts():
    from app.services.user_store import UserStore
    return UserStore()


# ── accounts ─────────────────────────────────────────────

def test_customers_and_what_they_pay_for_come_back(container):
    users = _accounts()
    users.create("amy", "correct-horse", email="amy@example.com")
    users.record_subscription("amy", "sub_1", plan="solo", state="live",
                              customer_id="cus_1", said_at=1.0)
    container("second")
    after = _accounts()
    assert not after.is_empty()
    assert after.verify("amy", "correct-horse").plan == "solo"
    assert after.by_customer_id("cus_1").username == "amy"


def test_an_unreachable_bucket_is_not_a_service_without_customers(
        container, bucket):
    _accounts().create("amy", "correct-horse")
    container("second")
    bucket.down = True
    with pytest.raises(StoreUnavailable):
        _accounts()


def test_a_payment_that_was_not_kept_is_not_believed(container, bucket):
    users = _accounts()
    users.create("amy", "correct-horse")
    bucket.down = True
    with pytest.raises(StoreUnavailable):
        users.grant_plan("amy", "solo")
    assert users.get("amy").plan != "solo"
    assert "solo" not in open(users.path).read()


def test_the_old_container_s_last_changes_are_not_written_over(container):
    """Both answer for a while during a deploy."""
    old = _accounts()
    old.create("amy", "correct-horse")
    container("second")
    new = _accounts()
    container("first")
    old.create("bob", "correct-horse")
    old.grant_plan("amy", "practice")
    container("second")
    new.create("cat", "correct-horse")
    assert {u.username for u in new.list()} == {"amy", "bob", "cat"}
    assert new.get("amy").plan == "practice"


def test_someone_who_signed_up_on_the_old_container_can_sign_in(
        container, monkeypatch):
    old = _accounts()
    container("second")
    new = _accounts()
    container("first")
    old.create("bob", "correct-horse")
    container("second")
    new._looked -= 3
    assert new.verify("bob", "correct-horse") is not None


def test_a_bucket_added_later_takes_over_what_the_disk_has(
        container, bucket, monkeypatch):
    monkeypatch.setattr(kept, "_bucket", None)
    _accounts().create("amy", "correct-horse")
    monkeypatch.setattr(kept, "_bucket", bucket)
    assert _accounts().exists("amy")
    container("second")
    assert _accounts().exists("amy")


def test_a_bucket_switched_back_on_does_not_undo_the_time_without_it(
        container, bucket, monkeypatch):
    users = _accounts()
    users.create("amy", "correct-horse")
    monkeypatch.setattr(kept, "_bucket", None)
    users.create("bob", "correct-horse")
    later = os.path.getmtime(users.path) + 5
    os.utime(users.path, (later, later))
    monkeypatch.setattr(kept, "_bucket", bucket)
    assert _accounts().exists("bob")
    container("second")
    assert _accounts().exists("bob")


def test_the_account_file_is_for_this_process_only(container):
    users = _accounts()
    users.create("amy", "correct-horse")
    container("second")
    after = _accounts()
    assert os.stat(after.path).st_mode & 0o077 == 0


# ── sessions ─────────────────────────────────────────────

def test_nobody_is_signed_out_by_a_deploy(container, monkeypatch):
    monkeypatch.setattr(config, "app_secret", "")
    monkeypatch.setattr(tokens, "_secret_cache", None)
    token = tokens.issue_token("amy")
    container("second")
    monkeypatch.setattr(tokens, "_secret_cache", None)
    assert tokens.read_token(token).username == "amy"


# ── schedules, usage, jobs ───────────────────────────────

def _schedule(owner="amy", sid="s1"):
    from app.services.schedules import Schedule
    return Schedule(schedule_id=sid, owner=owner, dataset_id="d1",
                    kind="health-report", cadence="weekly")


def test_schedules_go_on_after_a_deploy(container):
    from app.services.schedules import ScheduleStore
    ScheduleStore().save(_schedule())
    container("second")
    after = ScheduleStore()
    assert [s.schedule_id for s in after.everyone()] == ["s1"]
    assert after.delete("amy", "s1")
    container("third")
    assert ScheduleStore().everyone() == []


def test_a_schedule_that_could_not_be_removed_is_not_called_removed(
        container, bucket):
    from app.services.schedules import ScheduleStore
    store = ScheduleStore()
    store.save(_schedule())
    bucket.down = True
    with pytest.raises(StoreUnavailable):
        store.delete("amy", "s1")
    assert store.get("amy", "s1") is not None


def test_the_month_s_usage_is_not_given_back(container):
    from app.services.usage import UsageStore
    UsageStore().record("amy", "reports", 3)
    assert kept.flush()
    container("second")
    assert UsageStore().used("amy", "reports") == 3


def test_what_could_not_be_sent_waits(container, bucket):
    path = os.path.join(config.data_dir, "usage.json")
    bucket.down = True
    kept._waiting[path] = b"{}"
    assert not kept.flush()
    bucket.down = False
    assert kept.flush()
    assert bucket.read("usage.json") == b"{}"


def test_a_removed_file_is_not_brought_back_by_what_was_waiting(
        container, bucket):
    path = os.path.join(config.data_dir, "jobs", "amy", "j.json")
    kept._waiting[path] = b"{}"
    kept.remove(path)
    kept.flush()
    assert bucket.read("jobs/amy/j.json") is None


# ── knowledge bases ──────────────────────────────────────

def test_a_knowledge_base_comes_back_with_its_vectors(container):
    from app.rag.vector_store import RagStore
    kb = RagStore().create("amy", "Contracts")
    kb.chunks = [{"id": "1", "text": "net 30", "source": "a.pdf"}]
    kb.vectors = np.ones((1, 4), dtype=np.float32)
    kb.save()
    container("second")
    after = RagStore()
    assert after.holds_anything_for("amy")
    assert [k["name"] for k in after.list("amy")] == ["Contracts"]
    assert after.get("amy", kb.kb_id).vectors.shape == (1, 4)
    assert after.get("bob", kb.kb_id) is None

    after.delete_all("amy")
    container("third")
    assert not RagStore().holds_anything_for("amy")


# ── knowing the difference ───────────────────────────────

def test_a_report_that_cannot_be_checked_is_not_swept_away(tmp_path,
                                                           monkeypatch):
    from app.services.artifacts import ArtifactStore
    blobs = Bucket(str(tmp_path / "b"))
    store = ArtifactStore(blobs=blobs)
    art = store.put("amy", "ds1", "report", "pdf", b"x", "r.pdf")
    store._known.clear()
    monkeypatch.setattr(store, "_recent", lambda *a: False)
    monkeypatch.setattr(blobs, "read", lambda key: (_ for _ in ()).throw(
        StoreUnavailable("no")))
    assert store.sweep() == 0
    assert store.get("amy", art.artifact_id) is not None


def test_a_name_is_not_free_because_nobody_could_look(tmp_path):
    from app.services.artifacts import ArtifactStore
    from app.services.dataset_store import DatasetStore
    blobs = Bucket(str(tmp_path / "b"))
    blobs.down = True
    with pytest.raises(StoreUnavailable):
        ArtifactStore(blobs=blobs).holds_anything_for("amy")
    with pytest.raises(StoreUnavailable):
        DatasetStore(base_dir=str(tmp_path / "d"),
                     blobs=blobs).holds_anything_for("amy")


def test_a_dataset_still_in_the_bucket_is_not_called_deleted(tmp_path):
    import pandas as pd
    from app.services.dataset_store import DatasetStore
    blobs = Bucket(str(tmp_path / "b"))
    store = DatasetStore(base_dir=str(tmp_path / "d"), blobs=blobs)
    meta = store.create("amy", pd.DataFrame({"a": [1]}), "a.csv", 0.1)
    blobs.down = True
    with pytest.raises(StoreUnavailable):
        store.delete("amy", meta.dataset_id)


def test_only_what_lives_in_the_data_folder_goes_to_the_bucket(
        container, bucket, tmp_path):
    outside = str(tmp_path / "elsewhere.json")
    kept.write(outside, b"{}")
    assert open(outside, "rb").read() == b"{}"
    assert bucket.listing("") == []


# ── what the operator is told ────────────────────────────

def test_the_storage_page_says_when_accounts_will_be_lost(container,
                                                          monkeypatch):
    import asyncio

    from app.api.admin import storage_status
    said = asyncio.run(storage_status())
    assert said["accounts_durable"] is True

    monkeypatch.setattr(kept, "_bucket", None)
    monkeypatch.setattr(kept, "own_disk", lambda: False)
    said = asyncio.run(storage_status())
    assert said["accounts_durable"] is False
    assert "paying customers included" in said["accounts_detail"]

    monkeypatch.setattr(kept, "own_disk", lambda: True)
    assert asyncio.run(storage_status())["accounts_durable"] is True


def test_storage_that_is_down_is_a_try_again_not_a_crash(monkeypatch):
    from fastapi.testclient import TestClient

    from app.api import customers
    from app.main import app
    monkeypatch.setattr(config, "app_admin_key", "k" * 20)

    def down(*a, **k):
        raise StoreUnavailable("s3://secret-bucket did not answer")
    monkeypatch.setattr(customers.user_store, "list", down)
    answer = TestClient(app).get("/api/admin/users",
                                 headers={
                                     "Authorization": "Bearer " + "k" * 20})
    assert answer.status_code == 503
    assert "secret-bucket" not in answer.text


def test_the_bucket_says_what_it_could_not_delete(monkeypatch):
    import sys
    import types

    class Client:
        def list_objects_v2(self, **k):
            return {"Contents": [{"Key": "p/a"}]}

        def delete_objects(self, **k):
            return {"Errors": [{"Key": "p/a", "Code": "AccessDenied"}]}

        def get_object(self, **k):
            raise RuntimeError("timed out")

    stub = types.ModuleType("boto3")
    stub.client = lambda *a, **k: Client()
    monkeypatch.setitem(sys.modules, "boto3", stub)
    from app.services.blobstore import S3BlobStore
    store = S3BlobStore("b", prefix="p")
    with pytest.raises(StoreUnavailable):
        store.delete_prefix("")
    with pytest.raises(StoreUnavailable):
        store.read("a")
    assert store.get("a") is None


def test_records_written_here_are_still_plain_json(container):
    users = _accounts()
    users.create("amy", "correct-horse")
    assert "amy" in json.load(open(users.path))
