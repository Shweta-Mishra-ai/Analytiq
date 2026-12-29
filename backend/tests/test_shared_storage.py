"""
Files several servers share (services/blobs.py), and the datasets and
knowledge bases kept in them.

Every test runs with the files in a folder the servers mount and in an S3
bucket (moto's, in memory), and with the records in SQLite and, where
TEST_POSTGRES_URL is set, in Postgres.
"""
from __future__ import annotations

import io
import os
import pickle
import threading
import time

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from sqlalchemy import select, update

from app.config import config
from app.services import blobs, db


def _bucket(monkeypatch, name="clients"):
    import boto3
    for setting, value in (("s3_region", "us-east-1"), ("s3_access_key_id", "test"),
                           ("s3_secret_access_key", "test"), ("s3_endpoint_url", "")):
        monkeypatch.setattr(config, setting, value)
    boto3.client("s3", region_name="us-east-1", aws_access_key_id="test",
                 aws_secret_access_key="test").create_bucket(Bucket=name)
    return blobs.S3BlobStore(name, "analytiq/")


@pytest.fixture(params=["folder", "s3"])
def files(request, tmp_path, monkeypatch):
    """Storage that every server reaches."""
    if request.param == "folder":
        yield blobs.LocalBlobStore(str(tmp_path / "mount"))
        return
    from moto import mock_aws
    with mock_aws():
        yield _bucket(monkeypatch)


def _age(files, key, seconds):
    """Make a stored file look `seconds` old."""
    when = time.time() - seconds
    if files.kind == "local":
        os.utime(files.path(key), (when, when))
        return
    import datetime
    from moto.s3.models import s3_backends
    stored = next(iter(s3_backends.values()))["global"].buckets[files.bucket]
    stored.keys[files.prefix + key].last_modified = datetime.datetime.fromtimestamp(
        when, datetime.timezone.utc)


def _sales(n=50, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"region": rng.choice(["North", "South"], n),
                         "amount": rng.normal(500, 80, n).round(2)})


# ── the storage itself ───────────────────────────────────

def test_files_are_written_read_listed_and_deleted(files):
    files.write_bytes("a/one.pkl", b"1")
    with files.open_write("a/two.pkl") as f:
        f.write(b"22")
    files.write_bytes("ab/three.pkl", b"333")
    assert files.read_bytes("a/one.pkl") == b"1" and files.exists("a/two.pkl")
    with files.open_read("a/two.pkl") as f:
        assert f.read() == b"22"
    assert sorted(b.key for b in files.list("a/")) == ["a/one.pkl", "a/two.pkl"]
    assert files.usage("a/") == 3 and files.usage("") == 6
    assert all(abs(b.mtime - time.time()) < 60 for b in files.list(""))
    assert files.delete("a/one.pkl") is True and files.delete("a/one.pkl") is False
    assert files.read_bytes("a/one.pkl") is None and not files.exists("a/one.pkl")
    with pytest.raises(FileNotFoundError):
        with files.open_read("a/one.pkl"):
            pass
    assert files.delete_prefix("a/") == 1
    assert [b.key for b in files.list("")] == ["ab/three.pkl"], "a neighbour was deleted"


def test_a_write_that_fails_leaves_the_file_as_it_was(files):
    files.write_bytes("d/x.pkl", b"whole")
    with pytest.raises(RuntimeError):
        with files.open_write("d/x.pkl") as f:
            f.write(b"hal")
            raise RuntimeError("the disk is full")
    assert files.read_bytes("d/x.pkl") == b"whole"
    assert len(files.list("")) == 1


@pytest.mark.parametrize("key", ["", "/etc/passwd", "a/../../b", "a//b", "a/./b", "a\\b", "a\0b"])
def test_a_key_cannot_leave_its_folder(files, key):
    inside = blobs.Prefixed(files, "datasets")
    for f in (files, inside):
        with pytest.raises(ValueError):
            f.write_bytes(key, b"x")
        with pytest.raises(ValueError):
            f.read_bytes(key)


def test_a_large_file_is_sent_in_parts_and_comes_back_whole(files):
    data = os.urandom(20 * 2**20)
    with files.open_write("big.pkl") as f:
        for i in range(0, len(data), 1 << 20):
            f.write(data[i:i + (1 << 20)])
    with files.open_read("big.pkl") as f:
        assert f.read() == data
    assert files.list("big")[0].size == len(data)


@pytest.fixture()
def bucket(monkeypatch):
    from moto import mock_aws
    with mock_aws():
        yield _bucket(monkeypatch)


def test_more_files_than_one_request_deletes(bucket):
    bucket.client.meta.events.unregister("before-send.s3")
    for i in range(1003):
        bucket.write_bytes(f"d/{i}", b"")
    bucket.write_bytes("e/kept", b"")
    assert bucket.delete_prefix("d/") == 1003
    assert [b.key for b in bucket.list("")] == ["e/kept"]


def test_a_service_that_takes_no_batches_is_asked_one_by_one(bucket, monkeypatch):
    from botocore.exceptions import ClientError
    bucket.write_bytes("d/1", b""), bucket.write_bytes("d/2", b"")

    def refuse(**_kw):
        raise ClientError({"Error": {"Code": "NotImplemented"}}, "DeleteObjects")
    monkeypatch.setattr(bucket.client, "delete_objects", refuse)
    assert bucket.delete_prefix("d/") == 2 and bucket.list("") == []


def test_files_that_could_not_be_deleted_are_not_reported_as_deleted(bucket, monkeypatch):
    bucket.write_bytes("d/1", b"")
    monkeypatch.setattr(bucket.client, "delete_objects", lambda **_kw: {
        "Errors": [{"Key": "d/1", "Code": "AccessDenied", "Message": "Access Denied"}]})
    with pytest.raises(OSError, match="1 of 1 files could not be deleted: Access Denied"):
        bucket.delete_prefix("d/")


def test_a_bucket_that_is_not_there_is_named_when_the_server_starts(bucket):
    bucket.check()
    with pytest.raises(Exception, match="NoSuchBucket"):
        blobs.S3BlobStore("typo").check()


def test_half_written_files_of_a_killed_server_are_removed(tmp_path):
    files = blobs.LocalBlobStore(str(tmp_path))
    (tmp_path / "datasets").mkdir()
    old, new = tmp_path / "datasets" / "a.pkl.tmp-1", tmp_path / "datasets" / "b.pkl.tmp-2"
    old.write_bytes(b"x"), new.write_bytes(b"x")
    os.utime(old, (1, 1))
    assert files.list("") == [], "half a file was listed"
    assert files.sweep_temporary() == 1
    assert not old.exists() and new.exists()


# ── signed files ─────────────────────────────────────────

class _Bomb:
    """Unpickling this runs code."""

    def __reduce__(self):
        return (exec, ("import os; os.environ['ANALYTIQ_TEST_RAN'] = 'yes'",))


def test_only_files_these_servers_wrote_are_loaded(files, engines, monkeypatch):
    monkeypatch.delenv("ANALYTIQ_TEST_RAN", raising=False)
    mine = blobs.Prefixed(files, "datasets")
    blobs.dump_signed(mine, "asha/1/raw.pkl", {"rows": 3}, engines[0])
    assert blobs.load_signed(mine, "asha/1/raw.pkl", engines[1]) == {"rows": 3}
    good = mine.read_bytes("asha/1/raw.pkl")

    def refused(key, data, why):
        mine.write_bytes(key, data)
        with pytest.raises(blobs.BadSignature, match=why):
            blobs.load_signed(mine, key, engines[0])
    refused("asha/1/a", pickle.dumps(_Bomb()), "not a file these servers wrote")
    refused("asha/1/a", b"", "not a file these servers wrote")
    # The real beginning and end around something else.
    refused("asha/1/raw.pkl", good[:18] + pickle.dumps(_Bomb()) + good[-32:], "altered")
    refused("asha/1/raw.pkl", good[:-1] + bytes([good[-1] ^ 1]), "altered")
    refused("asha/1/raw.pkl", good[:-5], "altered")
    # Another client's file put in this one's place.
    refused("ravi/2/raw.pkl", good, "altered")
    # The same path in another folder.
    blobs.Prefixed(files, "rag").write_bytes("asha/1/raw.pkl", good)
    with pytest.raises(blobs.BadSignature):
        blobs.load_signed(blobs.Prefixed(files, "rag"), "asha/1/raw.pkl", engines[0])
    assert "ANALYTIQ_TEST_RAN" not in os.environ, "a file that was refused was run"
    with pytest.raises(FileNotFoundError):
        blobs.load_signed(mine, "asha/1/none", engines[0])


def test_each_installation_signs_with_a_key_of_its_own(files, engines, new_database):
    other = db.make_engine(new_database())
    db.create_schema(other)
    try:
        blobs.dump_signed(files, "a", 1, other)
        with pytest.raises(blobs.BadSignature, match="another installation"):
            blobs.load_signed(files, "a", engines[0])
    finally:
        other.dispose()


# ── whose storage it is ──────────────────────────────────

def test_servers_on_one_storage_agree_it_is_theirs(files, engines, together):
    a, b = engines
    assert together(lambda: blobs.storage_state(files, a),
                    lambda: blobs.storage_state(files, b)) == ["ours", "ours"]


def test_servers_with_a_disk_each_are_found_out(engines, together, tmp_path):
    """DATABASE_URL set, no bucket, and two machines: whichever starts first,
    the other's files are not where it looks for them."""
    disks = [blobs.LocalBlobStore(str(tmp_path / name)) for name in ("one", "two")]
    states = together(*[lambda d=d, e=e: blobs.storage_state(d, e)
                        for d, e in zip(disks, engines)])
    assert sorted(states) == ["missing", "ours"]
    # Neither answer changes by looking again.
    assert [blobs.storage_state(d, engines[0]) for d in disks] == states


def test_storage_out_of_reach_at_the_first_start_is_marked_at_the_next(files, engines,
                                                                       monkeypatch):
    with monkeypatch.context() as m:
        def down(*_a):
            raise ConnectionError("wrong storage key")
        m.setattr(type(files), "write_bytes", down)
        with pytest.raises(ConnectionError):
            blobs.storage_state(files, engines[0])
    assert blobs.storage_state(files, engines[1]) == "ours"


def test_another_installations_storage_is_recognised(files, engines, new_database):
    assert blobs.storage_state(files, engines[0]) == "ours"
    other = db.make_engine(new_database())
    db.create_schema(other)
    try:
        assert blobs.storage_state(files, other) == "another"
        assert blobs.storage_state(files, engines[0]) == "ours"
    finally:
        other.dispose()


# ── datasets on two servers ──────────────────────────────

@pytest.fixture()
def servers(engines, files):
    """The dataset store of two servers."""
    from app.services.dataset_store import SharedDatasetStore
    return [SharedDatasetStore(e, blobs.Prefixed(files, "shared/datasets")) for e in engines]


@pytest.fixture()
def request_():
    """`with request_():` one request, with its own record of what it read."""
    from contextlib import contextmanager
    from app.services import dataset_store

    @contextmanager
    def one():
        token = dataset_store.begin_request()
        try:
            yield
        finally:
            dataset_store.end_request(token)
    return one


def test_a_change_on_one_server_is_what_the_other_shows(servers, request_):
    a, b = servers
    ds = a.create("asha", _sales(), "sales.csv", 0.1).dataset_id
    with request_():
        assert len(b.get_df("asha", ds)) == 50 and b.get_meta("asha", ds).rows == 50
        b.cache_set("asha", ds, "kpis", {"rows": 50})
    a.update_active("asha", ds, _sales().head(20))
    with request_():
        assert len(b.get_df("asha", ds)) == 20 and b.get_meta("asha", ds).rows == 20
        assert b.cache_get("asha", ds, "kpis") is None, "an analysis of the old data was served"
        b.cache_set("asha", ds, "kpis", {"rows": 20})
    with request_():
        assert a.cache_get("asha", ds, "kpis") == {"rows": 20}, "the work was not shared"
    b.set_column_roles("asha", ds, {"amount": {"role": "measure", "direction": 1}})
    with request_():
        assert a.get_df("asha", ds).attrs["column_roles"]["amount"]["role"] == "measure"
        assert a.cache_get("asha", ds, "kpis") is None
    assert len(b.reset_active("asha", ds)) == 50
    with request_():
        assert len(a.get_df("asha", ds)) == 50
    assert [m.dataset_id for m in b.list_meta("asha")] == [ds] and b.count("asha") == 1
    assert a.list_meta("ravi") == [] and a.get_df("ravi", ds) is None
    assert a.delete("asha", ds) is True
    with request_():
        assert b.get_df("asha", ds) is None and b.get_meta("asha", ds) is None
    assert b.delete("asha", ds) is False


def test_an_analysis_that_finishes_after_a_change_is_not_kept_for_the_new_data(servers,
                                                                               request_):
    a, b = servers
    ds = a.create("asha", _sales(), "sales.csv", 0.1).dataset_id
    with request_():
        rows = len(a.get_df("asha", ds))                     # the analysis starts
        b.update_active("asha", ds, _sales().head(5))        # a cleaning step elsewhere
        a.cache_set("asha", ds, "kpis", {"rows": rows})      # it finishes
        assert a.cache_get("asha", ds, "kpis") is None
    for s in servers:
        with request_():
            s.get_df("asha", ds)
            assert s.cache_get("asha", ds, "kpis") is None


def test_readers_and_writers_on_both_servers_never_see_half_a_change(servers, files, request_):
    a, b = servers
    ds = a.create("asha", _sales(200), "sales.csv", 0.1).dataset_id
    stop, wrong = threading.Event(), []

    def write(store, sizes):
        for n in sizes:
            store.update_active("asha", ds, _sales(n))

    def read(store):
        while not stop.is_set():
            try:
                with request_():
                    df, meta = store.get_df("asha", ds), store.get_meta("asha", ds)
                    again = store.get_df("asha", ds)
                    if df is None or len(df) not in range(100, 201) or meta is None:
                        wrong.append((df is None, meta))
                    if len(again) not in range(100, 201):
                        wrong.append(len(again))
            except HTTPException as e:
                if e.status_code != 503:                     # "being changed right now"
                    wrong.append(e.detail)
            except Exception as e:
                wrong.append(repr(e))
    readers = [threading.Thread(target=read, args=(s,)) for s in servers]
    writers = [threading.Thread(target=write, args=(s, range(100 + i, 125 + i)))
               for i, s in enumerate(servers)]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    for t in readers:
        t.join()
    assert wrong == []
    # One working frame is left, the one the record names, and it fits.
    frames = [k.key for k in files.list(f"shared/datasets/asha/{ds}/active-")]
    with db.transaction(a._eng()) as c:
        key = c.execute(select(db.datasets.c.active_key)).scalar_one()
    assert frames == ["shared/datasets/" + key]
    with request_():
        assert len(a.get_df("asha", ds)) == a.get_meta("asha", ds).rows \
            == b.get_meta("asha", ds).rows


def test_two_role_changes_at_once_both_check_the_data_as_it_is(servers, together):
    a, b = servers
    ds = a.create("asha", _sales(), "sales.csv", 0.1).dataset_id
    results = together(
        lambda: a.set_column_roles("asha", ds, {"amount": {"role": "measure", "direction": 1}}),
        lambda: b.update_active("asha", ds, _sales().rename(columns={"amount": "total"})))
    assert not [r for r in results if isinstance(r, Exception) and
                not isinstance(r, (HTTPException, ValueError))], results
    assert "total" in a.get_df("asha", ds).columns


def test_changing_a_dataset_deleted_meanwhile_leaves_nothing_behind(servers, files):
    from app.services.dataset_store import DatasetGone
    a, b = servers
    ds = a.create("asha", _sales(), "sales.csv", 0.1).dataset_id
    b.delete("asha", ds)
    with pytest.raises(DatasetGone):
        a.update_active("asha", ds, _sales(3))
    assert files.list("shared/datasets/") == []


def test_data_gone_from_storage_is_said_not_an_error_page(servers, files, request_):
    a, b = servers
    ds = a.create("asha", _sales(), "sales.csv", 0.1).dataset_id
    files.delete_prefix(f"shared/datasets/asha/{ds}/")
    with request_():
        with pytest.raises(HTTPException) as e:
            b.get_df("asha", ds)
    assert e.value.status_code == 410 and "upload the file again" in e.value.detail
    assert b.get_meta("asha", ds) and b.count("asha") == 1       # still there to delete
    assert b.delete("asha", ds) is True


def _broken_commit(monkeypatch, after: bool):
    """The connection breaks during a commit: before the database makes the
    change, or after, when only its answer is lost."""
    real = db.atomic

    def atomic(fn, eng=None, attempts=6):
        if after:
            real(fn, eng, attempts)
        raise db.Unavailable("server closed the connection unexpectedly")
    monkeypatch.setattr(db, "atomic", atomic)


@pytest.mark.parametrize("made", [False, True])
def test_a_connection_lost_during_a_commit_never_loses_the_data(servers, files, monkeypatch,
                                                                request_, made):
    a, b = servers
    ds = a.create("asha", _sales(), "sales.csv", 0.1).dataset_id
    a.get_raw_df("asha", ds)                       # the signing key is known by now
    with monkeypatch.context() as m:
        _broken_commit(m, after=made)
        with pytest.raises(db.Unavailable):
            a.update_active("asha", ds, _sales(7))
    with request_():
        assert len(b.get_df("asha", ds)) == (7 if made else 50)
    with monkeypatch.context() as m:
        _broken_commit(m, after=made)
        with pytest.raises(db.Unavailable):
            a.create("asha", _sales(9), "second.csv", 0.1)
    listed = [m.dataset_id for m in b.list_meta("asha")]
    assert len(listed) == (2 if made else 1)
    for i in listed:
        with request_():
            assert b.get_df("asha", i) is not None
    if not made:
        # What the failed changes wrote was taken back at once.
        assert len({k.key.split("/")[3] for k in files.list("shared/datasets/")}) == 1
        assert len(files.list(f"shared/datasets/asha/{ds}/active-")) == 1


def test_leftovers_are_deleted_after_a_day_and_nothing_else(servers, files, request_):
    a, _b = servers
    ds = a.create("asha", _sales(), "sales.csv", 0.1).dataset_id
    a.update_active("asha", ds, _sales(7))
    kept = {k.key for k in files.list("")}
    old = ["shared/datasets/asha/gone/raw.pkl", f"shared/datasets/asha/{ds}/active-dead.pkl"]
    for key in old + ["shared/datasets/asha/uploading/raw.pkl"]:
        files.write_bytes(key, b"x")
    for key in list(kept) + old:
        _age(files, key, 90000)
    assert a.sweep_orphans() == 2
    assert {k.key for k in files.list("")} == kept | {"shared/datasets/asha/uploading/raw.pkl"}
    with request_():
        assert len(a.get_df("asha", ds)) == 7


def test_storage_used_is_counted_for_each_client(servers):
    a, b = servers
    a.create("asha", _sales(500), "sales.csv", 0.1)
    assert b.bytes_stored("asha") > 1000 and b.bytes_stored("ash") == 0


# ── knowledge bases on two servers ───────────────────────

def _passage(text, source):
    return [{"text": text, "source": source, "locator": "p. 1", "kind": "text"}]


@pytest.fixture()
def libraries(engines, files, monkeypatch):
    from app.rag.shared_store import SharedRagStore
    monkeypatch.setattr(config, "gemini_api_key", "")
    return [SharedRagStore(e, blobs.Prefixed(files, "shared/rag")) for e in engines]


def test_files_added_on_both_servers_at_once_are_all_kept(libraries, files, together):
    a, b = libraries
    kb_id = a.create("asha", "Policies").kb_id
    names = ["leave", "refund", "travel", "expense", "laptop", "holiday"]
    results = together(*[
        lambda s=s, n=n: s.get("asha", kb_id).add_chunks(
            _passage(f"The {n} policy allows 14 days.", f"{n}.txt"), f"{n}.txt", "text")
        for s, n in zip([a, b] * 3, names)])
    assert results == [0] * 6, results
    for s in libraries:
        kb = s.get("asha", kb_id)
        assert sorted(f["filename"] for f in kb.files) == sorted(f"{n}.txt" for n in names)
        assert len(kb.chunks) == len(kb.vectors) == 6
        for n in names:
            assert n in kb.search(f"what does the {n} policy allow?")[0]["text"]
    assert a.list("asha")[0]["files"] == 6 and a.list("asha") == b.list("asha")
    assert len(files.list("shared/rag/")) == 1, "replaced versions were left in storage"


def test_the_file_limit_holds_across_servers(libraries, together, monkeypatch):
    from app.rag import service
    monkeypatch.setattr(config, "rag_max_files_per_kb", 2)
    a, b = libraries
    kb_id = a.create("asha", "Policies").kb_id
    results = together(*[
        lambda s=s, i=i: service.ingest_file(s.get("asha", kb_id), f"f{i}.txt",
                                             f"Document number {i} about leave.".encode())
        for i, s in enumerate([a, b] * 2)])
    refused = [r for r in results if isinstance(r, service.KbLimitError)]
    assert len(refused) == 2, results
    assert len(b.get("asha", kb_id).files) == 2


def test_a_file_taken_out_or_replaced_is_gone_on_the_other_server(libraries):
    a, b = libraries
    kb_id = a.create("asha", "Policies").kb_id
    a.get("asha", kb_id).add_chunks(_passage("Refunds take 14 days.", "p.txt"), "p.txt", "text")
    assert "14" in b.get("asha", kb_id).search("how long do refunds take?")[0]["text"]
    a.get("asha", kb_id).add_chunks(_passage("Refunds take 30 days.", "p.txt"), "p.txt", "text")
    hits = b.get("asha", kb_id).search("how long do refunds take?")
    assert [h["text"] for h in hits] == ["Refunds take 30 days."]
    assert b.get("asha", kb_id).remove_file("p.txt") is True
    assert b.get("asha", kb_id).remove_file("p.txt") is False
    assert a.get("asha", kb_id).search("how long do refunds take?") == []
    assert b.delete("asha", kb_id) is True and a.get("asha", kb_id) is None
    assert a.list("asha") == [] and a.delete("asha", kb_id) is False


def test_a_knowledge_base_gone_from_storage_is_said(libraries, files):
    a, b = libraries
    kb_id = a.create("asha", "Policies").kb_id
    files.delete_prefix("shared/rag/")
    with pytest.raises(HTTPException) as e:
        b.get("asha", kb_id)
    assert e.value.status_code == 410
    assert b.delete("asha", kb_id) is True


@pytest.mark.parametrize("made", [False, True])
def test_a_connection_lost_while_a_document_is_added_never_loses_the_others(
        libraries, files, monkeypatch, made):
    a, b = libraries
    kb = a.create("asha", "Policies")
    kb.add_chunks(_passage("Refunds take 14 days.", "p.txt"), "p.txt", "text")
    with monkeypatch.context() as m:
        _broken_commit(m, after=made)
        with pytest.raises(db.Unavailable):
            kb.add_chunks(_passage("Leave is 24 days.", "l.txt"), "l.txt", "text")
    now = b.get("asha", kb.kb_id)
    assert len(now.files) == (2 if made else 1)
    assert "14" in now.search("how long do refunds take?")[0]["text"]
    kb = a.get("asha", kb.kb_id)
    kb.add_chunks(_passage("Travel is by train.", "t.txt"), "t.txt", "text")
    assert len(b.get("asha", kb.kb_id).files) == (3 if made else 2)


def test_leftovers_of_knowledge_bases_are_deleted_after_a_day(libraries, files):
    a, _b = libraries
    kb = a.create("asha", "Policies")
    kept = {k.key for k in files.list("")}
    for key in ("shared/rag/asha/x/old.pkl", "shared/rag/asha/x/new.pkl"):
        files.write_bytes(key, b"x")
    for key in list(kept) + ["shared/rag/asha/x/old.pkl"]:
        _age(files, key, 90000)
    assert a.sweep_orphans() == 1
    assert {k.key for k in files.list("")} == kept | {"shared/rag/asha/x/new.pkl"}
    assert a.get("asha", kb.kb_id) is not None


# ── the cleanup ───────────────────────────────────────────

@pytest.fixture()
def cleaning(shared_mode, files, monkeypatch):
    """The scheduled cleanup of a server on `shared_mode`'s database."""
    from app.rag import vector_store
    from app.rag.shared_store import SharedRagStore
    from app.services import cleanup
    from app.services.dataset_store import SharedDatasetStore
    blobs.set_store(files)
    monkeypatch.setattr(cleanup, "dataset_store", SharedDatasetStore())
    monkeypatch.setattr(vector_store, "rag_store", SharedRagStore())
    monkeypatch.setattr(config, "data_ttl_days", 30)
    return cleanup


def _expire(eng, ds_id):
    with db.transaction(eng) as c:
        t = db.datasets
        meta = c.execute(select(t.c.meta).where(t.c.dataset_id == ds_id)).scalar_one()
        import json
        old = {**json.loads(meta), "uploaded_at": 1.0}
        c.execute(update(t).where(t.c.dataset_id == ds_id).values(uploaded_at=1.0,
                                                                  meta=json.dumps(old)))


def test_expired_data_is_deleted_with_its_files(cleaning, shared_mode, files):
    store = cleaning.dataset_store
    old = store.create("asha", _sales(), "old.csv", 0.1).dataset_id
    new = store.create("asha", _sales(), "new.csv", 0.1).dataset_id
    _expire(shared_mode, old)
    result = cleaning.sweep_expired()
    assert (result.datasets_deleted, result.errors) == ([old], [])
    assert {k.key.split("/")[3] for k in files.list("shared/datasets/")} == {new}


def test_nothing_is_deleted_from_another_installations_storage(cleaning, shared_mode, files):
    """A test server on a copy of the production database, given the
    production bucket: expired or unknown to it, no file is its to delete."""
    store = cleaning.dataset_store
    old = store.create("asha", _sales(), "old.csv", 0.1).dataset_id
    _expire(shared_mode, old)
    files.write_bytes("shared/datasets/ravi/1/raw.pkl", b"x")
    _age(files, "shared/datasets/ravi/1/raw.pkl", 90000)
    blobs.mark_storage("the-production-installation")
    before = {k.key for k in files.list("")}
    result = cleaning.sweep_expired()
    assert result.datasets_deleted == [] and result.leftovers_deleted == 0
    assert "belongs to another installation" in result.errors[0]
    assert {k.key for k in files.list("")} == before


def test_a_single_servers_files_are_not_leftovers_of_the_shared_ones(cleaning, tmp_path,
                                                                     monkeypatch):
    """DATABASE_URL was set on a server in use, before its data was moved."""
    from app.services.dataset_store import DatasetStore
    disk = blobs.LocalBlobStore(str(tmp_path / "in-use"))
    blobs.set_store(disk)
    cleaning.dataset_store._blob_store = None
    monkeypatch.setattr(config, "data_dir", disk.root)
    single = DatasetStore(os.path.join(disk.root, "datasets"))
    ds = single.create("asha", _sales(), "sales.csv", 0.1).dataset_id
    for b in disk.list(""):
        _age(disk, b.key, 90000)
    assert cleaning.sweep_expired().errors == []
    assert len(single.get_raw_df("asha", ds)) == 50


# ── what the operator is told ────────────────────────────

def test_storage_that_cannot_work_is_among_the_problems(shared_mode, files, monkeypatch,
                                                        tmp_path):
    from app.services import status
    blobs.set_store(files)
    assert [p for p in status.problems() if "storage" in p] == []
    blobs.set_store(blobs.LocalBlobStore(str(tmp_path / "another-disk")))
    assert "is not the one this database's servers have used" in " ".join(status.problems())
    blobs.set_store(files)
    blobs.mark_storage("somebody-else")
    assert "belongs to another installation" in " ".join(status.problems())
    monkeypatch.setattr(config, "database_url", "")
    monkeypatch.setattr(config, "s3_bucket", "clients")
    assert "S3_BUCKET is set but DATABASE_URL is not" in " ".join(status.problems())


# ── backups while clients work ───────────────────────────

@pytest.fixture()
def backing_up(shared_mode, servers, libraries, files, monkeypatch):
    from app.services import backups
    blobs.set_store(files)
    monkeypatch.setattr(config, "min_free_disk_mb", 0)
    return backups


def _archive(backups, **kw):
    import tarfile
    out = io.BytesIO()
    backups.write_archive(out, **kw)
    out.seek(0)
    with tarfile.open(fileobj=out, mode="r:gz") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar}


def test_a_backup_fits_together_although_the_data_changes_under_it(
        backing_up, servers, libraries, monkeypatch):
    import json
    from app.services import dbdump
    a, b = servers
    changed = a.create("asha", _sales(), "changed.csv", 0.1).dataset_id
    deleted = a.create("asha", _sales(), "deleted.csv", 0.1).dataset_id
    kb = libraries[0].create("asha", "Policies")
    real = dbdump.write

    def write(*args, **kw):
        """Clients work on, once the records have been read."""
        held = real(*args, **kw)
        b.update_active("asha", changed, _sales(7))
        b.delete("asha", deleted)
        kb.add_chunks(_passage("Refunds take 14 days.", "p.txt"), "p.txt", "text")
        return held
    monkeypatch.setattr(dbdump, "write", write)
    held = _archive(backing_up)
    rows = [json.loads(line) for line in held["database.jsonl"].splitlines()]
    text = held["database.jsonl"].decode()
    assert deleted not in text and rows
    with db.transaction(a._eng()) as c:
        active = c.execute(select(db.datasets.c.active_key)).scalar_one()
        kb_key = c.execute(select(db.knowledge_bases.c.blob_key)).scalar_one()
    assert set(held) == {"database.jsonl", f"files/datasets/{active}", f"files/rag/{kb_key}",
                         f"files/datasets/asha/{changed}/raw.pkl"}
    assert active in text and kb_key in text


def test_a_scheduled_snapshot_beside_a_bucket_holds_the_records_only(backing_up, servers, files):
    servers[0].create("asha", _sales(), "sales.csv", 0.1)
    made = backing_up.take_backup()
    assert backing_up.has_files() is (files.kind == "local")
    size, content = backing_up.open_backup(made["name"])
    data = b"".join(content)
    assert len(data) == size
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        names = tar.getnames()
    assert ("database.jsonl" in names) and (len(names) == (3 if files.kind == "local" else 1))
    assert backing_up.open_backup("../users.pkl") is None
    assert backing_up.delete_backup(made["name"]) and backing_up.list_backups() == []
