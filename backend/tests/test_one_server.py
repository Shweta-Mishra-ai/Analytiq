"""
tests/test_one_server.py — many requests at once on a single server.

The tests of several servers (test_shared_database, test_shared_storage) go
through the shared stores. One server keeps files of its own, with other code,
and has the same requests at the same moment: a burst of sign-ins, an analysis
that outlives a cleaning step, a question while documents are being added.
"""
import pickle
import threading
import time

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from app.config import config
from app.rag import service, vector_store
from app.rag.vector_store import KnowledgeBase, RagStore
from app.services import dataset_store
from app.services.dataset_store import DatasetStore


# ── sign-in ───────────────────────────────────────────────

def test_guesses_sent_at_once_meet_the_limit(client, together, monkeypatch):
    """Checked first and counted after, every guess of a burst got through."""
    from app.services import auth
    monkeypatch.setattr(config, "app_admin_key", "one-server-admin-key")
    monkeypatch.setattr(auth, "login_throttle", auth.LoginThrottle(max_failures=5))
    answers = together(*[
        lambda i=i: client.post("/api/auth/login", json={
            "username": "nobody-here", "password": f"guess-number-{i}"}).status_code
        for i in range(24)])
    assert sorted(set(answers)) == [401, 429] and answers.count(401) == 5, answers


# ── datasets ──────────────────────────────────────────────

def _sales(n=50):
    return pd.DataFrame({"region": ["North", "South"] * (n // 2) + ["North"] * (n % 2),
                         "amount": np.full(n, float(n))})


class _Request:
    """`with _Request():` one request, with its own record of what it read."""

    def __enter__(self):
        self.token = dataset_store.begin_request()

    def __exit__(self, *_):
        dataset_store.end_request(self.token)


def test_an_analysis_that_outlives_a_cleaning_step_is_not_kept(tmp_path):
    store = DatasetStore(str(tmp_path))
    ds = store.create("asha", _sales(), "sales.csv", 0.1).dataset_id
    started, cleaned = threading.Event(), threading.Event()

    def analyse():
        with _Request():
            rows = len(store.get_df("asha", ds))
            started.set()
            cleaned.wait(10)
            store.cache_set("asha", ds, "kpis", {"rows": rows})
    slow = threading.Thread(target=analyse)
    slow.start()
    assert started.wait(10)
    with _Request():
        store.update_active("asha", ds, _sales(20))
    cleaned.set()
    slow.join()
    for again in (store, DatasetStore(str(tmp_path))):           # in memory, on disk
        with _Request():
            assert len(again.get_df("asha", ds)) == 20
            assert again.cache_get("asha", ds, "kpis") is None


def test_readers_never_see_half_a_change(tmp_path, monkeypatch):
    """Two stores on one folder, so that one of them always reads the files,
    and a memory budget of nothing."""
    monkeypatch.setattr(DatasetStore, "_MEM_BUDGET", 0)
    store = DatasetStore(str(tmp_path))
    ds = store.create("asha", _sales(200), "sales.csv", 0.1).dataset_id
    other = store.create("asha", _sales(3), "other.csv", 0.1).dataset_id
    stop, wrong, seen = threading.Event(), [], set()

    def read():
        while not stop.is_set():
            try:
                with _Request():
                    df = store.get_df("asha", ds)
                    # Every row says how many rows its version has.
                    if set(df["amount"]) != {float(len(df))}:
                        wrong.append((len(df), set(df["amount"])))
                    seen.add(len(df))
                    store.get_df("asha", other)                  # puts the first out of memory
            except HTTPException as e:
                if e.status_code != 503:                         # "being changed right now"
                    wrong.append(e.detail)
            except Exception as e:
                wrong.append(repr(e))
    readers = [threading.Thread(target=read) for _ in range(4)]
    for t in readers:
        t.start()
    for n in range(100, 160):
        store.update_active("asha", ds, _sales(n))
        time.sleep(0.002)
    stop.set()
    for t in readers:
        t.join()
    assert wrong == [] and len(seen) > 5, (wrong[:3], seen)
    with _Request():
        assert len(store.get_df("asha", ds)) == store.get_meta("asha", ds).rows == 159


# ── knowledge bases ───────────────────────────────────────

TOPICS = ["leave", "refund", "travel", "expense", "laptop", "holiday", "pension", "parking"]


def _passages(topic, n=6):
    return [{"text": f"The {topic} policy, rule {i}: ask the {topic} desk within {i + 2} days.",
             "source": f"{topic}.txt", "locator": f"p. {i + 1}", "kind": "text"} for i in range(n)]


@pytest.fixture()
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "gemini_api_key", "")
    return RagStore(str(tmp_path / "rag"))


def test_questions_asked_while_documents_arrive_cite_the_right_one(library):
    """Passages and vectors changed one after the other: a question in
    between was answered with the passage of another file."""
    kb_id = library.create("asha", "Policies").kb_id
    library.get("asha", kb_id).add_chunks(_passages("leave"), "leave.txt", "text")
    stop, wrong, asked = threading.Event(), [], []

    def ask():
        while not stop.is_set():
            try:
                for h in library.get("asha", kb_id).search("what does the leave policy say?"):
                    asked.append(1)
                    if h["source"] != "leave.txt" or "leave" not in h["text"]:
                        wrong.append((h["source"], h["text"]))
            except Exception as e:
                wrong.append(repr(e))
    askers = [threading.Thread(target=ask) for _ in range(4)]
    for t in askers:
        t.start()
    for _round in range(3):
        for topic in TOPICS[1:]:
            library.get("asha", kb_id).add_chunks(_passages(topic), f"{topic}.txt", "text")
        for topic in TOPICS[1::2]:
            assert library.get("asha", kb_id).remove_file(f"{topic}.txt")
    stop.set()
    for t in askers:
        t.join()
    assert wrong == [] and len(asked) > 20, wrong[:3]
    kb = RagStore(library.base_dir).get("asha", kb_id)
    assert {f["filename"] for f in kb.files} == {"leave.txt"} | {f"{t}.txt" for t in TOPICS[2::2]}
    assert len(kb.chunks) == len(kb.vectors) == 6 * len(kb.files)


def test_files_sent_at_once_are_all_kept(library, together):
    kb_id = library.create("asha", "Policies").kb_id
    results = together(*[
        lambda t=t: library.get("asha", kb_id).add_chunks(_passages(t), f"{t}.txt", "text")
        for t in TOPICS])
    assert results == [0] * len(TOPICS), results
    kb = library.get("asha", kb_id)
    assert len(kb.files) == len(TOPICS)
    for t in TOPICS:
        assert kb.search(f"what does the {t} policy say?")[0]["source"] == f"{t}.txt"


def test_knowledge_bases_stay_in_memory_within_a_budget(library, monkeypatch):
    ids = []
    for t in TOPICS[:4]:
        kb = library.create("asha", t)
        kb.add_chunks(_passages(t), f"{t}.txt", "text")
        ids.append(kb.kb_id)
    one = library.get("asha", ids[0])._v.memory_bytes
    monkeypatch.setattr(library, "_MEM_BUDGET", int(one * 2.5))
    library.get("asha", ids[1])
    library.get("asha", ids[0])
    assert list(library._cache) == [f"asha/{ids[1]}", f"asha/{ids[0]}"]
    # One larger than the budget is still served, and those put out are read again.
    monkeypatch.setattr(library, "_MEM_BUDGET", 1)
    for t, kb_id in zip(TOPICS, ids):
        assert library.get("asha", kb_id).search(f"the {t} policy")[0]["source"] == f"{t}.txt"
        assert list(library._cache) == [f"asha/{kb_id}"]


def test_listing_knowledge_bases_does_not_read_them(library, monkeypatch):
    for t in TOPICS[:3]:
        library.create("asha", t).add_chunks(_passages(t), f"{t}.txt", "text")
    fresh = RagStore(library.base_dir)

    def read(_path):
        raise AssertionError("a whole knowledge base was read for its name")
    monkeypatch.setattr(KnowledgeBase, "load", staticmethod(read))
    assert {(e["name"], e["files"], e["chunks"]) for e in fresh.list("asha")} == \
        {(t, 1, 6) for t in TOPICS[:3]}
    assert [e["owner"] for e in fresh.list_all()] == ["asha"] * 3
    assert fresh._cache == {}


def test_documents_in_hindi_are_found_without_a_model(library):
    """Only a to z counted as letters, so a Hindi document had no words, and
    every question about it was "not covered"."""
    kb = library.create("asha", "नीतियाँ")
    texts = {"छुट्टी.txt": "कर्मचारी को साल में 24 दिन की छुट्टी मिलती है।",
             "वापसी.txt": "सामान की वापसी 14 दिन के भीतर स्वीकार की जाती है।",
             "travel.txt": "Travel is booked by the office in Pune."}
    for name, text in texts.items():
        kb.add_chunks([{"text": text, "source": name, "locator": "p. 1", "kind": "text"}],
                      name, "text")
    assert [h["source"] for h in kb.search("छुट्टी कितने दिन की है?")] == ["छुट्टी.txt"]
    assert [h["source"] for h in kb.search("सामान वापसी का नियम")] == ["वापसी.txt"]
    assert [h["source"] for h in kb.search("who books travel?")] == ["travel.txt"]
    assert kb.search("क्या पार्किंग है?") == []


def test_a_knowledge_base_indexed_by_an_older_release_is_indexed_again(library):
    kb = library.create("asha", "Policies")
    kb.add_chunks(_passages("leave"), "leave.txt", "text")
    state = kb.__getstate__()
    state.pop("local_index")                                     # before there was a number
    state["vectors"] = np.zeros_like(state["vectors"])           # words it did not know
    old = KnowledgeBase.__new__(KnowledgeBase)
    old.__setstate__(pickle.loads(pickle.dumps(state)))
    assert old.search("what does the leave policy say?")[0]["source"] == "leave.txt"
    state["local_index"] = vector_store.LOCAL_INDEX              # one of today is left alone
    old.__setstate__(state)
    assert not old.vectors.any()


def test_a_model_that_finds_no_answer_in_the_passages_is_believed(library, monkeypatch):
    """Its "not covered" was shown as an answer that cites no source, with a
    warning not to trust it."""
    kb = library.create("asha", "Policies")
    kb.add_chunks(_passages("leave"), "leave.txt", "text")

    def says(text):
        monkeypatch.setattr(service, "_generate", lambda *_a, **_k: text)
        return service.answer_question(kb, "does the leave policy name a manager?")
    for text in ("NOT COVERED: the uploaded material does not name one.",
                 "**Not covered:** the uploaded material does not name one."):
        out = says(text)
        assert out["answer"] == "The uploaded material does not name one."
        assert (out["grounded"], out["sources"], out["written"]) == (False, [], True)
    assert says("NOT COVERED:")["answer"] == service.NOT_IN_KB
    out = says("Rule 1 names the leave desk [1]. Parking is not covered: ask them.")
    assert out["grounded"] and not out["uncited"]
