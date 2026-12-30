"""
rag/vector_store.py — small, dependency-free vector store.

Embeddings come from Gemini's embedding model when a key is configured.
Without a key we fall back to a deterministic local hashing embedder —
retrieval quality is lower but the whole pipeline stays testable offline.

Persistence: one pickle per knowledge base under DATA_DIR/rag/, or, with
several servers, the shared database and object storage (shared_store.py).
Scale target is thousands of chunks per KB, where brute-force cosine
similarity with numpy is faster than spinning up a vector DB.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import logging
import os
import pickle
import random
import re
import threading
import time
import unicodedata
import uuid
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from fastapi import HTTPException

from app.config import config
from app.services.files import replacing

logger = logging.getLogger(__name__)

_EMBED_BATCH = 90
_LOCAL_DIM = 384


# ── embedding backends ───────────────────────────────────

def _gemini_embed(texts: List[str], task: str) -> Optional[np.ndarray]:
    # Embedding sends the text of the client's documents to Google. In
    # privacy mode the local embedder is used instead; letting
    # gemini_client's refusal propagate made every upload fail with a 503.
    from app.ai.local_llm import privacy_mode
    if not config.gemini_api_key or privacy_mode():
        return None
    from app.ai import gemini_client
    vecs: list = []
    for i in range(0, len(texts), _EMBED_BATCH):
        batch = texts[i:i + _EMBED_BATCH]
        result = gemini_client.embed(batch, task=task)
        if result is None:
            return None  # gemini_client already logged the failure
        vecs.extend(result)
    return np.array(vecs, dtype=np.float32)


# Function words carry no topic. Left in, they dominate the similarity:
# "what was warehouse throughput in the third quarter" matched a passage
# about probation periods at 0.16 — entirely on "the", "in" and "was" —
# which is enough to clear any floor low enough to admit real matches.
# Removing them takes that same off-topic query to 0.0 while a genuine
# question about leave rises from 0.32 to 0.42.
_STOPWORDS = frozenset("""
a an the and or but if then than that this these those of in on at to for
from by with without within into over under is are was were be been being
am do does did done have has had having it its as we our ours you your they
them their he she him her his hers i me my mine not no nor so such about up
down out off only own same too very can will just should would could may
might must shall there here when where which who whom whose what why how all
any both each few more most other some only per via
""".split()) | frozenset("""
का की के को से में पर है हैं था थी थे हो होता होती होते और या एवं तथा यह वह ये वे इस उस
इन उन इसके उसके इसका उसका इसकी उसकी जो तो भी ही ने एक कि तक साथ लिए लिये द्वारा कर करना
करने करता करती करते किया किए गया गई गए रहा रही रहे जाता जाती जाते सकता सकती सकते चाहिए
अपना अपनी अपने कुछ कोई क्या कब कहाँ कहां कैसे क्यों कौन कितना कितनी कितने मैं हम आप मेरा
हमारा आपका बाद पहले अगर जब तब अब यदि
""".split())

# A word is a run of letters, digits and the marks that belong to them, in
# any script. Matching a-z only made documents in Hindi, Arabic or Chinese
# unsearchable without Gemini: they had no words at all, so every question
# about them was answered "your documents do not cover this". Vowel signs
# are marks, not letters, so they are listed or "कर्मचारी" falls apart.
_WORD = re.compile("(?:[^\\W_]|[{}])+".format("".join(
    re.escape(chr(c)) for c in range(0x300, 0x10000)
    if unicodedata.category(chr(c)).startswith("M"))))
# Scripts written without spaces between words: matched by pairs of characters.
_UNSPACED = re.compile("[\u0e00-\u0e7f\u0e80-\u0eff\u1000-\u109f\u1780-\u17ff"
                       "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def _tokens(text: str) -> List[str]:
    """Topic-bearing tokens, with plurals folded onto their singular.

    "expense claim deadline" should match a passage about "Expense claims"
    — without the fold it does not, because the hashed dimensions for
    "claim" and "claims" are unrelated.
    """
    out = []
    text = unicodedata.normalize("NFC", text.lower())
    for tok in (re.findall(r"[a-z0-9]+", text) if text.isascii() else _WORD.findall(text)):
        if not tok.isascii():
            runs = _UNSPACED.findall(tok)
            if runs:
                out += [r[i:i + 2] for r in runs for i in range(max(1, len(r) - 1))]
            elif len(tok) >= 2 and tok not in _STOPWORDS:
                out.append(tok)
            continue
        if len(tok) <= 2 or tok in _STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


# Raised when _tokens changes what a text's words are. A knowledge base
# indexed locally by an earlier version is indexed again when it is read.
LOCAL_INDEX = 2


@functools.lru_cache(maxsize=65536)
def _bucket(tok: str) -> int:
    return int(hashlib.md5(tok.encode(), usedforsecurity=False).hexdigest(), 16) % _LOCAL_DIM


def _local_embed(texts: List[str]) -> np.ndarray:
    """Deterministic hashed bag-of-words embedding (offline fallback)."""
    out = np.zeros((len(texts), _LOCAL_DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for tok in _tokens(text):
            out[i, _bucket(tok)] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


def embed(texts: List[str], task: str = "retrieval_document") -> tuple[np.ndarray, str]:
    vecs = _gemini_embed(texts, task)
    if vecs is not None:
        return vecs, "gemini"
    return _local_embed(texts), "local"


# ── relevance ────────────────────────────────────────────

# Absolute cosine floor below which a chunk is not about the query at
# all. The two embedders live on different scales — Gemini's vectors put
# unrelated business text around 0.3-0.5, while the local hashing
# embedder scores unrelated text far lower because it only matches on
# shared tokens — so one number cannot serve both.
MIN_SCORE = {"gemini": 0.45, "local": 0.12}
# A chunk scoring far below the best match is padding: it was returned
# only because k slots had to be filled.
RELATIVE_FLOOR = 0.55


def _filter_by_relevance(hits: List[dict], embedder: str) -> List[dict]:
    """Drop chunks that are not about the query.

    An empty result is a correct and useful answer — it is what lets the
    caller say "your documents do not cover this" instead of composing a
    confident paragraph out of the nearest unrelated text.
    """
    if not hits:
        return []
    floor = MIN_SCORE.get(embedder or "local", MIN_SCORE["local"])
    top = hits[0]["score"]
    if top < floor:
        return []
    return [h for h in hits if h["score"] >= max(floor, top * RELATIVE_FLOOR)]


# ── knowledge bases ──────────────────────────────────────

class KbGone(HTTPException):
    """Deleted, possibly while this request was adding to it."""

    def __init__(self):
        super().__init__(404, "Knowledge base not found")


@dataclass(frozen=True)
class _Version:
    """What a knowledge base holds at one moment. Never changed in place:
    adding a file makes a new version, so a search that runs meanwhile keeps
    passages and vectors that belong together. Changing the lists under it
    could pair a passage with another passage's vector, and the answer then
    cited the wrong source."""
    chunks: List[dict] = field(default_factory=list)   # {id,text,source,locator,kind}
    vectors: Optional[np.ndarray] = None
    embedder: str = ""
    files: List[dict] = field(default_factory=list)    # {filename,kind,chunks,added_at}
    revision: str = ""                                 # of the stored copy; "" until stored

    def without_file(self, filename: str) -> "_Version":
        keep = [c.get("source") != filename for c in self.chunks]
        chunks = [c for c, k in zip(self.chunks, keep) if k]
        vectors = self.vectors
        if vectors is not None:
            vectors = vectors[np.asarray(keep, dtype=bool)] if chunks else None
        return replace(self, chunks=chunks, vectors=vectors,
                       files=[f for f in self.files if f.get("filename") != filename])

    def with_file(self, chunks: List[dict], vecs: np.ndarray, backend: str,
                  filename: str, kind: str) -> "_Version":
        """With `chunks` as the passages of `filename`. A file uploaded again
        replaces its earlier copy: with both kept, every answer quoted the
        same passage twice, and a corrected file left the wrong one beside
        it."""
        base = self.without_file(filename)
        kept = base.vectors
        if kept is not None and (backend != base.embedder or kept.shape[1] != vecs.shape[1]):
            # Indexed by another embedder: one space for all of it.
            every, backend = embed([c["text"] for c in base.chunks + chunks],
                                   "retrieval_document")
            kept, vecs = every[:len(base.chunks)], every[len(base.chunks):]
        return replace(
            base, chunks=base.chunks + chunks, embedder=backend,
            vectors=vecs if kept is None else np.vstack([kept, vecs]),
            files=base.files + [{"filename": filename, "kind": kind,
                                 "chunks": len(chunks), "added_at": time.time()}])

    @functools.cached_property
    def by_words(self) -> np.ndarray:
        """The passages indexed on this server, for a search that cannot use
        the vectors Gemini made."""
        return _local_embed([c["text"] for c in self.chunks])

    @functools.cached_property
    def memory_bytes(self) -> int:
        return ((self.vectors.nbytes if self.vectors is not None else 0)
                + sum(len(c.get("text", "")) + 400 for c in self.chunks))


def _reindexed(v: _Version, local_index: int) -> _Version:
    if v.embedder != "local" or local_index >= LOCAL_INDEX or not v.chunks:
        return v
    return replace(v, vectors=_local_embed([c["text"] for c in v.chunks]))


# One lock per knowledge base, held while a file is merged into it, so
# uploads to it take turns on this server. (Several servers are kept apart by
# the revision each change starts from; see KnowledgeBase._put.) Kept outside
# the KnowledgeBase because that is pickled and a lock cannot be.
_kb_locks: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
_kb_locks_guard = threading.Lock()


def kb_lock(kb: "KnowledgeBase"):
    key = f"{kb.owner}/{kb.kb_id}"
    with _kb_locks_guard:
        lock = _kb_locks.get(key)
        if lock is None:
            lock = _kb_locks[key] = threading.Lock()
        return lock


def _part(name: str) -> property:
    """A field of the current version."""
    def get(self):
        return getattr(self._v, name)

    def put(self, value):
        self._v = replace(self._v, **{name: value})
    return property(get, put)


class KnowledgeBase:
    """A client's documents, cut into passages and indexed for search.
    Stored as one file at `path`; SharedKnowledgeBase keeps it where every
    server reaches it."""

    chunks = _part("chunks")
    vectors = _part("vectors")
    embedder = _part("embedder")
    files = _part("files")

    def __init__(self, kb_id: str, name: str, path: str):
        self.kb_id = kb_id
        self.name = name
        self.path = path
        self.owner: str = ""
        self.created_at = time.time()
        self._v = _Version()

    # storage -------------------------------------------------------------
    #
    # A stored version has a revision, and a change is written only over the
    # version it was made from. If another upload got in first, the change is
    # made again on top of what that one stored.

    def __getstate__(self) -> dict:
        v = self._v
        return {"kb_id": self.kb_id, "name": self.name, "path": self.path,
                "owner": self.owner, "created_at": self.created_at, "chunks": v.chunks,
                "vectors": v.vectors, "embedder": v.embedder, "files": v.files,
                "local_index": LOCAL_INDEX}

    def __setstate__(self, d: dict) -> None:
        for k in ("kb_id", "name", "path", "owner", "created_at"):
            setattr(self, k, d.get(k, ""))
        self._v = _reindexed(_Version(chunks=d["chunks"], vectors=d["vectors"],
                                      embedder=d["embedder"], files=d["files"]),
                             d.get("local_index", 1))

    @staticmethod
    def load(path: str) -> "KnowledgeBase":
        with open(path, "rb") as f:
            # A file this server wrote to its own data dir; uploads are never unpickled.
            return pickle.load(f)  # nosec B301

    def _stored_revision(self) -> Optional[str]:
        """The revision stored now; None when nothing is."""
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            return None
        return "{}-{}-{}".format(st.st_ino, st.st_size, st.st_mtime_ns)

    def _fetch(self) -> None:
        """Read the stored version into this object."""
        # The revision first: if the file is replaced before it is opened,
        # the next look sees a newer revision and reads it again.
        revision = self._stored_revision()
        try:
            stored = KnowledgeBase.load(self.path)
        except FileNotFoundError:
            raise KbGone()
        self.name, self.created_at = stored.name, stored.created_at
        self._v = replace(stored._v, revision=revision or "")

    def _put(self, v: _Version, expected: Optional[str]) -> Optional[_Version]:
        """Store `v`, provided the stored version is still `expected` (None:
        whichever it is). Returns it as stored, or None when it was not."""
        now = self._stored_revision()
        if now is None and v.revision:
            raise KbGone()
        if expected is not None and (now or "") != expected:
            return None
        as_stored = copy.copy(self)
        as_stored._v = v
        _write_file(self.path, lambda f: pickle.dump(as_stored, f,
                                                     protocol=pickle.HIGHEST_PROTOCOL))
        v = replace(v, revision=self._stored_revision() or "")
        self._write_entry(v)
        return v

    def _entry_path(self) -> str:
        return os.path.splitext(self.path)[0] + ".json"

    def _write_entry(self, v: _Version) -> dict:
        """What a list shows of it, beside the file, so that listing does not
        read every knowledge base into memory."""
        entry = {"kb_id": self.kb_id, "name": self.name, "files": len(v.files),
                 "chunks": len(v.chunks), "created_at": self.created_at}
        data = json.dumps({"revision": v.revision, "entry": entry}).encode("utf-8")
        _write_file(self._entry_path(), lambda f: f.write(data))
        return entry

    def entry(self) -> dict:
        try:
            with open(self._entry_path(), encoding="utf-8") as f:
                d = json.load(f)
            if d["revision"] == self._stored_revision():
                return d["entry"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        self.refresh()
        return self._write_entry(self._v)

    def refresh(self) -> None:
        """Bring in what has been stored since this copy was read."""
        now = self._stored_revision()
        if now is None:
            if self._v.revision:
                raise KbGone()
        elif now != self._v.revision:
            self._fetch()

    def save(self) -> None:
        """Store this copy as it is."""
        self._v = self._put(self._v, None) or self._v

    def _update(self, change: Callable[[_Version], _Version]) -> None:
        """Store `change(version)`, given the version stored now."""
        with kb_lock(self):
            for attempt in range(10):
                self.refresh()
                base = self._v
                stored = self._put(change(base), base.revision)
                if stored is not None:
                    self._v = stored
                    return
                time.sleep(random.uniform(0.02, 0.1) * (attempt + 1))  # nosec B311
        raise HTTPException(503, "This knowledge base is receiving other files right now. "
                                 "Please try again in a moment.", headers={"Retry-After": "5"})

    # ops -----------------------------------------------------------------
    def add_chunks(self, chunks: List[dict], filename: str, kind: str,
                   check: Optional[Callable[[Any], None]] = None) -> int:
        """Add `chunks` as the passages of `filename`; returns how many
        passages of an earlier copy they replaced. `check(version)` may refuse
        (raise): it is given the very version the file would be added to, so
        two uploads at once cannot both take the last of the room."""
        if check:
            self.refresh()
            check(self._v)                # before paying for the embedding
        vecs, backend = embed([c["text"] for c in chunks], "retrieval_document")
        chunks = [{**c, "id": uuid.uuid4().hex[:8]} for c in chunks]
        replaced = 0

        def change(v: _Version) -> _Version:
            nonlocal replaced
            if check:
                check(v)
            replaced = sum(1 for c in v.chunks if c.get("source") == filename)
            return v.with_file(chunks, vecs, backend, filename, kind)
        self._update(change)
        return replaced

    def remove_file(self, filename: str) -> bool:
        """Take a file and its passages out; False when it is not there."""
        found = False

        def change(v: _Version) -> _Version:
            nonlocal found
            found = any(f.get("filename") == filename for f in v.files)
            return v.without_file(filename)
        self.refresh()
        if not any(f.get("filename") == filename for f in self.files):
            return False
        self._update(change)
        return found

    def search(self, query: str, k: int = 6) -> List[dict]:
        """The k best-matching chunks that are actually about the query.

        Returning the k least-irrelevant chunks regardless of score was
        the single thing that let this answer questions the documents do
        not cover: ask a KB of HR policies about churn and it handed the
        model six unrelated paragraphs, which the model then answered
        from. Nothing in the pipeline afterwards can recover from that —
        the citations even look right, because they point at the
        paragraphs that were supplied.
        """
        v = self._v                       # one version for the whole search
        if v.vectors is None or not len(v.chunks):
            return []
        mat, embedder = v.vectors, v.embedder
        if embedder == "gemini":
            qv, embedder = embed([query], "retrieval_query")
            if embedder != "gemini" or qv.shape[1] != mat.shape[1]:
                # Gemini did not answer, may not be asked any more (privacy
                # mode) or is another model now, and only its own vectors
                # compare with the stored ones. Every question used to fail
                # until it was back; the words are here.
                embedder, mat, qv = "local", v.by_words, _local_embed([query])
        else:
            qv = _local_embed([query])
        qv = qv[0]
        sims = (mat @ qv) / (
            (np.linalg.norm(mat, axis=1) * np.linalg.norm(qv)) + 1e-9)
        idx = np.argsort(-sims)[:k]
        hits = [{**v.chunks[i], "score": float(sims[i])} for i in idx]
        if embedder != "gemini":
            # The hashing embedder puts words in 384 buckets, so unrelated
            # words collide; one collision against a short passage scores
            # ~0.14, above the floor — "what is our churn rate" was answered
            # from an onboarding handbook sharing no word with it. A local
            # hit must share an actual word with the question.
            q_words = set(_tokens(query))
            hits = [h for h in hits if q_words & set(_tokens(h["text"]))]
        return _filter_by_relevance(hits, embedder)


def _write_file(path: str, write) -> None:
    """Replace the file at `path` whole. Writing over it left a knowledge
    base that could not be opened again if the server stopped half way."""
    with replacing(path) as f:
        write(f)


# ── store ────────────────────────────────────────────────

class RagStore:
    """Every client's knowledge bases: DATA_DIR/rag/{owner}/{kb_id}.pkl.

    Recently used ones stay in memory, within a budget, least recently used
    dropped first. They used to stay forever, and the cleanup sweep opened
    every client's, so a server held all of them until it was restarted."""

    _MEM_BUDGET = config.rag_mem_mb * 1024 * 1024

    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = base_dir or os.path.join(config.data_dir, "rag")
        os.makedirs(self.base_dir, exist_ok=True)
        self._init_memory()

    def _init_memory(self) -> None:
        self._lock = threading.RLock()
        self._cache: dict[str, KnowledgeBase] = {}  # cache key: "owner/kb_id"

    @staticmethod
    def _safe(part: str) -> str:
        if not part or "/" in part or "\\" in part or part in (".", "..") or "\0" in part:
            raise ValueError(f"Invalid path segment: {part!r}")
        return part

    def _valid(self, owner: str, kb_id: str) -> bool:
        """An id from a request that no knowledge base could have is simply
        not found."""
        try:
            self._safe(owner)
            self._safe(kb_id)
            return True
        except ValueError:
            return False

    def _path(self, owner: str, kb_id: str) -> str:
        return os.path.join(self.base_dir, self._safe(owner), f"{self._safe(kb_id)}.pkl")

    def _ckey(self, owner: str, kb_id: str) -> str:
        return f"{owner}/{kb_id}"

    # memory --------------------------------------------------------------
    def _remember(self, kb: KnowledgeBase) -> None:
        ckey = self._ckey(kb.owner, kb.kb_id)
        with self._lock:
            self._cache.pop(ckey, None)
            self._cache[ckey] = kb
            sizes = {k: v._v.memory_bytes for k, v in self._cache.items()}
            while len(self._cache) > 1 and sum(sizes.values()) > self._MEM_BUDGET:
                oldest = next(iter(self._cache))
                self._cache.pop(oldest)
                sizes.pop(oldest)

    def _forget(self, owner: str, kb_id: str) -> None:
        with self._lock:
            self._cache.pop(self._ckey(owner, kb_id), None)

    # the knowledge bases -------------------------------------------------
    def _handle(self, owner: str, kb_id: str, name: str = "") -> KnowledgeBase:
        """A knowledge base with nothing read into it yet."""
        kb = KnowledgeBase(kb_id, name, self._path(owner, kb_id))
        kb.owner = owner
        return kb

    def create(self, owner: str, name: str) -> KnowledgeBase:
        os.makedirs(os.path.join(self.base_dir, self._safe(owner)), exist_ok=True)
        kb = self._handle(owner, uuid.uuid4().hex[:12], name)
        kb.save()
        self._remember(kb)
        return kb

    def get(self, owner: str, kb_id: str) -> Optional[KnowledgeBase]:
        if not self._valid(owner, kb_id):
            return None
        with self._lock:
            kb = self._cache.get(self._ckey(owner, kb_id))
        try:
            if kb is None:
                kb = self._handle(owner, kb_id)
                kb._fetch()
            else:
                kb.refresh()              # another copy of it may have been changed
        except KbGone:
            self._forget(owner, kb_id)
            return None
        self._remember(kb)
        return kb

    def list(self, owner: str) -> List[dict]:
        owner_dir = os.path.join(self.base_dir, self._safe(owner))
        if not os.path.isdir(owner_dir):
            return []
        out = []
        for fn in os.listdir(owner_dir):
            if fn.endswith(".pkl"):
                try:
                    out.append(self._handle(owner, fn[:-4]).entry())
                except KbGone:
                    pass                  # deleted just now
        out.sort(key=lambda x: x["created_at"], reverse=True)
        return out

    def list_all(self) -> List[dict]:
        """Every KB across every owner. Internal use only (cleanup sweep)."""
        out = []
        for owner in sorted(os.listdir(self.base_dir)):
            if os.path.isdir(os.path.join(self.base_dir, owner)):
                out += [{**kb, "owner": owner} for kb in self.list(owner)]
        return out

    def delete(self, owner: str, kb_id: str) -> bool:
        if not self._valid(owner, kb_id):
            return False
        self._forget(owner, kb_id)
        kb = self._handle(owner, kb_id)
        with kb_lock(kb):                 # not while a file is being added to it
            existed = False
            for path in (kb.path, kb._entry_path()):
                try:
                    os.unlink(path)
                    existed = existed or path == kb.path
                except FileNotFoundError:
                    pass
        return existed

    def sweep_orphans(self, older_than: float = 86400) -> int:
        """Nothing to do for files on this server: a knowledge base is one
        file, replaced whole."""
        return 0

    def bytes_stored(self, owner: str) -> int:
        """Bytes held for `owner`."""
        owner_dir = os.path.join(self.base_dir, self._safe(owner))
        total = 0
        for name in (os.listdir(owner_dir) if os.path.isdir(owner_dir) else ()):
            try:
                total += os.path.getsize(os.path.join(owner_dir, name))
            except OSError:
                pass
        return total

    def held_by(self, owners: List[str]) -> Dict[str, int]:
        """{owner: bytes stored} for each of `owners`."""
        return {o: self.bytes_stored(o) for o in owners}


def _make_store() -> RagStore:
    from app.services import db
    if db.enabled():
        from app.rag.shared_store import SharedRagStore
        return SharedRagStore()
    return RagStore()


rag_store = _make_store()
