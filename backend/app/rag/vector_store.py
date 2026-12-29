"""
rag/vector_store.py — small, dependency-free vector store.

Embeddings come from Gemini's embedding model when a key is configured.
Without a key we fall back to a deterministic local hashing embedder —
retrieval quality is lower but the whole pipeline stays testable offline.

Persistence: a JSON manifest plus a .npy of embeddings per
knowledge base under DATA_DIR/rag/.
Scale target is thousands of chunks per KB, where brute-force cosine
similarity with numpy is faster than spinning up a vector DB.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from typing import Dict, List, Optional

import numpy as np

from app.config import config
from app.services import kept
from app.rag.retrieval import (BM25Index, CrossEncoderReranker,
                               hybrid_search)

logger = logging.getLogger(__name__)

# Small, fast, and good enough that offline retrieval stops
# being keyword matching. 384 dimensions, ~90MB. Configurable via
# EMBED_LOCAL_MODEL — swapping it re-embeds the store, see below.
def _local_model_name() -> str:
    return config.embed_local_model

_EMBED_BATCH = 90
_LOCAL_DIM = 384


# ── embedding backends ───────────────────────────────────

def _api_embed(texts: List[str], task: str) -> tuple[Optional[np.ndarray], str]:
    """Embeddings from whichever model the `embedding` task routes to.

    Returns the vectors and the model id that produced them. The id
    matters as much as the vectors: two embedding models put the same
    sentence in different places, so a stored index searched with
    another model's query vector returns confident nonsense.
    """
    from app.ai import providers, routing

    for spec in routing.resolve_models("embedding"):
        provider = providers.get(spec.provider)
        embedder = getattr(provider, "embed", None) if provider else None
        if embedder is None:
            continue
        vecs: list = []
        ok = True
        for i in range(0, len(texts), _EMBED_BATCH):
            result = embedder(texts[i:i + _EMBED_BATCH], task=task,
                              model=spec.model)
            if result is None:
                ok = False
                break
            vecs.extend(result)
        if ok and vecs:
            return np.array(vecs, dtype=np.float32), spec.id
    return None, ""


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
""".split())


def _tokens(text: str) -> List[str]:
    """Topic-bearing tokens, with plurals folded onto their singular.

    "expense claim deadline" should match a passage about "Expense claims"
    — without the fold it does not, because the hashed dimensions for
    "claim" and "claims" are unrelated.
    """
    out = []
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if len(tok) <= 2 or tok in _STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


def _local_embed(texts: List[str]) -> np.ndarray:
    """Deterministic hashed bag-of-words embedding (offline fallback)."""
    out = np.zeros((len(texts), _LOCAL_DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for tok in _tokens(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            out[i, h % _LOCAL_DIM] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


class _SentenceEmbedder:
    """all-MiniLM-L6-v2, loaded once, when it is available.

    This is what makes offline retrieval semantic rather than lexical.
    The hashed fallback below cannot match "annual leave" to "vacation
    entitlement" — the two share no token, so their hashed dimensions are
    unrelated and the cosine is zero. A sentence encoder puts them next
    to each other, which is the whole point of embedding text.

    Optional on purpose: the model is a download and a torch dependency,
    and an install without it still works, on BM25 and the hashed vector.
    """

    _model = None
    _tried = False

    @classmethod
    def get(cls):
        if cls._tried:
            return cls._model
        cls._tried = True
        try:
            from sentence_transformers import SentenceTransformer
            name = _local_model_name()
            cls._model = SentenceTransformer(name)
            logger.info("local sentence embedder loaded: %s", name)
        except Exception as exc:
            logger.info("local sentence embedder unavailable (%s) — falling "
                        "back to hashed term vectors, which match on shared "
                        "words only", exc)
            cls._model = None
        return cls._model

    @classmethod
    def encode(cls, texts: List[str]) -> Optional[np.ndarray]:
        model = cls.get()
        if model is None:
            return None
        try:
            return np.asarray(
                model.encode(list(texts), normalize_embeddings=True,
                             show_progress_bar=False),
                dtype=np.float32)
        except Exception:
            logger.warning("sentence embedding failed", exc_info=True)
            return None


def embed(texts: List[str], task: str = "retrieval_document") -> tuple[np.ndarray, str]:
    """Vectors for a batch of texts, and which backend produced them.

    Order is deliberate: a configured API embedder is the strongest, a
    local sentence model is the strongest thing that needs no key, and
    the hashed vector is the floor that guarantees retrieval works at
    all. The name comes back because the relevance floor differs per
    backend — their cosines are not on the same scale.
    """
    vecs, model_id = _api_embed(texts, task)
    if vecs is not None:
        # The identity carries the model, not just the family. The store
        # already re-embeds when this string changes, so recording the
        # model here is what turns "someone switched embedding models"
        # from silently-mixed vector spaces into an automatic rebuild.
        return vecs, f"gemini:{model_id}"
    vecs = _SentenceEmbedder.encode(texts)
    if vecs is not None:
        return vecs, f"sentence:{_local_model_name()}"
    return _local_embed(texts), "local"


# ── relevance ────────────────────────────────────────────

# Absolute cosine floor below which a chunk is not about the query at
# all. The two embedders live on different scales — Gemini's vectors put
# unrelated business text around 0.3-0.5, while the local hashing
# embedder scores unrelated text far lower because it only matches on
# shared tokens — so one number cannot serve both.
MIN_SCORE = {"gemini": 0.45, "sentence": 0.28, "local": 0.12}


def _family(backend: str) -> str:
    """The scale a backend's cosines live on.

    Backend identities gained a `:model` suffix so a model swap forces a
    re-embed; the floor is a property of the family, and manifests
    written before the suffix existed carry the bare family name — both
    resolve here.
    """
    return (backend or "local").split(":", 1)[0]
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
    floor = MIN_SCORE.get(_family(embedder), MIN_SCORE["local"])
    top = hits[0]["score"]
    if top < floor:
        return []
    return [h for h in hits if h["score"] >= max(floor, top * RELATIVE_FLOOR)]


# ── store ────────────────────────────────────────────────

class KnowledgeBase:
    def __init__(self, kb_id: str, name: str, path: str):
        self.kb_id = kb_id
        self.name = name
        self.path = path
        self.owner: str = ""
        self.created_at = time.time()
        self.chunks: List[dict] = []      # {id,text,source,locator,kind}
        self.vectors: Optional[np.ndarray] = None
        self.embedder: str = ""
        self.files: List[dict] = []       # {filename,kind,chunks,added_at}
        # The last report written from it, as it was read: {title, focus,
        # markdown, sources, written_at}. It cost a report off the month's
        # allowance, and used to be gone with the page it was shown on.
        self.report: Optional[dict] = None
        # Two uploads into one set used to interleave, leaving passages
        # that answered to another passage's vector.
        self._changing = threading.RLock()
        self._deleted = False

    # persistence ---------------------------------------------------------
    # A knowledge base is text plus an array of floats, so it is stored as
    # JSON plus a .npy — not as a pickle of this object. Unpickling runs
    # whatever the file says to run, and a knowledge base is built from
    # user-uploaded documents in a directory the server later re-reads.
    @property
    def _vec_path(self) -> str:
        return self.path[:-5] + ".vec.npy" if self.path.endswith(".json") \
            else self.path + ".vec.npy"

    def save(self):
        with self._changing:
            if not self._deleted:
                self._write()
            if self._deleted:
                # Deleted while this was being written, by somebody who
                # was told it is gone.
                self._remove()

    def forget(self):
        """Delete it, and let nothing still at work on it bring it back."""
        self._deleted = True
        self._remove()

    def _remove(self):
        # The embeddings live in a sibling file; deleting only the
        # manifest would leave the user's document vectors behind.
        for path in (self.path, self._vec_path):
            kept.remove(path)

    def _write(self):
        payload = {
            "kb_id": self.kb_id,
            "name": self.name,
            "owner": self.owner,
            "created_at": self.created_at,
            "chunks": self.chunks,
            "embedder": self.embedder,
            "files": self.files,
            "report": self.report,
        }
        kept.write(self.path, json.dumps(payload).encode("utf-8"))
        if self.vectors is None:
            kept.remove(self._vec_path)
        else:
            raw = io.BytesIO()
            np.save(raw, np.asarray(self.vectors), allow_pickle=False)
            kept.write(self._vec_path, raw.getvalue())

    @staticmethod
    def load(path: str) -> "KnowledgeBase":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        kb = KnowledgeBase(payload["kb_id"], payload["name"], path)
        kb.owner = payload.get("owner", "")
        kb.created_at = float(payload.get("created_at", time.time()))
        kb.chunks = payload.get("chunks", [])
        kb.embedder = payload.get("embedder", "")
        kb.files = payload.get("files", [])
        kb.report = payload.get("report")
        if kept.bring_file(kb._vec_path):
            # allow_pickle stays off: a .npy is only ever an array here,
            # and the flag is the whole point of not using a pickle.
            with open(kb._vec_path, "rb") as f:
                kb.vectors = np.load(f, allow_pickle=False)
        return kb

    # ops -----------------------------------------------------------------
    def summary(self) -> dict:
        return _summary({"kb_id": self.kb_id, "name": self.name,
                         "files": self.files, "chunks": self.chunks,
                         "created_at": self.created_at,
                         "report": self.report})

    def keep_report(self, title: str, focus: str, written: dict) -> dict:
        self.report = {"title": title, "focus": focus,
                       "markdown": written["markdown"],
                       "sources": written["sources"],
                       "written_at": time.time()}
        self.save()
        return self.report

    def add_chunks(self, chunks: List[dict], filename: str, kind: str):
        with self._changing:
            self._add_chunks(chunks, filename, kind)

    def _add_chunks(self, chunks: List[dict], filename: str, kind: str):
        texts = [c["text"] for c in chunks]
        vecs, backend = embed(texts, "retrieval_document")
        if self.vectors is not None and self.embedder and backend != self.embedder:
            # re-embed everything with the new backend to keep space consistent
            all_texts = [c["text"] for c in self.chunks] + texts
            all_vecs, backend = embed(all_texts, "retrieval_document")
            self.vectors = all_vecs[:len(self.chunks)]
            vecs = all_vecs[len(self.chunks):]
        for c in chunks:
            c["id"] = uuid.uuid4().hex[:8]
        self.chunks.extend(chunks)
        self.vectors = vecs if self.vectors is None else np.vstack([self.vectors, vecs])
        self.embedder = backend
        self.files.append({"filename": filename, "kind": kind,
                           "chunks": len(chunks), "added_at": time.time()})
        self.save()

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
        if not len(self.chunks):
            return []

        # Dense half — only when the query can be embedded the same way
        # the chunks were. A query vector from a different backend is not
        # comparable to the stored ones.
        qv = None
        if self.vectors is not None:
            # Compared by family, not by the full identity. The identity
            # carries the model so that a model change forces a re-embed
            # (see add_chunks, where the comparison must stay exact) —
            # but the question here is only "can this query be embedded
            # into the same space as the stored chunks", and the answer
            # to that is the family. Comparing identities here sent a
            # sentence-embedded store through the hashed embedder and
            # returned nothing at all.
            family = _family(self.embedder)
            if family == "gemini":
                vec, backend = embed([query], "retrieval_query")
                qv = vec[0] if _family(backend) == "gemini" else None
            elif family == "sentence":
                vec = _SentenceEmbedder.encode([query])
                qv = vec[0] if vec is not None else None
            else:
                qv = _local_embed([query])[0]

        mat = self.vectors
        if mat is not None and qv is not None:
            # Normalise once so the fusion sees a cosine, whichever
            # backend produced the vectors.
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            mat = mat / norms
            qv = qv / (np.linalg.norm(qv) or 1.0)
        else:
            mat = None

        # Sparse half — exact terms a dense model has no way to hold: a
        # policy number, a surname, an SKU.
        bm25 = self._bm25_index()

        fused = hybrid_search(query, mat, qv, bm25,
                              k=max(k * 3, 12), candidates=30)
        if not fused:
            return []

        # Reranking reads each candidate against the question rather than
        # comparing two vectors built in isolation. Too slow for a
        # corpus, affordable on a shortlist, and it is what moves the
        # right passage from rank six to rank one.
        order = [i for i, _ in fused]
        if CrossEncoderReranker.available():
            texts = [self.chunks[i].get("text", "") for i in order]
            ranked = CrossEncoderReranker.rerank(query, texts, top_k=k)
            order = [order[pos] for pos, _score in ranked]

        scores = dict(fused)
        hits = []
        for i in order[:k]:
            chunk = self.chunks[i]
            # The cosine, where there is one, is what the relevance floor
            # is calibrated against — a fused RRF score has no absolute
            # meaning.
            cosine = float(mat[i] @ qv) if mat is not None and qv is not None \
                else float(scores.get(i, 0.0))
            hits.append({**chunk, "score": cosine,
                         "fusion_score": float(scores.get(i, 0.0))})
        return _filter_by_relevance(hits, self.embedder)

    def _bm25_index(self):
        """Built on first use and rebuilt when the chunks change."""
        signature = len(self.chunks)
        cached = getattr(self, "_bm25_cache", None)
        if cached is not None and cached[0] == signature:
            return cached[1]
        try:
            index = BM25Index([c.get("text", "") for c in self.chunks])
        except Exception:
            logger.warning("could not build the keyword index", exc_info=True)
            return None
        self._bm25_cache = (signature, index)
        return index


def _summary(kb: dict) -> dict:
    """What a list says about a document set."""
    used = [float(kb.get("created_at") or 0.0),
            float((kb.get("report") or {}).get("written_at") or 0.0)]
    used += [float(f.get("added_at") or 0.0) for f in kb.get("files", [])]
    return {"kb_id": kb["kb_id"], "name": kb["name"],
            "files": len(kb.get("files", [])),
            "chunks": len(kb.get("chunks", [])),
            "created_at": used[0],
            # The last time anything was put into it or written from it.
            "used_at": max(used)}


# How many document sets are held in memory at a time. One is its
# passages and a vector for each: tens of megabytes when it is full.
KEEP_LOADED = 24


class RagStore:
    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = base_dir or os.path.join(config.data_dir, "rag")
        os.makedirs(self.base_dir, exist_ok=True)
        self._lock = threading.RLock()
        self._brought: set = set()        # owners whose sets are all here
        # Every set that something is using, by "owner/kb_id", so that two
        # requests never work on two copies of one — and the last few
        # used, which is all that keeps the others from being let go.
        # Each one ever opened used to stay for good, and the cleanup
        # opened everybody's.
        self._cache: "weakref.WeakValueDictionary[str, KnowledgeBase]" = (
            weakref.WeakValueDictionary())
        self._recent: "OrderedDict[str, KnowledgeBase]" = OrderedDict()
        self._summaries: Dict[str, tuple] = {}

    @staticmethod
    def _safe(part: str) -> str:
        if not part or "/" in part or "\\" in part or part in (".", ".."):
            raise ValueError(f"Invalid path segment: {part!r}")
        return part

    def _owner_dir(self, owner: str) -> str:
        d = os.path.join(self.base_dir, self._safe(owner))
        os.makedirs(d, exist_ok=True)
        return d

    def _path(self, owner: str, kb_id: str) -> str:
        return os.path.join(self._owner_dir(owner), f"{self._safe(kb_id)}.json")

    def _bring(self, owner: str) -> None:
        """Have this account's sets on this disk, once per container. The
        vectors follow when a set is opened."""
        if owner not in self._brought:
            kept.bring(os.path.join(self.base_dir, self._safe(owner)),
                       ".json")
            self._brought.add(owner)

    def _ckey(self, owner: str, kb_id: str) -> str:
        return f"{owner}/{kb_id}"

    def create(self, owner: str, name: str) -> KnowledgeBase:
        kb_id = uuid.uuid4().hex[:12]
        kb = KnowledgeBase(kb_id, name, self._path(owner, kb_id))
        kb.owner = owner
        with self._lock:
            kb.save()
            self._hold(self._ckey(owner, kb_id), kb)
        return kb

    def _hold(self, ckey: str, kb: KnowledgeBase) -> None:
        self._cache[ckey] = kb
        self._recent[ckey] = kb
        self._recent.move_to_end(ckey)
        while len(self._recent) > KEEP_LOADED:
            self._recent.popitem(last=False)

    def get(self, owner: str, kb_id: str) -> Optional[KnowledgeBase]:
        ckey = self._ckey(owner, kb_id)
        with self._lock:
            kb = self._cache.get(ckey)
            if kb is None:
                p = self._path(owner, kb_id)
                if not kept.bring_file(p):
                    return None
                kb = KnowledgeBase.load(p)
                kb.path = p
            self._hold(ckey, kb)
            return kb

    def _summary(self, owner: str, kb_id: str) -> Optional[dict]:
        """What a list says about one, without holding the set itself."""
        with self._lock:
            kb = self._cache.get(self._ckey(owner, kb_id))
        if kb is not None:
            return kb.summary()
        path = self._path(owner, kb_id)
        try:
            stamp = os.stat(path).st_mtime_ns
            known = self._summaries.get(path)
            if known is None or known[0] != stamp:
                with open(path, "r", encoding="utf-8") as f:
                    known = (stamp, _summary(json.load(f)))
                self._summaries[path] = known
            return dict(known[1])
        except FileNotFoundError:
            return None          # deleted since it was listed
        except Exception:
            logger.warning("unreadable knowledge base %s/%s", owner, kb_id,
                           exc_info=True)
            return None

    def list(self, owner: str) -> List[dict]:
        out = []
        owner_dir = os.path.join(self.base_dir, self._safe(owner))
        self._bring(owner)
        if not os.path.isdir(owner_dir):
            return out
        for fn in os.listdir(owner_dir):
            if fn.endswith(".json"):
                said = self._summary(owner, fn[:-5])
                if said:
                    out.append(said)
        out.sort(key=lambda x: x["created_at"], reverse=True)
        return out

    def list_all(self) -> List[dict]:
        """Every KB across every owner. Internal use only (cleanup sweep)."""
        out = []
        kept.bring(self.base_dir, ".json")
        if not os.path.isdir(self.base_dir):
            return out
        for owner in sorted(os.listdir(self.base_dir)):
            if os.path.isdir(os.path.join(self.base_dir, owner)):
                for kb in self.list(owner):
                    out.append({**kb, "owner": owner})
        return out

    def delete(self, owner: str, kb_id: str) -> bool:
        with self._lock:
            p = self._path(owner, kb_id)
            held = kept.bring_file(p)
            ckey = self._ckey(owner, kb_id)
            kb = self._cache.pop(ckey, None) or KnowledgeBase(kb_id, "", p)
            self._recent.pop(ckey, None)
            self._summaries.pop(p, None)
            kb.forget()
            return held

    def holds_anything_for(self, owner: str) -> bool:
        owner_dir = os.path.join(self.base_dir, self._safe(owner))
        self._bring(owner)
        return os.path.isdir(owner_dir) and bool(os.listdir(owner_dir))

    def delete_all(self, owner: str) -> List[str]:
        """Remove every knowledge base this account has.

        By filename, without opening them: one that cannot be read has
        to go too, and list() would stop at it.
        """
        owner_dir = os.path.join(self.base_dir, self._safe(owner))
        self._bring(owner)
        if not os.path.isdir(owner_dir):
            return []
        with self._lock:
            removed = [name[:-5] for name in sorted(os.listdir(owner_dir))
                       if name.endswith(".json")]
            for kb_id in removed:
                self.delete(owner, kb_id)
            kept.remove_folder(owner_dir)
            shutil.rmtree(owner_dir)
        return removed


rag_store = RagStore()
