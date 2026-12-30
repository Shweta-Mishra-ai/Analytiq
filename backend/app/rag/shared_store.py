"""
rag/shared_store.py — knowledge bases for several servers (services/db.py).

The `knowledge_bases` table holds each one's name, counts and revision, and
the name of the file with its passages and vectors: a signed file in the blob
store, written once per revision and never changed. Adding a document writes
a new file and points the row at it, provided the row is still at the
revision the change was made from; otherwise the change is made again on top
of what another server stored (KnowledgeBase._update). So two servers taking
uploads to one knowledge base never lose either.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import replace
from typing import Dict, List, Optional

from fastapi import HTTPException
from sqlalchemy import delete, func, insert, select, update

from app.rag.vector_store import (LOCAL_INDEX, KbGone, KnowledgeBase, RagStore, _reindexed,
                                  _Version)
from app.services import blobs, db

logger = logging.getLogger(__name__)


class SharedKnowledgeBase(KnowledgeBase):

    def __init__(self, store: "SharedRagStore", owner: str, kb_id: str, name: str = ""):
        super().__init__(kb_id, name, "")
        self.owner = owner
        self._store = store

    def _row(self):
        t = db.knowledge_bases
        with db.transaction(self._store.eng()) as c:
            return c.execute(self._mine(select(t))).first()

    def _mine(self, stmt):
        t = db.knowledge_bases
        return stmt.where(t.c.owner == self.owner).where(t.c.kb_id == self.kb_id)

    def _stored_revision(self) -> Optional[str]:
        row = self._row()
        return row.revision if row is not None else None

    def _fetch(self) -> None:
        last = ""
        for _ in range(6):
            row = self._row()
            if row is None:
                raise KbGone()
            try:
                held = blobs.load_signed(self._store.blobs(), row.blob_key, self._store.eng())
            except FileNotFoundError:
                if row.revision == last:
                    # Nobody is changing it, and its file is not there.
                    logger.error("the file of knowledge base %s/%s is missing from storage",
                                 self.owner, self.kb_id)
                    raise HTTPException(410, "This knowledge base's content is no longer in "
                                             "storage. Delete it and upload the files again.")
                last = row.revision
                continue                  # replaced since the row was read: look again
            local_index = held.pop("local_index", 1)
            self.name, self.created_at = row.name, row.created_at
            self._v = _reindexed(_Version(**held, revision=row.revision), local_index)
            return
        raise HTTPException(503, "This knowledge base is being changed right now. Please try "
                                 "again in a moment.", headers={"Retry-After": "2"})

    def _put(self, v: _Version, expected: Optional[str]) -> Optional[_Version]:
        t = db.knowledge_bases
        revision = uuid.uuid4().hex
        key = "{}/{}/{}.pkl".format(self.owner, self.kb_id, revision)
        size = blobs.dump_signed(self._store.blobs(), key, {
            "chunks": v.chunks, "vectors": v.vectors, "embedder": v.embedder,
            "files": v.files, "local_index": LOCAL_INDEX}, self._store.eng())
        row = {"name": self.name[:200], "created_at": self.created_at, "revision": revision,
               "blob_key": key, "files": len(v.files), "chunks": len(v.chunks), "bytes": size}

        def swap(c) -> tuple[bool, str]:
            """(stored?, the file it replaces)"""
            now = c.execute(self._mine(select(t.c.revision, t.c.blob_key))
                            .with_for_update()).first()
            if now is None:
                if v.revision:
                    raise KbGone()
                c.execute(insert(t).values(owner=self.owner, kb_id=self.kb_id, **row))
                return True, ""
            if expected is not None and now.revision != expected:
                return False, ""
            c.execute(self._mine(update(t)).values(**row))
            return True, now.blob_key
        try:
            stored, old = db.atomic(swap, self._store.eng())
        except BaseException:
            self._take_back(key)
            raise
        if not stored:
            self._store.drop(key)
            return None
        if old:
            self._store.drop(old)
        return replace(v, revision=revision)

    def _take_back(self, key: str) -> None:
        """Delete the file of a change that failed, unless the row points at
        it after all: when the connection breaks during a commit, the change
        may have been made. While the database cannot say, the file stays for
        the cleanup."""
        try:
            row = self._row()
        except Exception:
            logger.warning("%s stays until the cleanup", key, exc_info=True)
            return
        if row is None or row.blob_key != key:
            self._store.drop(key)


class SharedRagStore(RagStore):
    shared = True

    def __init__(self, engine=None, blob_store: Optional[blobs.BlobStore] = None):
        self._engine = engine
        self._blobs = blob_store
        self._init_memory()

    def eng(self):
        return self._engine or db.engine()

    def blobs(self) -> blobs.BlobStore:
        if self._blobs is None:
            self._blobs = blobs.folder("rag")
        return self._blobs

    def drop(self, key: str) -> None:
        """Delete a file nothing points at. Failing to only leaves an orphan
        for sweep_orphans."""
        try:
            self.blobs().delete(key)
        except Exception:
            logger.warning("could not delete %s; the cleanup will", key, exc_info=True)

    def _handle(self, owner: str, kb_id: str, name: str = "") -> KnowledgeBase:
        return SharedKnowledgeBase(self, self._safe(owner), self._safe(kb_id), name)

    def create(self, owner: str, name: str) -> KnowledgeBase:
        kb = self._handle(owner, uuid.uuid4().hex[:12], name)
        kb.save()
        self._remember(kb)
        return kb

    def _entries(self, owner: Optional[str]) -> List[dict]:
        t = db.knowledge_bases
        stmt = select(t).order_by(t.c.created_at.desc())
        if owner is not None:
            stmt = stmt.where(t.c.owner == self._safe(owner))
        with db.transaction(self.eng()) as c:
            return [{"kb_id": r.kb_id, "name": r.name, "files": r.files, "chunks": r.chunks,
                     "created_at": r.created_at, "owner": r.owner} for r in c.execute(stmt)]

    def list(self, owner: str) -> List[dict]:
        return [{k: v for k, v in e.items() if k != "owner"} for e in self._entries(owner)]

    def list_all(self) -> List[dict]:
        return self._entries(None)

    def delete(self, owner: str, kb_id: str) -> bool:
        if not self._valid(owner, kb_id):
            return False
        self._forget(owner, kb_id)
        kb = self._handle(owner, kb_id)
        existed = db.atomic(lambda c: c.execute(
            kb._mine(delete(db.knowledge_bases))).rowcount > 0, self.eng())
        # The row first: with it gone the knowledge base no longer exists, and
        # files a failed delete leaves behind are collected later.
        try:
            self.blobs().delete_prefix(f"{owner}/{kb_id}/")
        except Exception:
            logger.warning("could not delete the files of %s/%s; the cleanup will",
                           owner, kb_id, exc_info=True)
        return existed

    def bytes_stored(self, owner: str) -> int:
        return self.held_by([self._safe(owner)])[owner]

    def held_by(self, owners: List[str]) -> Dict[str, int]:
        t = db.knowledge_bases
        with db.transaction(self.eng()) as c:
            rows = c.execute(select(t.c.owner, func.sum(t.c.bytes))
                             .where(t.c.owner.in_(owners)).group_by(t.c.owner)).all()
        return {**dict.fromkeys(owners, 0), **{o: int(size) for o, size in rows}}

    def sweep_orphans(self, older_than: float = 86400) -> int:
        """Delete files no knowledge base points at: left by a server that
        stopped half way through a change, or by a delete storage refused."""
        t = db.knowledge_bases
        files = self.blobs().list("")
        with db.transaction(self.eng()) as c:
            live = {r.blob_key for r in c.execute(select(t.c.blob_key))}
        cutoff = time.time() - older_than
        stale = [b.key for b in files if b.key not in live and b.mtime <= cutoff]
        for key in stale:
            self.drop(key)
        return len(stale)
