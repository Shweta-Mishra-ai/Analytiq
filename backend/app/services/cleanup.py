"""
services/cleanup.py — deleting what is no longer wanted.

  - datasets and knowledge bases older than DATA_TTL_DAYS;
  - report downloads whose links have expired;
  - what a server that was killed, or a delete the disk refused, left behind:
    half-written files, uploads that never finished, files of datasets that
    no longer exist;
  - with several servers, expired counters and locks in the shared database.

Runs on the schedule (services/jobs.py) and on demand from
POST /api/admin/cleanup.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from app.config import config
from app.services.dataset_store import store as dataset_store
from app.services.wording import count

logger = logging.getLogger(__name__)

# Files nothing points at are kept this long: an upload writes its files
# before its record, and a database restored by mistake can still be put
# right the same day.
LEFTOVER_AGE_SEC = 86400


@dataclass
class CleanupResult:
    datasets_deleted: list[str] = field(default_factory=list)
    kbs_deleted: list[str] = field(default_factory=list)
    leftovers_deleted: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def total_deleted(self) -> int:
        return len(self.datasets_deleted) + len(self.kbs_deleted)


def _rag_store():
    """The shared instance (see delete_client_user in main.py for why a
    fresh one would leave deleted knowledge bases being served); None when
    the knowledge-base packages are not installed."""
    try:
        from app.rag.vector_store import rag_store
        return rag_store
    except ImportError:
        return None


def _storage_is_ours(result: CleanupResult) -> bool:
    """With several servers: whether the files are this database's. Nothing
    is deleted from storage that belongs to another installation. No row here
    points at its files; and where this database is a copy of the other, its
    expired datasets have the same names."""
    from app.services import blobs, db
    if not db.enabled():
        return True
    try:
        if blobs.storage_state() != "another":
            return True
        logger.error("this storage belongs to another installation's database; its "
                     "files are left alone. Check DATABASE_URL and S3_BUCKET.")
        result.errors.append("storage: it belongs to another installation's database, "
                             "so nothing in it was cleaned")
    except Exception as e:
        logger.warning("cleanup: the storage could not be checked", exc_info=True)
        result.errors.append(f"storage: {e}")
    return False


def _sweep_leftovers(result: CleanupResult) -> None:
    from app.services import blobs

    def step(what: str, fn) -> None:
        """One failing step must not keep the others from running."""
        try:
            result.leftovers_deleted += int(fn() or 0)
        except Exception as e:
            logger.warning("cleanup of %s failed", what, exc_info=True)
            result.errors.append(f"{what}: {e}")

    def reports() -> int:
        try:
            from app.mcp_server import sweep_reports
        except ImportError:            # the MCP package is optional
            return 0
        return sweep_reports()

    step("report downloads", reports)
    step("half-written files", lambda: blobs.store().sweep_temporary(LEFTOVER_AGE_SEC))
    step("dataset files", lambda: dataset_store.sweep_orphans(LEFTOVER_AGE_SEC))
    kbs = _rag_store()
    if kbs is not None:
        step("knowledge-base files", lambda: kbs.sweep_orphans(LEFTOVER_AGE_SEC))


def _sweep_old(result: CleanupResult, ttl: int) -> None:
    """Datasets and knowledge bases older than `ttl` days."""
    cutoff = time.time() - ttl * 86400
    for meta in dataset_store.list_all_meta():
        if meta.uploaded_at < cutoff:
            try:
                if dataset_store.delete(meta.owner, meta.dataset_id):
                    result.datasets_deleted.append(meta.dataset_id)
            except Exception as e:
                result.errors.append(f"dataset {meta.dataset_id}: {e}")
    kbs = _rag_store()
    for kb in (kbs.list_all() if kbs is not None else ()):
        if kb.get("created_at", 0) < cutoff:
            try:
                if kbs.delete(kb["owner"], kb["kb_id"]):
                    result.kbs_deleted.append(kb["kb_id"])
            except Exception as e:
                result.errors.append(f"kb {kb.get('kb_id')}: {e}")


def sweep_expired(ttl_days: int | None = None) -> CleanupResult:
    """Delete leftovers, and datasets and knowledge bases older than the
    TTL."""
    from app.services import db
    ttl = ttl_days if ttl_days is not None else config.data_ttl_days
    result = CleanupResult()
    if db.enabled():
        try:
            db.prune()
        except Exception as e:
            logger.warning("cleanup of expired counters failed", exc_info=True)
            result.errors.append(f"expired counters: {e}")
    if _storage_is_ours(result):
        _sweep_leftovers(result)
        if ttl > 0:                    # 0 or negative disables expiry entirely
            _sweep_old(result, ttl)

    if result.total_deleted:
        logger.info(
            "Cleanup: removed %s and %s older than %s",
            count(len(result.datasets_deleted), "dataset"),
            count(len(result.kbs_deleted), "knowledge base"), count(ttl, "day"))
    if result.leftovers_deleted:
        logger.info("Cleanup: removed %s", count(result.leftovers_deleted, "leftover file"))
    if result.errors:
        logger.warning("Cleanup errors: %s", result.errors)
    return result
