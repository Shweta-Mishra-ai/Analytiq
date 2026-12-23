"""
services/cleanup.py — storage lifecycle for uploaded datasets and RAG
knowledge bases.

Without this, `DatasetStore`/`RagStore` write to disk forever with no
expiry — fine for a demo, but a real deployment needs old data to age
out automatically. When something's time is up is not decided here but in
retention.py: `DATA_TTL_DAYS` after it arrived, unless the account's plan
keeps it.

Runs on a background loop from app startup (see main.py's lifespan)
and can also be triggered on demand via POST /api/admin/cleanup.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from app.config import config
from app.services import retention
from app.services.dataset_store import store as dataset_store

logger = logging.getLogger(__name__)


@dataclass
class CleanupResult:
    datasets_deleted: list[str] = field(default_factory=list)
    kbs_deleted: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def total_deleted(self) -> int:
        return len(self.datasets_deleted) + len(self.kbs_deleted)


def sweep_expired(ttl_days: int | None = None) -> CleanupResult:
    """Delete the datasets and document sets whose time is up, as
    services/retention.py tells it. Synchronous and safe to call directly
    (e.g. from a test or an admin endpoint) as well as from the
    background loop."""
    ttl = ttl_days if ttl_days is not None else config.data_ttl_days
    result = CleanupResult()
    if ttl <= 0:
        return result  # 0 or negative disables expiry entirely

    # The stores the API reads from, not second ones over the same
    # folders: they keep things in memory, so deleting behind their back
    # left an expired document set answering questions until the next
    # restart.
    from app.services.schedules import store as schedules
    try:
        from app.rag.vector_store import rag_store
        document_sets = rag_store.list_all()
    except ImportError:
        document_sets = []  # RAG deps not installed in this environment

    now = time.time()
    orphans = set()

    by_owner: dict[str, list] = {}
    for meta in dataset_store.list_all_meta():
        by_owner.setdefault(meta.owner, []).append(meta)
    for owner, metas in by_owner.items():
        if retention.nobodys(owner):
            orphans.add(owner)
            continue
        try:
            due = retention.datasets_due(owner, metas, ttl)
        except Exception as e:
            result.errors.append(f"datasets of {owner}: {e}")
            continue
        for ds_id, when in due.items():
            if not when or now < when:
                continue
            try:
                if dataset_store.delete(owner, ds_id):
                    result.datasets_deleted.append(ds_id)
                # Whatever still reads it was paused, and could only fail
                # from now on.
                schedules.delete_all(owner, ds_id)
            except Exception as e:
                result.errors.append(f"dataset {ds_id}: {e}")

    for kb in document_sets:
        if retention.nobodys(kb["owner"]):
            orphans.add(kb["owner"])
            continue
        try:
            when = retention.removed_at(kb["owner"], kb["used_at"], ttl)
            if when and now >= when and rag_store.delete(kb["owner"],
                                                         kb["kb_id"]):
                result.kbs_deleted.append(kb["kb_id"])
        except Exception as e:
            result.errors.append(f"kb {kb.get('kb_id')}: {e}")

    if orphans:
        logger.warning(
            "Cleanup: there is data on file for %d name(s) that no account "
            "has (%s). It is not swept. If the accounts file was lost, put "
            "it back; if these are closed accounts, DELETE "
            "/api/admin/users/<name> removes what is left of one.",
            len(orphans), ", ".join(sorted(orphans)[:10]))
    if result.total_deleted:
        logger.info(
            f"Cleanup: removed {len(result.datasets_deleted)} dataset(s) and "
            f"{len(result.kbs_deleted)} knowledge base(s) whose time was up")
    if result.errors:
        logger.warning(f"Cleanup errors: {result.errors}")
    return result


async def cleanup_loop(interval_hours: float | None = None) -> None:
    """Background task: sweep on startup, then every `interval_hours`.
    Cancelled cleanly on app shutdown (see main.py lifespan)."""
    interval = interval_hours if interval_hours is not None \
        else config.cleanup_interval_hours
    while True:
        try:
            # On a thread: it opens everybody's metadata, and everybody
            # else's requests were waiting for it.
            await asyncio.to_thread(sweep_expired)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Scheduled cleanup sweep failed")
        await asyncio.sleep(max(interval, 0.1) * 3600)
