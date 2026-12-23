"""
services/retention.py — how long an account's data stays.

There was one period for everybody. DATA_TTL_DAYS after a file arrived it
was deleted, for a customer who had paid that morning as much as for one
who never had, and nothing had told either of them: the account page said
that data "stays where it is".

A plan somebody pays for keeps what it holds for as long as it is in
force. Without one, data goes a fixed time after it arrived — or after
the plan that was keeping it ended, so that the first day without a plan
is not the day somebody's work is deleted.

Everything that says when something goes, and the sweep that takes it,
asks here.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, Iterable, Optional, Set

from app.config import config
from app.services import plans, quota

logger = logging.getLogger(__name__)

DAY = 86400.0


def days_for(owner: str) -> int:
    """How long this account's data is kept after it arrives, in days. 0
    is until somebody deletes it."""
    if config.is_metered:
        return plans.days_kept(quota.plan_for(owner))
    return max(int(config.data_ttl_days), 0)


def nobodys(owner: str) -> bool:
    """Data on file under a name no account has.

    What that was promised cannot be known, so it is not deleted. An
    accounts file lost in a move, or restored a day late, would otherwise
    cost every paying customer everything at the next sweep. An operator
    can remove it by name.
    """
    from app.services.auth import LOCAL_OWNER
    from app.services.user_store import user_store
    return (config.is_metered and owner != LOCAL_OWNER
            and not user_store.exists(owner))


def removed_at(owner: str, arrived_at: float,
               ttl_days: Optional[int] = None) -> float:
    """When something of this account's that arrived then is deleted, or
    0.0 if only a person deletes it."""
    from app.services.user_store import user_store

    days = config.data_ttl_days if ttl_days is None else ttl_days
    if days <= 0 or nobodys(owner):
        return 0.0
    since = 0.0
    if config.is_metered:
        if quota.plan_for(owner).keeps_data:
            return 0.0
        user = user_store.get(owner)
        since = user.plan_since if user else 0.0
    return max(float(arrived_at), since) + days * DAY


def _scheduled(owner: str) -> Set[str]:
    """The datasets a schedule of this account's will read again."""
    from app.services import schedules

    mine = [s for s in schedules.store.list(owner) if s.enabled]
    paused = schedules.paused(owner, mine) if mine else {}
    return {s.dataset_id for s in mine if s.schedule_id not in paused}


def datasets_due(owner: str, metas: Iterable,
                 ttl_days: Optional[int] = None) -> Dict[str, float]:
    """When each of these datasets is deleted, by id. 0.0 for one that is
    not: a report somebody is expecting on Monday is made from it."""
    due = {m.dataset_id: removed_at(owner, m.uploaded_at, ttl_days)
           for m in metas}
    if any(due.values()):
        for ds_id in _scheduled(owner) & set(due):
            due[ds_id] = 0.0
    return due


def described(owner: str, meta) -> dict:
    """The same, in words, for a report's governance record. It is read by
    a client of the account's, so it says nothing about plans."""
    from app.services.artifacts import DEFAULT_RETENTION_DAYS

    reports = (" Reports made from it are deleted {} days after they are "
               "made, or when the last link to them expires if that is "
               "later.".format(DEFAULT_RETENTION_DAYS))
    days = days_for(owner)
    when = datasets_due(owner, [meta])[meta.dataset_id] if meta else 0.0
    if when:
        day = datetime.fromtimestamp(when).strftime("%d %B %Y").lstrip("0")
        note = "This dataset is deleted automatically on {}".format(day)
        if abs(when - (float(meta.uploaded_at) + days * DAY)) < 1:
            note += ", {} days after it was uploaded".format(days)
        return {"retention_days": days, "retention": "Until " + day,
                "retention_note": note + "." + reports}
    if days and not nobodys(owner):
        return {"retention": "While reports are scheduled from it",
                "retention_note": "This dataset is kept for as long as "
                "reports are scheduled from it, and deleted after that."
                + reports}
    return {"retention": "Until deleted",
            "retention_note": "This dataset is kept until whoever uploaded "
                              "it deletes it." + reports}
