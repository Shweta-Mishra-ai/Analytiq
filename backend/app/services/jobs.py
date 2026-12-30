"""
services/jobs.py — the work done on a schedule, whoever is using the app.

  cleanup    delete expired data, dead links and leftovers    CLEANUP_INTERVAL_HOURS
  backup     keep a snapshot of everything                    BACKUP_EVERY_HOURS
  payments   credit payments whose buyer never came back,
             issue invoices that could not be issued          hourly
  credits    give back what was taken for work that ended
             with its server                                  every ten minutes

One server keeps its own clock. With several, all of them ask and the shared
database lets one do the job (db.run_when_due), so a snapshot is taken once
and not once per server. Either way a job that fails is tried again within
the hour, not when it is next due.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

from app.config import config
from app.services import db

logger = logging.getLogger(__name__)

RETRY_SEC = 3600
CHECK_EVERY_SEC = 600


@dataclass(frozen=True)
class Job:
    name: str
    every: Callable[[], float]                     # seconds between runs; 0 = off
    run: Callable[[], Any]                         # False: could not be done now
    last: Callable[[], float] = lambda: 0.0        # when it last ran, if that can be seen


def _cleanup() -> None:
    from app.services.cleanup import sweep_expired
    sweep_expired()


def _backup() -> bool:
    from app.services.backups import take_backup
    return take_backup() is not None


def _last_backup() -> float:
    from app.services.backups import newest
    return newest()


def _payments() -> None:
    from app.services.billing import catch_up
    catch_up()


def _credits() -> None:
    from app.services.credits import credit_store
    credit_store.give_back_lost()


JOBS: List[Job] = [
    Job("cleanup", lambda: max(config.cleanup_interval_hours, 0.1) * 3600, _cleanup),
    # From the newest snapshot, so a restart neither takes one nor puts the
    # next one off.
    Job("backup", lambda: config.backup_every_hours * 3600, _backup, _last_backup),
    Job("payments", lambda: 3600.0, _payments),
    Job("credits", lambda: float(CHECK_EVERY_SEC), _credits),
]

_due: Dict[str, float] = {}                        # one server's clock


def _run_when_due_here(job: Job, every: float) -> bool:
    """db.run_when_due, for a server on its own."""
    started = time.time()
    if job.name not in _due:
        _due[job.name] = job.last() + every
    if started < _due[job.name]:
        return False
    _due[job.name] = started + min(RETRY_SEC, every)
    if job.run() is not False:
        _due[job.name] = started + every
    return True


def run_if_due(job: Job) -> bool:
    """Run `job` if it is due. True if it ran here."""
    every = job.every()
    if every <= 0:
        return False
    if db.enabled():
        return db.run_when_due(job.name, every, job.run, lease=RETRY_SEC)
    return _run_when_due_here(job, every)


async def _loop(job: Job) -> None:
    while True:
        try:
            # Off the event loop: these read and write whole directories, and
            # every request would wait for them.
            await asyncio.to_thread(run_if_due, job)
        except Exception:
            logger.exception("scheduled %s failed; it will be tried again", job.name)
        await asyncio.sleep(CHECK_EVERY_SEC)


def start() -> List["asyncio.Task"]:
    """Start the schedule on the running event loop; cancel the tasks to
    stop it."""
    return [asyncio.create_task(_loop(job), name="job-" + job.name) for job in JOBS]
