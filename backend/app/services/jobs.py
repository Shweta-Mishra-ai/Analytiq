"""
services/jobs.py — work that outlives the request that asked for it.

A report is 3.0 seconds of CPU, measured. Holding that on the request
thread caps throughput at roughly one report per worker per three
seconds, and it is why the load gate added earlier has to refuse people:
there is nowhere to put work except in front of a waiting socket.

More than throughput, though, it is the shape that blocks two features
the product needs. A schedule has nobody to hold a socket open for it.
A share link needs something that already exists to link to. Both want
the same thing: a run that is recorded, does its work away from the
request, and leaves a result behind.

What this is not: a distributed queue. It is a bounded thread pool and a
JSON record per run, in one process. That is the honest size for a
single-container deployment, and the seam is drawn so that swapping the
executor for a real broker later touches this file and nothing else —
callers submit and poll, and never learn how the work was run.

Failure is a first-class outcome. A job that raised is a job with a
status of "failed" and the reason on it, not a log line and a request
that never returns. The request id of whoever submitted it is carried
onto the run, so a failure in a background thread can still be traced
back to the person who asked for it.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import threading
import time
import traceback
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

from app.config import config

logger = logging.getLogger(__name__)

# How many run at once. The work is CPU-bound, so more in flight than
# cores makes each slower without finishing any sooner — the same
# reasoning as the request-side gate, and deliberately the same number.
WORKERS = 2

# How long the record of a finished run is kept. The report it made has
# its own, equal, retention; a record that outlives it only says that
# something which no longer exists was once built.
KEEP_RECORDS_DAYS = 30

# A run that has been going this long has hung. It is marked failed so a
# client polling it gets an answer rather than "running" forever.
MAX_RUNTIME_SECONDS = 900

QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"

# Identifies this process. The pool is in memory, so any job still
# queued or running under a *different* boot id belongs to a process
# that is gone and will never finish it. That is an exact test, where a
# timeout is a guess — see reap_stalled.
BOOT_ID = uuid.uuid4().hex[:12]


@dataclass
class Job:
    job_id: str
    owner: str
    kind: str                    # "report" | "health-report" | "deck"
    dataset_id: str
    status: str = QUEUED
    created_at: float = 0.0
    started_at: float = 0.0
    finished_at: float = 0.0
    artifact_id: str = ""
    error: str = ""
    # The request that asked for this, so a background failure can be
    # traced to the person who triggered it.
    request_id: str = ""
    # Which run of the server accepted this job. See BOOT_ID.
    boot_id: str = ""
    params: Dict = field(default_factory=dict)

    @property
    def terminal(self) -> bool:
        return self.status in (DONE, FAILED)

    @property
    def duration_s(self) -> float:
        if not self.started_at:
            return 0.0
        end = self.finished_at or time.time()
        return round(end - self.started_at, 2)


class JobStore:
    """Job records, owned and on disk so a restart does not lose them."""

    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = base_dir or os.path.join(config.data_dir, "jobs")
        os.makedirs(self.base_dir, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, owner: str, job_id: str) -> str:
        from app.services.artifacts import _safe
        directory = os.path.join(self.base_dir, _safe(owner))
        os.makedirs(directory, exist_ok=True)
        return os.path.join(directory, _safe(job_id) + ".json")

    def save(self, job: Job) -> None:
        from app.services.blobstore import atomic_write as _atomic_write
        with self._lock:
            _atomic_write(self._path(job.owner, job.job_id),
                          json.dumps(asdict(job)).encode("utf-8"))

    def get(self, owner: str, job_id: str) -> Optional[Job]:
        # Whose it is comes from the record, not from where it was
        # found: two names can share a directory. See artifacts._load.
        job = self._read(self._path(owner, job_id))
        return job if job is not None and job.owner == owner else None

    def _read(self, path: str) -> Optional[Job]:
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return Job(**json.load(fh))
        except Exception:
            logger.warning("unreadable job record at %s", path, exc_info=True)
            return None

    def everyone(self) -> List[Job]:
        """Every account's runs. For the timed sweep, never a request."""
        out = []
        for path in sorted(glob.glob(os.path.join(
                glob.escape(self.base_dir), "*", "*.json"))):
            job = self._read(path)
            if job is not None:
                out.append(job)
        return out

    def delete(self, job: Job) -> None:
        with self._lock:
            path = self._path(job.owner, job.job_id)
            if os.path.exists(path):
                os.remove(path)

    def delete_all(self, owner: str) -> int:
        gone = [job for job in self.everyone() if job.owner == owner]
        for job in gone:
            self.delete(job)
        return len(gone)

    def list(self, owner: str, dataset_id: str = "", limit: int = 30) -> List[Job]:
        from app.services.artifacts import _safe
        directory = os.path.join(self.base_dir, _safe(owner))
        if not os.path.isdir(directory):
            return []
        out: List[Job] = []
        for name in os.listdir(directory):
            if not name.endswith(".json"):
                continue
            job = self.get(owner, name[:-5])
            if job is None:
                continue
            if dataset_id and job.dataset_id != dataset_id:
                continue
            out.append(job)
        out.sort(key=lambda j: j.created_at, reverse=True)
        return out[:limit]


store = JobStore()

# What each kind of job actually does. Registered rather than imported
# here so this module does not depend on the report builders — they
# depend on it, which is the direction that keeps the seam clean.
_HANDLERS: Dict[str, Callable] = {}
_TAKES: Dict[str, Callable] = {}


def register(kind: str, handler: Callable,
             takes: Callable[[Dict], Dict] = dict) -> None:
    """handler(job) -> an artifacts.Built, or any (bytes, filename, fmt,
    title). takes(params) -> those a job of this kind can be asked for,
    or ValueError saying what is wrong with them."""
    _HANDLERS[kind] = handler
    _TAKES[kind] = takes


_pool = ThreadPoolExecutor(max_workers=WORKERS,
                           thread_name_prefix="analytiq-job")


def check_kind(kind: str) -> None:
    if kind not in _HANDLERS:
        raise ValueError("There is no job of kind {!r}.".format(kind))


def settings(kind: str, params: Optional[Dict]) -> Dict:
    """What a request asks of a job of this kind, or ValueError.

    Checked when it is asked for: a schedule with something wrong in it
    used to be saved, and to fail at seven on Monday morning. A name with
    an underscore is left out. That is what the server itself says about a
    run, such as the schedule it is for, whose recipients it then emails.
    """
    check_kind(kind)
    return _TAKES.get(kind, dict)({k: v for k, v in (params or {}).items()
                                   if not k.startswith("_")})


def submit(owner: str, kind: str, dataset_id: str,
           params: Optional[Dict] = None) -> Job:
    """Record the run and hand it to the pool. Returns immediately.

    What a job makes is a report like any other and is counted as one,
    whoever asked for it: a button, or a schedule. Raises QuotaExceeded
    if the account has none left this month.
    """
    check_kind(kind)

    from app.services import quota
    from app.services.request_context import current_request_id

    job = Job(job_id=uuid.uuid4().hex[:16], owner=owner, kind=kind,
              dataset_id=dataset_id, created_at=time.time(),
              request_id=current_request_id(), boot_id=BOOT_ID,
              params=dict(params or {}))
    quota.hold(owner, "reports")
    try:
        store.save(job)
        _in_line.add(job)
        _pool.submit(_run_next)
    except BaseException:
        quota.settle(owner, "reports", done=False)
        raise
    logger.info("job %s queued (%s) for %s", job.job_id, kind, owner)
    return job


class _Line:
    """Whose report is built next.

    First come, first served let one account put ten reports in front of
    everybody. The next is for whoever has the fewest being built, and of
    those the one who has gone longest without.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiting: List[Job] = []
        self._building: Counter = Counter()
        self._served: Dict[str, int] = {}
        self._turn = 0

    def add(self, job: Job) -> None:
        with self._lock:
            self._waiting.append(job)

    def take(self) -> Job:
        with self._lock:
            job = min(self._waiting, key=lambda j: (
                self._building[j.owner], self._served.get(j.owner, 0)))
            self._waiting.remove(job)
            self._building[job.owner] += 1
            self._turn += 1
            self._served[job.owner] = self._turn
            return job

    def done(self, job: Job) -> None:
        with self._lock:
            self._building[job.owner] -= 1
            if not self._waiting and not +self._building:
                self._building.clear()
                self._served.clear()


_in_line = _Line()


def _run_next() -> None:
    job = _in_line.take()
    try:
        _run(job)
    finally:
        _in_line.done(job)


def _run(job: Job) -> None:
    from app.services import quota
    from app.services.artifacts import store as artifacts
    from app.services.request_context import bind_request_id

    # The submitting request's id follows the work into the worker
    # thread, so every line this run logs is attributable to the person
    # who asked for it rather than to "analytiq-job-1".
    with bind_request_id(job.request_id):
        job.status = RUNNING
        job.started_at = time.time()
        try:
            store.save(job)
            data, filename, fmt, title, *more = _HANDLERS[job.kind](job)
            if not _still_a_customer(job.owner):
                # The account was closed while this was being built. Its
                # data has been removed; storing the report now would
                # put a piece of it back, for whoever takes the name
                # next to find.
                raise LookupError("The account this was for is closed.")
            art = artifacts.put(
                owner=job.owner, dataset_id=job.dataset_id, kind=job.kind,
                fmt=fmt, data=data, filename=filename, title=title,
                job_id=job.job_id, meta=more[0] if more else None)
            job.artifact_id = art.artifact_id
            job.status = DONE

            # A schedule's whole point is that something arrives, so
            # delivery is part of finishing the job rather than a
            # separate thing that might not happen.
            schedule_id = job.params.get("_schedule_id")
            if schedule_id:
                from app.services.schedules import deliver
                try:
                    outcome = deliver(schedule_id, job.owner, art.artifact_id)
                    logger.info("schedule %s: %s", schedule_id, outcome)
                except Exception:
                    # The report exists; only delivery failed. That is
                    # worth an error and not worth failing the job over,
                    # because the client can still fetch it.
                    logger.error("schedule %s built but could not deliver",
                                 schedule_id, exc_info=True)
            logger.info("job %s finished in %.1fs -> artifact %s",
                        job.job_id, job.duration_s, art.artifact_id)
        except Exception as exc:                          # noqa: BLE001
            job.status = FAILED
            # The message a client sees, not a traceback: the traceback
            # goes to the log, where the request id ties it to this run.
            job.error = _why(exc)[:400]
            logger.error("job %s failed after %.1fs: %s\n%s",
                         job.job_id, job.duration_s, job.error,
                         traceback.format_exc())
            _tell_its_schedule(job, job.error)
        finally:
            quota.settle(job.owner, "reports", done=job.status == DONE)
            job.finished_at = time.time()
            store.save(job)


def _why(exc: Exception) -> str:
    """What went wrong, for whoever asked for the report. Something that
    was written to be read is said as it is; anything else names itself,
    because "'region'" is the whole of what a KeyError has to say."""
    said = str(getattr(exc, "detail", "") or exc)
    if isinstance(exc, KeyError) or " " not in said:
        return "{}: {}".format(type(exc).__name__, said)
    return said


def _tell_its_schedule(job: Job, why: str, again: bool = True) -> None:
    """Nobody is watching a scheduled run, so its schedule has to say
    what became of it. Never the reason a job's own record is lost."""
    if not job.params.get("_schedule_id"):
        return
    from app.services.schedules import not_made
    try:
        not_made(job.owner, job.params["_schedule_id"],
                 job.params.get("_period", ""), why, again)
    except Exception:
        logger.error("could not note on schedule %s that job %s failed",
                     job.params["_schedule_id"], job.job_id, exc_info=True)


def _still_a_customer(owner: str) -> bool:
    from app.services.auth import LOCAL_OWNER
    from app.services.user_store import user_store
    return owner == LOCAL_OWNER or user_store.exists(owner)


_ABANDONED = ("This run stopped without finishing — the server was "
              "probably restarted while it was working. Start it again.")


def reap_all() -> int:
    """Every account's stranded runs.

    The list endpoint reaps the account doing the listing, which covers
    anyone who comes back for their report. It does not cover a job a
    *schedule* started: nobody is polling that one, so without this it
    would sit at "queued" in the record for ever and the schedule would
    keep reporting that as its last outcome.

    Also where old records are dropped. Every report leaves one behind,
    nothing removed them, and listing an account's runs reads them all.
    """
    reaped = 0
    cutoff = time.time() - KEEP_RECORDS_DAYS * 86400
    for job in store.everyone():
        if job.terminal and job.created_at < cutoff:
            store.delete(job)
        else:
            reaped += _reap(job)
    return reaped


def reap_stalled(owner: str) -> int:
    """Mark as failed any run that nothing will ever finish.

    Two distinct cases, and only one of them is a timeout:

    *Left by a previous process.* The pool lives in memory, so a job
    still queued or running under an older boot id died with the process
    that accepted it. A job killed while it was merely queued never got
    a started_at, so a runtime timeout would never notice it and the
    client would poll "queued" forever. The boot id settles it exactly.

    *Hung in this process.* Still the current boot, but running far
    longer than any real report takes.

    Checked when jobs are listed, which is when it matters and costs
    nothing.
    """
    return sum(_reap(job) for job in store.list(owner, limit=100))


def reap(job: Job) -> Job:
    """The single-job form, for the poll route.

    Polling one job by id is how a client actually waits for a report,
    so the check has to happen there too — reaping only on the list
    endpoint would leave the one caller who cares reading "running"
    forever.
    """
    _reap(job)
    return job


def _reap(job: Job) -> bool:
    """Fail `job` in place if nothing will ever finish it. True if it
    was changed."""
    if job.terminal:
        return False
    now = time.time()
    stale_boot = job.boot_id != BOOT_ID
    hung = (job.status == RUNNING and job.started_at
            and now - job.started_at > MAX_RUNTIME_SECONDS)
    if not (stale_boot or hung):
        return False
    job.status = FAILED
    job.error = _ABANDONED
    job.finished_at = now
    store.save(job)
    # Not again if it hung: the first one is still in the way.
    _tell_its_schedule(job, "it stopped without finishing", again=stale_boot)
    return True
