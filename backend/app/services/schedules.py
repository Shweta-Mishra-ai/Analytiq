"""
services/schedules.py — a report that arrives without anyone asking.

The difference between a tool someone opens and a service they rely on
is whether it shows up on its own. Everything needed for that now
exists — a run that survives the request, a result with an identity, a
link that reaches someone without an account — so a schedule is a small
thing on top rather than a feature of its own.

Deliberately modest:

**Cadences, not cron.** Daily, weekly and monthly. A cron expression is
more expressive and nobody outside engineering can read one, and the
person setting this up is the analyst who wants Monday numbers on
Monday.

**The tick is idempotent.** A schedule records the period it last ran
for, not the last time it ran, so a restart, a slow tick, or two ticks
in the same minute produce one report — not none and not three.

**Missed windows are not backfilled.** A server that was down for a week
does not wake up and send seven reports. It sends the current one, which
is what anybody wanted.

**Delivery degrades honestly.** With SMTP configured, the link is
emailed. Without it, the report is still built and still waiting on the
Reports page, and the schedule says so rather than silently doing
nothing — a schedule that quietly produces no output is worse than no
schedule.

**The hour is the customer's.** "Monday at 07:00" is Monday at 07:00
where they are. The server is usually on UTC, and a report promised for
seven in the morning in Mumbai was arriving after lunch.

**The first one waits for its time too.** A schedule set up on a
Wednesday for every Monday starts on Monday. It used to owe a report the
moment it was saved, and the client had it in their inbox within five
minutes, while whoever set it up was still looking at the form.

**A plan that ends pauses, it does not delete.** A schedule the plan has
no room for stops and says so. It carries on by itself the day the plan
has room for it again.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from app.config import config

logger = logging.getLogger(__name__)

CADENCES = ("daily", "weekly", "monthly")

# A schedule is for the people around one table, not for a mailing list.
MAX_RECIPIENTS = 25

# As forgiving as the one at signup, except about the characters that
# mean something in the "To" line of an email.
_ADDRESS = re.compile(r'[^@\s,;:<>"]+@[^@\s,;:<>"]+\.[^@\s,;:<>"]+')


@dataclass
class Schedule:
    schedule_id: str
    owner: str
    dataset_id: str
    kind: str = "health-report"
    cadence: str = "weekly"
    hour: int = 7                    # on the clock of `timezone`
    timezone: str = ""               # "Asia/Kolkata"; "" is the server's
    recipients: List[str] = field(default_factory=list)
    enabled: bool = True
    created_at: float = 0.0
    # The PERIOD last produced ("2026-W37"), not the timestamp of the
    # last run: this is what makes a tick idempotent across restarts.
    last_period: str = ""
    # The period that was given a second try because the first one came
    # to nothing. Two is all any period gets: the report may be what
    # brought the server down.
    retried_period: str = ""
    last_run_at: float = 0.0
    last_status: str = ""
    last_artifact_id: str = ""
    params: Dict = field(default_factory=dict)


def _zone(name: str) -> Optional[ZoneInfo]:
    """The time zone called this, or None if there is no such thing."""
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        return None


def clock(s: Schedule, now: Optional[datetime] = None) -> datetime:
    """What the time is where this schedule's owner is."""
    now = now or datetime.now()
    zone = _zone(s.timezone) if s.timezone else None
    return now.astimezone(zone) if zone else now


def period_key(cadence: str, when: Optional[datetime] = None) -> str:
    """The window a moment belongs to. Two moments in one window share
    a key, which is the whole mechanism against double-sending."""
    now = when or datetime.now()
    if cadence == "daily":
        return now.strftime("%Y-%m-%d")
    if cadence == "monthly":
        return now.strftime("%Y-%m")
    iso = now.isocalendar()
    return "{}-W{:02d}".format(iso[0], iso[1])


class ScheduleStore:
    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = base_dir or os.path.join(config.data_dir, "schedules")
        os.makedirs(self.base_dir, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, owner: str, schedule_id: str) -> str:
        from app.services.artifacts import _safe
        directory = os.path.join(self.base_dir, _safe(owner))
        os.makedirs(directory, exist_ok=True)
        return os.path.join(directory, _safe(schedule_id) + ".json")

    def save(self, s: Schedule) -> None:
        from app.services.blobstore import atomic_write as _atomic_write
        with self._lock:
            _atomic_write(self._path(s.owner, s.schedule_id),
                          json.dumps(asdict(s)).encode("utf-8"))

    def edit(self, owner: str, schedule_id: str,
             only_if: Optional[Callable[[Schedule], bool]] = None,
             **changes) -> Optional[Schedule]:
        """Change part of a schedule. None, and no change, if it is gone
        or `only_if` says no to it as it stands.

        Read and written in one go. A report takes a while to build, and
        writing back the schedule as it was when that began would bring
        back one its owner had removed in the meantime.
        """
        with self._lock:
            s = self.get(owner, schedule_id)
            if s is None or (only_if and not only_if(s)):
                return None
            s = replace(s, **changes)
            self.save(s)
            return s

    def add(self, s: Schedule) -> None:
        """Keep a new schedule, or raise QuotaExceeded if the plan has no
        room for it."""
        from app.services import quota
        with self._lock:
            quota.check_room(s.owner, "scheduled_reports",
                             len(self.list(s.owner)))
            self.save(s)

    def get(self, owner: str, schedule_id: str) -> Optional[Schedule]:
        # Whose it is comes from the record, not from where it was
        # found: two names can share a directory. See artifacts._load.
        s = self._read(self._path(owner, schedule_id))
        return s if s is not None and s.owner == owner else None

    def _read(self, path: str) -> Optional[Schedule]:
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return Schedule(**json.load(fh))
        except Exception:
            logger.warning("unreadable schedule at %s", path, exc_info=True)
            return None

    def list(self, owner: str) -> List[Schedule]:
        from app.services.artifacts import _safe
        directory = os.path.join(self.base_dir, _safe(owner))
        if not os.path.isdir(directory):
            return []
        out = []
        for name in os.listdir(directory):
            if name.endswith(".json"):
                s = self.get(owner, name[:-5])
                if s:
                    out.append(s)
        return sorted(out, key=lambda s: s.created_at, reverse=True)

    def everyone(self) -> List[Schedule]:
        """Every account's schedules. For the timed loop, never a request."""
        found = (self._read(path) for path in sorted(glob.glob(os.path.join(
            glob.escape(self.base_dir), "*", "*.json"))))
        return [s for s in found if s is not None]

    def delete(self, owner: str, schedule_id: str) -> bool:
        with self._lock:
            if self.get(owner, schedule_id) is None:
                return False
            os.remove(self._path(owner, schedule_id))
            return True

    def delete_all(self, owner: str, dataset_id: str = "") -> int:
        """Remove an account's schedules, or those on one dataset."""
        return sum(self.delete(owner, s.schedule_id)
                   for s in self.list(owner)
                   if not dataset_id or s.dataset_id == dataset_id)


store = ScheduleStore()


def create(owner: str, dataset_id: str, kind: str = "health-report",
           cadence: str = "weekly", hour: int = 7,
           recipients: Optional[List[str]] = None,
           params: Optional[Dict] = None, timezone: str = "") -> Schedule:
    """Raises ValueError for one that could never work, and QuotaExceeded
    for one the plan has no room for."""
    from app.services import report_jobs    # noqa: F401  names the kinds
    from app.services.jobs import check_kind

    if cadence not in CADENCES:
        raise ValueError("Cadence must be one of: {}.".format(
            ", ".join(CADENCES)))
    check_kind(kind)
    timezone = str(timezone or "").strip()
    if timezone and _zone(timezone) is None:
        raise ValueError("{!r} is not a time zone this server knows."
                         .format(timezone[:60]))
    s = Schedule(schedule_id=uuid.uuid4().hex[:12], owner=owner,
                 dataset_id=dataset_id, kind=kind, cadence=cadence,
                 hour=max(0, min(int(hour), 23)), timezone=timezone,
                 recipients=_addresses(recipients),
                 created_at=time.time(), params=dict(params or {}))
    if due(s):
        s.last_period = period_key(cadence, clock(s))
    store.add(s)
    logger.info("schedule %s created (%s %s) for %s",
                s.schedule_id, cadence, kind, owner)
    return s


def _addresses(wanted: Optional[List[str]]) -> List[str]:
    """Who to email, each once, or ValueError naming the one that is not
    an address. Better said now than by a report that never arrives."""
    out: Dict[str, str] = {}
    for entry in wanted or []:
        address = str(entry or "").strip()
        if not address:
            continue
        if not _ADDRESS.fullmatch(address):
            raise ValueError("{!r} is not an email address.".format(
                address[:80]))
        out.setdefault(address.lower(), address)
    if len(out) > MAX_RECIPIENTS:
        raise ValueError("A schedule can email up to {} people, and that is "
                         "{}.".format(MAX_RECIPIENTS, len(out)))
    return list(out.values())


def _promised(s: Schedule, now: datetime) -> datetime:
    """When the report of the window `now` falls in is promised for:
    that day, that week's Monday or the first of that month."""
    at = now.replace(hour=s.hour, minute=0, second=0, microsecond=0)
    if s.cadence == "weekly":
        return at - timedelta(days=at.weekday())
    if s.cadence == "monthly":
        return at.replace(day=1)
    return at


def due(s: Schedule, now: Optional[datetime] = None) -> bool:
    """Whether this schedule owes a report for the current window."""
    now = clock(s, now)
    return (s.enabled and now >= _promised(s, now)
            and s.last_period != period_key(s.cadence, now))


def next_run(s: Schedule, now: Optional[datetime] = None) -> datetime:
    """When it will next produce something — shown in the UI, because a
    schedule whose next run you cannot see is one you do not trust."""
    now = clock(s, now)
    if due(s, now):
        return now
    this = _promised(s, now)
    if this > now:
        return this
    if s.cadence == "monthly":
        return (this + timedelta(days=32)).replace(day=1)
    return this + timedelta(days=7 if s.cadence == "weekly" else 1)


def paused(owner: str, mine: List[Schedule]) -> Dict[str, str]:
    """The schedules this account's plan is holding back: {id: why}.

    A plan ends, or is moved down, and the schedules made on it are still
    there. The oldest carry on. Which of them matters most is not ours to
    guess, and the first one set up is the likeliest to have somebody
    waiting for it.
    """
    from app.services import quota

    plan = quota.plan_for(owner)
    room = plan.scheduled_reports
    out: Dict[str, str] = {}
    if room is not None and len(mine) > room:
        why = quota.no_room(plan, "scheduled_reports", len(mine))
        oldest_first = sorted(
            mine, key=lambda s: (s.created_at, s.schedule_id))
        out = {s.schedule_id: why for s in oldest_first[room:]}

    spent = quota.used_up(owner, "reports")
    if spent:
        for s in mine:
            out.setdefault(s.schedule_id, spent)
    return out


def run_due(now: Optional[datetime] = None,
            only_owner: str = "") -> int:
    """Submit a job for every schedule that owes one. Returns how many.

    `only_owner` narrows the sweep to one account. The timed loop runs
    every account, because that is its job; a tick driven from the API
    by a signed-in client runs only theirs, so one tenant pressing a
    button cannot consume another tenant's window or spend their CPU.
    """
    accounts: Dict[str, List[Schedule]] = {}
    for s in store.list(only_owner) if only_owner else store.everyone():
        accounts.setdefault(s.owner, []).append(s)

    started = 0
    for owner, mine in accounts.items():
        try:
            waiting = paused(owner, mine)
            for s in mine:
                if s.schedule_id not in waiting and due(s, now):
                    started += _start(s, now)
        except Exception:                                  # noqa: BLE001
            # Whatever is wrong with one account's schedules, the next
            # account's client is still expecting a report this morning.
            logger.error("could not run the schedules of %s", owner,
                         exc_info=True)
    if started:
        logger.info("%d scheduled report(s) started", started)
    return started


def _start(s: Schedule, now: Optional[datetime]) -> bool:
    """Queue this window's report. Whether it was queued.

    The period is claimed BEFORE the job is submitted. A tick that
    crashes between claiming and submitting loses one report; the other
    order sends two, and a client who receives the same report twice
    stops trusting the ones that arrive.

    Nothing is written after a job is under way: a quick one has already
    said how it ended by then.
    """
    from app.services.jobs import submit
    from app.services.quota import QuotaExceeded

    period = period_key(s.cadence, clock(s, now))
    if store.edit(s.owner, s.schedule_id,
                  only_if=lambda latest: latest.last_period != period,
                  last_period=period, last_run_at=time.time(),
                  last_status="queued") is None:
        return False         # removed, or started by somebody else, just now
    try:
        submit(s.owner, s.kind, s.dataset_id,
               {**s.params, "_schedule_id": s.schedule_id,
                "_period": period})
        return True
    except QuotaExceeded as e:
        status = "paused: {}".format(e)
    except Exception as exc:                               # noqa: BLE001
        status = "failed: {}".format(exc)
        logger.error("schedule %s could not start: %s",
                     s.schedule_id, exc,
                     exc_info=status[:300] != s.last_status)

    # The window is claimed before submitting so a crash mid-tick cannot
    # double-send. A submit that RAISED is a different thing: nothing was
    # queued, so holding the claim would mean this schedule silently
    # skips the whole week over a transient failure, or over a limit that
    # an upgrade lifts this afternoon. Give it back.
    store.edit(s.owner, s.schedule_id, last_period=s.last_period,
               last_run_at=s.last_run_at, last_status=status[:300])
    return False


def not_made(owner: str, schedule_id: str, period: str, why: str,
             again: bool = False) -> None:
    """Say on the schedule why this period's report is not there.

    Without this a run that failed left its schedule at "queued", which
    reads as a report that is on its way.

    With `again` the window is handed back the first time, so the next
    tick tries once more. A week is a long time to wait for a report
    that a restart cut short.
    """
    s = store.get(owner, schedule_id)
    if s is None:
        return
    changes = {"last_status": "failed: {}".format(why)[:300]}
    if again and s.retried_period != period:
        changes = {"last_status": changes["last_status"]
                   + " (trying once more)",
                   "last_period": "", "retried_period": period}
    # Unless it has moved on to another period since.
    store.edit(owner, schedule_id,
               only_if=lambda latest: latest.last_period == period, **changes)


def deliver(schedule_id: str, owner: str, artifact_id: str) -> str:
    """Hand the finished report to whoever the schedule names.

    Returns what happened, in words, so the schedule can display it.
    Email needs SMTP; without it the report is still built and still
    waiting, and the schedule says exactly that rather than implying
    something was sent.
    """
    s = store.get(owner, schedule_id)
    if s is None:
        return "ready"
    said = _send_email(s, artifact_id) if s.recipients else "ready"
    store.edit(owner, schedule_id, last_artifact_id=artifact_id,
               last_status=said)
    return said


def _link_days(cadence: str) -> int:
    """A link outlives its cadence but not by much — a weekly report
    should not still be openable a quarter later."""
    return {"daily": 3, "weekly": 10, "monthly": 40}.get(cadence, 10)


def _setting(name: str, default: str = "") -> str:
    return (os.environ.get(name) or "").strip() or default


def cannot_email() -> str:
    """Why this server cannot email a report, or "" if it can."""
    if not _setting("SMTP_HOST"):
        return "no email configured on this server"
    if not _setting("PUBLIC_BASE_URL"):
        # All the email has to say is where the report is.
        return "this server has not been told its own address"
    return ""


def _sender(base: str) -> str:
    from urllib.parse import urlsplit

    user = _setting("SMTP_USER")
    return (_setting("SMTP_FROM") or (user if "@" in user else "")
            or "reports@{}".format(urlsplit(base).hostname or "localhost"))


def _signed_by(s: Schedule) -> str:
    """Whose report it is, in their own words, or ""."""
    from app.engines.imprint import named
    return named(s.params, "agency_name") or named(s.params, "prepared_by")


def _from(s: Schedule, sender: str):
    """Who an email about this schedule's report is from.

    The address is this server's, because a mail server takes nothing
    else from it. The name beside it is the customer's: the reader is
    their client, and has never heard of whoever runs this.
    """
    from email.headerregistry import Address
    from email.utils import parseaddr

    from app.services.quota import mark_for

    ours, address = parseaddr(sender)
    name = _signed_by(s)
    if not name and not (config.is_metered and not mark_for(s.owner)):
        # Nobody was named. Whoever runs this for themselves chose the
        # name in SMTP_FROM; on a plan sold as carrying no name of ours,
        # there is none.
        name = ours
    try:
        return Address(display_name=name, addr_spec=address)
    except ValueError:
        logger.warning("SMTP_FROM is not an address this server can put a "
                       "name to: %r", sender)
        return sender


def _send_email(s: Schedule, artifact_id: str) -> str:
    missing = cannot_email()
    if missing:
        return "ready, but not sent: {}".format(missing)

    import smtplib
    from email.message import EmailMessage
    from email.utils import localtime, make_msgid

    from app.services import sharing
    from app.services.artifacts import store as artifacts

    # A link only when there is an email to put it in. One used to be
    # made for every scheduled report, sent or not.
    from app.engines.imprint import named, prepared_for

    days = _link_days(s.cadence)
    art = artifacts.get(s.owner, artifact_id)
    token, _expires = sharing.share(
        s.owner, artifact_id, days, counted=False,
        note="{} schedule, emailed to {}".format(
            s.cadence, ", ".join(s.recipients)))
    base = _setting("PUBLIC_BASE_URL").rstrip("/")
    sender = _sender(base)

    title = " ".join(((art.title if art else "") or "").split())
    client, by = named(s.params, "client_name"), _signed_by(s)
    msg = EmailMessage()
    msg["Subject"] = "Your {} report: {}".format(
        s.cadence, title or "ready to read")
    msg["From"] = _from(s, sender)
    msg["To"] = ", ".join(s.recipients)
    msg["Date"] = localtime()
    msg["Message-ID"] = make_msgid(domain=sender.rpartition("@")[2]
                                   .strip("> ") or None)
    said = ["Your {} report is ready.".format(s.cadence)]
    if title:
        said.append(title + ("\n" + prepared_for(client, by=by)
                             if client or by else ""))
    said += ["{}/api/shared/{}".format(base, token),
             "The link expires in {} days. It opens the report only — it is "
             "not a sign-in.".format(days)]
    msg.set_content("\n\n".join(said + [by] * bool(by)) + "\n")

    try:
        host, port = _setting("SMTP_HOST"), int(_setting("SMTP_PORT", "587"))
        # 465 is encrypted from the first byte; there is nothing to
        # upgrade, and asking hangs until the timeout.
        secure = port == 465
        connect = smtplib.SMTP_SSL if secure else smtplib.SMTP
        with connect(host, port, timeout=20) as smtp:
            if not secure and _setting("SMTP_STARTTLS", "1") == "1":
                smtp.starttls()
            user = _setting("SMTP_USER")
            if user:
                smtp.login(user, os.environ.get("SMTP_PASSWORD", ""))
            refused = smtp.send_message(msg) or {}
        reached = [a for a in s.recipients if a not in refused]
        if refused:
            logger.warning("schedule %s: the mail server refused %d of %d "
                           "recipients", s.schedule_id, len(refused),
                           len(s.recipients))
            return "sent to {}; the mail server would not take {}".format(
                ", ".join(reached), ", ".join(refused))[:300]
        return "sent to {}".format(", ".join(reached))[:300]
    except Exception as exc:                                # noqa: BLE001
        # The report exists either way; only the delivery failed, and
        # saying which is the difference between a fixable problem and
        # a mystery.
        logger.error("schedule %s built its report but could not email it: %s",
                     s.schedule_id, exc, exc_info=True)
        return "built, but the email failed: {}".format(exc)[:300]
