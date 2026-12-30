"""
services/status.py — whether this server is set up and working: what it logs
when it starts, what /api/health answers and what the admin screen shows.

With several servers the answers depend on the shared database and storage,
which can be out of reach just when somebody looks. Nothing here waits long
for them or fails because of them: a health check that failed with the
database would have every server restarted for a fault none of them has.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import threading
import time
from typing import Any, Callable, List, Optional, TypeVar

from app.config import config
from app.services import blobs, db

logger = logging.getLogger(__name__)

T = TypeVar("T")


def is_outage(e: BaseException) -> bool:
    """Whether an error means the shared database or object storage could
    not be reached, which passes, rather than a fault in the app."""
    return db.is_unavailable(e) or type(e).__module__.startswith("botocore")


def reason(e: BaseException) -> str:
    return (str(getattr(e, "orig", None) or e).strip().splitlines() or [type(e).__name__])[0][:300]


# ── what needs the operator's attention ──────────────────

_OUTAGES = ("The shared database (DATABASE_URL) cannot be reached",
            "The file storage cannot be used")

_STORAGE_PROBLEMS = {
    "another": ["The file storage belongs to another installation's database. Clients' files "
                "will not be found, and nothing in it is cleaned up. Check DATABASE_URL, "
                "S3_BUCKET and S3_PREFIX."],
    "missing": ["This server's file storage is not the one this database's servers have used "
                "so far, so files clients uploaded before, or through another server, cannot "
                "be opened here. Set S3_BUCKET, or make DATA_DIR a folder that every server "
                "mounts and that outlives a restart. If the storage was lost or replaced, see "
                "docs/OPERATIONS.md: python -m app.migrate --check-storage."],
}


# Of these, one without the other does something else than was meant.
_TOGETHER = (
    ("RAZORPAY_KEY_ID", "RAZORPAY_KEY_SECRET", "paying with Razorpay is off"),
    ("PAYPAL_CLIENT_ID", "PAYPAL_CLIENT_SECRET", "paying with PayPal is off"),
    ("TURNSTILE_SITE_KEY", "TURNSTILE_SECRET", "the robot check on the sign-up form is off"),
    ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY",
     "the file storage is opened with whatever other credentials this machine has, or none"),
    ("SMTP_USER", "SMTP_PASSWORD", "the mail server will refuse to send"),
)


def _quiet_mistakes() -> List[str]:
    """Settings that are accepted and then do not do what was meant: found
    out by a client, or in the accounts at the end of the month."""
    from app.services import billing, emails, gst
    out: List[str] = []

    def filled(name: str) -> bool:
        return bool(getattr(config, name.lower()))

    for a, b, effect in _TOGETHER:
        if filled(a) != filled(b):
            here, missing = (a, b) if filled(a) else (b, a)
            out.append(f"{here} is set but {missing} is not, so {effect}.")
    on = billing.providers()
    stripe = config.stripe_secret_key
    if stripe.startswith("pk_"):
        out.append("STRIPE_SECRET_KEY holds the publishable key (pk_...), and no payment can be "
                   "started with it. Copy the secret key or a restricted key (sk_... or rk_...).")
    testing = [name for name, test in (
        ("Razorpay (RAZORPAY_KEY_ID starts with rzp_test_)",
         on["razorpay"] and config.razorpay_key_id.startswith("rzp_test_")),
        ("Stripe (STRIPE_SECRET_KEY is a test key)", stripe.startswith(("sk_test_", "rk_test_"))),
        ("PayPal (PAYPAL_MODE is sandbox)", on["paypal"] and config.paypal_mode == "sandbox"),
    ) if test]
    if testing:
        out.append("Payments are in test mode: " + ", ".join(testing) + ". No money is taken, and "
                   "anyone can get credits with a test card or account. Set the live keys "
                   "before clients use this server.")
    if config.upi_id and not re.fullmatch(r"[A-Za-z0-9._-]+@[A-Za-z][A-Za-z0-9.-]*", config.upi_id):
        out.append(f"UPI_ID is {config.upi_id!r}, which is not a UPI address (name@bank): "
                   "payment apps will refuse it.")
    unnamed = [n for n in ("BUSINESS_NAME", "BUSINESS_ADDRESS", "SUPPORT_EMAIL") if not filled(n)]
    if any(on.values()) and unnamed:
        out.append("Payments are on, but " + " and ".join([", ".join(unnamed[:-1]), unnamed[-1]]
                                                          if len(unnamed) > 1 else unnamed)
                   + (" are" if len(unnamed) > 1 else " is") + " not set. The contact and policy "
                   "pages say so to buyers, and payment providers check those pages.")
    if config.gstin and not gst.is_gstin(config.gstin):
        out.append(f"GSTIN {config.gstin} is not a valid number (its check digit does not fit): "
                   "a character is missing or mistyped. It is printed on every tax invoice.")
    if config.gstin and not config.invoice_sac:
        out.append("GSTIN is set without INVOICE_SAC, so tax invoices do not say which service "
                   "was sold. Ask your accountant for the SAC code to print.")
    longest = len(config.invoice_prefix) + len("-2627-00001")
    if config.gstin and longest > 16:
        out.append(f"INVOICE_PREFIX makes invoice numbers of {longest} characters. On a tax "
                   "invoice 16 are allowed: use a prefix of at most 5.")
    if emails.enabled() and "@" not in (config.smtp_from or config.smtp_user):
        out.append("Email is set up without an address to send from: set SMTP_FROM.")
    for name in ("ALERT_WEBHOOK_URL", "S3_ENDPOINT_URL", "LOCAL_LLM_URL"):
        value = getattr(config, name.lower())
        if value and not re.match(r"https?://[^/\s]+", value):
            out.append(f"{name} is not a web address (https://...), so it cannot be used.")
    return out


def problems() -> List[str]:
    """What is wrong with how this server is set up, in words for whoever
    runs it."""
    from app.services import emails, links
    from app.services.auth import EXAMPLE_ADMIN_KEY, MIN_ADMIN_KEY, setup_required
    from app.services.user_store import user_store
    out: List[str] = []
    key = config.effective_admin_key
    if key == EXAMPLE_ADMIN_KEY:
        out.append("APP_ADMIN_KEY is still the example from .env.example, which anyone can read, "
                   "so it is not accepted. Set one of your own: python3 -c \"import secrets; "
                   "print(secrets.token_urlsafe(32))\"")
    elif key and len(key) < MIN_ADMIN_KEY:
        out.append(f"APP_ADMIN_KEY has fewer than {MIN_ADMIN_KEY} characters and could be "
                   "guessed. It opens every client's account: set a long random one.")
    if emails.enabled() and not links.known():
        out.append("Email is set up, but APP_PUBLIC_URL is not: confirmation and password reset "
                   "emails are not sent, because they need this server's address for their links.")
    out += _quiet_mistakes()
    if db.enabled():
        try:
            db.check()
        except Exception as e:
            return [f"{_OUTAGES[0]}: {reason(e)}"] + out
    if setup_required() and not key:
        out.append("APP_ADMIN_KEY is not set and there are no accounts: every request is "
                   "refused until it is set (REQUIRE_AUTH is on).")
    if config.s3_bucket and not db.enabled():
        out.append("S3_BUCKET is set but DATABASE_URL is not. Clients' files stay on this "
                   "server's disk, and backups fail, until both are set or neither is.")
    if db.enabled():
        try:
            blobs.store().check()
            out += _STORAGE_PROBLEMS.get(blobs.storage_state(), [])
        except Exception as e:
            out.append(f"{_OUTAGES[1]}: {reason(e)}")
        if os.path.exists(os.path.join(config.data_dir, "users.pkl")) and user_store.is_empty():
            out.append("DATA_DIR holds the accounts and data of a single server, and the "
                       "shared database is empty. Run: python -m app.migrate")
    return out


def log_problems() -> None:
    """At startup: say what is wrong now, not at the first client's request."""
    try:
        for p in problems():
            logger.error("%s", p)
    except Exception:
        logger.exception("the startup checks could not be completed")


# ── /api/health ───────────────────────────────────────────

_FRESH_SEC = 5
_WAIT_SEC = 3
_seen: dict = {"at": 0.0, "state": None}
_looking = threading.Lock()


def _look() -> dict:
    from app.services.auth import _open_mode, setup_required
    state = {"setup_required": setup_required(), "auth_required": not _open_mode()}
    if db.enabled():
        state["database"] = "ok" if db.ping() else "unreachable"
    return state


def _look_once() -> Optional[dict]:
    """Ask the database, unless another request is asking it already."""
    if not _looking.acquire(blocking=False):
        return _seen["state"]
    try:
        _seen["state"], _seen["at"] = _look(), time.time()
        return _seen["state"]
    finally:
        _looking.release()


async def sign_in_state() -> dict:
    """Whether signing in is needed and possible. Anyone may ask, and load
    balancers do all the time, so the database is asked at most every few
    seconds and never waited on for long."""
    if not db.enabled():
        return _look()
    if _seen["state"] is not None and time.time() - _seen["at"] < _FRESH_SEC:
        return _seen["state"]
    try:
        state = await asyncio.wait_for(asyncio.to_thread(_look_once), _WAIT_SEC)
        if state is not None:
            return state
    except Exception as e:
        logger.warning("health: the shared database did not answer: %s", reason(e))
    return {"setup_required": False, "auth_required": True, "database": "unreachable"}


# ── the admin screen ──────────────────────────────────────

def _memory_mb() -> Optional[int]:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def overview() -> dict:
    """What the server is doing, how much room it has and what is wrong. A
    part that cannot be read is listed under `problems`; the rest still
    shows, as this is where somebody looks when things are broken."""
    from app.services.alerts import recent_errors
    from app.services.backups import list_backups
    from app.services.dataset_store import store as dataset_store
    from app.services.limits import job_gate
    from app.services.user_store import user_store
    wrong: List[str] = []
    outage = False                       # already named by problems()

    def part(what: str, fn: Callable[[], T], default: T) -> T:
        try:
            return fn()
        except Exception as e:
            logger.warning("admin status: %s unavailable", what, exc_info=True)
            if not (outage and is_outage(e)):
                wrong.append(f"{what} could not be read: {reason(e)}")
            return default

    # Unknown is null, never 0: "0 clients" would be a false figure.
    wrong += part("The setup", problems, [])
    outage = any(p.startswith(_OUTAGES) for p in wrong)
    disk = part("The data disk", lambda: shutil.disk_usage(_disk_folder()), None)
    out: dict[str, Any] = {
        "memory_mb": _memory_mb(), "heavy_jobs": job_gate.stats(),
        "datasets_in_memory": dataset_store.memory_stats(),
        "disk_free_mb": disk.free // 2**20 if disk else None,
        "disk_total_mb": disk.total // 2**20 if disk else None,
        "clients": part("The accounts", user_store.count, None),
        "recent_errors": recent_errors()[:20],
        "alerts_configured": bool(config.alert_webhook_url),
        "backups": part("The backups", list_backups, None),
        "backup_every_hours": config.backup_every_hours,
        "server": db.INSTANCE_ID,
        "storage": {"database": _database_kind(), "files": part(
            "The file storage", lambda: blobs.store().kind, "unknown")},
        "limits": {"max_file_mb": config.max_file_mb,
                   "max_storage_mb_per_client": config.max_storage_mb_per_owner,
                   "max_datasets_per_client": config.max_datasets_per_owner,
                   "data_ttl_days": config.data_ttl_days}}
    out["problems"] = wrong
    return out


def _disk_folder() -> str:
    """The folder whose disk fills up: the data, or with object storage the
    temporary files."""
    import tempfile
    return config.data_dir if os.path.isdir(config.data_dir) else tempfile.gettempdir()


def _database_kind() -> str:
    if not db.enabled():
        return "files"
    return "sqlite" if db.normalize_url(config.database_url).startswith("sqlite") else "postgresql"
