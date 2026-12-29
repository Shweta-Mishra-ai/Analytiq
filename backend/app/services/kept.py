"""
services/kept.py — the small files the service cannot do without.

Reports and datasets already went to the bucket when one is configured.
Everything that says who the customers are did not: the accounts and what
they pay for, the key that signs their sessions and share links, their
schedules, their knowledge bases, the month's usage. All of it was on the
container's own disk, so a deploy on a platform without a volume left the
reports safe in the bucket and nobody able to sign in to read them — and
the first stranger to open the page was offered the administrator's
account.

One rule for all of them. With a bucket configured the bucket's copy is
the real one and the disk is a working copy; without one, this is a plain
file on disk, exactly as before.

  * What matters is written to the bucket first, and a write that did not
    get there is an error, not a warning: a payment that exists only on a
    disk about to be thrown away has not been recorded.
  * Not being able to read is never the same answer as nothing being
    there. An account file that looks empty is an invitation to set the
    service up afresh.
"""
from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from app.config import config
from app.services.blobstore import (BlobStore, StoreUnavailable, atomic_write,
                                    build_store)

logger = logging.getLogger(__name__)

# How long a change that can wait may wait. See later().
SETTLE_SECONDS = 2.0

_lock = threading.RLock()
_bucket: Optional[BlobStore] = None
_made = False

_waiting: Dict[str, bytes] = {}
_putting = threading.RLock()        # held while the bucket is written behind
_wake = threading.Event()
_writer: Optional[threading.Thread] = None


# ── where ────────────────────────────────────────────────

def bucket() -> Optional[BlobStore]:
    """The bucket these files go to, or None when there is not one."""
    global _bucket, _made
    with _lock:
        if not _made:
            made = build_store("state") if config.s3_bucket else None
            _bucket = made if made is not None and made.durable else None
            _made = True
        return _bucket


def _key(path: str) -> str:
    """This file's name in the bucket, or "" if it does not belong there.

    Only what lives under DATA_DIR does. A store pointed anywhere else is
    a test or a script, and must not write over the real thing.
    """
    inside = os.path.relpath(os.path.abspath(path),
                             os.path.abspath(config.data_dir))
    if inside == os.curdir or inside.split(os.sep)[0] == os.pardir:
        return ""
    return inside.replace(os.sep, "/")


def _where(path: str):
    kept = bucket()
    key = _key(path) if kept is not None else ""
    return (kept, key) if key else (None, "")


def own_disk() -> bool:
    """Whether DATA_DIR looks like a volume rather than the container.

    A mounted volume is a different device from the root of the
    filesystem. A folder made inside the image is not.
    """
    try:
        return os.stat(config.data_dir).st_dev != os.stat(os.sep).st_dev
    except OSError:
        return False


def durable() -> bool:
    return bucket() is not None or own_disk()


# ── one file ─────────────────────────────────────────────

def _local(path: str) -> Optional[bytes]:
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except FileNotFoundError:
        return None


def read(path: str, private: bool = False) -> Optional[bytes]:
    """What was last written there, or None if nothing ever was.

    Raises StoreUnavailable when that cannot be found out.
    """
    kept, key = _where(path)
    here = _local(path)
    if kept is None:
        return here
    there = kept.read(key)
    if there is None:
        if here is not None:
            # A bucket added to a service that already had customers.
            kept.put(key, here)
        return here
    if here is None or here == there:
        newer = there
    else:
        # Written on both sides, which takes a bucket that was switched
        # off for a while. The later one is what customers last saw.
        when = kept.modified_at(key)
        newer = (here if when is not None and os.path.getmtime(path) > when
                 else there)
        logger.warning("%s differed between disk and bucket; kept the %s "
                       "copy", key, "disk's" if newer is here else "bucket's")
        atomic_write(path + ".other", there if newer is here else here,
                     private=True)
    if newer is not there:
        kept.put(key, newer)
    if newer is not here:
        atomic_write(path, newer, private=private)
    return newer


def write(path: str, data: bytes, private: bool = False) -> None:
    """Keep this. Raises if it could not be kept."""
    kept, key = _where(path)
    if kept is not None:
        with _putting:
            _waiting.pop(path, None)
        kept.put(key, data)
    atomic_write(path, data, private=private, settle=True)


def version(path: str) -> Optional[str]:
    """Changes whenever the bucket's copy does. None without a bucket."""
    kept, key = _where(path)
    return kept.version(key) if kept is not None else None


def remove(path: str) -> None:
    """Gone from both, the bucket first: what is only gone from the disk
    comes back with the next container."""
    kept, key = _where(path)
    if kept is not None:
        with _putting:
            _waiting.pop(path, None)
            kept.delete(key)
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


# ── a change that can wait ───────────────────────────────

def later(path: str, data: bytes) -> None:
    """Keep this on disk now and in the bucket in a moment.

    For what is written many times a minute and costs little to lose the
    last second of: a usage counter, how far a job has got.
    """
    atomic_write(path, data)
    if _where(path)[0] is None:
        return
    global _writer
    with _lock:
        _waiting[path] = data
        if _writer is None or not _writer.is_alive():
            _writer = threading.Thread(target=_write_behind, daemon=True,
                                       name="kept-writer")
            _writer.start()
    _wake.set()


def _write_behind() -> None:
    while True:
        _wake.wait()
        _wake.clear()
        threading.Event().wait(SETTLE_SECONDS)
        if not flush():
            threading.Event().wait(30)
            _wake.set()


def flush() -> bool:
    """Send whatever is waiting. False if some of it is still here."""
    for path in list(_waiting):
        with _putting:
            data = _waiting.pop(path, None)
            if data is None:
                continue
            kept, key = _where(path)
            if kept is None:
                continue
            try:
                kept.put(key, data)
            except Exception:
                logger.warning("could not copy %s to the bucket; will try "
                               "again", key, exc_info=True)
                _waiting.setdefault(path, data)
                return False
    return True


# ── a folder of files ────────────────────────────────────

def _missing_here(folder: str, suffix: str) -> List[str]:
    kept, key = _where(folder)
    if kept is None:
        return []
    base = os.path.abspath(config.data_dir)
    return [os.path.join(base, *name.split("/"))
            for name in kept.listing(key)
            if name.endswith(suffix)
            and not os.path.exists(os.path.join(base, *name.split("/")))]


def bring(folder: str, suffix: str = "") -> int:
    """Fetch what the bucket has under this folder and the disk does not.

    Raises StoreUnavailable when the bucket cannot be read.
    """
    missing = _missing_here(folder, suffix)
    if not missing:
        return 0

    def fetch(path: str) -> int:
        kept, key = _where(path)
        data = kept.read(key)
        if data is None:                # removed since it was listed
            return 0
        atomic_write(path, data)
        return 1

    with ThreadPoolExecutor(max_workers=8) as pool:
        brought = sum(pool.map(fetch, missing))
    logger.info("brought %d file(s) back into %s", brought, folder)
    return brought


def bring_file(path: str) -> bool:
    """Make one file present here if it exists at all."""
    if os.path.exists(path):
        return True
    kept, key = _where(path)
    data = kept.read(key) if kept is not None else None
    if data is None:
        return False
    atomic_write(path, data)
    return True


def adopt(folder: str) -> int:
    """Send up what is only on this disk: a bucket added later on."""
    kept, key = _where(folder)
    if kept is None or not os.path.isdir(folder):
        return 0
    there, sent = set(kept.listing(key)), 0
    for where, _dirs, names in os.walk(folder):
        for name in names:
            path = os.path.join(where, name)
            if name.endswith(".tmp") or _key(path) in there:
                continue
            data = _local(path)
            if data is not None:
                kept.put(_key(path), data)
                sent += 1
    if sent:
        logger.info("copied %d file(s) from %s to the bucket", sent, folder)
    return sent


def open_folder(folder: str) -> None:
    """Get a folder ready at start: both sides hold what either did.

    A bucket that cannot be reached is logged and not fatal here. Nothing
    is lost by it, and the timed passes ask again.
    """
    os.makedirs(folder, exist_ok=True)
    try:
        adopt(folder)
        bring(folder)
    except Exception:
        logger.error("could not bring %s back from the bucket", folder,
                     exc_info=True)


def remove_folder(folder: str) -> None:
    """Everything under it, in the bucket. The disk is the caller's."""
    kept, key = _where(folder)
    if kept is None:
        return
    inside = os.path.abspath(folder) + os.sep
    with _putting:
        for path in [p for p in _waiting
                     if os.path.abspath(p).startswith(inside)]:
            _waiting.pop(path, None)
        kept.delete_prefix(key)


__all__ = ["StoreUnavailable", "adopt", "bring", "bring_file", "bucket",
           "durable", "flush", "later", "open_folder", "own_disk", "read",
           "remove", "remove_folder", "version", "write"]
