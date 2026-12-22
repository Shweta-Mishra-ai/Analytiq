"""
services/backups.py — snapshots of everything the server stores.

A snapshot is one .tar.gz. They are taken on a schedule and kept beside the
data, which covers a deleted dataset, a bad release or a damaged file. They
do NOT cover losing the storage itself: for that, download one from the
admin screen (or fetch /api/admin/backup on a schedule) and keep it
somewhere else.

One server            data/...         DATA_DIR: accounts, the signing key,
                                       every client's data
Several (services/db)  database.jsonl   every record in the shared database
                      files/...        every client's data

With files in object storage (S3_BUCKET), the scheduled snapshot holds the
database alone: a copy of every file beside the files would protect nothing
and could cost more than the originals. Switch on versioning in the bucket
for that. The backup downloaded from the admin screen holds both.

What is left out of every snapshot can be made again or has no use later:
cached analyses, report downloads whose links expire within the hour, files
half written, and earlier snapshots.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import tarfile
import tempfile
import threading
import time
from contextlib import contextmanager
from typing import BinaryIO, Iterator, List, Optional, Tuple

from app.config import config
from app.services import blobs, db

logger = logging.getLogger(__name__)

_SKIP_DIRS = {"backups", "mcp_reports", "shared"}
_NAME = re.compile(r"analytiq-backup-[\w-]+\.tar\.gz")
_lock = threading.Lock()


class NoRoom(OSError):
    """Not enough free disk to write a snapshot."""


# ── writing one ───────────────────────────────────────────

def write_archive(out: BinaryIO, files: bool = True) -> None:
    """Everything stored, as a .tar.gz, to `out`. With several servers,
    `files=False` leaves out the clients' data and writes the database only."""
    with tarfile.open(fileobj=out, mode="w:gz", compresslevel=3) as tar:
        if db.enabled():
            _add_shared(tar, files)
        else:
            _add_data_dir(tar)


def _wanted(name: str) -> bool:
    # A cached analysis is dropped rather than restored beside data it may
    # not belong to; "users.pkl.tmp" and "active.pkl.tmp-1f3a" are half written.
    return not (name.startswith("cache_") or ".tmp-" in name or name.endswith(".tmp"))


def _add_data_dir(tar: tarfile.TarFile) -> None:
    from app.services.dataset_store import store as dataset_store
    root = os.path.abspath(config.data_dir)
    for folder, dirs, names in os.walk(root):
        rel = os.path.relpath(folder, root).replace(os.sep, "/")
        if rel == ".":
            rel = ""
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        dirs.sort()
        if rel.startswith("datasets/"):
            # A dataset's files belong together: all are opened before any of
            # them can be replaced, and an open file keeps its content.
            with dataset_store.hold():
                opened = _open_all(folder)
        else:
            opened = _open_all(folder, names)
        try:
            for name, f in opened:
                ti = tar.gettarinfo(arcname="/".join(p for p in ("data", rel, name) if p),
                                    fileobj=f)
                tar.addfile(ti, f)
        finally:
            for _name, f in opened:
                f.close()


# Read before the balances beside them. A payment writes the balance first and
# its order after, so a copy that has the order paid has the credits as well;
# the other way round, a restored server would take the order for settled
# without its buyer having the credits.
_FIRST = ("orders.json", "upi_requests.json")


def _open_all(folder: str, names: Optional[List[str]] = None) -> List[Tuple[str, BinaryIO]]:
    """The folder's files, open. One deleted since the folder was listed (a
    client deleting a dataset, an analysis cleared) is not in the snapshot;
    it used to abort the whole backup."""
    if names is None:
        try:
            names = [n for n in os.listdir(folder) if os.path.isfile(os.path.join(folder, n))]
        except FileNotFoundError:
            return []
    opened: List[Tuple[str, BinaryIO]] = []
    for name in sorted((n for n in names if _wanted(n)), key=lambda n: (n not in _FIRST, n)):
        try:
            opened.append((name, open(os.path.join(folder, name), "rb")))
        except FileNotFoundError:
            continue
    return opened


def _add_shared(tar: tarfile.TarFile, files: bool) -> None:
    """The database, and with it the files its rows point at.

    The rows are read first, all of one moment. A dataset changed after
    that has a new file and the old one is gone; its row is then read again,
    so what is in the snapshot always fits together."""
    from app.services import dbdump
    kinds = (("datasets", "active_key"), ("knowledge_bases", "blob_key"))
    with tempfile.TemporaryFile() as out:
        held = dbdump.write(out, hold_back=[name for name, _ in kinds])
        if files:
            for name, column in kinds:
                held[name] = [row for row in (_add_files_of(tar, name, column, r)
                                              for r in held[name]) if row is not None]
        dbdump.finish(out, held)
        ti = tarfile.TarInfo("database.jsonl")
        ti.size, ti.mtime, ti.mode = out.tell(), int(time.time()), 0o600
        out.seek(0)
        tar.addfile(ti, out)


def _add_files_of(tar: tarfile.TarFile, table: str, column: str, row: dict) -> Optional[dict]:
    """Add the files of one dataset or knowledge base; returns its row as it
    is in the snapshot, or None when it has been deleted meanwhile."""
    from sqlalchemy import select
    t = db.metadata.tables[table]
    ident = "dataset_id" if table == "datasets" else "kb_id"
    folder = blobs.folder("datasets" if table == "datasets" else "rag")
    prefix = "files/{}/".format("datasets" if table == "datasets" else "rag")
    for _ in range(5):
        try:
            with folder.open_read(row[column]) as f:
                _add_stream(tar, prefix + row[column], f)
            break
        except FileNotFoundError:
            with db.transaction() as c:
                now = c.execute(select(t).where(t.c.owner == row["owner"])
                                .where(t.c[ident] == row[ident])).first()
            if now is None:
                return None
            if now._mapping[column] == row[column]:
                logger.error("%s is missing from storage; the backup is without it",
                             row[column])
                break
            row = dict(now._mapping)
    if table == "datasets":
        raw = "{}/{}/raw.pkl".format(row["owner"], row[ident])
        try:
            with folder.open_read(raw) as f:
                _add_stream(tar, prefix + raw, f)
        except FileNotFoundError:
            logger.error("%s is missing from storage; the backup is without it", raw)
    return row


def _add_stream(tar: tarfile.TarFile, name: str, f: BinaryIO) -> None:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode = f.seek(0, os.SEEK_END), int(time.time()), 0o600
    f.seek(0)
    tar.addfile(ti, f)


# ── the ones kept ─────────────────────────────────────────

def _folder() -> blobs.BlobStore:
    return blobs.folder("backups")


def list_backups() -> List[dict]:
    """The snapshots kept, newest first."""
    return sorted(({"name": b.key, "created_at": b.mtime, "size_mb": round(b.size / 2**20, 2)}
                   for b in _folder().list("") if _NAME.fullmatch(b.key)),
                  key=lambda b: (b["created_at"], b["name"]), reverse=True)


def has_files() -> bool:
    """Whether a scheduled snapshot holds the clients' data too."""
    return blobs.store().kind == "local"


def _data_bytes(files: bool = True) -> int:
    """About how much a snapshot reads (it is written compressed)."""
    if db.enabled():
        return sum(blobs.folder(f).usage("") for f in ("datasets", "rag")) if files else 0
    total = 0
    root = os.path.abspath(config.data_dir)
    for folder, dirs, names in os.walk(root):
        if folder == root:
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for name in names:
            if _wanted(name):
                try:
                    total += os.path.getsize(os.path.join(folder, name))
                except OSError:
                    pass
    return total


def _check_room(folder: str, files: bool) -> None:
    need, free = _data_bytes(files), shutil.disk_usage(folder).free
    if free - need < config.min_free_disk_mb * 2**20:
        raise NoRoom("{} MB of data, {} MB free on the disk".format(need // 2**20,
                                                                    free // 2**20))


def take_backup(keep: Optional[int] = None) -> Optional[dict]:
    """Write a snapshot and drop the oldest beyond `keep`. Returns its
    entry, or None when it was skipped for lack of disk space: a snapshot
    that fills the disk would stop every upload."""
    keep = config.backup_keep if keep is None else keep
    with _lock:
        folder, files = _folder(), has_files()
        try:
            _check_room(config.data_dir if files else tempfile.gettempdir(), files)
        except NoRoom as e:
            logger.warning("backup skipped: %s", e)
            return None
        name = "analytiq-backup-{}.tar.gz".format(time.strftime("%Y%m%d-%H%M%S"))
        with folder.open_write(name) as f:
            write_archive(f, files)
        for old in list_backups()[max(keep, 1):]:
            try:
                delete_backup(old["name"])
            except Exception:
                logger.warning("could not remove old backup %s", old["name"], exc_info=True)
        logger.info("backup written: %s", name)
        return next((b for b in list_backups() if b["name"] == name), None)


def delete_backup(name: str) -> bool:
    return bool(_NAME.fullmatch(name)) and _folder().delete(name)


def full_backup() -> str:
    """A snapshot of everything, made now, as a temporary file on this
    server; the caller deletes it. Raises NoRoom rather than fill the disk."""
    folder = tempfile.gettempdir()
    _check_room(folder, True)
    fd, path = tempfile.mkstemp(suffix=".tar.gz", prefix="analytiq-backup-")
    try:
        with os.fdopen(fd, "wb") as f:
            write_archive(f)
    except BaseException:
        os.unlink(path)
        raise
    return path


@contextmanager
def _reading(name: str) -> Iterator[BinaryIO]:
    with _folder().open_read(name) as f:
        yield f


def open_backup(name: str) -> Optional[Tuple[int, Iterator[bytes]]]:
    """(size, content) of a listed snapshot; None for anything else, so a
    name from a request cannot reach outside the folder."""
    if not _NAME.fullmatch(name):
        return None
    size = next((b.size for b in _folder().list(name) if b.key == name), None)
    if size is None:
        return None

    def content() -> Iterator[bytes]:
        with _reading(name) as f:
            yield from blobs.stream(f)
    return size, content()


def newest() -> float:
    """When the newest snapshot was taken; 0 when there is none."""
    kept = list_backups()
    return kept[0]["created_at"] if kept else 0.0
