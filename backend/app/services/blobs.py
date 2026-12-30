"""
services/blobs.py — where large files live: uploaded data, knowledge bases,
report PDFs and backups.

Two places, one interface (keys are "/"-separated paths):

  LocalBlobStore  a directory (DATA_DIR by default). One server, or several
                  that mount the same directory.
  S3BlobStore     S3-compatible object storage (AWS S3, Cloudflare R2,
                  Backblaze B2, MinIO): S3_BUCKET and friends in config.

Every write replaces a file whole: a reader sees the old content or the
new, never part of one (a temporary file renamed into place locally; S3
replaces an object on a single PUT or a completed multipart upload).
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import logging
import os
import pickle
import shutil
import tempfile
import time
import uuid
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, BinaryIO, Iterator, List, Optional

from app.config import config
from app.services.files import replacing

logger = logging.getLogger(__name__)

# Files up to this size are buffered in memory on their way to or from S3;
# larger ones spill to a temporary file.
_SPOOL_BYTES = 32 * 2**20


@dataclass
class Blob:
    key: str
    size: int
    mtime: float


def _check_key(key: str) -> str:
    parts = key.split("/")
    if not key or key.startswith("/") or any(p in ("", ".", "..") or "\\" in p or "\0" in p
                                              for p in parts):
        raise ValueError(f"Invalid storage key: {key!r}")
    return key


class BlobStore:
    """Interface. `open_read` raises FileNotFoundError for a missing key."""

    kind = "abstract"

    def open_write(self, key: str):           # pragma: no cover - interface
        raise NotImplementedError

    def open_read(self, key: str):            # pragma: no cover - interface
        raise NotImplementedError

    def delete(self, key: str) -> bool:       # pragma: no cover - interface
        raise NotImplementedError

    def list(self, prefix: str = "") -> List[Blob]:   # pragma: no cover - interface
        raise NotImplementedError

    def exists(self, key: str) -> bool:       # pragma: no cover - interface
        raise NotImplementedError

    def local_path(self, key: str) -> Optional[str]:
        """A file on this server's disk holding `key`, when there is one."""
        return None

    def check(self) -> None:
        """Raise, with the reason, if the store cannot be used."""

    def sweep_temporary(self, older_than: float = 6 * 3600) -> int:
        """Delete half-written files a server that was killed left behind."""
        return 0

    # conveniences ---------------------------------------------------------
    def read_bytes(self, key: str) -> Optional[bytes]:
        try:
            with self.open_read(key) as f:
                return f.read()
        except FileNotFoundError:
            return None

    def write_bytes(self, key: str, data: bytes) -> None:
        with self.open_write(key) as f:
            f.write(data)

    def delete_prefix(self, prefix: str) -> int:
        n = 0
        for b in self.list(prefix):
            if self.delete(b.key):
                n += 1
        return n

    def usage(self, prefix: str) -> int:
        return sum(b.size for b in self.list(prefix))


class LocalBlobStore(BlobStore):
    kind = "local"

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def path(self, key: str) -> str:
        return os.path.join(self.root, *_check_key(key).split("/"))

    def local_path(self, key: str) -> Optional[str]:
        p = self.path(key)
        return p if os.path.isfile(p) else None

    @contextmanager
    def open_write(self, key: str) -> Iterator[BinaryIO]:
        final = self.path(key)
        os.makedirs(os.path.dirname(final), exist_ok=True)
        with replacing(final) as f:
            yield f

    @contextmanager
    def open_read(self, key: str) -> Iterator[BinaryIO]:
        try:
            with open(self.path(key), "rb") as f:
                yield f
        except OSError as e:
            if e.errno == errno.ESTALE:
                # On a network mount, deleted by another server while open.
                raise FileNotFoundError(key) from e
            raise

    def delete(self, key: str) -> bool:
        try:
            os.unlink(self.path(key))
            return True
        except FileNotFoundError:
            return False

    def delete_prefix(self, prefix: str) -> int:
        """Everything under `prefix`; a prefix ending in "/" is a folder,
        removed with whatever is in it."""
        if prefix.endswith("/"):
            d = self.path(prefix.rstrip("/"))
            if not os.path.isdir(d):
                return 0
            n = sum(len(files) for _r, _d, files in os.walk(d))
            shutil.rmtree(d, ignore_errors=True)
            return n
        return super().delete_prefix(prefix)

    def exists(self, key: str) -> bool:
        return os.path.isfile(self.path(key))

    def check(self) -> None:
        if not os.access(self.root, os.W_OK):
            raise PermissionError(f"{self.root} is not writable")

    def sweep_temporary(self, older_than: float = 6 * 3600) -> int:
        cutoff, n = time.time() - older_than, 0
        for folder, _dirs, files in os.walk(self.root):
            for name in files:
                full = os.path.join(folder, name)
                try:
                    if ".tmp-" in name and os.path.getmtime(full) < cutoff:
                        os.unlink(full)
                        n += 1
                except OSError:
                    logger.warning("could not remove %s", full, exc_info=True)
        return n

    def list(self, prefix: str = "") -> List[Blob]:
        # Walk only the folder the prefix is in.
        head, _, _tail = prefix.rpartition("/")
        start = self.path(head) if head else self.root
        out: List[Blob] = []
        if not os.path.isdir(start):
            return out
        for folder, _dirs, files in os.walk(start):
            for name in files:
                if ".tmp-" in name:
                    continue
                full = os.path.join(folder, name)
                key = os.path.relpath(full, self.root).replace(os.sep, "/")
                if not key.startswith(prefix):
                    continue
                try:
                    st = os.stat(full)
                except OSError:
                    continue
                out.append(Blob(key, st.st_size, st.st_mtime))
        return out


class S3BlobStore(BlobStore):
    kind = "s3"

    def __init__(self, bucket: str, prefix: str = "", client=None):
        if not bucket:
            raise ValueError("S3_BUCKET is required")
        self.bucket = bucket
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.client = client or _s3_client()

    def _k(self, key: str) -> str:
        return self.prefix + _check_key(key)

    @contextmanager
    def open_write(self, key: str) -> Iterator[BinaryIO]:
        buf = tempfile.SpooledTemporaryFile(max_size=_SPOOL_BYTES)
        try:
            yield buf
            buf.seek(0)
            # upload_fileobj switches to a multipart upload for large files;
            # the object appears only when the upload completes.
            self.client.upload_fileobj(buf, self.bucket, self._k(key))
        finally:
            buf.close()

    @contextmanager
    def open_read(self, key: str) -> Iterator[BinaryIO]:
        buf = tempfile.SpooledTemporaryFile(max_size=_SPOOL_BYTES)
        try:
            try:
                self.client.download_fileobj(self.bucket, self._k(key), buf)
            except Exception as e:
                if _is_missing(e):
                    raise FileNotFoundError(key) from e
                raise
            buf.seek(0)
            yield buf
        finally:
            buf.close()

    def read_bytes(self, key: str) -> Optional[bytes]:
        try:
            obj = self.client.get_object(Bucket=self.bucket, Key=self._k(key))
        except Exception as e:
            if _is_missing(e):
                return None
            raise
        return obj["Body"].read()

    def write_bytes(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=self._k(key), Body=data)

    def delete(self, key: str) -> bool:
        if not self.exists(key):
            return False
        self.client.delete_object(Bucket=self.bucket, Key=self._k(key))
        return True

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except Exception as e:
            if _is_missing(e):
                return False
            raise

    def list(self, prefix: str = "") -> List[Blob]:
        out: List[Blob] = []
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix + prefix)
        for page in pages:
            for o in page.get("Contents", []) or []:
                key = o["Key"][len(self.prefix):]
                mtime = o["LastModified"].timestamp() if o.get("LastModified") else time.time()
                out.append(Blob(key, int(o.get("Size", 0)), mtime))
        return out

    def delete_prefix(self, prefix: str) -> int:
        keys = [self.prefix + b.key for b in self.list(prefix)]
        for i in range(0, len(keys), 1000):
            self._delete_many(keys[i:i + 1000])
        return len(keys)

    def _delete_many(self, keys: List[str]) -> None:
        from botocore.exceptions import ClientError
        try:
            answer = self.client.delete_objects(
                Bucket=self.bucket,
                Delete={"Objects": [{"Key": k} for k in keys], "Quiet": True})
        except ClientError:
            # Not every S3-compatible service takes a batch.
            logger.info("deleting %d files one at a time", len(keys), exc_info=True)
            for k in keys:
                self.client.delete_object(Bucket=self.bucket, Key=k)
            return
        # What could not be deleted is listed in an answer that says 200.
        failed = answer.get("Errors") or []
        if failed:
            raise OSError("{} of {} files could not be deleted: {}".format(
                len(failed), len(keys), failed[0].get("Message") or failed[0].get("Code")))

    def check(self) -> None:
        """Fail now, with the reason, if the bucket cannot be used. (Listing,
        which the app needs anyway: a key limited to one bucket may not be
        allowed to ask about the bucket itself.)"""
        self.client.list_objects_v2(Bucket=self.bucket, Prefix=self.prefix, MaxKeys=1)


def _is_missing(e: Exception) -> bool:
    resp = getattr(e, "response", None) or {}
    code = str(resp.get("Error", {}).get("Code", ""))
    status = resp.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code in ("404", "NoSuchKey", "NotFound") or status == 404


def _s3_client():
    import boto3
    from botocore.config import Config
    kw = {}
    if config.s3_endpoint_url:
        kw["endpoint_url"] = config.s3_endpoint_url
    if config.s3_region:
        kw["region_name"] = config.s3_region
    if config.s3_access_key_id and config.s3_secret_access_key:
        kw["aws_access_key_id"] = config.s3_access_key_id
        kw["aws_secret_access_key"] = config.s3_secret_access_key
    return boto3.client("s3", config=Config(
        signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"},
        # Storage that does not answer is an error in seconds, not a request
        # that hangs for minutes.
        connect_timeout=5, read_timeout=60, max_pool_connections=40,
        # Newer clients add checksums some S3-compatible services refuse.
        # Every file that matters carries a signature of its own (below).
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required"), **kw)


_store: Optional[BlobStore] = None


def store() -> BlobStore:
    """The blob store for this deployment: the bucket when S3_BUCKET is set,
    otherwise DATA_DIR."""
    global _store
    if _store is None:
        if config.s3_bucket:
            from app.services import db
            if not db.enabled():
                raise RuntimeError(
                    "S3_BUCKET is set but DATABASE_URL is not. The servers sharing a "
                    "bucket must also share a database (see docs/OPERATIONS.md).")
            _store = S3BlobStore(config.s3_bucket, config.s3_prefix)
        else:
            _store = LocalBlobStore(config.data_dir)
    return _store


def set_store(s: Optional[BlobStore]) -> None:
    """Point the module at another store (tests)."""
    global _store
    _store = s


class Prefixed(BlobStore):
    """A view of a store under a folder: keys are relative to `prefix`."""

    def __init__(self, inner: BlobStore, prefix: str):
        self.inner = inner
        self.prefix = prefix.strip("/") + "/"
        self.kind = inner.kind

    def _k(self, key: str) -> str:
        return self.prefix + _check_key(key)

    def open_write(self, key: str):
        return self.inner.open_write(self._k(key))

    def open_read(self, key: str):
        return self.inner.open_read(self._k(key))

    def read_bytes(self, key: str) -> Optional[bytes]:
        return self.inner.read_bytes(self._k(key))

    def write_bytes(self, key: str, data: bytes) -> None:
        self.inner.write_bytes(self._k(key), data)

    def delete(self, key: str) -> bool:
        return self.inner.delete(self._k(key))

    def delete_prefix(self, prefix: str) -> int:
        return self.inner.delete_prefix(self.prefix + prefix)

    def exists(self, key: str) -> bool:
        return self.inner.exists(self._k(key))

    def local_path(self, key: str) -> Optional[str]:
        return self.inner.local_path(self._k(key))

    def list(self, prefix: str = "") -> List[Blob]:
        return [Blob(b.key[len(self.prefix):], b.size, b.mtime)
                for b in self.inner.list(self.prefix + prefix)]


def folder(name: str) -> BlobStore:
    """The deployment's store, under `name/` (datasets, rag, mcp_reports...).

    Several servers use folders of their own, under `shared/`. On a DATA_DIR
    that a single server used before, its files would otherwise be in the
    shared store's folders with nothing in the database pointing at them,
    and the cleanup would delete them as leftovers: every client's data,
    before anyone had run app.migrate."""
    from app.services import db
    return Prefixed(store(), "shared/" + name if db.enabled() else name)


# ── whose storage this is ────────────────────────────────
#
# Two mistakes in setting up several servers lose clients' files quietly:
#
#   - each server keeps files on a disk of its own (DATABASE_URL set, no
#     S3_BUCKET, DATA_DIR not a folder they all mount). What a client uploads
#     through one is "no longer in storage" when another answers, and on a
#     host that starts with an empty disk everything is gone after a deploy;
#   - the storage belongs to another installation (a test server given the
#     production bucket, a new database put in front of old files). No row
#     points at its files, so the cleanup would delete every client's data.
#
# So the first server to use the storage marks it with the id of its
# database's installation, once, and the database remembers that it was
# marked. Storage without the mark is then not the storage the other servers
# use, and storage with another mark is somebody else's.

_MARKER = "shared/installation"
MARKED = "storage_marked"             # the setting that says it has been done


def installation_id(eng=None) -> str:
    """The id of the shared database's installation."""
    from app.services import db
    return bytes(db.setting("installation_id", lambda: uuid.uuid4().hex.encode("ascii"),
                            eng)).decode("ascii")


def storage_owner(store_: Optional[BlobStore] = None) -> Optional[str]:
    """The installation whose servers used this storage first; None when no
    server has yet."""
    mark = (store_ or store()).read_bytes(_MARKER)
    return mark.decode("ascii", "replace").strip() if mark is not None else None


def mark_storage(ident: str, store_: Optional[BlobStore] = None) -> None:
    (store_ or store()).write_bytes(_MARKER, ident.encode("ascii"))


def take_storage(store_: Optional[BlobStore] = None, eng=None) -> None:
    """Make the storage this database's, whatever it was before (a move or a
    restore, app/migrate.py)."""
    from app.services import db
    mark_storage(installation_id(eng), store_)
    db.put_setting(MARKED, b"1", eng)


def storage_state(store_: Optional[BlobStore] = None, eng=None) -> str:
    """"ours"; "another" installation's; or "missing": this database's servers
    have used storage before, and it was not this."""
    from app.services import db
    mine = installation_id(eng)

    def first_use(c) -> None:
        # One transaction, so that of two servers starting together one
        # marks the storage and the other then finds the mark, or does not.
        if db.insert_ignore(c, db.app_settings, {"name": MARKED, "value": b"1"}, ["name"]) \
                and storage_owner(store_) is None:
            mark_storage(mine, store_)
    db.atomic(first_use, eng)
    marked = storage_owner(store_)
    if marked is None:
        return "missing"
    return "ours" if marked == mine else "another"


# ── signed objects ───────────────────────────────────────
#
# Frames, analysis results and knowledge bases are stored pickled, and
# loading a pickle runs whatever code it carries. On one server those files
# are as trustworthy as the server itself. In a bucket or on a shared mount
# they are not: anyone who can write there, through a leaked storage key or a
# wrong policy, could run code on every server. So each file ends with an
# HMAC made with a key only the shared database holds, and it is checked
# before anything is loaded. The file's name is part of what is signed, so a
# file copied over another client's does not pass for it.

_MAGIC = b"analytiq-signed-1\n"
_MAC_BYTES = 32
_signing_keys: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()   # engine -> key


class BadSignature(ValueError):
    """The file was not written by these servers, or has been altered."""


def _signing_key(eng) -> bytes:
    from app.services import db
    eng = eng or db.engine()
    key = _signing_keys.get(eng)
    if key is None:
        key = db.setting("blob_signing_key", lambda: os.urandom(32), eng)
        _signing_keys[eng] = key
    return key


def forget_keys() -> None:
    """Ask the database for the key again: a backup was put into it."""
    _signing_keys.clear()


def _mac_for(store_: BlobStore, key: str, eng) -> "hmac.HMAC":
    name = (getattr(store_, "prefix", "") + key).encode("utf-8")
    return hmac.new(_signing_key(eng), len(name).to_bytes(4, "big") + name, hashlib.sha256)


class _SigningWriter:
    def __init__(self, f, mac):
        self._f, self._mac = f, mac

    def write(self, data) -> int:
        self._mac.update(data)
        self._f.write(data)
        return memoryview(data).nbytes


def dump_signed(store_: BlobStore, key: str, obj: Any, eng=None) -> int:
    """Pickle `obj` to `key`, signed. Returns the size of the file."""
    mac = _mac_for(store_, key, eng)
    with store_.open_write(key) as f:
        f.write(_MAGIC)
        pickle.dump(obj, _SigningWriter(f, mac), protocol=pickle.HIGHEST_PROTOCOL)
        f.write(mac.digest())
        return f.tell()


def load_signed(store_: BlobStore, key: str, eng=None) -> Any:
    """The object `dump_signed` wrote to `key`. FileNotFoundError when there
    is none; BadSignature, before anything is unpickled, when it is not one
    these servers wrote."""
    with store_.open_read(key) as f:
        end = f.seek(0, os.SEEK_END) - _MAC_BYTES
        f.seek(0)
        if end < len(_MAGIC) or f.read(len(_MAGIC)) != _MAGIC:
            raise BadSignature(f"{key} is not a file these servers wrote")
        mac = _mac_for(store_, key, eng)
        left = end - len(_MAGIC)
        while left:
            data = f.read(min(left, 1 << 20))
            if not data:
                raise BadSignature(f"{key} is cut short")
            mac.update(data)
            left -= len(data)
        if not hmac.compare_digest(mac.digest(), f.read(_MAC_BYTES)):
            raise BadSignature(f"{key} has been altered, or was signed by another installation")
        f.seek(len(_MAGIC))
        # The signature was checked just above.
        return pickle.load(f)  # nosec B301


def stream(f: BinaryIO, chunk: int = 1 << 20) -> Iterator[bytes]:
    while True:
        data = f.read(chunk)
        if not data:
            return
        yield data


__all__ = ["BadSignature", "Blob", "BlobStore", "LocalBlobStore", "S3BlobStore", "Prefixed",
           "dump_signed", "folder", "forget_keys", "installation_id", "load_signed",
           "mark_storage", "set_store", "storage_owner", "storage_state", "store", "stream",
           "take_storage"]
