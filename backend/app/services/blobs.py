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

import logging
import os
import shutil
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import BinaryIO, Iterator, List, Optional

from app.config import config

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
        tmp = "{}.tmp-{}".format(final, uuid.uuid4().hex[:8])
        try:
            with open(tmp, "wb") as f:
                yield f
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, final)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    @contextmanager
    def open_read(self, key: str) -> Iterator[BinaryIO]:
        with open(self.path(key), "rb") as f:
            yield f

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
            self.client.delete_objects(
                Bucket=self.bucket,
                Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True})
        return len(keys)

    def check(self) -> None:
        """Fail now, with the reason, if the bucket cannot be reached."""
        self.client.head_bucket(Bucket=self.bucket)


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
    return boto3.client("s3", config=Config(retries={"max_attempts": 5, "mode": "standard"},
                                            signature_version="s3v4"), **kw)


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
    """The deployment's store, under `name/` (datasets, rag, mcp_reports...)."""
    return Prefixed(store(), name)


def stream(f: BinaryIO, chunk: int = 1 << 20) -> Iterator[bytes]:
    while True:
        data = f.read(chunk)
        if not data:
            return
        yield data


__all__ = ["Blob", "BlobStore", "LocalBlobStore", "S3BlobStore", "Prefixed", "store",
           "folder", "set_store", "stream"]
