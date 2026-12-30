"""
services/dataset_store.py — the uploaded datasets and their analysis caches.

Each uploaded dataset gets an id and is scoped to the owner (client
username) who uploaded it. We keep:
  - raw df      (as uploaded, never mutated)
  - active df   (after cleaning steps)
  - meta        (name, size, shape, the column roles the user confirmed)
  - a revision, new with every change to the active df or its roles
  - per-dataset analysis caches, each valid for exactly one revision

Two stores, one interface:
  DatasetStore         files under DATA_DIR/datasets/{owner}/{ds_id}/, for a
                       single server. DataFrames are pickled (preserves
                       dtypes exactly) with an in-memory cache in front.
  SharedDatasetStore   several servers (DATABASE_URL set): the index (meta
                       and revision) in the shared database, the frames and
                       caches in the blob store, each file signed.

Storage is laid out per owner — physical separation, not just a filtered
query, so a bug in one code path can't accidentally cross-serve another
client's files. Every method requires an explicit `owner` argument (no
default) so a new call site can't forget to scope it.

Two rules keep what a client sees true to their data:
  - a frame in memory is used only while its revision is still the stored
    one, so a cleaning step on one server is seen by the next request on
    every other;
  - a result is cached under the revision of the data it was computed from
    (remembered per request, see begin_request), never under whatever the
    revision has become since. A slow analysis that finished after a
    cleaning step used to be stored as the answer for the cleaned data.
"""
from __future__ import annotations
import logging

import contextvars
import dataclasses
import hashlib
import json
import os
import pickle
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import pandas as pd
from fastapi import HTTPException

from app.config import config

logger = logging.getLogger(__name__)


def _code_version() -> str:
    """A fingerprint of the application's source. Cached analysis carries
    it: results were keyed to the data alone, so after a release that fixed
    an analysis, a client went on seeing the old answer for that dataset
    until it expired, up to DATA_TTL_DAYS later."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha256()
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if name.endswith((".py", ".json")):
                path = os.path.join(folder, name)
                h.update(os.path.relpath(path, root).encode())
                with open(path, "rb") as f:
                    h.update(f.read())
    return h.hexdigest()[:12]


CODE_VERSION = _code_version()


class DatasetGone(KeyError):
    """No such dataset, or it was deleted while this request worked on it.
    The web app answers 404 (see main.py)."""


@dataclass
class DatasetMeta:
    dataset_id: str
    filename: str
    size_mb: float
    uploaded_at: float
    rows: int
    cols: int
    owner: str = ""
    sheet_names: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    # What each column is, as the user confirmed it ({} until they do).
    column_roles: dict = field(default_factory=dict)

    def __setstate__(self, state: dict) -> None:
        """Saved by an earlier release, it lacks the fields added since:
        without them the first cleaning step on such a dataset failed."""
        self.__init__(**{**{"dataset_id": "", "filename": "", "size_mb": 0.0,
                            "uploaded_at": 0.0, "rows": 0, "cols": 0},
                         **{k: v for k, v in state.items()
                            if k in self.__dataclass_fields__}})


# ── what each request has read ───────────────────────────
#
# {(store, owner, ds_id): revision of the data this request works from}.
# The middleware starts a fresh dict for every request; it is a mutable dict,
# not a new value per read, because routes run in worker threads with a copy
# of the context: a value set there would not be seen by the next step.

_reads: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "analytiq_dataset_reads", default=None)


def begin_request() -> contextvars.Token:
    """Start a request's record of the revisions it reads."""
    return _reads.set({})


def end_request(token: contextvars.Token) -> None:
    _reads.reset(token)


@dataclass
class _Snapshot:
    """The stored state of a dataset at one moment. `active_key` and `meta`
    are filled in only where they are read together (the shared index)."""
    revision: str
    active_key: str = ""
    meta: Optional[DatasetMeta] = None


def _without_roles(df: pd.DataFrame) -> pd.DataFrame:
    """Roles live in the metadata and are applied on load; the stored frame
    stays free of them so a stale copy can never win."""
    if "column_roles" in df.attrs:
        df = df.copy(deep=False)
        df.attrs = {k: v for k, v in df.attrs.items() if k != "column_roles"}
    return df


def _busy() -> HTTPException:
    return HTTPException(503, "This dataset is being changed right now. Please try "
                              "again in a moment.", headers={"Retry-After": "2"})


class DatasetStore:
    """Thread-safe store for uploaded datasets and analysis caches."""

    # Working frames kept in RAM, least recently used evicted first, within
    # a byte budget. A count limit ("8 datasets") held eight copies of a
    # million-row file, about 3 GB, on a server with a fraction of that;
    # the original upload was also held beside every working copy. Only the
    # working frame is kept now; the original is read from disk on the rare
    # request for it (reset). The most recent frame always stays, even when
    # it alone exceeds the budget.
    _MEM_BUDGET = config.dataset_mem_mb * 1024 * 1024

    # How often a read that keeps meeting a concurrent change is retried.
    _RETRIES = 6

    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = base_dir or os.path.join(config.data_dir, "datasets")
        os.makedirs(self.base_dir, exist_ok=True)
        self._init_memory()

    def _init_memory(self) -> None:
        self._lock = threading.RLock()
        self._mem: Dict[str, Dict[str, Any]] = {}      # "owner/id" -> {active, meta, bytes, revision}
        self._caches: Dict[str, Dict[str, Any]] = {}   # "owner/id" -> {key -> (tag, obj)}
        self._store_id = uuid.uuid4().hex              # tells this store's reads from another's

    # ── paths ────────────────────────────────────────────
    @staticmethod
    def _safe(part: str) -> str:
        # owner/ds_id are always our own generated slugs or validated
        # usernames, but never trust path components blindly.
        if not part or "/" in part or "\\" in part or part in (".", "..") or "\0" in part:
            raise ValueError(f"Invalid path segment: {part!r}")
        return part

    def _dir(self, owner: str, ds_id: str) -> str:
        return os.path.join(self.base_dir, self._safe(owner), self._safe(ds_id))

    def _path(self, owner: str, ds_id: str, name: str) -> str:
        return os.path.join(self._dir(owner, ds_id), name)

    def _valid(self, owner: str, ds_id: str) -> bool:
        """Whether an id names a possible dataset. An id comes from the
        request (a URL, or a body such as Compare's other dataset), and one
        that is blank or path-like is simply not found: refusing it by
        raising made every lookup of it a server error."""
        try:
            self._safe(owner)
            self._safe(ds_id)
            return True
        except ValueError:
            return False

    def _mkey(self, owner: str, ds_id: str) -> str:
        return f"{owner}/{ds_id}"

    # ── what this request has read ───────────────────────
    def _note_read(self, owner: str, ds_id: str, revision: str) -> None:
        reads = _reads.get()
        if reads is None:                 # outside a request (a script, a test)
            reads = {}
            _reads.set(reads)
        reads[(self._store_id, owner, ds_id)] = revision

    def _revision_read(self, owner: str, ds_id: str) -> Optional[str]:
        reads = _reads.get()
        return reads.get((self._store_id, owner, ds_id)) if reads else None

    # ── lifecycle ────────────────────────────────────────
    def create(self, owner: str, df_raw: pd.DataFrame, filename: str, size_mb: float,
               sheet_names: Optional[list] = None,
               warnings: Optional[list] = None) -> DatasetMeta:
        # Every upload path (file, image, video, MCP) arrives here, so an
        # order-line file without a revenue column gets one in one place.
        from app.engines.transactions import derive_line_revenue
        self._safe(owner)
        df_raw, derived = derive_line_revenue(df_raw)
        warnings = list(warnings or []) + ([derived] if derived else [])
        ds_id = uuid.uuid4().hex[:12]
        meta = DatasetMeta(
            dataset_id=ds_id,
            filename=filename,
            size_mb=round(size_mb, 2),
            uploaded_at=time.time(),
            rows=len(df_raw),
            cols=df_raw.shape[1],
            owner=owner,
            sheet_names=sheet_names or [],
            warnings=warnings or [],
        )
        revision = self._store_new(owner, ds_id, df_raw, meta)
        with self._lock:
            self._touch_mem(owner, ds_id, active=df_raw, meta=meta, revision=revision)
        self._note_read(owner, ds_id, revision)
        return meta

    def list_meta(self, owner: str) -> list[DatasetMeta]:
        return self._list(self._safe(owner))

    def list_all_meta(self) -> list[DatasetMeta]:
        """Every dataset across every owner. Internal use only (cleanup
        sweep) — never expose this to a client-facing route."""
        return self._list(None)

    def get_meta(self, owner: str, ds_id: str) -> Optional[DatasetMeta]:
        if not self._valid(owner, ds_id):
            return None
        snap = self._snapshot(owner, ds_id)
        if snap is None:
            return None
        mkey = self._mkey(owner, ds_id)
        with self._lock:
            entry = self._mem.get(mkey)
            if entry is not None and entry.get("revision") == snap.revision:
                return entry["meta"]
        meta = self._meta_at(owner, ds_id, snap)
        if meta is None or (meta.owner and meta.owner != owner):
            return None  # defense in depth; should be unreachable via _dir()
        return meta

    def delete(self, owner: str, ds_id: str) -> bool:
        if not self._valid(owner, ds_id):
            return False
        mkey = self._mkey(owner, ds_id)
        with self._lock:
            self._mem.pop(mkey, None)
            self._caches.pop(mkey, None)
        return self._remove(owner, ds_id)

    def count(self, owner: str) -> int:
        """How many datasets `owner` has."""
        owner_dir = os.path.join(self.base_dir, self._safe(owner))
        if not os.path.isdir(owner_dir):
            return 0
        return sum(os.path.isfile(os.path.join(owner_dir, d, "meta.pkl"))
                   for d in os.listdir(owner_dir))

    def bytes_stored(self, owner: str) -> int:
        """Bytes this store holds for `owner`: uploads, working copies, caches."""
        total = 0
        for folder, _, files in os.walk(os.path.join(self.base_dir, self._safe(owner))):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(folder, name))
                except OSError:
                    pass
        return total

    def held_by(self, owners: list[str]) -> dict[str, tuple[int, int]]:
        """{owner: (datasets, bytes stored)} for each of `owners`."""
        return {o: (self.count(o), self.bytes_stored(o)) for o in owners}

    # ── dataframes ───────────────────────────────────────
    def get_df(self, owner: str, ds_id: str) -> Optional[pd.DataFrame]:
        """Active (possibly cleaned) dataframe."""
        if not self._valid(owner, ds_id):
            return None
        mkey = self._mkey(owner, ds_id)
        snap = self._snapshot(owner, ds_id)
        if snap is None:
            with self._lock:
                self._mem.pop(mkey, None)
                self._caches.pop(mkey, None)
            return None
        with self._lock:
            entry = self._mem.get(mkey)
            if entry is not None and entry.get("revision") == snap.revision:
                self._mem[mkey] = self._mem.pop(mkey)       # most recently used
                self._note_read(owner, ds_id, snap.revision)
                return entry["active"]
        found = self._read(owner, ds_id)
        if found is None:
            return None
        snap, df, meta = found
        active = self._with_roles(df, meta)
        with self._lock:
            self._touch_mem(owner, ds_id, active=active, meta=meta, revision=snap.revision)
        self._note_read(owner, ds_id, snap.revision)
        return active

    def _read(self, owner: str,
              ds_id: str) -> Optional[tuple[_Snapshot, pd.DataFrame, DatasetMeta]]:
        """The stored working frame with the revision and metadata that
        belong to it; None when there is no such dataset. A change that lands
        in the middle is noticed and everything is read again."""
        last = ""
        for _ in range(self._RETRIES):
            snap = self._snapshot(owner, ds_id)
            if snap is None:
                return None
            df = self._frame_at(owner, ds_id, snap)
            if df is not None:
                meta = self._meta_at(owner, ds_id, snap)
                if meta is not None and self._still_current(owner, ds_id, snap):
                    return snap, df, meta
            elif snap.revision == last:
                # Nobody is changing it, and its file is not there.
                logger.error("the data file of dataset %s/%s is missing from storage",
                             owner, ds_id)
                raise HTTPException(410, "This dataset's data is no longer in storage. "
                                         "Delete it and upload the file again.")
            last = snap.revision
        raise _busy()

    def get_raw_df(self, owner: str, ds_id: str) -> Optional[pd.DataFrame]:
        """The upload as it arrived, read from storage (never held in memory)."""
        if not self._valid(owner, ds_id):
            return None
        snap = self._snapshot(owner, ds_id)
        return self._frame_at(owner, ds_id, snap, "raw") if snap is not None else None

    def update_active(self, owner: str, ds_id: str, df: pd.DataFrame) -> None:
        """Replace the working frame. Raises DatasetGone when there is no
        such dataset (it may have been deleted while `df` was computed)."""
        stored = self._store_active(owner, ds_id, df) if self._valid(owner, ds_id) else None
        if stored is None:
            raise DatasetGone(ds_id)
        revision, meta = stored
        self._changed(owner, ds_id)
        with self._lock:
            if self._mkey(owner, ds_id) in self._mem:
                self._touch_mem(owner, ds_id, active=self._with_roles(df, meta),
                                meta=meta, revision=revision)
        self._note_read(owner, ds_id, revision)

    def reset_active(self, owner: str, ds_id: str) -> Optional[pd.DataFrame]:
        """Restore active df back to the raw upload."""
        raw = self.get_raw_df(owner, ds_id)
        if raw is None:
            return None
        self.update_active(owner, ds_id, raw.copy())
        return raw

    # ── column roles ─────────────────────────────────────
    @staticmethod
    def _with_roles(df: Optional[pd.DataFrame], meta) -> Optional[pd.DataFrame]:
        """The frame as analysed: confirmed roles applied on every load, so
        cleaning, undo and reset keep them."""
        roles = getattr(meta, "column_roles", None) or {}
        if df is None or not roles:
            return df
        from app.services.column_roles import apply
        return apply(df, roles, strict=False)[0]

    def set_column_roles(self, owner: str, ds_id: str, roles: dict) -> list:
        """Confirm what each column is. Raises column_roles.RoleError when the
        data cannot support a role, DatasetGone when there is no such dataset;
        returns notes for the user otherwise."""
        from app.services.column_roles import apply
        for _ in range(self._RETRIES):
            found = self._read(owner, ds_id) if self._valid(owner, ds_id) else None
            if found is None:
                raise DatasetGone(ds_id)
            snap, stored, _meta = found
            # From the stored data, not the frame with the previous roles
            # applied: a column changed back from date to text must not stay
            # converted.
            applied, notes = apply(stored, roles, strict=True)
            kept = dict(applied.attrs.get("column_roles", {}))
            saved = self._store_roles(owner, ds_id, snap, kept)
            if saved is None:
                continue          # the data changed: check the roles against it again
            revision, meta = saved
            # Every analysis depends on the roles, so none of the cached
            # results still holds.
            self._changed(owner, ds_id)
            with self._lock:
                if self._mkey(owner, ds_id) in self._mem:
                    self._touch_mem(owner, ds_id, active=applied, meta=meta, revision=revision)
            self._note_read(owner, ds_id, revision)
            return notes
        raise _busy()

    # ── analysis caches (revision-invalidated) ───────────
    #
    # An entry is valid for exactly one revision of the active frame; every
    # write to it (create, clean, reset, roles) issues a new revision. This
    # used to compare a hash of the shape, dtypes and first 100 rows, so any
    # edit past row 100 that kept the shape — imputing a gap, capping an
    # outlier — served the analysis of the previous data as if it were
    # current. Hashing every row on every request would be correct but costs
    # seconds on a large file; a revision token is exact and free.
    #
    # Keys routinely contain user column names ("ml_Revenue/Unit"), so the
    # filename is a digest of the key, never the key itself: a "/" made the
    # write fail silently, and distinct parameter sets could collide.

    @staticmethod
    def _cache_file(key: str) -> str:
        return "cache_{}.pkl".format(hashlib.sha256(key.encode("utf-8")).hexdigest()[:32])

    @staticmethod
    def _tag(revision: str) -> str:
        return f"{revision}:{CODE_VERSION}"

    def cache_get(self, owner: str, ds_id: str, key: str) -> Optional[Any]:
        if not self._valid(owner, ds_id):
            return None
        # For the data this request has read, so an answer never mixes a
        # result for the new data with figures from the old.
        revision = self._revision_read(owner, ds_id)
        if revision is None:
            snap = self._snapshot(owner, ds_id)
            if snap is None:
                return None
            revision = snap.revision
        tag = self._tag(revision)
        mkey = self._mkey(owner, ds_id)
        with self._lock:
            entry = self._caches.get(mkey, {}).get(key)
            if entry and entry[0] == tag:
                return entry[1]
        try:
            stored = self._cache_load(owner, ds_id, key)
        except Exception:
            logger.warning("cache_get: unreadable cache entry for %s/%s ignored",
                           owner, ds_id, exc_info=True)
            return None
        if stored is None or len(stored) != 3 or stored[0] != tag or stored[1] != key:
            return None
        with self._lock:
            if mkey in self._mem:
                self._caches.setdefault(mkey, {})[key] = (tag, stored[2])
        return stored[2]

    def cache_set(self, owner: str, ds_id: str, key: str, obj: Any) -> None:
        if not self._valid(owner, ds_id):
            return
        snap = self._snapshot(owner, ds_id)
        if snap is None:
            return
        read = self._revision_read(owner, ds_id)
        if read is not None and read != snap.revision:
            logger.info("%s/%s changed while %r was computed; the result is not kept",
                        owner, ds_id, key)
            return
        tag = self._tag(snap.revision)
        mkey = self._mkey(owner, ds_id)
        with self._lock:
            # In memory only beside a frame that is in memory, so evicting
            # the frame bounds these too; the stored copy serves the rest.
            if mkey in self._mem:
                self._caches.setdefault(mkey, {})[key] = (tag, obj)
        from app.services.limits import room_on_disk
        if not room_on_disk():
            logger.warning("disk nearly full: the result %r is not kept", key)
            return
        try:
            self._cache_store(owner, ds_id, key, (tag, key, obj))
        except Exception:
            # Best-effort, but no longer silent: a failure here means every
            # request recomputes, which is worth knowing about.
            logger.warning("cache_set: could not persist %r for %s/%s",
                           key, owner, ds_id, exc_info=True)

    def _changed(self, owner: str, ds_id: str) -> None:
        """After a new revision: every cached result belongs to a revision
        nobody will ask for; left in storage they accumulated with each
        clean, reset or role change."""
        with self._lock:
            self._caches.pop(self._mkey(owner, ds_id), None)
        self._cache_clear(owner, ds_id)

    # ── storage: files on this server ────────────────────
    #
    # Files: raw.pkl, active.pkl, meta.pkl, revision, cache_<digest>.pkl.
    # The lock is held from the first file a change replaces to its new
    # revision, and `_still_current` reads the revision under the same lock,
    # so a frame read while it was being replaced is read again rather than
    # paired with the wrong revision. Every file is written beside the old
    # one and renamed over it, so a reader never sees part of a write; the
    # slow part, writing the frame, happens before the lock is taken.

    def _snapshot(self, owner: str, ds_id: str) -> Optional[_Snapshot]:
        with self._lock:
            if not os.path.exists(self._path(owner, ds_id, "meta.pkl")):
                return None
            try:
                with open(self._path(owner, ds_id, "revision")) as f:
                    revision = f.read().strip()
            except FileNotFoundError:
                revision = ""
            if not revision:
                # A dataset stored before revisions existed: start one, which
                # invalidates its old hash-keyed caches once.
                revision = self._new_revision(owner, ds_id)
                self._cache_clear(owner, ds_id)
            return _Snapshot(revision)

    def _still_current(self, owner: str, ds_id: str, snap: _Snapshot) -> bool:
        now = self._snapshot(owner, ds_id)
        return now is not None and now.revision == snap.revision

    def _frame_at(self, owner: str, ds_id: str, snap: _Snapshot,
                  which: str = "active") -> Optional[pd.DataFrame]:
        return self._read_pickle(self._path(owner, ds_id, f"{which}.pkl"))

    def _meta_at(self, owner: str, ds_id: str, snap: _Snapshot) -> Optional[DatasetMeta]:
        return self._read_pickle(self._path(owner, ds_id, "meta.pkl"))

    def _store_new(self, owner: str, ds_id: str, df: pd.DataFrame, meta: DatasetMeta) -> str:
        import shutil
        d = self._dir(owner, ds_id)
        os.makedirs(d, exist_ok=True)
        try:
            self._save_df(owner, ds_id, "raw.pkl", df)
            self._save_df(owner, ds_id, "active.pkl", df)
            with self._lock:
                self._save_meta(owner, ds_id, meta)
                return self._new_revision(owner, ds_id)
        except BaseException:
            # A full disk, most likely. Half an upload is not a dataset, and
            # left behind it would keep the space that ran out.
            shutil.rmtree(d, ignore_errors=True)
            raise

    def _store_active(self, owner: str, ds_id: str,
                      df: pd.DataFrame) -> Optional[tuple[str, DatasetMeta]]:
        path = self._path(owner, ds_id, "active.pkl")
        try:
            tmp = self._write_beside(path, self._pickler(_without_roles(df)))
        except FileNotFoundError:
            return None                   # no such dataset
        try:
            with self._lock:
                meta = self._read_pickle(self._path(owner, ds_id, "meta.pkl"))
                if meta is None:
                    return None
                os.replace(tmp, path)
                meta = dataclasses.replace(meta, rows=len(df), cols=df.shape[1])
                self._save_meta(owner, ds_id, meta)
                return self._new_revision(owner, ds_id), meta
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _store_roles(self, owner: str, ds_id: str, snap: _Snapshot,
                     roles: dict) -> Optional[tuple[str, DatasetMeta]]:
        with self._lock:
            meta = self._read_pickle(self._path(owner, ds_id, "meta.pkl"))
            if meta is None or not self._still_current(owner, ds_id, snap):
                return None
            meta = dataclasses.replace(meta, column_roles=roles)
            self._save_meta(owner, ds_id, meta)
            return self._new_revision(owner, ds_id), meta

    def _remove(self, owner: str, ds_id: str) -> bool:
        import shutil
        with self._lock:
            d = self._dir(owner, ds_id)
            if not os.path.isdir(d):
                return False
            # The metadata first: with it gone the dataset no longer exists,
            # whatever a slow or interrupted delete leaves behind.
            try:
                os.unlink(os.path.join(d, "meta.pkl"))
            except FileNotFoundError:
                pass
            shutil.rmtree(d, ignore_errors=True)
            return True

    def hold(self):
        """`with store.hold():` no dataset changes meanwhile. For a caller
        that opens a dataset's files together (the backup); keep it short."""
        return self._lock

    def sweep_orphans(self, older_than: float = 86400) -> int:
        """Delete the folders of uploads that never finished and of datasets
        a delete left part of: no metadata, nothing changed for `older_than`
        seconds. They are in no list, so nothing else would ever remove them,
        and they count against their owner's storage."""
        import shutil
        cutoff, removed = time.time() - older_than, 0
        for owner in os.listdir(self.base_dir):
            owner_dir = os.path.join(self.base_dir, owner)
            for ds_id in (os.listdir(owner_dir) if os.path.isdir(owner_dir) else ()):
                d = os.path.join(owner_dir, ds_id)
                with self._lock:
                    if not os.path.isdir(d) or os.path.exists(os.path.join(d, "meta.pkl")):
                        continue
                    times = [os.path.getmtime(os.path.join(d, n)) for n in os.listdir(d)]
                    if max(times, default=os.path.getmtime(d)) < cutoff:
                        shutil.rmtree(d, ignore_errors=True)
                        removed += 1
        if removed:
            logger.info("removed %d unfinished or half-deleted datasets", removed)
        return removed

    def _list(self, owner: Optional[str]) -> list[DatasetMeta]:
        if owner is None:
            out: list[DatasetMeta] = []
            if os.path.isdir(self.base_dir):
                for name in sorted(os.listdir(self.base_dir)):
                    if os.path.isdir(os.path.join(self.base_dir, name)):
                        out.extend(self._list(name))
            return out
        owner_dir = os.path.join(self.base_dir, owner)
        if not os.path.isdir(owner_dir):
            return []
        found = [self.get_meta(owner, ds_id) for ds_id in sorted(os.listdir(owner_dir))]
        return sorted((m for m in found if m), key=lambda m: m.uploaded_at, reverse=True)

    def _cache_load(self, owner: str, ds_id: str, key: str) -> Optional[tuple]:
        return self._read_pickle(self._path(owner, ds_id, self._cache_file(key)))

    def _cache_store(self, owner: str, ds_id: str, key: str, payload: tuple) -> None:
        self._write(self._path(owner, ds_id, self._cache_file(key)), self._pickler(payload),
                    durable=False)

    def _cache_clear(self, owner: str, ds_id: str) -> None:
        d = self._dir(owner, ds_id)
        try:
            names = os.listdir(d)
        except FileNotFoundError:
            return
        for name in names:
            if name.startswith("cache_"):
                try:
                    os.remove(os.path.join(d, name))
                except OSError:
                    logger.warning("could not remove stale cache %s", name, exc_info=True)

    @staticmethod
    def _read_pickle(path: str) -> Optional[Any]:
        try:
            with open(path, "rb") as f:
                # A file this server wrote to its own data dir; uploads are never unpickled.
                return pickle.load(f)  # nosec B301
        except FileNotFoundError:
            return None

    @staticmethod
    def _pickler(obj: Any):
        return lambda f: pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def _write_beside(path: str, write, durable: bool = True) -> str:
        """Write a new version of the file at `path` next to it; returns the
        name to rename over it. `durable` waits for the disk, so a crash or
        power cut cannot leave a renamed file whose contents never arrived."""
        tmp = "{}.tmp-{}".format(path, uuid.uuid4().hex[:8])
        try:
            with open(tmp, "wb") as f:
                write(f)
                if durable:
                    f.flush()
                    os.fsync(f.fileno())
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return tmp

    @classmethod
    def _write(cls, path: str, write, durable: bool = True) -> None:
        os.replace(cls._write_beside(path, write, durable), path)

    def _save_df(self, owner: str, ds_id: str, name: str, df: pd.DataFrame) -> None:
        self._write(self._path(owner, ds_id, name), self._pickler(_without_roles(df)))

    def _save_meta(self, owner: str, ds_id: str, meta: DatasetMeta) -> None:
        self._write(self._path(owner, ds_id, "meta.pkl"), self._pickler(meta))

    def _new_revision(self, owner: str, ds_id: str) -> str:
        revision = uuid.uuid4().hex
        self._write(self._path(owner, ds_id, "revision"),
                    lambda f: f.write(revision.encode("ascii")))
        return revision

    # ── memory ───────────────────────────────────────────
    @staticmethod
    def _frame_bytes(df: Optional[pd.DataFrame]) -> int:
        """Memory a frame holds. Measured on a sample and scaled: a deep
        count of a million text cells takes seconds."""
        if df is None or not len(df):
            return 0
        sample = df.head(5000)
        per_row = sample.memory_usage(deep=True, index=True).sum() / len(sample)
        return int(per_row * len(df))

    def _touch_mem(self, owner: str, ds_id: str, active, meta, revision: str) -> None:
        mkey = self._mkey(owner, ds_id)
        self._mem.pop(mkey, None)
        self._mem[mkey] = {"active": active, "meta": meta, "revision": revision,
                           "bytes": self._frame_bytes(active)}
        while len(self._mem) > 1 and self.memory_bytes() > self._MEM_BUDGET:
            oldest = next(iter(self._mem))
            self._mem.pop(oldest)
            # Its analysis results go with it; they were never released and
            # outlived every frame they described.
            self._caches.pop(oldest, None)

    def memory_bytes(self) -> int:
        """Bytes of working frames held in memory."""
        with self._lock:
            return sum(e.get("bytes", 0) for e in self._mem.values())

    def memory_stats(self) -> dict:
        with self._lock:
            return {"datasets_in_memory": len(self._mem),
                    "memory_mb": round(self.memory_bytes() / 2**20, 1),
                    "budget_mb": round(self._MEM_BUDGET / 2**20, 1),
                    "datasets_with_cached_results": len(self._caches)}


# ── several servers ──────────────────────────────────────

def _meta_to_json(meta: DatasetMeta) -> str:
    return json.dumps(dataclasses.asdict(meta), default=str)


def _meta_from_json(text: str) -> DatasetMeta:
    known = {f.name for f in dataclasses.fields(DatasetMeta)}
    return DatasetMeta(**{k: v for k, v in json.loads(text).items() if k in known})


class SharedDatasetStore(DatasetStore):
    """The same store for several servers (see services/db.py).

    The `datasets` table holds each dataset's metadata, its revision and the
    name of the file with its working frame. That file is named after the
    revision that wrote it and never changed afterwards: a change writes a
    new file, points the row at it in one transaction, then deletes the old
    one. A server therefore reads a frame and its revision as one consistent
    pair, or finds the file gone, looks at the row again and reads the new
    one.

    Memory stays per server: a frame held there is used only while its
    revision is the one in the table.
    """

    shared = True

    def __init__(self, engine=None, blobs=None):
        from app.services import db
        self._db = db
        self._engine = engine
        self._blob_store = blobs
        self._init_memory()

    def _eng(self):
        return self._engine or self._db.engine()

    def _blobs(self):
        if self._blob_store is None:
            from app.services import blobs
            self._blob_store = blobs.folder("datasets")
        return self._blob_store

    def _key(self, owner: str, ds_id: str, name: str) -> str:
        return "{}/{}/{}".format(self._safe(owner), self._safe(ds_id), name)

    def _where(self, stmt, owner: str, ds_id: str):
        t = self._db.datasets
        return stmt.where(t.c.owner == owner).where(t.c.dataset_id == ds_id)

    def _dump(self, key: str, obj: Any) -> int:
        from app.services.blobs import dump_signed
        return dump_signed(self._blobs(), key, obj, self._eng())

    def _load_blob(self, key: str) -> Optional[Any]:
        from app.services.blobs import load_signed
        try:
            return load_signed(self._blobs(), key, self._eng())
        except FileNotFoundError:
            return None

    def _drop(self, key: str) -> None:
        """Delete a file nothing points at any more. Failing to only leaves
        an orphan, which sweep_orphans collects later."""
        try:
            self._blobs().delete(key)
        except Exception:
            logger.warning("could not delete %s; the cleanup will", key, exc_info=True)

    # reads ----------------------------------------------------------------
    def _snapshot(self, owner: str, ds_id: str) -> Optional[_Snapshot]:
        from sqlalchemy import select
        t = self._db.datasets
        with self._db.transaction(self._eng()) as c:
            row = c.execute(self._where(select(t.c.revision, t.c.active_key, t.c.meta),
                                        owner, ds_id)).first()
        if row is None:
            return None
        return _Snapshot(row.revision, row.active_key, _meta_from_json(row.meta))

    def _still_current(self, owner: str, ds_id: str, snap: _Snapshot) -> bool:
        # The frame's file is written once and its metadata came in the same
        # row, so the pair is consistent whatever has happened since.
        return True

    def _frame_at(self, owner: str, ds_id: str, snap: _Snapshot,
                  which: str = "active") -> Optional[pd.DataFrame]:
        key = snap.active_key if which == "active" else self._key(owner, ds_id, f"{which}.pkl")
        return self._load_blob(key)

    def _meta_at(self, owner: str, ds_id: str, snap: _Snapshot) -> Optional[DatasetMeta]:
        return snap.meta

    def _list(self, owner: Optional[str]) -> list[DatasetMeta]:
        from sqlalchemy import select
        t = self._db.datasets
        stmt = select(t.c.meta).order_by(t.c.uploaded_at.desc())
        if owner is not None:
            stmt = stmt.where(t.c.owner == owner)
        with self._db.transaction(self._eng()) as c:
            return [_meta_from_json(r.meta) for r in c.execute(stmt)]

    def count(self, owner: str) -> int:
        return self.held_by([self._safe(owner)])[owner][0]

    def bytes_stored(self, owner: str) -> int:
        return self.held_by([self._safe(owner)])[owner][1]

    def held_by(self, owners: list[str]) -> dict[str, tuple[int, int]]:
        """Uploads and working copies; not the caches, which the app makes
        for itself."""
        from sqlalchemy import func, select
        t = self._db.datasets
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t.c.owner, func.count(),
                                    func.sum(t.c.raw_bytes + t.c.active_bytes))
                             .where(t.c.owner.in_(owners)).group_by(t.c.owner)).all()
        return {**{o: (0, 0) for o in owners}, **{o: (int(n), int(size)) for o, n, size in rows}}

    # changes --------------------------------------------------------------
    def _store_new(self, owner: str, ds_id: str, df: pd.DataFrame, meta: DatasetMeta) -> str:
        return self.put(owner, ds_id, meta, lambda _which: df)

    def put(self, owner: str, ds_id: str, meta: DatasetMeta,
            frame: Callable[[str], pd.DataFrame]) -> str:
        """Store a whole dataset under an id that is not in use: its files,
        then the row that makes it exist. `frame("raw")` and `frame("active")`
        give the upload and the working copy, asked for one at a time."""
        from sqlalchemy import insert
        revision = uuid.uuid4().hex
        active_key = self._key(owner, ds_id, f"active-{revision}.pkl")
        try:
            raw = self._dump(self._key(owner, ds_id, "raw.pkl"), _without_roles(frame("raw")))
            active = self._dump(active_key, _without_roles(frame("active")))
            self._db.atomic(lambda c: c.execute(insert(self._db.datasets).values(
                owner=owner, dataset_id=ds_id, meta=_meta_to_json(meta), revision=revision,
                active_key=active_key, uploaded_at=meta.uploaded_at, raw_bytes=raw,
                active_bytes=active)), self._eng())
        except BaseException:
            self._take_back(owner, ds_id, active_key)
            raise
        return revision

    def _take_back(self, owner: str, ds_id: str, key: str) -> None:
        """Delete what a change that failed wrote, unless the row points at
        it after all: when the connection breaks during a commit, the change
        may have been made. Deleting its file then would lose the data. While
        the database cannot say, the files stay for the cleanup."""
        try:
            now = self._snapshot(owner, ds_id)
            if now is None:
                self._blobs().delete_prefix(f"{owner}/{ds_id}/")
            elif now.active_key != key:
                self._blobs().delete(key)
        except Exception:
            logger.warning("could not take back %s; the cleanup will", key, exc_info=True)

    def _store_active(self, owner: str, ds_id: str,
                      df: pd.DataFrame) -> Optional[tuple[str, DatasetMeta]]:
        from sqlalchemy import select, update
        t = self._db.datasets
        revision = uuid.uuid4().hex
        key = self._key(owner, ds_id, f"active-{revision}.pkl")
        size = self._dump(key, _without_roles(df))

        def swap(c):
            row = c.execute(self._where(select(t.c.active_key, t.c.meta), owner, ds_id)
                            .with_for_update()).first()
            if row is None:
                return None
            meta = dataclasses.replace(_meta_from_json(row.meta), rows=len(df),
                                       cols=df.shape[1])
            c.execute(self._where(update(t), owner, ds_id).values(
                revision=revision, active_key=key, meta=_meta_to_json(meta),
                active_bytes=size))
            return row.active_key, meta
        try:
            swapped = self._db.atomic(swap, self._eng())
        except BaseException:
            self._take_back(owner, ds_id, key)
            raise
        if swapped is None:
            self._drop(key)
            return None
        old_key, meta = swapped
        self._drop(old_key)
        return revision, meta

    def _store_roles(self, owner: str, ds_id: str, snap: _Snapshot,
                     roles: dict) -> Optional[tuple[str, DatasetMeta]]:
        from sqlalchemy import select, update
        t = self._db.datasets
        revision = uuid.uuid4().hex

        def save(c):
            row = c.execute(self._where(select(t.c.revision, t.c.meta), owner, ds_id)
                            .with_for_update()).first()
            if row is None or row.revision != snap.revision:
                return None
            meta = dataclasses.replace(_meta_from_json(row.meta), column_roles=roles)
            c.execute(self._where(update(t), owner, ds_id).values(
                revision=revision, meta=_meta_to_json(meta)))
            return revision, meta
        return self._db.atomic(save, self._eng())

    def _remove(self, owner: str, ds_id: str) -> bool:
        from sqlalchemy import delete
        existed = self._db.atomic(lambda c: c.execute(self._where(
            delete(self._db.datasets), owner, ds_id)).rowcount > 0, self._eng())
        # The row first: with it gone the dataset no longer exists, and files
        # a failed delete leaves behind are orphans the cleanup collects.
        try:
            self._blobs().delete_prefix(f"{owner}/{ds_id}/")
        except Exception:
            logger.warning("could not delete the files of %s/%s; the cleanup will",
                           owner, ds_id, exc_info=True)
        return existed

    def sweep_orphans(self, older_than: float = 86400) -> int:
        """Delete files no dataset row points at: left by a server that
        stopped mid-upload or mid-change, or by a delete storage refused.
        Only files older than `older_than` seconds, since an upload writes
        its files before its row."""
        from sqlalchemy import select
        t = self._db.datasets
        blobs = self._blobs()
        files = blobs.list("")
        # Read the rows after the listing: a dataset created in between has
        # its files in neither, never in the listing alone.
        with self._db.transaction(self._eng()) as c:
            live = {(r.owner, r.dataset_id): r.active_key
                    for r in c.execute(select(t.c.owner, t.c.dataset_id, t.c.active_key))}
        cutoff = time.time() - older_than
        removed = 0
        for b in files:
            parts = b.key.split("/")
            if b.mtime > cutoff or len(parts) != 3:
                continue
            owner, ds_id, name = parts
            active = live.get((owner, ds_id))
            stale_frame = name.startswith("active-") and b.key != active
            if active is None or stale_frame:
                self._drop(b.key)
                removed += 1
        if removed:
            logger.info("removed %d orphaned dataset files", removed)
        return removed

    # caches ---------------------------------------------------------------
    def _cache_load(self, owner: str, ds_id: str, key: str) -> Optional[tuple]:
        return self._load_blob(self._key(owner, ds_id, self._cache_file(key)))

    def _cache_store(self, owner: str, ds_id: str, key: str, payload: tuple) -> None:
        self._dump(self._key(owner, ds_id, self._cache_file(key)), payload)

    def _cache_clear(self, owner: str, ds_id: str) -> None:
        try:
            self._blobs().delete_prefix(f"{owner}/{ds_id}/cache_")
        except Exception:
            # Harmless: each carries the revision it was computed for.
            logger.warning("could not clear the caches of %s/%s", owner, ds_id, exc_info=True)


def _make_store() -> DatasetStore:
    from app.services import db
    return SharedDatasetStore() if db.enabled() else DatasetStore()


store = _make_store()
