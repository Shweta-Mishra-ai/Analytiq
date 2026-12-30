"""
app/migrate.py — moving one server's data to the database several servers
share, and putting a backup into one.

    python -m app.migrate                    copy DATA_DIR into DATABASE_URL
    python -m app.migrate --from /old/data   copy another folder
    python -m app.migrate --dry-run          read everything, store nothing
    python -m app.migrate --restore FILE     put a backup into an empty database

Run it with the settings of the new servers (DATABASE_URL, S3_BUCKET, ...)
while every server is stopped: what a running one changes meanwhile would be
missed. The folder is only read, so the way back is to start the old server
again.

It can be run again until it has succeeded. What the database already has
stays as it is there, a balance is added once, and a dataset exists only
when all of it has been stored. A file that cannot be read is reported and
the rest is still copied.

Accounts go first. Everything else belongs to one, and a record is copied
only when the account of that name in the database is the same account: two
clients of two servers may both be "acme", and neither may see the other's.

Backups hold pickled files, which can run code when they are read. Restore
only what your own server wrote.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import logging
import os
import pickle
import shutil
import sys
import tarfile
import tempfile
import time
import uuid
import zlib
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Callable, Dict, Iterator, List, Optional, Tuple

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.exc import DataError, IntegrityError

from app.config import config
from app.services import blobs, db, dbdump, files
from app.services.status import is_outage, reason

logger = logging.getLogger(__name__)

# Set in the database once a folder has been copied in full.
_DONE = "moved_from_files"
# Which backup is being restored, until it has been: a run cut short can then
# be repeated although the database is no longer empty.
_RESTORING = "restoring"


class Refused(RuntimeError):
    """Nothing was done, and why."""


class _NotCopied(Exception):
    """One thing was left out, and why."""


@dataclass
class Report:
    copied: Counter = field(default_factory=Counter)      # "invoice" -> how many
    present: Counter = field(default_factory=Counter)
    problems: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def text(self, verb: str) -> str:
        lines = [f"{verb}: {_counted(self.copied) or 'nothing'}."]
        if self.present:
            lines.append(f"In the database already: {_counted(self.present)}.")
        lines += self.notes
        if self.problems:
            n = len(self.problems)
            lines.append("{} need{} your attention:".format(
                "1 thing" if n == 1 else f"{n} things", "s" if n == 1 else ""))
            lines += [f"  - {p}" for p in self.problems]
        return "\n".join(lines)


def _counted(counts: Counter) -> str:
    return ", ".join("{:,} {}{}".format(n, kind, "" if n == 1 else "s")
                     for kind, n in counts.items() if n)


def _setting(eng, name: str) -> Optional[bytes]:
    t = db.app_settings
    with db.transaction(eng) as c:
        v = c.execute(select(t.c.value).where(t.c.name == name)).scalar()
    return bytes(v) if v is not None else None


def _clear_setting(eng, name: str) -> None:
    t = db.app_settings
    db.atomic(lambda c: c.execute(delete(t).where(t.c.name == name)), eng)


# ── before anything is stored ────────────────────────────

def _database():
    """The shared database, once it and the storage are known to work."""
    if not db.enabled():
        raise Refused("DATABASE_URL is not set, so there is no shared database to copy into.")
    try:
        eng = db.engine()
    except Exception as e:
        raise Refused(f"The shared database cannot be used: {reason(e)}") from e
    try:
        blobs.store().check()
    except Exception as e:
        raise Refused(f"The file storage cannot be used: {reason(e)}") from e
    return eng


def _claim_storage(eng, take_over: bool, dry: bool, replaced: bool = False) -> None:
    """Make sure this is the storage of this database's servers, and of no
    other installation: two sharing one would each delete the other's files
    as leftovers."""
    owner, mine = blobs.storage_owner(), blobs.installation_id(eng)
    if owner is None and not replaced and _setting(eng, blobs.MARKED):
        raise Refused(
            "The servers of this database have kept their files somewhere else so far. Check "
            "S3_BUCKET, S3_PREFIX and DATA_DIR. If that storage was lost or replaced, run "
            "python -m app.migrate --check-storage first.")
    if owner not in (None, mine) and not take_over:
        raise Refused(
            "The file storage was used with another database. Check DATABASE_URL, S3_BUCKET "
            "and S3_PREFIX. Only if the servers with that other database are gone for good, "
            "add --take-over-storage. Files that this database then does not know are "
            "deleted after a day.")
    if not dry:
        blobs.take_storage(eng=eng)


def _need_room(need: int, what: str, folder: str = "") -> None:
    """Refuse what would not fit into `folder`, by default the one the
    servers share (there is none to fill when the files go to S3)."""
    if not folder:
        if blobs.store().kind != "local":
            return
        folder = config.data_dir
    free = shutil.disk_usage(folder).free - config.min_free_disk_mb * 2**20
    if need > free:
        raise Refused("{} need {:,} MB on the disk that holds {}, and {:,} MB may be used "
                      "(MIN_FREE_DISK_MB stays free).".format(
                          what, need // 2**20 + 1, folder, max(0, free) // 2**20))


# ── reading a single server's folder ─────────────────────

@contextmanager
def _reading(name: str) -> Iterator[None]:
    """An error in here is the file's: it is damaged, or not what it should be."""
    try:
        yield
    except Exception as e:
        raise _NotCopied(f"{name} cannot be read ({reason(e)})") from e


def _unpickled(path: str) -> Any:
    with open(path, "rb") as f:
        # Written by the server being moved; uploads are never unpickled.
        return pickle.load(f)  # nosec B301


def _subfolders(path: str) -> List[str]:
    if not os.path.isdir(path):
        return []
    return sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))


def _size(paths: List[str]) -> int:
    return sum(os.path.getsize(p) for p in paths if os.path.exists(p))


# ── copying it ───────────────────────────────────────────

# Who the data of a server without accounts belongs to (services/auth.py).
_NO_ACCOUNT_NEEDED = {"local", "admin"}


class _Copy:
    """One run. With `dry` everything is read and compared, nothing stored."""

    def __init__(self, src: str, dry: bool, eng):
        self.src, self.dry, self.eng = src, dry, eng
        self.report = Report()
        self.accounts: Dict[str, Any] = {}          # in the folder
        self.there: Dict[str, float] = {}           # in the database: name -> created_at
        self.told: set = set()

    def run(self) -> Report:
        self._read_accounts()
        self._part("The sign-in key", self._token_key)
        self._part("Accounts", self._copy_accounts)
        # Each needs the one before. Without the payments credited so far, an
        # order would be credited again; without the invoices issued so far,
        # it would get a second one, and the numbering would start again at 1.
        money = (("Credits", self._copy_credits), ("Invoices", self._copy_invoices),
                 ("Payment orders", self._copy_orders), ("UPI payments", self._copy_upi))
        for i, (what, step) in enumerate(money):
            if not self._part(what, step):
                left = [w for w, _s in money[i + 1:]]
                if left:
                    self.report.problems.append("{}: not copied, because they need the {}.".format(
                        ", ".join(left), what.lower()))
                break
        self._copy_files()
        return self.report

    @contextmanager
    def _each(self, what: str) -> Iterator[None]:
        """Around one thing: when it cannot be copied, that is reported and
        the rest goes on. An outage is not caught: everything after it would
        fail as well, and the run is repeated once it is over."""
        try:
            yield
        except (_NotCopied, IntegrityError, DataError) as e:
            why = str(e) if isinstance(e, _NotCopied) else reason(e)
            self.report.problems.append(f"{what}: not copied. {why[:1].upper()}{why[1:]}.")

    def _part(self, what: str, step: Callable[[], None]) -> bool:
        with self._each(what):
            step()
            return True
        return False

    def _json(self, name: str, default: Any) -> Any:
        with _reading(f"billing/{name}"):
            data = files.load_json(os.path.join(self.src, "billing", name), default)
            if type(data) is not type(default):
                raise ValueError("it does not hold what it should")
            return data

    # accounts -----------------------------------------------------------
    def _read_accounts(self) -> None:
        path = os.path.join(self.src, "users.pkl")
        if os.path.exists(path):
            try:
                self.accounts = dict(_unpickled(path))
            except Exception as e:
                # The old server does not start with it either. Without it
                # nobody can say whose the rest is.
                raise Refused(f"The accounts in {path} cannot be read ({reason(e)}). Restore "
                              "that file from a backup first.") from e
        with db.transaction(self.eng) as c:
            self.there = {r.username: r.created_at for r in
                          c.execute(select(db.users.c.username, db.users.c.created_at))}

    def _ours(self, name: str) -> bool:
        """Whether what belongs to `name` in the folder may go under that
        name in the database: nobody has it there, or the same account does."""
        if name not in self.there:
            return True
        mine = self.accounts.get(name)
        if mine is not None and float(mine.created_at) == self.there[name]:
            return True
        if name not in self.told:
            self.told.add(name)
            self.report.problems.append(
                (f"The database has another account called '{name}'. Nothing of the '{name}' in "
                 "this folder was copied") if mine is not None else
                (f"The folder has the payment records of a deleted account '{name}', and the "
                 "database has a new account of that name. They were not copied"))
            self.report.problems[-1] += ", or one client would see the other's data."
        return False

    def _copy_accounts(self) -> None:
        from app.services.user_store import SqlUserStore
        t = db.users
        with db.transaction(self.eng) as c:
            emails = {r.email_key: r.username for r in
                      c.execute(select(t.c.email_key, t.c.username)) if r.email_key}
        new: List[Tuple[str, dict]] = []
        for name, user in sorted(self.accounts.items()):
            if name in self.there:
                if self._ours(name):
                    self.report.present["account"] += 1
                continue
            what = f"Account '{name}'"
            with self._each(what):
                with _reading("users.pkl"):
                    row = SqlUserStore.row_of(user)
                if row["email_key"]:
                    if row["email_key"] in emails:
                        raise _NotCopied("the account '{}' has the same email address".format(
                            emails[row["email_key"]]))
                    emails[row["email_key"]] = name
                new.append((what, row))
        self._insert("account", t, new)

    def _token_key(self) -> None:
        """What sign-ins are signed with: without it every client would have
        to sign in again."""
        path = os.path.join(self.src, ".secret_key")
        if not os.path.exists(path):
            return
        with _reading(".secret_key"):
            with open(path, "rb") as f:
                key = f.read()
        if len(key) >= 32 and not self.dry and db.setting("token_secret", lambda: key,
                                                          self.eng) != key:
            self.report.notes.append("The new servers have been in use and have a sign-in key of "
                                     "their own: clients sign in once more.")

    # records ------------------------------------------------------------
    def _insert(self, kind: Optional[str], table, rows: List[Tuple[str, dict]]) -> None:
        """Store new rows, each with what to call it when it is refused."""
        def store(part: List[Tuple[str, dict]]) -> None:
            if part and not self.dry:
                db.atomic(lambda c: c.execute(insert(table), [v for _w, v in part]), self.eng)
            if kind:
                self.report.copied[kind] += len(part)
        for i in range(0, len(rows), 500):
            part = rows[i:i + 500]
            try:
                store(part)
            except (IntegrityError, DataError):
                for one in part:                    # which of them was it?
                    with self._each(one[0]):
                        store([one])

    def _stored(self, *columns) -> Dict[Any, Any]:
        """{first column: row} of a whole table."""
        with db.transaction(self.eng) as c:
            return {r[0]: r for r in c.execute(select(*columns))}

    def _copy_credits(self) -> None:
        data = self._json("credits.json", {})
        ledger = self._ledger()
        with _reading("billing/credits.json"):
            accounts = dict(data.get("accounts") or {})
            refs = [str(r) for r in data.get("refs") or []]
            nets = data.get("nets") or {}
            pools = [{"net": str(n), "day": str(nets["day"]), "used": int(used)}
                     for n, used in (nets.get("used") or {}).items()]
            # Work the old server did not live to finish: given back by the new.
            held: Dict[str, List[dict]] = {}
            for key, h in (data.get("held") or {}).items():
                held.setdefault(str(h["user"]), []).append({
                    "id": str(key), "username": str(h["user"]), "action": str(h["action"]),
                    "free": int(h["free"]), "paid": int(h["paid"]), "day": str(h["day"]),
                    "t": float(h["t"])})
        moved = {r for r in self._stored(db.credit_refs.c.ref) if r.startswith("moved:")}
        for name in sorted(set(accounts) | set(ledger)):
            if not self._ours(name):
                continue
            with self._each(f"The credits of '{name}'"):
                balance = None
                if name in accounts:
                    with _reading("billing/credits.json"):
                        a = accounts[name]
                        balance = {"username": name, "paid": int(a.get("paid") or 0),
                                   "free_day": str(a.get("free_day") or ""),
                                   "free_used": int(a.get("free_used") or 0),
                                   "unlimited": bool(a.get("unlimited")),
                                   "net": str(a.get("net") or "")}
                if f"moved:{name}" in moved:
                    self.report.present["credit balance"] += balance is not None
                    continue
                self._copy_balance(name, balance, ledger.get(name, []), held.get(name, []))
                self.report.copied["credit balance"] += balance is not None
        self._copy_refs(refs, ledger)
        if not self.dry:
            db.atomic(lambda c: [db.insert_ignore(c, db.credit_networks, p, ["net"])
                                 for p in pools], self.eng)

    def _copy_balance(self, name: str, balance: Optional[dict], entries: List[dict],
                      held: List[dict]) -> None:
        """A client's balance and its history: both or neither, and once."""
        if self.dry:
            return
        t = db.credit_accounts

        def run(c) -> None:
            if not db.insert_ignore(c, db.credit_refs, {"ref": f"moved:{name}", "username": name,
                                                        "t": time.time()}, ["ref"]):
                return
            if balance and not db.insert_ignore(c, t, balance, ["username"]):
                # The client has been on a new server already: that row holds
                # what happened there, and this balance comes on top of it.
                now = c.execute(select(t).where(t.c.username == name).with_for_update()).one()
                c.execute(update(t).where(t.c.username == name).values(
                    paid=now.paid + balance["paid"], net=now.net or balance["net"],
                    unlimited=bool(now.unlimited or balance["unlimited"])))
            if entries:
                c.execute(insert(db.credit_ledger), entries)
            if held:
                c.execute(insert(db.credit_holds), held)
        db.atomic(run, self.eng)

    def _ledger(self) -> Dict[str, List[dict]]:
        """The history of every account, in order. A line cut short by a
        crash is left out, as the server itself does."""
        path = os.path.join(self.src, "billing", "ledger.jsonl")
        out: Dict[str, List[dict]] = {}
        if not os.path.exists(path):
            return out
        with _reading("billing/ledger.jsonl"):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                        row = {"t": float(e["t"]), "username": str(e["user"]),
                               "change": int(e["change"]), "kind": str(e["kind"])[:32],
                               "note": str(e.get("note") or "")[:500],
                               "ref": str(e.get("ref") or "")[:200]}
                    except (ValueError, KeyError, TypeError):
                        continue
                    out.setdefault(row["username"], []).append(row)
        return out

    def _copy_refs(self, refs: List[str], ledger: Dict[str, List[dict]]) -> None:
        """The payments credited so far. A provider repeats its message for
        days; without these the repeat would be credited again."""
        by_ref = {e["ref"]: e for entries in ledger.values() for e in entries if e["ref"]}
        have = self._stored(db.credit_refs.c.ref)
        new = [{"ref": r, "username": by_ref[r]["username"] if r in by_ref else "",
                "t": by_ref[r]["t"] if r in by_ref else 0.0}
               for r in dict.fromkeys(refs) if r not in have]
        self._insert(None, db.credit_refs, [(f"Payment {v['ref']}", v) for v in new])

    def _copy_invoices(self) -> None:
        from app.services.invoices import SqlInvoiceBook
        book = self._json("invoices.json", {})
        t = db.invoices
        stored = self._stored(t.c.number, t.c.ref)
        refs = {r.ref: r.number for r in stored.values()}
        new: List[Tuple[str, dict]] = []
        for inv in book.get("invoices") or []:
            what = "Invoice {}".format(inv.get("number", "?") if isinstance(inv, dict) else "?")
            with self._each(what):
                with _reading("billing/invoices.json"):
                    row = SqlInvoiceBook.row_of(inv)
                if not self._ours(row["username"]):
                    continue
                if row["number"] in stored:
                    if stored[row["number"]].ref != row["ref"]:
                        raise _NotCopied("the database has another invoice of that number")
                    self.report.present["invoice"] += 1
                    continue
                if row["ref"] in refs:
                    raise _NotCopied(f"its payment has the invoice {refs[row['ref']]} in the "
                                     "database")
                refs[row["ref"]] = row["number"]
                new.append((what, row))
        self._insert("invoice", t, new)
        with _reading("billing/invoices.json"):
            counters = {str(fy): int(n) for fy, n in (book.get("counters") or {}).items()}
        if not self.dry:
            db.atomic(lambda c: self._raise_counters(c, counters), self.eng)

    @staticmethod
    def _raise_counters(c, counters: Dict[str, int]) -> None:
        """The next invoice follows the last one of either side."""
        t = db.invoice_counters
        for fy, n in counters.items():
            if not db.insert_ignore(c, t, {"fy": fy, "seq": n}, ["fy"]):
                c.execute(update(t).where(t.c.fy == fy).where(t.c.seq < n).values(seq=n))

    def _copy_orders(self) -> None:
        from app.services.billing import SqlOrderBook
        t = db.orders
        stored = self._stored(t.c.key)
        new: List[Tuple[str, dict]] = []
        for key, order in self._json("orders.json", {}).items():
            what = f"Payment order {key}"
            with self._each(what):
                with _reading("billing/orders.json"):
                    row = SqlOrderBook.row_of(key, order)
                if not self._ours(row["username"]):
                    continue
                if key in stored:
                    self.report.present["payment order"] += 1
                else:
                    new.append((what, row))
        self._insert("payment order", t, new)

    def _copy_upi(self) -> None:
        from app.services.billing import SqlUpiQueue
        t = db.upi_requests
        stored = self._stored(t.c.id, t.c.utr, t.c.status)
        live = {r.utr for r in stored.values() if r.status != "rejected"}
        new: List[Tuple[str, dict]] = []
        for item in self._json("upi_requests.json", []):
            what = "UPI payment {}".format(item.get("id", "?") if isinstance(item, dict) else "?")
            with self._each(what):
                with _reading("billing/upi_requests.json"):
                    row = SqlUpiQueue.row_of(item)
                if not self._ours(row["username"]):
                    continue
                if row["id"] in stored:
                    self.report.present["UPI payment"] += 1
                    continue
                if row["status"] != "rejected":
                    if row["utr"] in live:
                        raise _NotCopied(
                            "the reference ending {} was reported by '{}' although another "
                            "report has it. Check that it was not credited twice".format(
                                row["utr"][-4:], row["username"]))
                    live.add(row["utr"])
                new.append((what, row))
        self._insert("UPI payment", t, new)

    # files --------------------------------------------------------------
    def _owners(self, folder: str) -> Iterator[Tuple[str, str]]:
        """(client, their folder) for every client whose files may be copied."""
        for owner in _subfolders(os.path.join(self.src, folder)):
            path = os.path.join(self.src, folder, owner)
            if owner not in self.accounts and owner not in _NO_ACCOUNT_NEEDED:
                if os.listdir(path):
                    self.report.problems.append(
                        f"{folder}/{owner}: not copied. There is no account '{owner}', and "
                        "whoever opens one next would see it.")
            elif self._ours(owner):
                yield owner, path

    def _copy_files(self) -> None:
        with db.transaction(self.eng) as c:
            sets = {(r.owner, r.dataset_id) for r in
                    c.execute(select(db.datasets.c.owner, db.datasets.c.dataset_id))}
            bases = {(r.owner, r.kb_id) for r in
                     c.execute(select(db.knowledge_bases.c.owner, db.knowledge_bases.c.kb_id))}
        todo: List[Tuple[Callable[[str, str, str], None], str, str, str]] = []
        need = 0
        for owner, folder in self._owners("datasets"):
            for ds_id in _subfolders(folder):
                path = os.path.join(folder, ds_id)
                if not os.path.exists(os.path.join(path, "meta.pkl")):
                    continue                    # an upload that never finished
                if (owner, ds_id) in sets:
                    self.report.present["dataset"] += 1
                    continue
                todo.append((self._copy_dataset, owner, ds_id, path))
                need += _size([os.path.join(path, n) for n in ("raw.pkl", "active.pkl")])
        for owner, folder in self._owners("rag"):
            for name in sorted(os.listdir(folder)):
                if not name.endswith(".pkl"):
                    continue
                if (owner, name[:-4]) in bases:
                    self.report.present["knowledge base"] += 1
                    continue
                path = os.path.join(folder, name)
                todo.append((self._copy_kb, owner, name[:-4], path))
                need += _size([path])
        if todo:
            _need_room(need, "The clients' files")
        for step, owner, ident, path in todo:
            step(owner, ident, path)

    def _copy_dataset(self, owner: str, ds_id: str, path: str) -> None:
        from app.services.dataset_store import DatasetMeta, SharedDatasetStore
        what = f"Dataset {ds_id} of '{owner}'"
        lost: Dict[str, str] = {}

        def frame(which: str):
            """The upload or the working copy. If one of them is damaged the
            other takes its place, which is said in the report."""
            for name in (which, "active" if which == "raw" else "raw"):
                try:
                    return _unpickled(os.path.join(path, f"{name}.pkl"))
                except Exception as e:
                    lost[name] = reason(e)
            raise _NotCopied("neither the uploaded file nor the working copy can be read "
                             f"({lost['raw']})")
        with self._each(what):
            with _reading("meta.pkl"):
                meta = _unpickled(os.path.join(path, "meta.pkl"))
                if not isinstance(meta, DatasetMeta):
                    raise ValueError("it does not describe a dataset")
            if meta.owner and meta.owner != owner:
                raise _NotCopied(f"it says it belongs to '{meta.owner}'")
            meta = dataclasses.replace(meta, dataset_id=ds_id, owner=owner)
            if self.dry:
                for which in ("raw", "active"):
                    frame(which)
            else:
                SharedDatasetStore(self.eng).put(owner, ds_id, meta, frame)
            self.report.copied["dataset"] += 1
            if "raw" in lost:
                self.report.problems.append(
                    f"{what}: the uploaded file cannot be read ({lost['raw']}). The working copy "
                    "was copied in its place, so a reset does not bring back the original.")
            if "active" in lost:
                self.report.problems.append(
                    f"{what}: the working copy cannot be read ({lost['active']}). The uploaded "
                    "file was copied in its place, without the cleaning steps made since.")

    def _copy_kb(self, owner: str, kb_id: str, path: str) -> None:
        from app.rag.shared_store import SharedKnowledgeBase, SharedRagStore
        from app.rag.vector_store import KnowledgeBase
        with self._each(f"Knowledge base {kb_id} of '{owner}'"):
            with _reading(f"{kb_id}.pkl"):
                old = KnowledgeBase.load(path)
                kb = SharedKnowledgeBase(SharedRagStore(self.eng), owner, kb_id, str(old.name))
                kb.created_at = float(old.created_at)
                kb._v = dataclasses.replace(old._v, revision="")
            if not self.dry:
                kb.save()
            self.report.copied["knowledge base"] += 1


def copy(src: Optional[str] = None, dry: bool = False, again: bool = False,
         take_over: bool = False) -> Report:
    """Copy a single server's folder into the shared database and storage."""
    eng = _database()
    src = os.path.abspath(src or config.data_dir)
    if not any(os.path.exists(os.path.join(src, n)) for n in
               ("users.pkl", "billing", "datasets", "rag")):
        raise Refused(f"{src} does not hold a server's data (DATA_DIR of the old server).")
    done = _setting(eng, _DONE)
    if done and not again:
        raise Refused("A server's data was copied into this database on {}. Copying again would "
                      "bring back what clients have deleted since. To do it all the same, add "
                      "--again.".format(done.decode()))
    _claim_storage(eng, take_over, dry)
    report = _Copy(src, dry, eng).run()
    if not dry and not report.problems:
        db.put_setting(_DONE, time.strftime("%Y-%m-%d").encode(), eng)
    return report


# ── putting a backup back ────────────────────────────────

_KINDS = {"users": "account", "credit_accounts": "credit balance", "invoices": "invoice",
          "orders": "payment order", "upi_requests": "UPI payment", "datasets": "dataset",
          "knowledge_bases": "knowledge base"}


@contextmanager
def _archive(path: str) -> Iterator[tarfile.TarFile]:
    with gzip.open(path, "rb") as gz, tarfile.open(fileobj=gz, mode="r:") as tar:
        yield tar
        while gz.read(1 << 20):          # to the end, where the checksum is
            pass


def _look_into(path: str, dump: BinaryIO) -> Tuple[bool, int]:
    """Read a backup from end to end. Returns whether several servers made
    it (their database is then in `dump`) and how many bytes its files take."""
    shared = single = False
    size = 0
    try:
        with _archive(path) as tar:
            for m in tar:
                if m.name == "database.jsonl" and m.isreg():
                    shared = True
                    shutil.copyfileobj(tar.extractfile(m), dump)
                elif m.name.startswith(("data/", "files/")):
                    single = single or m.name.startswith("data/")
                    size += m.size
    except (tarfile.TarError, EOFError, OSError, zlib.error) as e:
        raise Refused(f"{path} is damaged, or is not a backup of this app ({reason(e)}).") from e
    if not shared and not single:
        raise Refused(f"{path} is not a backup of this app.")
    return shared, size


def restore(path: str, dry: bool = False, take_over: bool = False) -> Report:
    """Put a backup into an empty database and the storage beside it."""
    if not os.path.isfile(path):
        raise Refused(f"There is no file {path}.")
    eng = _database()
    with tempfile.TemporaryFile() as dump:
        shared, size = _look_into(path, dump)
        mark = "{}-{}".format(os.path.basename(path), size)[-200:].encode()
        started = _setting(eng, _RESTORING) == mark
        if dbdump.in_use(eng) and not started:
            raise Refused("The database already holds accounts or data. A backup is restored "
                          "into an empty one: create a new database and set DATABASE_URL to it.")
        if shared:
            report = _restore_shared(path, dump, size, mark, dry, take_over, eng)
        else:
            report = _restore_single(path, size, mark, dry, take_over, eng)
    if not dry:
        _clear_setting(eng, _RESTORING)
    return report


def _restore_single(path: str, size: int, mark: bytes, dry: bool, take_over: bool, eng) -> Report:
    """A backup made by a single server is unpacked and copied in."""
    with tempfile.TemporaryDirectory(prefix="analytiq-restore-") as folder:
        _need_room(size, "The files in the backup", folder)
        with _archive(path) as tar:
            tar.extractall(folder, members=(m for m in tar if m.name.startswith("data/")),
                           filter="data")
        if not dry:
            db.put_setting(_RESTORING, mark, eng)
        return copy(os.path.join(folder, "data"), dry, take_over=take_over)


def _restore_shared(path: str, dump: BinaryIO, size: int, mark: bytes, dry: bool,
                    take_over: bool, eng) -> Report:
    try:
        rows = dbdump.check(dump)
    except dbdump.NotADump as e:
        raise Refused(f"{path} cannot be restored. {e}") from e
    report = Report(copied=Counter({kind: rows[t] for t, kind in _KINDS.items() if rows.get(t)}))
    _need_room(size, "The files in the backup")
    _claim_storage(eng, take_over, dry=True)         # marked below, with the id it then has
    if dry:
        return report
    if not dbdump.in_use(eng):                       # else an earlier run got as far as this
        _put_back(path, dump, mark, eng)
    blobs.forget_keys()                              # they came with the backup
    blobs.take_storage(eng=eng)
    _find_files(eng, report)
    return report


def _put_back(path: str, dump: BinaryIO, mark: bytes, eng) -> None:
    # The files first: a row whose file is missing shows a client an error,
    # a file without its row shows nobody anything.
    with _archive(path) as tar:
        for m in tar:
            head, _, rest = m.name.partition("/")
            kind, _, key = rest.partition("/")
            if head == "files" and kind in ("datasets", "rag") and key and m.isreg():
                with blobs.folder(kind).open_write(key) as out:
                    shutil.copyfileobj(tar.extractfile(m), out)
    dbdump.read(dump, eng, settings={_RESTORING: mark})


# ── files newer than the backup's rows ───────────────────

def _find_files(eng, report: Report) -> None:
    """Check that every dataset and knowledge base has its file.

    A backup of the database alone is put beside storage that went on
    changing after it was made: cleaning a dataset writes a new file and
    deletes the one the row names. The newest file is then the client's
    latest work, and the row is pointed at it."""
    extra = 0
    for kind, table, ident, mend in (
            ("dataset", db.datasets, "dataset_id", _mend_dataset),
            ("knowledge base", db.knowledge_bases, "kb_id", _mend_kb)):
        folder = blobs.folder("datasets" if kind == "dataset" else "rag")
        found: Dict[Tuple[str, str], Dict[str, blobs.Blob]] = {}
        for b in folder.list(""):
            parts = b.key.split("/")
            if len(parts) == 3:
                found.setdefault((parts[0], parts[1]), {})[b.key] = b
        with db.transaction(eng) as c:
            rows = [dict(r._mapping) for r in c.execute(select(table))]
        for row in rows:
            held = found.pop((row["owner"], row[ident]), {})
            wrong = mend(eng, folder, row, held)
            if wrong:
                report.problems.append(f"{kind.capitalize()} {row[ident]} of '{row['owner']}': "
                                       f"{wrong}")
        extra += len(found)
    if extra:
        report.problems.append(
            "The storage also holds the files of {} dataset{} or knowledge base{} that the "
            "database has no record of: made after the backup it was restored from, or deleted "
            "since. Clients cannot open them, and the cleanup deletes them after a day.".format(
                extra, "" if extra == 1 else "s", "" if extra == 1 else "s"))


_LOST = ("its files are not in the storage: they are lost, or the client deleted it after the "
         "backup was made. It is still listed; opening it asks for a new upload.")


def check_storage(take_over: bool = False) -> Report:
    """Go on with the file storage as it is now, after it was lost, replaced
    or put back by itself: point every dataset and knowledge base at the
    newest file it has there, and say which have none."""
    eng = _database()
    blobs.store().check()
    report = Report()
    for kind, table in (("dataset", db.datasets), ("knowledge base", db.knowledge_bases)):
        with db.transaction(eng) as c:
            report.copied[kind] = c.execute(select(func.count()).select_from(table)).scalar_one()
    _claim_storage(eng, take_over, dry=False, replaced=True)
    _find_files(eng, report)
    return report


def _newest(held: Dict[str, blobs.Blob], prefix: str) -> List[str]:
    return [b.key for b in sorted(held.values(), key=lambda b: b.mtime, reverse=True)
            if b.key.rsplit("/", 1)[1].startswith(prefix)]


def _loaded(folder, keys: List[str], eng) -> Tuple[Optional[str], Any]:
    """The first of `keys` that one of these servers wrote, and what it holds."""
    for key in keys:
        try:
            return key, blobs.load_signed(folder, key, eng)
        except (FileNotFoundError, blobs.BadSignature) as e:
            logger.warning("%s cannot be used: %s", key, reason(e))
    return None, None


def _mend_dataset(eng, folder, row: dict, held: Dict[str, blobs.Blob]) -> str:
    from app.services.dataset_store import _meta_from_json, _meta_to_json
    raw = "{}/{}/raw.pkl".format(row["owner"], row["dataset_id"])
    if row["active_key"] not in held:
        key, df = _loaded(folder, _newest(held, "active-") + ([raw] if raw in held else []), eng)
        if key is None:
            return _LOST
        revision = uuid.uuid4().hex
        if key == raw:
            # Never the upload itself: the next change deletes the file it replaces.
            key = "{}/{}/active-{}.pkl".format(row["owner"], row["dataset_id"], revision)
            blobs.dump_signed(folder, key, df, eng)
        meta = dataclasses.replace(_meta_from_json(row["meta"]), rows=len(df), cols=df.shape[1])
        t = db.datasets
        db.atomic(lambda c: c.execute(
            update(t).where(t.c.owner == row["owner"]).where(t.c.dataset_id == row["dataset_id"])
            .values(active_key=key, revision=revision, meta=_meta_to_json(meta))), eng)
    if raw not in held:
        return ("the file as it was uploaded is missing. The dataset works, but cannot be reset "
                "to the original.")
    return ""


def _mend_kb(eng, folder, row: dict, held: Dict[str, blobs.Blob]) -> str:
    if row["blob_key"] in held:
        return ""
    key, kb = _loaded(folder, _newest(held, ""), eng)
    if key is None:
        return _LOST
    t = db.knowledge_bases
    db.atomic(lambda c: c.execute(
        update(t).where(t.c.owner == row["owner"]).where(t.c.kb_id == row["kb_id"])
        .values(blob_key=key, revision=uuid.uuid4().hex, files=len(kb["files"]),
                chunks=len(kb["chunks"]))), eng)
    return ""


# ── the command ──────────────────────────────────────────

def main(argv: Optional[List[str]] = None, say: Callable[[str], None] = print) -> int:
    """0: done. 1: done, with something left out. 2: nothing done, or
    stopped part way."""
    p = argparse.ArgumentParser(
        prog="python -m app.migrate",
        description="Copy a single server's data into the database several servers share "
                    "(DATABASE_URL), or put a backup into an empty one. Stop every server first.")
    p.add_argument("--from", dest="src", metavar="FOLDER",
                   help="the old server's DATA_DIR (default: DATA_DIR)")
    p.add_argument("--dry-run", action="store_true",
                   help="read everything and say what would be copied; store nothing")
    p.add_argument("--restore", metavar="FILE",
                   help="put this backup into an empty database; only one your own server made")
    p.add_argument("--again", action="store_true",
                   help="copy although it has been done; brings back what was deleted since")
    p.add_argument("--check-storage", action="store_true",
                   help="copy nothing; go on with the file storage as it is, after it was lost, "
                        "replaced or put back, and say what is missing in it")
    p.add_argument("--take-over-storage", action="store_true",
                   help="use file storage that belonged to another database, now gone for good")
    a = p.parse_args(argv)
    if a.restore and (a.src or a.again):
        p.error("--restore does not go with --from or --again")
    if a.check_storage and (a.src or a.again or a.restore or a.dry_run):
        p.error("--check-storage goes with --take-over-storage only")
    try:
        if a.check_storage:
            report = check_storage(a.take_over_storage)
        elif a.restore:
            report = restore(a.restore, a.dry_run, a.take_over_storage)
        else:
            report = copy(a.src, a.dry_run, a.again, a.take_over_storage)
    except Refused as e:
        say(f"Nothing was changed. {e}")
        return 2
    except (Exception, KeyboardInterrupt) as e:
        if not isinstance(e, (OSError, KeyboardInterrupt)) and not is_outage(e):
            logger.exception("the move stopped at an unexpected error")
        say(f"Stopped part way: {reason(e)}. When that is put right, run the same command "
            "again: nothing is copied twice.")
        return 2
    verb = "Checked" if a.check_storage else "Restored" if a.restore else "Copied"
    say(report.text(("Would be " + verb.lower()) if a.dry_run else verb))
    return 1 if report.problems else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    sys.exit(main())
