"""
services/credits.py — what each account may spend, and the record of it.

Every account gets a free allowance each day (FREE_DAILY_CREDITS) and can
buy more (services/billing.py). Heavy actions — a PDF report, training
models, a chat answer — cost credits (CREDIT_COSTS); looking at data,
dashboards and charts never does, so a new user sees what the product does
before being asked to pay.

Free credits are spent first and do not carry over; bought credits never
expire. Unlimited accounts (admins, the open single-user mode, usernames in
FREE_USERS, and any account an admin marks unlimited) are never charged.

A charge is taken when the action starts and given back if it fails, so a
client is never billed for an error (see `charge`). Until the action ends the
charge is on record as held: when the server dies at it, out of memory say,
the credits are given back later (`give_back_lost`). Every change is written
to an append-only ledger, and a payment is credited at most once whatever
number of times its confirmation arrives (`grant(..., ref=...)`).

One server: one lock, one JSON file written atomically (CreditStore).
Several servers: the shared database (SqlCreditStore, services/db.py).
"""
from __future__ import annotations

import collections
import json
import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

from fastapi import HTTPException
from starlette.requests import Request

from app.config import config
from app.services import files
from app.services.limits import window_limiter

logger = logging.getLogger(__name__)

# What each charged action is called in CREDIT_COSTS and in the ledger.
ACTIONS = {
    "pdf_report": "PDF report",
    "health_report": "Data health PDF",
    "ml_train": "Model training",
    "chat": "AI chat answer",
    "kb_answer": "AI answer from your documents",
    "kb_report": "AI report from your documents",
    "ai_reading": "Photo or video read by AI",
}


def costs() -> dict[str, int]:
    return {"pdf_report": 2, "health_report": 2, "ml_train": 1, "chat": 1, "kb_answer": 1,
            "kb_report": 1, "ai_reading": 1, **config.credit_costs}


def _today() -> str:
    return datetime.now(ZoneInfo(config.credits_timezone)).strftime("%Y-%m-%d")


class OutOfCredits(HTTPException):
    def __init__(self, need: int, have: int):
        super().__init__(
            402, "This needs {} credit{} and you have {}. Your free credits renew "
                 "tomorrow, or buy more on the Billing page.".format(
                     need, "" if need == 1 else "s", have))


# ── the rules, shared by both stores ─────────────────────────

def _free_left(allowance: int, free_used: int, net_left: Optional[int]) -> tuple[int, bool]:
    """(free credits left today, whether the network pool is what limits it)."""
    free_left = max(0, allowance - int(free_used))
    limited = net_left is not None and net_left < free_left
    return (net_left if limited else free_left), limited


def _plan_spend(cost: int, allowance: int, free_used: int, paid: int,
                net_left: Optional[int]) -> tuple[int, int]:
    """(from free, from paid) for an action costing `cost`, or the 402
    saying why it cannot be paid for."""
    free_left, limited = _free_left(allowance, free_used, net_left)
    if limited and free_left + paid < cost:
        raise HTTPException(
            402, "Today's free credits for accounts on your network are "
                 "used up. They renew tomorrow, or buy credits on the "
                 "Billing page.")
    if free_left + paid < cost:
        if allowance == 0 and config.free_daily_credits > 0 and not paid:
            raise HTTPException(
                402, "Confirm your email address to start using your free daily "
                     "credits: open the link we sent you (or send it again from "
                     "the banner at the top of the page). You can also buy "
                     "credits on the Billing page.")
        raise OutOfCredits(cost, free_left + int(paid))
    from_free = min(free_left, cost)
    return from_free, cost - from_free


def _balance_view(unlimited: bool, allowance: int, free_used: int, paid: int,
                  net_left: Optional[int], account_unlimited: bool) -> dict:
    free_left, limited = _free_left(allowance, free_used, net_left)
    return {"unlimited": unlimited, "free_left": free_left,
            "network_limited": limited,
            "free_daily": allowance, "needs_verification":
                allowance == 0 and config.free_daily_credits > 0,
            "paid": int(paid),
            "total": free_left + int(paid),
            "account_unlimited": bool(account_unlimited)}


def _always_unlimited(username: str, is_admin: bool, account=None) -> bool:
    """Unlimited whatever the store says: admins, the open single-user
    mode, admin accounts and FREE_USERS. `account` is the user store's, when
    it has been read already."""
    from app.services.auth import LOCAL_OWNER
    if is_admin or username in ("admin", LOCAL_OWNER):
        return True
    from app.services.user_store import user_store
    account = account or user_store.get(username)
    if account is not None and account.is_admin:
        return True
    free = {u.strip().lower() for u in config.free_users.split(",") if u.strip()}
    return username in free


def _allowance(account) -> int:
    """Free credits a day for this account (None: one the user store does not
    have): none until a signed-up account confirms its email (see
    services/emails.py), which is what keeps one person from collecting them
    on many accounts."""
    if account is not None and not account.email_verified:
        return 0
    return config.free_daily_credits


# Work that has not ended after this long never will. (One server knows at its
# start that everything held before it is lost; of several, nobody knows which
# has died.)
HELD_SEC = 3600


class CreditStore:
    def __init__(self, root: Optional[str] = None):
        self._lock = threading.RLock()
        self._run = uuid.uuid4().hex           # tells this process from those before it
        self.open(root)

    def open(self, root: Optional[str] = None) -> None:
        """(Re)read the store from `root` (tests point it at a temp dir)."""
        self.root = root or os.path.join(config.data_dir, "billing")
        os.makedirs(self.root, exist_ok=True)
        self.path = os.path.join(self.root, "credits.json")
        self.ledger_path = os.path.join(self.root, "ledger.jsonl")
        with self._lock:
            self._data = self._load()
            self._recent = self._read_ledger()

    # ── storage ─────────────────────────────────────────
    def _load(self) -> dict:
        data = files.load_json(self.path, {})
        data.setdefault("accounts", {})
        data.setdefault("refs", [])
        data.setdefault("held", {})
        return data

    def _save(self) -> None:
        try:
            files.save_json(self.path, self._data)
        except BaseException:
            # A full disk, most likely. What is on it is what has happened:
            # a balance kept in memory alone would be gone at the restart.
            self._data = self._load()
            raise

    # The latest entries of each account stay in memory: every visit to the
    # billing page used to read the whole ledger, all accounts, all years.
    _HISTORY = 50

    def _read_ledger(self) -> dict[str, collections.deque]:
        recent: dict[str, collections.deque] = {}
        if os.path.exists(self.ledger_path):
            with open(self.ledger_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                        who = e["user"]
                    except (ValueError, KeyError, TypeError):
                        continue          # a line cut short by a crash
                    recent.setdefault(who, collections.deque(maxlen=self._HISTORY)).append(e)
        return recent

    def _log(self, username: str, change: int, kind: str, note: str, ref: str = "") -> None:
        entry = {"t": time.time(), "user": username, "change": change, "kind": kind,
                 "note": note, "ref": ref}
        self._recent.setdefault(
            username, collections.deque(maxlen=self._HISTORY)).append(entry)
        try:
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            # The balance is already saved. Failing now would report an error
            # for a change that was made, and charge for a report not given.
            logger.exception("ledger entry not written: %s", json.dumps(entry))

    def _acct(self, username: str) -> dict:
        a = self._data["accounts"].setdefault(
            username, {"paid": 0, "free_day": "", "free_used": 0, "unlimited": False})
        if a.get("free_day") != _today():
            a["free_day"], a["free_used"] = _today(), 0
        return a

    def _net_left(self, a: dict) -> Optional[int]:
        """Free credits left today in the pool of the network this account
        signed up from; None when it is not in one."""
        cap = config.free_credits_per_network
        net = a.get("net")
        if not net or cap <= 0:
            return None
        day = self._data.setdefault("nets", {})
        if day.get("day") != _today():
            self._data["nets"] = day = {"day": _today(), "used": {}}
        return max(0, cap - int(day["used"].get(net, 0)))

    def _net_take(self, a: dict, n: int) -> None:
        if a.get("net") and self._net_left(a) is not None:
            used = self._data["nets"]["used"]
            used[a["net"]] = max(0, int(used.get(a["net"], 0)) + n)

    def set_network(self, username: str, network: str) -> None:
        """Record where a self-service account was opened (at sign-up)."""
        with self._lock:
            self._acct(username)["net"] = network
            self._save()

    # ── reading ─────────────────────────────────────────
    def is_unlimited(self, username: str, is_admin: bool = False) -> bool:
        if _always_unlimited(username, is_admin):
            return True
        with self._lock:
            return bool(self._data["accounts"].get(username, {}).get("unlimited"))

    @staticmethod
    def free_allowance(username: str) -> int:
        """Free credits a day for this account (see _allowance)."""
        from app.services.user_store import user_store
        return _allowance(user_store.get(username))

    def balance(self, username: str, is_admin: bool = False) -> dict:
        unlimited = self.is_unlimited(username, is_admin)
        allowance = self.free_allowance(username)
        with self._lock:
            a = self._acct(username)
            return _balance_view(unlimited, allowance, a["free_used"], a["paid"],
                                 self._net_left(a), bool(a.get("unlimited")))

    def balances(self, accounts: list) -> dict[str, dict]:
        """The balance of each of these accounts (the user store's), by name."""
        return {a.username: self.balance(a.username, a.is_admin) for a in accounts}

    def history(self, username: str, limit: int = _HISTORY, since: float = 0.0) -> list[dict]:
        """The account's latest entries from `since` on, newest first (at
        most _HISTORY)."""
        with self._lock:
            return [dict(e) for e in self._recent.get(username, ())
                    if e.get("t", 0) >= since][::-1][:limit]

    # ── changing ────────────────────────────────────────
    def spend(self, username: str, action: str, is_admin: bool = False,
              hold: bool = False) -> dict:
        """Take the cost of `action`. Returns what was taken, for `refund`.
        With `hold` it is given back unless `settle` says the action ended."""
        cost = costs().get(action, 0)
        if cost <= 0 or self.is_unlimited(username, is_admin):
            return {"free": 0, "paid": 0}
        allowance = self.free_allowance(username)
        with self._lock:
            a = self._acct(username)
            from_free, from_paid = _plan_spend(cost, allowance, a["free_used"], a["paid"],
                                               self._net_left(a))
            a["free_used"] += from_free
            self._net_take(a, from_free)
            a["paid"] -= from_paid
            taken = {"free": from_free, "paid": from_paid, "day": a["free_day"]}
            if hold:
                key = uuid.uuid4().hex
                self._data["held"][key] = {**taken, "user": username, "action": action,
                                           "t": time.time(), "run": self._run}
                taken["hold"] = key
            self._save()
            self._log(username, -cost, "spend", ACTIONS.get(action, action))
            return taken

    def settle(self, hold: str) -> None:
        """The action behind this charge has ended: it is not given back."""
        with self._lock:
            if self._data["held"].pop(hold, None) is not None:
                self._save()

    def _lost(self) -> list[dict]:
        """The charges whose work will not end any more."""
        with self._lock:
            return [{**h, "hold": key} for key, h in self._data["held"].items()
                    if h["run"] != self._run or h["t"] < time.time() - HELD_SEC]

    def give_back_lost(self) -> int:
        """Give back what was taken for work that a server did not live to
        finish, or could not be given back when the work failed. Returns how
        many charges that were."""
        lost = self._lost()
        for h in lost:
            self.refund(h["user"], h, h["action"])
            logger.warning("credits given back to %s for work that never ended: %s",
                           h["user"], ACTIONS.get(h["action"], h["action"]))
        return len(lost)

    def refund(self, username: str, taken: dict, action: str) -> None:
        if not (taken.get("free") or taken.get("paid")):
            return
        with self._lock:
            if "hold" in taken and self._data["held"].pop(taken["hold"], None) is None:
                return                                         # given back already
            a = self._acct(username)
            # Free credits come back only on the day they were taken from.
            if taken.get("day") == a["free_day"]:
                a["free_used"] = max(0, a["free_used"] - taken["free"])
                self._net_take(a, -taken["free"])
            a["paid"] += taken["paid"]
            self._save()
            self._log(username, taken["free"] + taken["paid"], "refund",
                      "{} did not complete".format(ACTIONS.get(action, action)))

    def grant(self, username: str, amount: int, note: str, ref: str = "") -> bool:
        """Add bought or given credits. With `ref` (a payment id), only once:
        returns False if that ref was already credited."""
        if amount <= 0:
            raise ValueError("amount must be positive")
        with self._lock:
            if ref and ref in self._data["refs"]:
                return False
            self._acct(username)["paid"] += int(amount)
            if ref:
                self._data["refs"].append(ref)
            self._save()
            self._log(username, int(amount), "purchase" if ref else "grant", note, ref)
            return True

    def deduct(self, username: str, amount: int, note: str, ref: str = "") -> int:
        """Take up to `amount` bought credits back (an admin correction or a
        refunded payment); returns how many were taken. With `ref`, once."""
        if amount <= 0:
            raise ValueError("amount must be positive")
        with self._lock:
            if ref and ref in self._data["refs"]:
                return 0
            a = self._acct(username)
            taken = min(int(amount), max(0, int(a["paid"])))
            a["paid"] -= taken
            if ref:
                self._data["refs"].append(ref)
            self._save()
            self._log(username, -taken, "deduct", note, ref)
            return taken

    def set_unlimited(self, username: str, on: bool) -> None:
        with self._lock:
            self._acct(username)["unlimited"] = bool(on)
            self._save()
            self._log(username, 0, "unlimited", "on" if on else "off")

    def forget(self, username: str) -> None:
        """An account was deleted. Its balance must not pass to a new
        account created later under the same name; the ledger stays."""
        with self._lock:
            held = {k: h for k, h in self._data["held"].items() if h["user"] != username}
            if self._data["accounts"].pop(username, None) is not None \
                    or len(held) < len(self._data["held"]):
                self._data["held"] = held
                self._save()


class SqlCreditStore(CreditStore):
    """The same credits in the database every server shares. Each change
    locks the account's row (and its network's) first, so two servers
    spending from one account at once cannot both take the last credit,
    and a payment reference is credited once by a unique key."""

    def __init__(self, engine=None):
        from app.services import db
        self._db = db
        self._engine = engine
        self._lock = threading.RLock()     # unused here; kept for the base class

    def open(self, root: Optional[str] = None) -> None:
        """Nothing to reopen: the records are in the database."""

    def _eng(self):
        return self._engine or self._db.engine()

    # ── rows ────────────────────────────────────────────
    def _locked_account(self, c, username: str):
        """The account's row, locked for this transaction, created if new,
        with a new day's free credits applied."""
        from sqlalchemy import select, update
        t = self._db.credit_accounts
        self._db.insert_ignore(c, t, {"username": username, "paid": 0, "free_day": "",
                                      "free_used": 0, "unlimited": False, "net": ""},
                               ["username"])
        row = dict(c.execute(select(t).where(t.c.username == username)
                             .with_for_update()).one()._mapping)
        if row["free_day"] != _today():
            row["free_day"], row["free_used"] = _today(), 0
            c.execute(update(t).where(t.c.username == username)
                      .values(free_day=row["free_day"], free_used=0))
        return row

    def _locked_network(self, c, net: str) -> Optional[dict]:
        """The network pool's row for today, locked; None when there is no
        pool for this account."""
        from sqlalchemy import select, update
        if not net or config.free_credits_per_network <= 0:
            return None
        t = self._db.credit_networks
        self._db.insert_ignore(c, t, {"net": net, "day": _today(), "used": 0}, ["net"])
        row = dict(c.execute(select(t).where(t.c.net == net).with_for_update()).one()._mapping)
        if row["day"] != _today():
            row["day"], row["used"] = _today(), 0
            c.execute(update(t).where(t.c.net == net).values(day=row["day"], used=0))
        return row

    @staticmethod
    def _net_left_of(net_row: Optional[dict]) -> Optional[int]:
        if net_row is None:
            return None
        return max(0, config.free_credits_per_network - int(net_row["used"]))

    def _write_account(self, c, row: dict) -> None:
        from sqlalchemy import update
        t = self._db.credit_accounts
        c.execute(update(t).where(t.c.username == row["username"]).values(
            paid=row["paid"], free_day=row["free_day"], free_used=row["free_used"],
            unlimited=row["unlimited"], net=row["net"]))

    def _add_network(self, c, net_row: Optional[dict], n: int) -> None:
        from sqlalchemy import update
        if net_row is None or not n:
            return
        t = self._db.credit_networks
        net_row["used"] = max(0, int(net_row["used"]) + n)
        c.execute(update(t).where(t.c.net == net_row["net"]).values(used=net_row["used"]))

    def _ledger(self, c, username: str, change: int, kind: str, note: str,
                ref: str = "") -> None:
        from sqlalchemy import insert
        c.execute(insert(self._db.credit_ledger).values(
            t=time.time(), username=username, change=int(change), kind=kind,
            note=str(note)[:500], ref=ref))

    # ── reading ─────────────────────────────────────────
    def _peek(self, username: str) -> Optional[dict]:
        from sqlalchemy import select
        t = self._db.credit_accounts
        with self._db.transaction(self._eng()) as c:
            row = c.execute(select(t).where(t.c.username == username)).first()
        return dict(row._mapping) if row is not None else None

    def is_unlimited(self, username: str, is_admin: bool = False) -> bool:
        if _always_unlimited(username, is_admin):
            return True
        row = self._peek(username)
        return bool(row and row["unlimited"])

    def _balances(self, who: dict, is_admin: bool = False) -> dict[str, dict]:
        """{username: balance} for {username: its account or None}, however
        many there are, in two questions to the database."""
        from sqlalchemy import select
        t, n = self._db.credit_accounts, self._db.credit_networks
        today, cap = _today(), config.free_credits_per_network
        with self._db.transaction(self._eng()) as c:
            rows = {r.username: r for r in c.execute(select(t).where(t.c.username.in_(who)))}
            nets = {r.net for r in rows.values() if r.net} if cap > 0 else set()
            used = {r.net: int(r.used) if r.day == today else 0
                    for r in c.execute(select(n).where(n.c.net.in_(nets)))} if nets else {}
        out = {}
        for name, account in who.items():
            r = rows.get(name)
            free_used = r.free_used if r is not None and r.free_day == today else 0
            net_left = max(0, cap - used.get(r.net, 0)) if r is not None and r.net in nets else None
            own = bool(r is not None and r.unlimited)
            out[name] = _balance_view(own or _always_unlimited(name, is_admin, account),
                                      _allowance(account), free_used,
                                      r.paid if r is not None else 0, net_left, own)
        return out

    def balance(self, username: str, is_admin: bool = False) -> dict:
        from app.services.user_store import user_store
        return self._balances({username: user_store.get(username)}, is_admin)[username]

    def balances(self, accounts: list) -> dict[str, dict]:
        return self._balances({a.username: a for a in accounts}) if accounts else {}

    def history(self, username: str, limit: int = 50, since: float = 0.0) -> list[dict]:
        from sqlalchemy import select
        t = self._db.credit_ledger
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.username == username).where(t.c.t >= since)
                             .order_by(t.c.t.desc(), t.c.id.desc())
                             .limit(limit)).mappings().all()
        # r["t"], not r.t: that is SQLAlchemy's name for the whole row.
        return [{"t": r["t"], "user": r["username"], "change": r["change"], "kind": r["kind"],
                 "note": r["note"], "ref": r["ref"]} for r in rows]

    # ── changing ────────────────────────────────────────
    def set_network(self, username: str, network: str) -> None:
        def run(c):
            row = self._locked_account(c, username)
            row["net"] = network
            self._write_account(c, row)
        self._db.atomic(run, self._eng())

    def spend(self, username: str, action: str, is_admin: bool = False,
              hold: bool = False) -> dict:
        cost = costs().get(action, 0)
        if cost <= 0 or self.is_unlimited(username, is_admin):
            return {"free": 0, "paid": 0}
        allowance = self.free_allowance(username)

        def run(c):
            a = self._locked_account(c, username)
            net = self._locked_network(c, a["net"])
            from_free, from_paid = _plan_spend(cost, allowance, a["free_used"], a["paid"],
                                               self._net_left_of(net))
            a["free_used"] += from_free
            a["paid"] -= from_paid
            self._write_account(c, a)
            self._add_network(c, net, from_free)
            self._ledger(c, username, -cost, "spend", ACTIONS.get(action, action))
            taken = {"free": from_free, "paid": from_paid, "day": a["free_day"]}
            if hold:
                key = uuid.uuid4().hex
                c.execute(self._db.credit_holds.insert().values(
                    id=key, username=username, action=action, t=time.time(), **taken))
                taken["hold"] = key
            return taken
        return self._db.atomic(run, self._eng())

    def _release(self, c, hold: str) -> bool:
        from sqlalchemy import delete
        t = self._db.credit_holds
        return c.execute(delete(t).where(t.c.id == hold)).rowcount > 0

    def settle(self, hold: str) -> None:
        self._db.atomic(lambda c: self._release(c, hold), self._eng())

    def _lost(self) -> list[dict]:
        from sqlalchemy import select
        t = self._db.credit_holds
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.t < time.time() - HELD_SEC)).mappings().all()
        return [{**r, "user": r["username"], "hold": r["id"]} for r in rows]

    def refund(self, username: str, taken: dict, action: str) -> None:
        if not (taken.get("free") or taken.get("paid")):
            return

        def run(c):
            if "hold" in taken and not self._release(c, taken["hold"]):
                return                                         # given back already
            a = self._locked_account(c, username)
            net = self._locked_network(c, a["net"])
            # Free credits come back only on the day they were taken from.
            if taken.get("day") == a["free_day"]:
                a["free_used"] = max(0, a["free_used"] - taken["free"])
                self._add_network(c, net, -taken["free"])
            a["paid"] += taken["paid"]
            self._write_account(c, a)
            self._ledger(c, username, taken["free"] + taken["paid"], "refund",
                         "{} did not complete".format(ACTIONS.get(action, action)))
        self._db.atomic(run, self._eng())

    def grant(self, username: str, amount: int, note: str, ref: str = "") -> bool:
        return self._db.atomic(lambda c: self.grant_in(c, username, amount, note, ref),
                               self._eng())

    def grant_in(self, c, username: str, amount: int, note: str, ref: str = "") -> bool:
        """`grant` as part of the caller's transaction."""
        if amount <= 0:
            raise ValueError("amount must be positive")
        if ref and not self._db.insert_ignore(
                c, self._db.credit_refs,
                {"ref": ref, "username": username, "t": time.time()}, ["ref"]):
            return False
        a = self._locked_account(c, username)
        a["paid"] += int(amount)
        self._write_account(c, a)
        self._ledger(c, username, int(amount), "purchase" if ref else "grant", note, ref)
        return True

    def deduct(self, username: str, amount: int, note: str, ref: str = "") -> int:
        """Take up to `amount` bought credits back (an admin correction or a
        refunded payment); returns how many were taken. With `ref`, once."""
        if amount <= 0:
            raise ValueError("amount must be positive")

        def run(c):
            if ref and not self._db.insert_ignore(
                    c, self._db.credit_refs,
                    {"ref": ref, "username": username, "t": time.time()}, ["ref"]):
                return 0
            a = self._locked_account(c, username)
            taken = min(int(amount), max(0, int(a["paid"])))
            a["paid"] -= taken
            self._write_account(c, a)
            self._ledger(c, username, -taken, "deduct", note, ref)
            return taken
        return self._db.atomic(run, self._eng())

    def set_unlimited(self, username: str, on: bool) -> None:
        def run(c):
            a = self._locked_account(c, username)
            a["unlimited"] = bool(on)
            self._write_account(c, a)
            self._ledger(c, username, 0, "unlimited", "on" if on else "off")
        self._db.atomic(run, self._eng())

    def forget(self, username: str) -> None:
        from sqlalchemy import delete

        def run(c):
            for t in (self._db.credit_holds, self._db.credit_accounts):
                c.execute(delete(t).where(t.c.username == username))
        self._db.atomic(run, self._eng())


def _make_store() -> CreditStore:
    from app.services import db
    return SqlCreditStore() if db.enabled() else CreditStore()


credit_store = _make_store()


# Questions an AI model could not answer are not charged for, this many a day
# per account: each still costs the operator, and a script could go on asking
# such questions for ever.
FREE_WITHOUT_ANSWER = 10
_without_answer = window_limiter(FREE_WITHOUT_ANSWER, 86400, "no-answer:")


class Charge:
    """Credits taken for one action before it is done."""

    def __init__(self, username: str, action: str, is_admin: bool = False):
        self._of = (username, action)
        self._taken: Optional[dict] = credit_store.spend(username, action, is_admin, hold=True)

    def done(self) -> None:
        """The client has what the credits were taken for."""
        taken, self._taken = self._taken, None
        if taken and "hold" in taken:
            try:
                credit_store.settle(taken["hold"])
            except Exception:
                # The work is done and the answer on its way. At worst the
                # credits are given back later, and it was free.
                logger.warning("a charge of %s could not be settled", self._of[0],
                               exc_info=True)

    def give_back(self) -> None:
        """It was not done. At once, not when the request has ended: the page
        asks for the new balance as soon as it has the answer."""
        taken, self._taken = self._taken, None
        if taken:
            try:
                credit_store.refund(self._of[0], taken, self._of[1])
            except Exception:
                # The client should hear what went wrong with their work, not
                # with this. The charge is still held: give_back_lost.
                logger.warning("credits of %s are given back later", self._of[0],
                               exc_info=True)

    def no_answer(self) -> bool:
        """An AI model was asked, and the client got nothing for it. True when
        the credits were given back."""
        taken = self._taken or {}
        back = bool(taken.get("free") or taken.get("paid")) and _without_answer.allow(self._of[0])
        if back:
            self.give_back()
        else:
            self.done()
        return back


@contextmanager
def charging(username: str, action: str, is_admin: bool = False):
    """`with charging(owner, "pdf_report"):` around work that costs credits.
    The charge is taken before the work and given back if it raises."""
    paid = Charge(username, action, is_admin)
    try:
        yield paid
    except BaseException:
        paid.give_back()
        raise
    paid.done()


def charge(action: str):
    """FastAPI dependency: charge the signed-in account for `action`, and
    refund it if the route fails."""
    def dep(request: Request):
        from app.services.auth import current_owner, is_admin
        with charging(current_owner(request), action, is_admin(request)) as paid:
            yield paid
    return dep
