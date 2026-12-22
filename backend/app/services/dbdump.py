"""
services/dbdump.py — the shared database as one file, and back.

A backup of a server that keeps its records in DATABASE_URL needs them as a
file that does not depend on the database product: one JSON line per row.
`write` makes it (services/backups.py), `read` puts one into an empty
database (python -m app.migrate).

The file holds password hashes and the keys that sign tokens and files:
whoever has it can sign in as anyone. Keep it as safe as the server.
"""
from __future__ import annotations

import base64
import json
import time
from typing import Any, BinaryIO, Dict, Iterable, List, Optional

from sqlalchemy import BigInteger, delete, insert, select

from app.config import config
from app.services import db

FORMAT = 1

# Nothing lost without them: counters that expire within days, locks, which
# server runs which job, the list of recent errors.
_TRANSIENT = {"throttle_events", "rate_windows", "named_locks", "leases", "app_errors"}
TABLES = [t for t in db.metadata.sorted_tables if t.name not in _TRANSIENT]

# Any row in these means the database is in use.
_IN_USE = ("users", "credit_accounts", "orders", "upi_requests", "invoices", "datasets",
           "knowledge_bases")


class NotADump(ValueError):
    """The file is not one `write` made, or is cut short."""


def _encode(v: Any) -> Any:
    return {"b64": base64.b64encode(v).decode("ascii")} if isinstance(v, (bytes, memoryview)) \
        else v


def _decode(v: Any) -> Any:
    return base64.b64decode(v["b64"]) if isinstance(v, dict) and set(v) == {"b64"} else v


def _line(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def write(out: BinaryIO, hold_back: Iterable[str] = (), eng=None) -> Dict[str, List[dict]]:
    """Write every row to `out`, except those of the tables in `hold_back`,
    which are returned for the caller to finish with `finish`: a backup
    first makes sure each one's file is in it too. All rows are of one
    moment, so a balance and its ledger agree."""
    eng = eng or db.engine()
    held: Dict[str, List[dict]] = {name: [] for name in hold_back}
    out.write(_line({"analytiq_database": FORMAT, "app_version": config.app_version,
                     "made_at": time.time()}))
    conn = eng.connect()
    try:
        if eng.dialect.name == "postgresql":
            conn = conn.execution_options(isolation_level="REPEATABLE READ",
                                          postgresql_readonly=True)
        with conn.begin():
            for table in TABLES:
                stmt = select(table).execution_options(yield_per=1000)
                if "id" in table.c and _is_serial(table.c.id):
                    stmt = stmt.order_by(table.c.id)
                for row in conn.execute(stmt):
                    values = {k: v for k, v in row._mapping.items()
                              if not _is_serial(table.c[k])}
                    if table.name in held:
                        held[table.name].append(values)
                    else:
                        out.write(_line([table.name, {k: _encode(v) for k, v in values.items()}]))
    finally:
        conn.close()
    return held


def finish(out: BinaryIO, held: Dict[str, List[dict]]) -> None:
    """Write the rows `write` held back, and the end mark that tells a whole
    file from one cut short."""
    for name, rows in held.items():
        for values in rows:
            out.write(_line([name, {k: _encode(v) for k, v in values.items()}]))
    out.write(_line({"end": True}))


def _is_serial(col) -> bool:
    """A number the database gives out itself. Left out of the file: a row
    put back with its old number would collide with the next new one."""
    return bool(col.primary_key and col.autoincrement is True
                and isinstance(col.type, BigInteger))


def in_use(eng=None) -> Optional[str]:
    """The first table that shows the database is in use, or None."""
    with db.transaction(eng) as c:
        for name in _IN_USE:
            table = db.metadata.tables[name]
            if c.execute(select(table).limit(1)).first() is not None:
                return name
    return None


def read(src: BinaryIO, eng=None) -> Dict[str, int]:
    """Put a file `write` made into an empty database: all of it or, on any
    error, none. Returns the rows added per table."""
    eng = eng or db.engine()
    if in_use(eng):
        raise ValueError("The database already holds accounts or data. A backup is restored "
                         "into an empty one.")
    known = {t.name: t for t in TABLES}
    counts: Dict[str, int] = {}

    def load(c) -> None:
        src.seek(0)
        counts.clear()
        header = _json(src.readline())
        if not isinstance(header, dict) or "analytiq_database" not in header:
            raise NotADump("This is not a database export.")
        if header["analytiq_database"] > FORMAT:
            raise NotADump("This export was made by a newer version of the app; update first.")
        # The server may have made keys of its own when it first started.
        c.execute(delete(db.app_settings))
        batch: List[dict] = []
        name, ended = "", False

        def flush() -> None:
            if batch:
                c.execute(insert(known[name]), batch)
                counts[name] = counts.get(name, 0) + len(batch)
                batch.clear()
        for line in src:
            row = _json(line)
            if isinstance(row, dict) and row.get("end"):
                ended = True
                break
            table, values = row
            if table not in known:
                raise NotADump(f"This export holds {table!r}, which this version of the app "
                               "does not have; update first.")
            if table != name or len(batch) >= 500:
                flush()
                name = table
            batch.append({k: _decode(v) for k, v in values.items()})
        flush()
        if not ended:
            raise NotADump("This export is cut short; nothing was restored.")
    with db.transaction(eng) as c:
        load(c)
    return counts


def _json(line: bytes) -> Any:
    try:
        return json.loads(line)
    except ValueError:
        raise NotADump("This is not a database export, or it is damaged.")
