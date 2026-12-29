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
import itertools
import json
import logging
import time
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, Optional, Tuple

from sqlalchemy import BigInteger, delete, insert, select

from app.config import config
from app.services import blobs, db

logger = logging.getLogger(__name__)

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


def _used(c) -> Optional[str]:
    for name in _IN_USE:
        if c.execute(select(db.metadata.tables[name]).limit(1)).first() is not None:
            return name
    return None


def in_use(eng=None) -> Optional[str]:
    """The first table that shows the database is in use, or None."""
    with db.transaction(eng) as c:
        return _used(c)


def _rows(src: BinaryIO) -> Iterator[Tuple[str, dict]]:
    """Every row of a file `write` made, as (table name, values). Raises
    NotADump when it is another kind of file, was made by a newer version of
    the app, or is damaged. A file cut short shows only at its end, so
    nothing read from here counts until the last row has been."""
    src.seek(0)
    header = _json(src.readline())
    if not isinstance(header, dict) or "analytiq_database" not in header:
        raise NotADump("This is not a database export.")
    if header["analytiq_database"] > FORMAT:
        raise NotADump("This export was made by a newer version of the app; update first.")
    known = {t.name: set(t.c.keys()) for t in TABLES}
    for line in src:
        row = _json(line)
        if isinstance(row, dict) and row.get("end"):
            return
        if not (isinstance(row, list) and len(row) == 2 and isinstance(row[1], dict)):
            raise NotADump(_DAMAGED)
        name, values = row
        strange = [name] if name not in known else [
            f"{name}.{col}" for col in values if col not in known[name]]
        if strange:
            raise NotADump(f"This export holds {strange[0]!r}, which this version of the app "
                           "does not have; update first.")
        yield name, {k: _decode(v) for k, v in values.items()}
    raise NotADump("This export is cut short.")


def _identity(name: str, values: dict) -> bool:
    """What says which installation the file was made from, and that it has
    storage (see blobs.storage_state). The database it is read into is
    another one, and takes an id of its own: if the first is still running
    after all, neither cleans up the other's files."""
    return name == "app_settings" and values.get("name") in ("installation_id", blobs.MARKED)


def check(src: BinaryIO) -> Dict[str, int]:
    """Read a file through without storing anything: the rows it holds per
    table. Raises NotADump when it could not be restored in full."""
    counts: Dict[str, int] = {}
    for name, _values in _rows(src):
        counts[name] = counts.get(name, 0) + 1
    return counts


def read(src: BinaryIO, eng=None, settings: Optional[Dict[str, bytes]] = None) -> Dict[str, int]:
    """Put a file `write` made into an empty database, and `settings` with
    it: all of it or, on any error, none. Returns the rows added per table."""
    counts: Dict[str, int] = {}
    with db.transaction(eng) as c:
        db.lock_key(c, "restore")
        if _used(c):
            raise ValueError("The database already holds accounts or data. A backup is "
                             "restored into an empty one.")
        # The server may have made keys of its own when it first started.
        c.execute(delete(db.app_settings))
        kept = (row for row in _rows(src) if not _identity(*row))
        for name, rows in itertools.groupby(kept, key=lambda row: row[0]):
            while batch := [values for _name, values in itertools.islice(rows, 500)]:
                c.execute(insert(db.metadata.tables[name]), batch)
                counts[name] = counts.get(name, 0) + len(batch)
        for name, value in (settings or {}).items():
            c.execute(insert(db.app_settings).values(name=name, value=value))
    logger.info("database restored: %s", counts)
    return counts


_DAMAGED = "This is not a database export, or it is damaged."


def _json(line: bytes) -> Any:
    try:
        return json.loads(line)
    except ValueError:
        raise NotADump(_DAMAGED)
