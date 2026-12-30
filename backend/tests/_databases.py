"""Empty databases for the tests of several servers."""
import os
import uuid
from contextlib import contextmanager

POSTGRES = os.environ.get("TEST_POSTGRES_URL", "").strip()
KINDS = ["sqlite", "postgresql"] if POSTGRES else ["sqlite"]


@contextmanager
def empty_databases(kind: str, folder):
    """Gives make(): the address of an empty database, a SQLite file in
    `folder` or a schema of its own on the Postgres server TEST_POSTGRES_URL
    names."""
    if kind == "sqlite":
        yield lambda: f"sqlite:///{folder}/shared-{uuid.uuid4().hex[:6]}.db"
        return
    from sqlalchemy import create_engine, text
    from app.services import db
    admin = create_engine(db.normalize_url(POSTGRES), isolation_level="AUTOCOMMIT")
    schemas = []

    def make() -> str:
        schemas.append("t_" + uuid.uuid4().hex[:12])
        with admin.connect() as c:
            c.execute(text(f"CREATE SCHEMA {schemas[-1]}"))
        return "{}{}options=-csearch_path%3D{}".format(
            POSTGRES, "&" if "?" in POSTGRES else "?", schemas[-1])
    yield make
    with admin.connect() as c:
        for schema in schemas:
            c.execute(text(f"DROP SCHEMA {schema} CASCADE"))
    admin.dispose()
