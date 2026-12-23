"""
services/account_data.py — everything filed under one account's name.

Offboarding described itself as "a full data wipe, not just access
revocation" and removed datasets and knowledge bases. Everything added
since stayed behind: finished reports, the share links that open them,
schedules that went on running every Monday for a client who had left,
and the month's usage count. All of it is filed under the username, so
the next person to sign up with that name inherited it.

One place, so that the next kind of thing an account can own has
somewhere obvious to be added — and a test that looks for the name in
every file the app writes, and fails if it was not.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_FOLDER_NAME = re.compile(r"^[^/\\\x00-\x1f\x7f]{1,64}$")


def storable(username: str) -> bool:
    """Whether data can be filed under this name at all.

    A username becomes a folder name. Wider than signup allows — an
    operator may name an account after its email address — but one with
    a slash in it was accepted, and then every upload it made failed.
    """
    return bool(_FOLDER_NAME.match(username)) and username not in (".", "..")


def _rag():
    try:
        from app.rag.vector_store import rag_store
    except ImportError:
        return None             # the RAG dependencies are optional
    return rag_store


def has_data(username: str) -> bool:
    """Whether anything is on file under this name.

    Asked before a stranger is given the name. An account can be gone
    while its data is not — closed before closing one removed its
    reports, or lost with a disk that did not survive a redeploy — and
    whoever takes the name next must not be handed it.
    """
    from app.services.artifacts import store as artifacts
    from app.services.dataset_store import store as datasets
    from app.services.jobs import store as jobs
    from app.services.schedules import store as schedules

    if not storable(username):
        return False
    rag = _rag()
    return bool(datasets.holds_anything_for(username)
                or (rag is not None and rag.holds_anything_for(username))
                or artifacts.holds_anything_for(username)
                or schedules.list(username)
                or jobs.list(username, limit=1))


def _wipe(username: str) -> dict:
    from app.services import usage
    from app.services.artifacts import store as artifacts
    from app.services.dataset_store import store as datasets
    from app.services.jobs import store as jobs
    from app.services.schedules import store as schedules

    rag = _rag()
    # What makes new things goes before the things it makes.
    removed = {
        "schedules_removed": schedules.delete_all(username),
        "datasets_removed": datasets.delete_all(username),
        "knowledge_bases_removed": rag.delete_all(username) if rag else [],
        # Takes the share links with it: a link opens a report, and
        # there is no report left for it to open.
        "reports_removed": artifacts.delete_all(username),
    }
    jobs.delete_all(username)
    usage.usage_store.reset(username)
    return removed


def remove_account(username: str) -> dict:
    """Remove an account and everything it owns. Returns what went.

    The account goes after its data. If something fails part-way the
    account is still listed, and closing it again finishes the job; the
    other order would leave data that belongs to nobody and that no
    route can reach.
    """
    from app.services.user_store import user_store

    username = str(username or "").strip().lower()
    if not storable(username):
        user_store.delete(username)         # it never held anything
        return {}
    removed = _wipe(username)
    user_store.delete(username)
    # Again, now that nobody can sign in as them: an upload or a report
    # that was finishing during the first pass has landed by now.
    _wipe(username)
    logger.info("account %s closed: %s", username, removed)
    return removed
