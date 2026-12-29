"""
services/accounts.py — opening and closing a client's account: the steps
that take more than one store, so that every way in does all of them.
"""
from __future__ import annotations

import logging

from app.services.user_store import PublicUser, user_store

logger = logging.getLogger(__name__)


def open_account(username: str, password: str, network: str = "", **details) -> PublicUser:
    """Create an account (ValueError says what is wrong with the request).
    `network` is where it was opened from, for the shared free credits."""
    from app.services.credits import credit_store
    user = user_store.create(username, password, **details)
    # An earlier account of this name may have left credits behind it: a
    # refund for a report that failed after the account was deleted.
    credit_store.forget(user.username)
    if network:
        credit_store.set_network(user.username, network)
    return user


def close_account(username: str) -> dict:
    """Delete an account and everything it stored: every dataset, every
    knowledge base, its credits. Invoices and the ledger are kept, as the
    tax rules ask. ValueError if there is no such account."""
    from app.services.credits import credit_store
    from app.services.dataset_store import store as dataset_store
    # Owner directories are keyed by the stored (lower-case) name; cascading
    # with the name as typed found nothing, deleted the account anyway and
    # left all of that client's data on disk with no owner to remove it.
    username = username.strip().lower()
    if not user_store.exists(username):
        raise ValueError("No such user")

    datasets = [m.dataset_id for m in dataset_store.list_meta(username)
                if dataset_store.delete(username, m.dataset_id)]
    kbs = []
    try:
        # The shared instance, not a fresh RagStore(): the API serves
        # knowledge bases from that instance's in-memory cache, so
        # deleting through a second instance left every one of them
        # readable — and re-savable to disk — until the next restart.
        from app.rag.vector_store import rag_store
        kbs = [kb["kb_id"] for kb in rag_store.list(username)
               if rag_store.delete(username, kb["kb_id"])]
    except ImportError:
        pass  # RAG deps not installed in this environment
    user_store.delete(username)
    credit_store.forget(username)
    return {"deleted_user": username, "datasets_removed": datasets,
            "knowledge_bases_removed": kbs}
