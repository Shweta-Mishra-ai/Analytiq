"""
Analytiq's MCP server: the tools Claude calls, locally (stdio, in-process
here) and remotely (Streamable HTTP at /mcp, one token per user).

The remote tests run the real web app on a local port and talk to it with
the official MCP client, as Claude does.
"""
from __future__ import annotations

import asyncio
import socket
import threading
import time

import numpy as np
import pandas as pd
import pytest

from mcp import Client

from app.mcp_server import mcp


def _text(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


def _sales_csv(path, n=2400, seed=11):
    rng = np.random.default_rng(seed)
    date = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    sales = rng.gamma(2, 250, n)
    disc = rng.choice([0, .1, .2, .3], n, p=[.5, .25, .15, .1])
    pd.DataFrame({"order_id": range(10001, 10001 + n), "order_date": date,
                  "region": rng.choice(["North", "South", "East", "West"], n),
                  "customer_id": rng.integers(1, 400, n), "sales": sales.round(2),
                  "discount": disc, "profit": (sales * (0.22 - 0.9 * disc)).round(2)}
                 ).to_csv(path, index=False)
    return path


def _run(coro):
    return asyncio.run(coro)


async def _local(calls):
    async with Client(mcp) as c:
        out = []
        for name, args in calls:
            out.append(_text(await c.call_tool(name, args)))
        return out


def _dataset_id(profile: str) -> str:
    return profile.split("`")[1]


# ── local (stdio) ────────────────────────────────────────────────────────

def test_the_tools_on_offer():
    async def names():
        async with Client(mcp) as c:
            return {t.name for t in (await c.list_tools()).tools}
    assert _run(names()) == {"list_datasets", "load_dataset", "business_summary",
                             "data_quality", "query", "find_drivers", "train_model",
                             "generate_report"}


def test_a_local_file_is_loaded_and_summarised_compactly(tmp_path):
    csv = _sales_csv(tmp_path / "sales.csv")
    profile, = _run(_local([("load_dataset", {"path": str(csv)})]))
    assert "2,400 rows × 7 columns" in profile
    assert "Identifiers (not analysed as measures): order_id, customer_id" in profile
    summary, = _run(_local([("business_summary", {"dataset_id": _dataset_id(profile)})]))
    assert "### Scorecard — 12 months to Dec 2024 vs 12 months to Dec 2023" in summary
    assert "Orders discounted over 20% lose money" in summary
    # The point of the server: the answer is a few hundred tokens, not the file.
    assert len(summary) < 4000 < csv.stat().st_size / 10
    assert "10001" not in summary


def test_queries_answer_with_the_chat_engines_honesty(tmp_path):
    csv = _sales_csv(tmp_path / "sales.csv")
    profile, = _run(_local([("load_dataset", {"path": str(csv)})]))
    ds = _dataset_id(profile)
    agg, corr, top, bad = _run(_local([
        ("query", {"dataset_id": ds, "operation": "aggregate", "column": "sales",
                   "group_by": "region", "agg": "mean"}),
        ("query", {"dataset_id": ds, "operation": "correlation", "column": "discount",
                   "other_column": "profit"}),
        ("query", {"dataset_id": ds, "operation": "top_n", "column": "profit", "n": 3}),
        ("query", {"dataset_id": ds, "operation": "drop_table"}),
    ]))
    assert "within what chance produces" in agg          # random regions
    assert "2,400 rows" in corr and "not proof" in corr
    assert top.count("\n|") == 5                         # header, rule, 3 rows
    assert bad.startswith("**Could not do that:** operation must be one of")


def test_a_local_report_is_written_where_asked(tmp_path):
    csv = _sales_csv(tmp_path / "sales.csv")
    profile, = _run(_local([("load_dataset", {"path": str(csv)})]))
    out = tmp_path / "out" / "review.pdf"
    msg, = _run(_local([("generate_report", {"dataset_id": _dataset_id(profile),
                                              "output_path": str(out), "language": "hi"})]))
    assert out.read_bytes()[:5] == b"%PDF-" and str(out) in msg


def test_input_mistakes_are_answered_not_raised(tmp_path):
    a, b, c, d = _run(_local([
        ("load_dataset", {}),
        ("load_dataset", {"path": str(tmp_path / "missing.csv")}),
        ("load_dataset", {"csv_text": "a,b\n" + "1,2\n" * 60_000}),
        ("business_summary", {"dataset_id": "nope"}),
    ]))
    assert "exactly one of path, url or csv_text" in a
    assert "No file at" in b
    assert "limited to 200 KB" in c
    assert "No dataset 'nope'" in d


def test_links_to_private_addresses_are_refused():
    from app.mcp_server import _public_host
    assert not _public_host("127.0.0.1")
    assert not _public_host("169.254.169.254")
    assert not _public_host("10.0.0.5")
    assert not _public_host("localhost")


class _Site:
    """In place of the internet: what a link's site does when asked."""

    def __init__(self, monkeypatch, does):
        from app import mcp_server
        monkeypatch.setattr(mcp_server, "_public_host", lambda host: True)
        monkeypatch.setattr(mcp_server.urllib.request, "build_opener", lambda *_a: self)
        self.does, self.sent = does, 0

    def open(self, req, timeout):
        assert timeout <= 60
        if isinstance(self.does, Exception):
            raise self.does
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read1(self, n):
        chunk = self.does(self.sent, n)
        self.sent += 1
        return chunk


def _answered(code, reason):
    import urllib.error
    return urllib.error.HTTPError("https://files.example/x.csv", code, reason, {}, None)


@pytest.mark.parametrize("does, words", [
    (_answered(404, "Not Found"), "The site did not give the file: it answered 404 Not Found."),
    (_answered(302, "Found"), "That link redirects to another address"),
    (TimeoutError("timed out"), "could not be downloaded: timed out"),
    (ConnectionResetError(104, "Connection reset by peer"), "could not be downloaded"),
])
def test_a_link_that_gives_no_file_says_why(monkeypatch, does, words):
    _Site(monkeypatch, does)
    out = _run(_local([("load_dataset", {"url": "https://files.example/x.csv"})]))[0]
    assert out.startswith("**Could not do that:**") and words in out


def test_a_link_is_not_followed_without_end(monkeypatch):
    """A site that sends a byte now and then, or never stops sending."""
    from app import mcp_server
    from app.config import config
    ask = [("load_dataset", {"url": "https://files.example/x.csv"})]
    monkeypatch.setattr(mcp_server, "MAX_FETCH_SEC", 0.05)
    slow = _Site(monkeypatch, lambda i, n: time.sleep(0.02) or b"a")
    assert "takes too long to download" in _run(_local(ask))[0] and slow.sent < 10
    monkeypatch.setattr(mcp_server, "MAX_FETCH_SEC", 60)
    monkeypatch.setattr(config, "max_file_mb", 1)
    endless = _Site(monkeypatch, lambda i, n: b"a" * n)
    assert "larger than 1 MB" in _run(_local(ask))[0] and endless.sent < 10
    _Site(monkeypatch, lambda i, n: _CSV.encode() if i == 0 else b"")
    assert "60 rows" in _run(_local(ask))[0]


def test_download_links_are_signed_and_expire(tmp_path, monkeypatch):
    from app import mcp_server
    from app.services.blobs import LocalBlobStore
    monkeypatch.setattr(mcp_server, "_reports", lambda: LocalBlobStore(str(tmp_path)))
    (tmp_path / "r.pdf").write_bytes(b"%PDF-1.4")
    exp = int(time.time()) + 60
    good = mcp_server._sign("r.pdf", exp)
    assert mcp_server.verify_download("r.pdf", exp, good) == b"%PDF-1.4"
    assert mcp_server.verify_download("r.pdf", exp, "0" * 32) is None
    assert mcp_server.verify_download("r.pdf", exp + 1, good) is None
    past = int(time.time()) - 1
    assert mcp_server.verify_download("r.pdf", past, mcp_server._sign("r.pdf", past)) is None
    assert mcp_server.verify_download("../r.pdf", exp, mcp_server._sign("../r.pdf", exp)) is None


# ── remote (Streamable HTTP) ─────────────────────────────────────────────

@pytest.fixture()
def server(monkeypatch):
    """The web app on a local port, with accounts switched on and two users."""
    import uvicorn
    from app.config import config
    from app.main import app
    from app.services.tokens import issue_token
    from app.services.user_store import user_store
    monkeypatch.setattr(config, "app_admin_key", "mcp-test-admin-key")
    for u in ("mcp_alice", "mcp_bob"):
        user_store.create(u, "correct-horse-7")
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    while not srv.started:
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}", {u: issue_token(u) for u in ("mcp_alice", "mcp_bob")}
    finally:
        srv.should_exit = True
        t.join(timeout=10)
        for u in ("mcp_alice", "mcp_bob"):
            user_store.delete(u)


async def _remote(base, token, name, args, extra_headers=None):
    import httpx2
    from mcp.client.streamable_http import streamable_http_client
    headers = dict(extra_headers or {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx2.AsyncClient(headers=headers, timeout=120) as h:
        async with Client(streamable_http_client(base + "/mcp/", http_client=h)) as c:
            return _text(await c.call_tool(name, args))


_CSV = "region,sales,profit\n" + "\n".join(
    f"{r},{100 + i},{10 + i % 7}" for i, r in zip(range(60), ["N", "S", "E", "W"] * 15))


def test_each_remote_user_sees_only_their_own_data(server):
    base, tok = server
    profile = _run(_remote(base, tok["mcp_alice"], "load_dataset",
                           {"csv_text": _CSV, "name": "alice_sales"}))
    ds = _dataset_id(profile)
    assert ds in _run(_remote(base, tok["mcp_alice"], "list_datasets", {}))
    assert ds not in _run(_remote(base, tok["mcp_bob"], "list_datasets", {}))
    assert "No dataset" in _run(_remote(base, tok["mcp_bob"], "business_summary",
                                        {"dataset_id": ds}))


def test_remote_callers_need_a_valid_token(server):
    base, _ = server
    for token in (None, "forged.token"):
        assert "Not signed in" in _run(_remote(base, token, "list_datasets", {}))


def test_remote_callers_cannot_read_server_files_or_internal_links(server):
    base, tok = server
    t = tok["mcp_alice"]
    assert "File paths work only" in _run(_remote(base, t, "load_dataset",
                                                  {"path": "/etc/passwd"}))
    assert "private or local" in _run(_remote(base, t, "load_dataset",
                                              {"url": base.replace("http", "https") + "/x"}))
    assert "Only https" in _run(_remote(base, t, "load_dataset",
                                        {"url": "http://example.com/a.csv"}))


def test_a_remote_report_comes_back_as_a_working_link(server):
    import httpx
    base, tok = server
    ds = _dataset_id(_run(_remote(base, tok["mcp_alice"], "load_dataset", {"csv_text": _CSV})))
    msg = _run(_remote(base, tok["mcp_alice"], "generate_report", {"dataset_id": ds}))
    link = msg.split("ready: ")[1].split(" (valid")[0].replace("https://", "http://")
    r = httpx.get(link)
    assert r.status_code == 200 and r.content[:5] == b"%PDF-"
    assert httpx.get(link.rsplit("sig=", 1)[0] + "sig=" + "0" * 32).status_code == 404


def test_open_mode_serves_this_machine_but_not_a_proxied_internet_caller():
    """Without accounts the server is single-user: local HTTP callers are
    served; a request forwarded by a proxy is not, even from 127.0.0.1."""
    import uvicorn
    from app.main import app
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    while not srv.started:
        time.sleep(0.05)
    try:
        base = f"http://127.0.0.1:{port}"
        assert not _run(_remote(base, None, "list_datasets", {})).startswith("**Could not")
        proxied = _run(_remote(base, None, "list_datasets", {},
                               {"X-Forwarded-For": "203.0.113.9"}))
        assert "Not signed in" in proxied
    finally:
        srv.should_exit = True
        t.join(timeout=10)


def test_every_tool_is_annotated_for_the_connector_directory():
    """The directory requires a title and read-only / destructive hints on
    every tool; Claude uses them to decide when to ask before calling."""
    async def tools():
        async with Client(mcp) as c:
            return (await c.list_tools()).tools
    read_only = {"list_datasets", "business_summary", "data_quality", "query", "find_drivers"}
    for t in _run(tools()):
        assert t.annotations and t.annotations.title, t.name
        assert t.annotations.read_only_hint is (t.name in read_only), t.name
        assert t.annotations.destructive_hint is False, t.name
        assert len(t.name) <= 64


def test_a_report_never_overwrites_an_existing_file(tmp_path):
    csv = _sales_csv(tmp_path / "sales.csv", n=300)
    profile, = _run(_local([("load_dataset", {"path": str(csv)})]))
    keep = tmp_path / "review.pdf"
    keep.write_bytes(b"keep me")
    msg, = _run(_local([("generate_report", {"dataset_id": _dataset_id(profile),
                                              "output_path": str(keep)})]))
    assert keep.read_bytes() == b"keep me"
    saved = tmp_path / "review (1).pdf"
    assert saved.read_bytes()[:5] == b"%PDF-" and str(saved) in msg


# ── the connector key (claude.ai has no way to sign in again) ────────────

def test_a_connector_key_signs_claude_in_until_it_is_replaced_or_removed(server):
    from app.services.user_store import user_store
    base, tok = server
    key = user_store.new_connector_key("mcp_alice")
    profile = _run(_remote(base, tok["mcp_alice"], "load_dataset",
                           {"csv_text": _CSV, "name": "alice_key"}))
    ds = _dataset_id(profile)
    # The key opens the same account's data as the sign-in token ...
    assert ds in _run(_remote(base, key, "list_datasets", {}))
    # ... and nobody else's: a key edited to name another user is refused.
    other = user_store.new_connector_key("mcp_bob")
    assert ds not in _run(_remote(base, other, "list_datasets", {}))
    forged = other.split("-", 2)
    forged[1] = key.split("-", 2)[1]
    assert "Not signed in" in _run(_remote(base, "-".join(forged), "list_datasets", {}))
    # A password change leaves it working; a new key replaces it.
    user_store.set_password("mcp_alice", "another-horse-9")
    assert ds in _run(_remote(base, key, "list_datasets", {}))
    newer = user_store.new_connector_key("mcp_alice")
    assert "Not signed in" in _run(_remote(base, key, "list_datasets", {}))
    assert ds in _run(_remote(base, newer, "list_datasets", {}))
    assert user_store.revoke_connector_key("mcp_alice")
    assert "Not signed in" in _run(_remote(base, newer, "list_datasets", {}))


def test_a_connector_key_does_not_open_the_web_api(server):
    import httpx2
    from app.services.user_store import user_store
    base, _ = server
    key = user_store.new_connector_key("mcp_alice")
    for path in ("/api/datasets", "/api/account"):
        r = httpx2.get(base + path, headers={"Authorization": f"Bearer {key}"})
        assert r.status_code == 401, path


def test_an_error_inside_the_server_is_not_shown_to_a_remote_caller(server, monkeypatch):
    """Its text can name the database, a host or a folder. The caller gets a
    reference, the operator the error under that reference."""
    from app import mcp_server
    from app.services import alerts, db
    base, tok = server
    secret = "connection to postgresql://app:hunter2@db.internal failed"

    def ask(error):
        def broken(*_a, **_k):
            raise error
        monkeypatch.setattr(mcp_server, "_store", broken)
        return _run(_remote(base, tok["mcp_alice"], "list_datasets", {}))
    for error, words in ((RuntimeError(secret), "The analysis failed"),
                         (db.Unavailable(secret), "The service is briefly unavailable")):
        out = ask(error)
        assert words in out and "hunter2" not in out and "internal" not in out
        noted = alerts.recent_errors()[0]
        assert noted["reference"] in out and secret in noted["error"]
        assert (noted["user"], noted["path"]) == ("mcp_alice", "list_datasets")
    # On the user's own machine there is nobody to keep it from.
    assert secret in _run(_local([("list_datasets", {})]))[0]


def test_a_dataset_deleted_meanwhile_is_said(server, monkeypatch):
    from app import mcp_server
    from app.services.dataset_store import DatasetGone
    base, tok = server

    def gone(*_a, **_k):
        raise DatasetGone("abc123")
    monkeypatch.setattr(mcp_server, "_df", gone)
    out = _run(_remote(base, tok["mcp_alice"], "data_quality", {"dataset_id": "abc123"}))
    assert "this dataset has been deleted" in out and "list_datasets" in out


def test_a_caller_that_cannot_be_told_apart_is_not_taken_for_the_owner():
    """An error in reading the request's headers counted as "no headers",
    which means the machine's own user: files by path, no key."""
    from app import mcp_server

    class Broken:
        @property
        def headers(self):
            raise RuntimeError("no request here")
    for ask in (mcp_server._is_local, mcp_server._owner):
        with pytest.raises(RuntimeError):
            ask(Broken())


def test_a_busy_server_tells_claude_so_in_words(server, monkeypatch):
    from app.services import limits
    base, tok = server
    profile = _run(_remote(base, tok["mcp_alice"], "load_dataset",
                           {"csv_text": _CSV, "name": "alice_busy"}))
    ds = _dataset_id(profile)
    full = limits.JobGate(slots=1, wait_sec=0.1)
    monkeypatch.setattr(limits, "job_gate", full)
    with full.job("report"):
        out = _run(_remote(base, tok["mcp_alice"], "generate_report", {"dataset_id": ds}))
    assert "Could not do that" in out and "busy" in out
