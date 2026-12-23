"""
The page's own files are served, and nothing beside them.

The route that serves the built frontend only exists in the production
image, where the page sits next to the app and its data, so no test had
ever reached it. It opened whatever file an address led to. Without
signing in, "/..%2fdata%2fusers.json" returned every account with its
password hash, and "/..%2fdata%2f.secret_key" the key that signs
sessions, which is enough to become any customer or the operator.

Addresses are given here as the server hands them over: decoded, and not
tidied up the way a browser or a test client would.
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI

from app.services.page import serve_page

PRIVATE = b"the key that signs sessions"
INDEX = b"<title>Analytiq</title>"


@pytest.fixture()
def get(tmp_path):
    """The production layout, and a way to ask it for any address."""
    page = tmp_path / "app" / "static"
    (page / "assets").mkdir(parents=True)
    (page / "index.html").write_bytes(INDEX)
    (page / "favicon.svg").write_bytes(b"<svg/>")
    (page / "assets" / "main.js").write_bytes(b"run()")
    (tmp_path / "app" / "config.py").write_bytes(PRIVATE)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / ".secret_key").write_bytes(PRIVATE)

    app = FastAPI()

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    serve_page(app, str(page))

    def ask(path):
        said = []

        async def send(message):
            said.append(message)

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {"type": "http", "asgi": {"version": "3.0"},
                 "http_version": "1.1", "method": "GET", "scheme": "http",
                 "path": path, "raw_path": path.encode(), "root_path": "",
                 "query_string": b"", "headers": [(b"host", b"x")],
                 "client": ("127.0.0.1", 1), "server": ("x", 80)}
        asyncio.run(app(scope, receive, send))
        body = b"".join(m.get("body", b"") for m in said[1:])
        return said[0]["status"], body

    ask.private = str(tmp_path / "data" / ".secret_key")
    return ask


@pytest.mark.parametrize("path", [
    "/../config.py",
    "/../../data/.secret_key",
    "/assets/../../config.py",
    "/assets/../../../data/.secret_key",
    "/./../config.py",
    "/favicon.svg/../../config.py",
    "/..\\config.py",
    "/api/../../config.py",
    "//etc/passwd",
    "/\x00",
    "/..",
])
def test_nothing_outside_the_page_can_be_downloaded(get, path):
    status, body = get(path)
    assert PRIVATE not in body and b"root:" not in body
    assert (status, body) == (200, INDEX) or status == 404


def test_an_absolute_path_is_not_followed(get):
    """Joining a folder and "/etc/passwd" gives "/etc/passwd"."""
    status, body = get("/" + get.private)
    assert (status, body) == (200, INDEX)


def test_the_page_and_its_files_are_served(get):
    assert get("/") == (200, INDEX)
    assert get("/index.html") == (200, INDEX)
    assert get("/favicon.svg") == (200, b"<svg/>")
    assert get("/assets/main.js") == (200, b"run()")


def test_the_page_does_its_own_routing(get):
    assert get("/account") == (200, INDEX)
    assert get("/reports/older") == (200, INDEX)


def test_a_wrong_api_address_is_an_error_and_not_the_page(get):
    assert get("/api/health")[0] == 200
    status, body = get("/api/helth")
    assert status == 404
    assert INDEX not in body
