"""
services/page.py — serving the built frontend, and nothing beside it.

In production one container serves both the API and the page. The page
is a folder of files, and every address that is not one of them gets
index.html, because the page does its own routing.

What somebody types is looked up in a list of those files. It used to be
joined to the folder's path and opened if the result existed, and the
folder has neighbours: "/..%2fdata%2fusers.json" downloaded every
account with its password hash, and the file next to it is the key that
sessions are signed with. No sign-in was needed for either.
"""
from __future__ import annotations

import logging
import os
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)


def _files_in(folder: str) -> Dict[str, str]:
    """{address: file} for everything in the built page."""
    found = {}
    for directory, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(directory, name)
            address = os.path.relpath(path, folder).replace(os.sep, "/")
            found[address] = path
    return found


def serve_page(app: FastAPI, folder: str) -> None:
    """Serve the built page from `folder`. Call after every API route."""
    files = _files_in(folder)
    index = os.path.join(folder, "index.html")
    if "index.html" not in files:
        logger.error("The page has no index.html in %s, so nobody will see "
                     "anything but errors. Was the frontend built?", folder)
    app.mount("/assets", StaticFiles(directory=os.path.join(folder, "assets")),
              name="assets")

    @app.get("/{full_path:path}")
    async def page(full_path: str):
        # Never let the fallback swallow API routes — a typo'd path,
        # wrong HTTP method, or missing router must surface as a real
        # 404 JSON error, not a 200 with the app's index.html. Without
        # this guard, every broken /api/... call looks "successful" to
        # monitoring, tests, and browser devtools alike.
        if full_path.startswith("api/"):
            raise HTTPException(404, f"No API route matches /{full_path}")
        return FileResponse(files.get(full_path, index))
