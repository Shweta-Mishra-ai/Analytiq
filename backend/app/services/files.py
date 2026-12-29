"""
services/files.py — replacing a file whole.

A file written in place is cut short by a crash half way, and one renamed
into place before its content reached the disk can come back empty after a
power cut. Both have the same cure: write beside it, wait for the disk, then
rename over it. Whoever opens the file, at any moment and after any crash,
finds all of the old content or all of the new.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from contextlib import contextmanager
from typing import Any, BinaryIO, Iterator

logger = logging.getLogger(__name__)


@contextmanager
def replacing(path: str) -> Iterator[BinaryIO]:
    """`with replacing(path) as f:` f becomes the file at `path` when the
    block ends; an error in it leaves the file at `path` as it was."""
    tmp = "{}.tmp-{}".format(path, uuid.uuid4().hex[:8])
    try:
        with open(tmp, "wb") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _sync_folder(os.path.dirname(path) or ".")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _sync_folder(folder: str) -> None:
    """Make the rename itself last: until its folder is on disk, a power cut
    can undo it."""
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:                  # Windows cannot open a folder
        logger.debug("%s cannot be opened to sync it", folder, exc_info=True)
        return
    try:
        os.fsync(fd)
    except OSError:                  # nor can some network mounts sync one
        logger.debug("%s cannot be synced", folder, exc_info=True)
    finally:
        os.close(fd)


def save_json(path: str, data: Any) -> None:
    with replacing(path) as f:
        f.write(json.dumps(data).encode("utf-8"))


def load_json(path: str, default: Any) -> Any:
    """The document at `path`; `default` when there is none. One that cannot
    be read raises: carrying on as if it were empty would forget balances."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
