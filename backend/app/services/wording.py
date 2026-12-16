"""Counts written the way a person writes them.

"1 column(s) hold a single value" is how a program writes; a report says
"1 column holds a single value" and "3 columns hold a single value".
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _whole(n) -> bool:
    try:
        return float(n).is_integer()
    except (TypeError, ValueError):
        return False


def count(n, singular: str, plural: str = "") -> str:
    """A count with its noun in agreement: "1 row", "3 rows", "1,234 rows"."""
    shown = "{:,}".format(int(n)) if _whole(n) else str(n)
    return "{} {}".format(shown, agree(n, singular, plural or singular + "s"))


def agree(n, singular: str, plural: str) -> str:
    """The form that agrees with `n`: agree(1, "has", "have") is "has"."""
    return singular if _whole(n) and int(n) == 1 else plural
