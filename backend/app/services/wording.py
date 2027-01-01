"""Counts and names written the way a person writes them.

"1 column(s) hold a single value" is how a program writes; a report says
"1 column holds a single value" and "3 columns hold a single value".
"""
from __future__ import annotations

import logging
import re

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


_TWICE = re.compile(r"\b(?:(total) (?:grand |sub)?totals?|(average) (?:average|mean|avg))\b(?:(?<=avg)\.)?"
                    r"|(कुल) कुल(?= |$)|(औसत) औसत(?= |$)", re.IGNORECASE)


def once(text: str) -> str:
    """"Total" or "average" said once: of a column 'Total Revenue' the
    exhibits, tiles and cards spoke of the "Monthly total total revenue"."""
    return _TWICE.sub(lambda m: next(g for g in m.groups() if g), text)
