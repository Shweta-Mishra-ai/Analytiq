"""
engines/present.py — the last step before a number or a name reaches a
reader.

Analysis code thinks in columns and floats; a report is read by someone
who thinks in their own vocabulary. Left to the default formatters, the
gap shows: a median salary printed as ``7.26e+03``, a driver named
``'MonthlyIncome'`` in single quotes, a rating of 3.00 to 4.00. Each one
is individually small and together they are the difference between a
deliverable and a debug dump.

Everything user-facing goes through here.
"""
from __future__ import annotations

import copy
import functools
import logging
import math
import re
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Acronyms a title-caser would otherwise mangle into "Mrr" or "Id".
_ACRONYMS = {
    "id", "kpi", "mrr", "arr", "arpu", "roi", "roas", "ctr", "cpc", "cpa",
    "cpm", "ltv", "cac", "aov", "sla", "nps", "csat", "ebitda", "hr", "it",
    "fte", "ytd", "mtd", "qtd", "yoy", "mom", "usd", "eur", "gbp", "inr",
    "sku", "url", "api", "ui", "ux", "b2b", "b2c", "saas", "gmv", "aht",
    "otd", "oee", "wip", "bmi", "los", "icu", "er",
}

# Split camelCase and PascalCase, but never inside a run like B2B or
# Q4 — a letter/digit boundary is part of the token, not a word break.
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
                    r"|(?<=[0-9])(?=[A-Z][a-z])")

# Column names the client writes as one word and reads as one word.
# "OverTime" split naively becomes "Over Time", which reads as the phrase
# rather than the thing.
_COMPOUNDS = {
    "overtime": "Overtime", "headcount": "Headcount", "worklife": "Work-Life",
    "workload": "Workload", "timestamp": "Timestamp", "username": "Username",
    "healthcare": "Healthcare", "onboarding": "Onboarding",
    "upsell": "Upsell", "downtime": "Downtime", "throughput": "Throughput",
    "leadtime": "Lead Time", "runrate": "Run Rate", "churn": "Churn",
}


def label(name: Any) -> str:
    """A column name as a person would write it.

    ``MonthlyIncome`` → ``Monthly Income``; ``years_at_company`` → ``Years
    at Company``; ``mrr_usd`` → ``MRR USD``. Never quoted — a report that
    prints 'JobRole' in quotes reads like a stack trace.
    """
    text = str(name).strip().strip("'\"")
    if not text:
        return ""
    flat = re.sub(r"[^a-z0-9]", "", text.lower())
    if flat in _COMPOUNDS:
        return _COMPOUNDS[flat]
    if flat in _ACRONYMS:
        return flat.upper()
    text = _CAMEL.sub(" ", text)
    text = re.sub(r"[_\-.]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    small = {"at", "of", "in", "on", "per", "by", "to", "for", "and", "or"}
    words = []
    for i, word in enumerate(text.split(" ")):
        low = word.lower()
        if low in _ACRONYMS:
            words.append(low.upper())
        elif i > 0 and low in small:
            words.append(low)
        elif word.isupper() and len(word) > 1:
            words.append(word)          # already an acronym the user chose
        else:
            words.append(word[:1].upper() + word[1:])
    return " ".join(words)


def words_in(name: Any) -> list:
    """The words a column's name is made of, in lower case."""
    return [w.lower() for w in re.findall(
        r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", str(name))]


@functools.lru_cache(maxsize=32)
def _spellings(columns: tuple):
    """How to find these column names in a text, and what to call each."""
    known = {c: label(c) or c for c in columns}

    def any_of(names):
        return "|".join(re.escape(c) for c in sorted(names, key=len,
                                                     reverse=True))

    coded = [c for c, said in known.items()
             if said != c and re.search(r"[a-z0-9][A-Z]|\w_\w", c)]
    return (known,
            re.compile(r"(?<![\w'\u2019])['\"\u2018\u201c`]({})"
                       r"['\"\u2019\u201d`](?!\w)".format(any_of(known)))
            if known else None,
            re.compile(r"(?<![\w.])({})(?!\w)".format(any_of(coded)))
            if coded else None)


def labelled(text: Any, columns) -> str:
    """`text` with the file's column names written as a person would.

    The engines name columns the way the file does, so a finding read
    "Attrition runs at 34.3% in JobSatisfaction '1'". A name in quotes is
    a name whatever it looks like; one without them is changed only where
    it cannot be an ordinary word, or "the returned items" would become
    "the Returned items".
    """
    text = str(text or "")
    known, quoted, coded = _spellings(tuple(str(c) for c in columns
                                            if str(c).strip()))
    for pattern in (quoted, coded):
        if pattern is not None:
            text = pattern.sub(lambda m: known[m.group(1)], text)
    return text


# What a finding, a verdict or an analysis says, as against the names and
# figures it holds: those are looked up in the file by their own spelling.
_SAID = ("title", "problem", "cause", "evidence", "action", "impact",
         "interpretation", "cost_estimate", "opportunity", "detail",
         "reason", "issue", "consequence", "fix", "summary",
         "recommendations", "key_insights", "executive_brief",
         "obligations", "lineage", "high_risk_profile", "description",
         # and what holds more of the same
         "verdict", "leakage", "blockers", "warnings", "cohorts", "segments",
         "root_causes", "pareto", "top_drivers", "drivers")


def in_words(thing: Any, columns) -> Any:
    """A text, or anything made of texts, with every one `labelled`.
    What was passed in is left as it was."""
    if thing is None or isinstance(thing, (bool, int, float)):
        return thing
    if isinstance(thing, str):
        return labelled(thing, columns)
    if isinstance(thing, (list, tuple)):
        return [in_words(t, columns) for t in thing]
    if isinstance(thing, dict):
        return {k: in_words(v, columns) if k in _SAID else v
                for k, v in thing.items()}
    if not hasattr(thing, "__dict__"):
        return thing
    said = copy.copy(thing)
    for name in _SAID:
        if name in vars(said):
            setattr(said, name, in_words(getattr(said, name), columns))
    return said


def value(val: Any) -> str:
    """A data value as it appears to the person who entered it.

    Cleaning turns ``OverTime`` into a 0/1 column, and the report then
    told the client their risk pocket was ``OverTime = True`` — a value
    that appears nowhere in their spreadsheet. Booleans map back to the
    yes/no they came from.
    """
    if val is None:
        return "—"
    # numpy.bool_ is not a Python bool, and pandas hands back numpy
    # scalars — without this the report says "Overtime: True at 39%",
    # naming a value that appears nowhere in the client's own file.
    # Matching on the type name does not work either: in numpy 2 the
    # class is called plain "bool".
    if isinstance(val, (bool, np.bool_)):
        return "Yes" if bool(val) else "No"
    if isinstance(val, str):
        stripped = val.strip().strip("'\"")
        if stripped.lower() in ("true", "false"):
            return "Yes" if stripped.lower() == "true" else "No"
        return stripped
    # Here a number is a name: job level 2, store 1041, the year 2024. A
    # column with one gap in it is read as decimals, and the report spoke
    # of "Job Level 2.00" and of the year "2,024".
    if isinstance(val, (int, float, np.integer, np.floating)):
        x = float(val)
        if not math.isfinite(x):
            return "—"
        return f"{x:.6f}".rstrip("0").rstrip(".")
    return str(val)


def num(val: Any, unit: str = "", decimals: int | None = None) -> str:
    """A number sized for reading, never in scientific notation.

    Precision follows magnitude rather than a fixed setting: a salary
    wants no decimals (8,024, not 8,024.30), a satisfaction score on a
    1–4 scale wants two.
    """
    try:
        x = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(x):
        return "—"

    if decimals is not None:
        body = f"{x:,.{decimals}f}"
    elif abs(x) >= 1_000_000_000:
        body = f"{x / 1_000_000_000:,.2f}bn"
    elif abs(x) >= 1_000_000:
        body = f"{x / 1_000_000:,.2f}m"
    elif abs(x) >= 1000:
        body = f"{x:,.0f}"
    elif abs(x) >= 100:
        body = f"{x:,.0f}"
    elif abs(x) >= 10:
        body = f"{x:,.1f}"
    elif abs(x) >= 1:
        body = f"{x:,.2f}"
    elif x == 0:
        body = "0"
    else:
        # Below 1 the useful precision depends on how small it is; a
        # rate of 0.0004 must not print as "0.00".
        places = min(6, max(2, 1 - int(math.floor(math.log10(abs(x))))))
        # A trailing zero here is noise, not precision: 0.0010 claims a
        # fourth digit the value does not have.
        body = f"{x:,.{places}f}".rstrip("0").rstrip(".")

    if body.startswith("-0") and float(body.replace(",", "")) == 0:
        body = body[1:]                 # no "-0"
    return f"{body}{unit}"


def signed(val: Any, decimals: int = 1, unit: str = "", write=None) -> str:
    """A difference, written with its sign, by `write` where the figures
    beside it were.

    One that rounds to nothing has no direction: "-0.0 pp" was printed as
    one. The minus is the character of that name, as wide as the plus
    above it in a column.
    """
    try:
        x = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(x):
        return "—"
    body = write(abs(x)) if write else f"{abs(x):,.{decimals}f}"
    if not re.search("[1-9]", body):
        return body + unit
    return ("+" if x > 0 else "\u2212") + body + unit


def count(val: Any) -> str:
    """A whole number of things.

    `num` scales its precision to magnitude, which is right for a measure
    and wrong for a tally: it rendered two unique records as "2.00" and
    forty-one as "41.0".
    """
    try:
        return "{:,}".format(int(round(float(val))))
    except (TypeError, ValueError):
        return "—"


def money(val: Any, symbol: str = "") -> str:
    """Currency: whole units, because nobody budgets to the cent."""
    try:
        x = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(x):
        return "—"
    if abs(x) >= 1_000_000:
        return f"{symbol}{x / 1_000_000:,.2f}m"
    if abs(x) >= 1000:
        return f"{symbol}{x:,.0f}"
    return f"{symbol}{x:,.0f}"


def pct(val: Any, decimals: int = 1) -> str:
    """A percentage already expressed on a 0–100 scale."""
    try:
        x = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(x):
        return "—"
    if abs(x) >= 10:
        decimals = min(decimals, 1)
    return f"{x:,.{decimals}f}%"


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def printable(text: Any) -> str:
    """Without the control characters an old export leaves in a cell. A
    page prints them as boxes, a slide as "_x000B_", and a workbook
    refuses to be written at all."""
    return _CONTROL.sub("", str(text))


def truncate(text: Any, limit: int, ellipsis: str = "…") -> str:
    """Shorten to fit, on a word boundary.

    A hard slice put ``Northwind Manufacturin`` on a cover page and
    ``HR Specialis`` inside a finding. Cutting at a space and marking the
    cut says "there is more here"; cutting mid-word just looks broken.
    """
    s = str(text)
    if len(s) <= limit:
        return s
    if limit <= len(ellipsis):
        return s[:limit]
    cut = s[:limit - len(ellipsis)]
    space = cut.rfind(" ")
    # Only honour the word boundary if it leaves most of the space used;
    # otherwise one long word would shrink the label to nothing.
    # A clean short name reads as deliberately shortened; a name cut
    # mid-word reads as a bug, so the boundary wins unless it would throw
    # away most of the text.
    if space >= int(limit * 0.45):
        cut = cut[:space]
    return cut.rstrip(" ,;:-") + ellipsis


def join_and(items, limit: int = 3) -> str:
    """`a, b and c`, with an honest count when the list runs long."""
    vals = [str(i) for i in items if str(i).strip()]
    if not vals:
        return ""
    if len(vals) > limit:
        extra = len(vals) - limit
        return "{} and {} {}".format(", ".join(vals[:limit]), extra,
                                     "other" if extra == 1 else "others")
    if len(vals) == 1:
        return vals[0]
    return "{} and {}".format(", ".join(vals[:-1]), vals[-1])


def sentence(text: Any) -> str:
    """Trim, drop stray quoting, and end on a full stop."""
    s = re.sub(r"\s+", " ", str(text)).strip()
    if not s:
        return ""
    s = s[:1].upper() + s[1:]
    if s[-1] not in ".!?:…":
        s += "."
    return s


def article(text: str) -> str:
    """"a" or "an" for what follows, judged by sound rather than spelling.

    "a 18% spread" and "a 8,024 median" are the kind of slip that makes a
    paragraph read as generated. The number 18 is spoken "eighteen", 8 is
    "eight" — both take "an" despite starting with a consonant letter.
    """
    word = str(text).strip().lstrip("$£€").lstrip()
    if not word:
        return "a"
    if word[0].isdigit():
        # 8, 11 and 18 are spoken with a leading vowel; 1 is "one".
        if word.startswith("8") or word.startswith("11") or \
                word.startswith("18"):
            return "an"
        return "a"
    return "an" if word[0].lower() in "aeiou" else "a"


def plural(count, singular: str, many: str = "") -> str:
    """Agree a verb or noun with its count: "1 group sits", "3 groups sit"."""
    return singular if abs(float(count)) == 1 else (many or singular + "s")


def quality_score(value) -> str:
    """The data-quality score, spelled the same way everywhere.

    The cover formatted it `{:.0f}` and the page-three summary used
    `str()`, so one deliverable carried "100 / 100" on its cover and
    "99.7 / 100" two pages later. Both were the same number; a client
    reading them in order sees two.

    One decimal place, and no trailing ".0" on a whole number.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value) if value not in (None, "") else "—"
    rounded = round(number, 1)
    return "{:.0f}".format(rounded) if rounded == int(rounded) \
        else "{:.1f}".format(rounded)


# ── Text a model wrote, or an engine numbered ─────────────
_MD_RULE = re.compile(r"^[\s|:*_=-]{3,}$")
_MD_LEAD = re.compile(r"^(?:#{1,6}\s+|>\s?|(?:[-*+\u2022]|\d{1,2}[.)])\s+)+")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)\s]*\)")
_MD_STRONG = re.compile(r"\*\*|__|`+")
_MD_SOFT = re.compile(r"(?<![\w*])([*_])(?=\S)(.+?)(?<=\S)\1(?![\w*])")


def plain(text: Any) -> list:
    """What a model wrote, as paragraphs of prose.

    Asked for a paragraph, a model very often returns headings, bullets, a
    small table and some asterisks, and a page or a slide prints all of
    them as they were typed. The words are kept; what was only there to be
    rendered goes.
    """
    paragraphs, current, headings = [], [], []

    def close():
        if current:
            paragraphs.append(" ".join(current))
            current.clear()

    for raw in printable(text or "").replace("\u2028", "\n").split("\n"):
        line = raw.strip()
        if not line or _MD_RULE.match(line):
            if "|" in line and current:
                current.pop()               # the names of the columns
            close()
            continue
        heading = line.startswith("#")
        item = bool(_MD_LEAD.match(line)) or line.startswith("|")
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            line = ": ".join(part for part in (
                cells[0], ", ".join(c for c in cells[1:] if c)) if part)
        line = _MD_LEAD.sub("", line)
        line = _MD_LINK.sub(r"\1", line)
        line = _MD_SOFT.sub(r"\2", _MD_STRONG.sub("", line)).strip()
        if not line:
            continue
        if heading:
            close()
            headings.append(line)
        else:
            current.append(sentence(line) if item else line)
    close()
    return paragraphs or headings


_STEP = re.compile(r"(?:(?<=^)|(?<=[.\s]))(?=\d{1,2}\.\s+[A-Z])")


def steps(action: Any) -> list:
    """An engine's numbered instructions, one to an entry and without
    their numbers, or the whole text if it is not a numbered list."""
    text = str(action or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _STEP.split(text) if p.strip()]
    return [re.sub(r"^\d{1,2}\.\s+", "", p) for p in parts]


def first_step(action: Any) -> str:
    """The first of them, without its number.

    It was cut at the first "2." in the text, so "cut the 2.5% that
    leaves" ended at "cut the", and its leading ones were taken off along
    with the "1.", so "11 stores" became " stores".
    """
    return (steps(action) or [""])[0]


def gist(text: Any, limit: int) -> str:
    """As much of a text as fits, ending where a thought does.

    Cut at the last word that fitted, a table of first actions said
    "Compare the settings of the two teams with the…". What stands before
    a dash or a semicolon says something by itself.
    """
    said = " ".join(str(text or "").split())
    if len(said) <= limit:
        return said
    ends = [m.start() for m in re.finditer(
        r"(?:(?<=[.!?])\s| \u2014 | \u2013 |; |: )", said[:limit + 1])]
    kept = [e for e in ends if e >= limit * 0.4]
    if kept:
        return said[:kept[-1]].rstrip(" .;:")
    return truncate(said, limit)


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[\"\u201c\u2018'(]?[A-Z0-9])")


def opening(text: Any, sentences: int = 2) -> str:
    """The first sentences of a longer text, whole."""
    return " ".join(_SENTENCE.split(" ".join(plain(text)))[:sentences]).strip()
