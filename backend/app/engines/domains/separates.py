"""
What separates the records that have something from those that do not: the
loss-making order lines, the returned orders, the late deliveries.

A report said of losses that their cause was "not identifiable from this data"
and asked the reader to look for what the lines share, in a file where every
one of them had a 30% discount; and it never said that orders from the web come
back four times as often as those from the shops.
"""
from __future__ import annotations
import logging
from typing import Dict, List, Tuple

import pandas as pd

from app.engines.domains.base import build_insight, is_id_column
from app.services.columns import named, revenue_column, words
from app.services.stat_guards import HEADLINE_P, bh_adjust

logger = logging.getLogger(__name__)

# A column that all but decides the answer says the same in other words: a
# return reason, an order's status.
SAME_THING = 0.9
MIN_SIDE = 20               # records with it, and without it, to compare
MOST_OUTCOMES = 2           # cards of a report

_YES = {"yes", "y", "true", "t", "1", "1.0"}
_NO = {"no", "n", "false", "f", "0", "0.0"}

# What can happen to a record, besides the words benchmarking knows as good or
# bad ("returned", "late", "renewal").
_GOOD = ("converted", "approved", "accepted", "completed", "passed", "paid", "resolved", "renewed",
         "survived", "recovered", "responded", "subscribed", "purchased", "on time", "won",
         "retained", "delivered", "clicked")
_BAD = ("default", "defaulted", "failed", "missed", "no show", "fraud", "fraudulent", "damaged",
        "overdue", "readmitted", "unsubscribed", "bounced", "died", "death", "deceased", "lost",
        "reopened", "breach", "breached")
_UNTOLD = ("outcome", "target", "label", "result")


def _tests(df: pd.DataFrame, has: pd.Series, skip) -> List[Tuple[float, Dict]]:
    """[(p, factor or None)] for each column that can be tested."""
    from app.engines.domains.hr import _driver_test
    tested = []
    for col in df.columns:
        if col in skip or is_id_column(col, df[col]):
            continue
        try:
            tested += _driver_test(df[col], has, col)
        except Exception:
            logger.warning("'%s' could not be tested", col, exc_info=True)
    return tested


def _beyond_chance(tested: List[Tuple[float, Dict]]) -> List[Dict]:
    found = [{**d, "q_value": q} for q, (_p, d) in zip(bh_adjust([p for p, _ in tested]), tested)
             if d and q < HEADLINE_P and d["strength"] < SAME_THING]
    return sorted(found, key=lambda d: d["strength"], reverse=True)


def factors(df: pd.DataFrame, has: pd.Series, skip=()) -> List[Dict]:
    """The columns in which the records with it (`has`) differ from the others
    by more than chance, every column tested counted; the strongest first."""
    return _beyond_chance(_tests(df, has, skip))


def describe(d: Dict) -> str:
    """One factor's figures: of a share by group, or of an average."""
    if d["type"] == "categorical":
        return "By '{}': from {:.0f}% in '{}' to {:.0f}% in '{}'.".format(
            d["factor"], d["best_rate"], d["best_cat"], d["worst_rate"], d["worst_cat"])
    from app.engines.chart_exporter import fmt_pair
    return "'{}' averages {} on them, against {} on the others.".format(
        d["factor"], *fmt_pair(d["left_mean"], d["stay_mean"]))


def where_to_look(d: Dict) -> str:
    """The records to start with, as the first step of a card."""
    if d["type"] == "categorical":
        return "Look first at the records with '{}' = '{}'".format(d["factor"], d["worst_cat"])
    return "Look first at the records where '{}' is {}".format(
        d["factor"], "highest" if d["direction"] == "higher" else "lowest")


# ── yes/no columns that say what happened ────────────────

def outcome_columns(df: pd.DataFrame, but=()) -> List[Tuple[str, pd.Series, int]]:
    """(column, whether it is yes on each record that says, +1 for good news,
    -1 for bad, 0 where the name does not tell) for each yes/no column that
    records what became of a record. "Smoker" and "has a phone" describe it."""
    from app.engines.benchmarking import metric_direction
    found = []
    for col in df.columns:
        if col in but:
            continue
        way = (metric_direction(col, df[col]) or (1 if named(col, *_GOOD) else 0)
               or (-1 if named(col, *_BAD) else 0))
        if not way and not named(col, *_UNTOLD):
            continue
        values = df[col].dropna()
        if values.nunique() != 2:
            continue
        values = values.astype(str).str.strip().str.lower()
        yes = values.isin(_YES)
        if not (yes | values.isin(_NO)).all():
            continue
        if yes.sum() >= MIN_SIDE and (~yes).sum() >= MIN_SIDE:
            found.append((col, yes, way))
    return found


def _root(word: str) -> str:
    """"return" of returned, returns and returning."""
    for end in ("ing", "ed", "es", "s", "d"):
        if word.endswith(end) and len(word) - len(end) >= 4:
            word = word[:-len(end)]
            # "cancelled" and "cancel_date"
            return word[:-1] if len(word) > 4 and word[-1] == word[-2] else word
    return word


def _about(col: str, outcome: str) -> bool:
    """Whether a column tells more of the outcome itself: a return's date, a
    delay in days."""
    roots = {_root(w) for w in words(outcome) if len(w) >= 4} - {"order", "customer"}
    return any(w.startswith(r) for w in words(col) for r in roots)


def outcome_insights(df: pd.DataFrame, but, insights: List, findings: List, risks: List) -> None:
    """What separates the records with an outcome from those without it, for
    the outcomes where something does."""
    told = []
    every = []
    for col, yes, way in outcome_columns(df, but):
        here = df.loc[yes.index]
        skip = set(but) | {c for c in df.columns if c == col or _about(c, col)}
        for p, d in _tests(here, yes, skip):
            every.append((p, d and {**d, "outcome": col, "yes": yes, "way": way}))
    # Counted together: ten yes/no columns are ten chances to find something.
    for d in _beyond_chance(every):
        same = next((t for t in told if t[0]["outcome"] == d["outcome"]), None)
        if same is not None:
            same.append(d)
        elif len(told) < MOST_OUTCOMES:
            told.append([d])
    for found in told:
        _tell(df, found, insights, findings, risks)


def _tell(df: pd.DataFrame, found: List[Dict], insights: List, findings: List,
          risks: List) -> None:
    lead, yes = found[0], found[0]["yes"]
    col, way = lead["outcome"], lead["way"]
    answer = str(df.loc[yes.index[yes.to_numpy()][0], col])
    answer = answer[:-2] if answer.endswith(".0") else answer
    n, k = len(yes), int(yes.sum())
    if lead["type"] == "categorical":
        # The group to act on: with most of what is bad, or least of what is good.
        title = "'{}': {:.0f}% of '{}' = '{}', against {:.0f}% of '{}'".format(
            col, lead["worst_rate"], lead["factor"], lead["worst_cat"], lead["best_rate"],
            lead["best_cat"])
        line = ("'{}' is '{}' on {:.0f}% of the records with '{}' = '{}', against {:.0f}% with "
                "'{}'.").format(col, answer, lead["worst_rate"], lead["factor"],
                                lead["worst_cat"], lead["best_rate"], lead["best_cat"])
        weak, strong = ((lead["worst_cat"], lead["best_cat"]) if way <= 0 else
                        (lead["best_cat"], lead["worst_cat"]))
        action = ("1. Look first at the records with '{}' = '{}'  2. Find out what is done "
                  "differently in '{}'").format(lead["factor"], weak, strong)
    else:
        from app.engines.chart_exporter import fmt_pair
        a, b = fmt_pair(lead["left_mean"], lead["stay_mean"])
        title = "'{}': '{}' averages {} where it is '{}', against {}".format(
            col, lead["factor"], a, answer, b)
        line = ("'{}' averages {} on the records with '{}' = '{}', against {} on the "
                "others.").format(lead["factor"], a, col, answer, b)
        action = where_to_look(lead) + "."
    impact = ""
    money = revenue_column(df)
    if money and way < 0:
        amounts = pd.to_numeric(df.loc[yes.index, money], errors="coerce").clip(lower=0)
        if amounts.sum() > 0:
            impact = "They carry {:.0f}% of '{}'.".format(
                float(amounts[yes].sum() / amounts.sum() * 100), money)
    insights.append(build_insight(
        title=title,
        problem="'{}' is '{}' on {:,} of {:,} records ({:.0f}%).".format(
            col, answer, k, n, k / n * 100),
        cause="These records differ from the others in the columns below by more than chance. "
              "That is an association: it shows where to look, not what caused it.",
        evidence=" ".join(describe(d) for d in found[:4]),
        action=action, impact=impact,
        severity="warning" if way else "info", category="segmentation"))
    (risks if way < 0 else findings).append(line)
