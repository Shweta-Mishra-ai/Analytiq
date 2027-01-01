"""
domains/cash.py — bank statements: what came in, what went out, what was left.

A statement has a column for each way the money goes, or one column of plus
and minus amounts, and the balance after each line. Read like any other list
it had "a few large values" and "no finding stands out". Its reader wants to
know what was left over, in which months more went out than came in, where it
went, and how low the balance fell.

Which way a column points is never guessed from "debit" and "credit": a
credit is the customer's money in the books of a bank, and what the customer
has paid back in those of a shop. The balance tells: after each line it is
the one before, plus what came in, less what went out.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.engines.domains.base import build_insight
from app.services.columns import covered, event_date, pick, words
from app.services.wording import count

logger = logging.getLogger(__name__)

CAME, WENT, LEFT = "Money in", "Money out", "Left over"

# The whole name, but for "amount" and the currency: "Calls received" is none.
_CAME = {("deposit",), ("deposits",), ("money", "in"), ("cash", "in"), ("paid", "in"), ("received",),
         ("receipt",), ("receipts",), ("inflow",), ("inflows",), ("incoming",)}
_WENT = {("withdrawal",), ("withdrawals",), ("money", "out"), ("cash", "out"), ("paid", "out"), ("paid",),
         ("payment",), ("payments",), ("outflow",), ("outflows",), ("outgoing",)}
_CREDIT, _DEBIT = {("credit",), ("credits",), ("cr",)}, {("debit",), ("debits",), ("dr",)}
_BESIDE = {"amount", "amounts", "value", "total", "inr", "rs", "usd", "eur", "gbp", "aed", "in", "rupees"}
_SIGNED = {("amount",), ("transaction", "amount"), ("value",), ("transaction", "value"), ("net", "amount")}
_STORY = ("narration", "description", "particulars", "remark", "detail", "payee", "merchant", "memo",
          "beneficiary", "counterparty", "paid to", "transaction")
# How the money was sent, by whom it was not: left out of a payee's name.
_HOW = frozenset("""
    upi neft imps rtgs pos atm atw nwd eaw ach ecs nach si emi tpt ift ib inb mb mbk bil bill billpay onl
    online net netbank netbanking bank banking mobile transfer trf tfr txn transaction payment pay paid
    purchase debit credit dr cr d c to by from for of the at on via ref reference no number id utr rrn cash
    cheque chq clg clearing micr cts card visa rupay mastercard wdl withdrawal deposit self fund funds mandate auto
    standing instruction order
    january february march april may june july august september october november december
    jan feb mar apr jun jul aug sep sept oct nov dec
""".split())


def _bare(name) -> tuple:
    """The name's words without "amount" and the currency; "money in" stays."""
    ws = words(name)
    return ws if ws in _CAME | _WENT else tuple(
        w for i, w in enumerate(ws) if w not in _BESIDE or w == "in" and i == 1 and len(ws) <= 3
        and ws[0] in ("money", "cash", "paid"))


# From a table to what came in and what went out, blank where a line is of the
# other kind.
Read = Callable[[pd.DataFrame], Tuple[pd.Series, pd.Series]]


@dataclass
class Statement:
    """What a statement's lines say."""
    came: pd.Series
    went: pd.Series
    date: str
    balance: Optional[str]
    read: Read                   # the same of a part of the file
    columns: List[str]           # the amounts were read from these
    said: str                    # how they were read, for the reader


def _follows(balance: pd.Series, change: pd.Series) -> int:
    """1 when each balance is the one before plus the change, -1 when less the
    change, 0 when neither. Banks also list the newest line first."""
    ok = (balance.notna() & change.notna()).to_numpy()
    b, c = balance.to_numpy(dtype=float)[ok], change.to_numpy(dtype=float)[ok]
    if len(b) < 5 or not np.abs(c).sum():
        return 0
    step, near = np.diff(b), 0.011 + 1e-9 * np.abs(b).max()
    for sign in (1, -1):
        for moved in (c[1:], -c[:-1]):
            if (np.abs(step - sign * moved) <= near).mean() >= 0.9:
                return sign
    return 0


def _numbers(df: pd.DataFrame, names: set) -> List[str]:
    return [c for c in df.columns if _bare(c) in names and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]


def _one_way_each(df, balance) -> Optional[Tuple[Read, List[str], str]]:
    """A column for what came in and one for what went out."""
    for ins, outs in ((_CAME, _WENT), (_CREDIT, _DEBIT)):
        came, went = _numbers(df, ins), _numbers(df, outs)
        if len(came) != 1 or len(went) != 1:
            continue
        minus = bool((df[went[0]].dropna() <= 0).all())

        def read(d, a=came[0], b=went[0], minus=minus):
            a, b = d[a].astype(float), d[b].astype(float)
            return a.where(a != 0), (-b if minus else b).where(b != 0)
        a, b = read(df)
        both = ((a.fillna(0) != 0) & (b.fillna(0) != 0)).sum()
        if both > 0.02 * len(df) or min((a > 0).sum(), (b > 0).sum()) < 2:
            continue
        if ins is _CREDIT and (balance is None or _follows(df[balance], a.fillna(0) - b.fillna(0)) != 1):
            continue
        return read, [came[0], went[0]], "'{}' was read as money in and '{}' as money out.".format(
            came[0], went[0])
    return None


def _told_by_a_word(df, balance) -> Optional[Tuple[Read, List[str], str]]:
    """One column of amounts and one that says "CR" or "DR"."""
    from app.engines.domains.kinds import _amount, _by_type, _labels, _plain
    a = _amount(df)
    for c in _labels(df, 6) if a is not None else []:
        ways = _by_type(df, c)
        if not ways or 0 in ways.values():
            continue
        way, amount = df[c].map(ways).astype(float), df[a].astype(float).abs()
        said = {(_plain(v),) for v in ways}
        sure = balance is not None and _follows(df[balance], way * amount) == 1
        if not sure and (said & (_CREDIT | _DEBIT) or not said <= {(" ".join(x),) for x in _CAME | _WENT}):
            continue

        def read(d, a=a, c=c, ways=ways):
            way, amount = d[c].map(ways).astype(float), d[a].astype(float).abs()
            return amount.where(way == 1), amount.where(way == -1)
        return read, [a, c], "'{}' was read as money in or money out, as '{}' says.".format(a, c)
    return None


def _a_card(df, amount) -> bool:
    """A credit card's own list has the purchases as plus amounts and what was
    paid back as minus ones."""
    story = pick(df, *_STORY, kind="text")
    if story is None or not (amount < 0).any() or (amount > 0).mean() < 0.6:
        return False
    return df.loc[amount < 0, story].astype(str).str.contains(
        r"payment|thank you|refund|cashback|reversal|sales? return|credit note|cancel", case=False).mean() >= 0.5


def _by_sign(df, balance) -> Optional[Tuple[Read, List[str], str]]:
    """One column of plus and minus amounts."""
    from app.engines.domains.kinds import _BACK, _SOLD, _labels, _plain
    found = _numbers(df, {tuple(w for w in ws if w not in _BESIDE) for ws in _SIGNED}) or []
    found = [c for c in found if words(c) in _SIGNED or set(words(c)) <= _BESIDE | {"transaction", "net"}]
    if len(found) != 1 or _a_card(df, df[found[0]]):
        return None
    amount = df[found[0]].astype(float)
    minus = float((amount < 0).sum()) / max(int(amount.notna().sum()), 1)
    if not 0.1 <= minus <= 0.97 or (amount > 0).sum() < 2:
        return None
    if (balance is None or _follows(df[balance], amount) != 1) and (
            _told(df) is None or pick(df, "product", "item", "sku", "store", "order")
            # A shop's sales less what came back.
            or any({_plain(v) for v in df[c].dropna().unique()} <= _SOLD | _BACK for c in _labels(df, 6))):
        return None

    def read(d, a=found[0]):
        amount = d[a].astype(float)
        return amount.where(amount > 0), (-amount).where(amount < 0)
    return read, found, "'{}' has plus and minus figures: plus was read as money in, minus as money " \
                        "out.".format(found[0])


def statement_of(df: pd.DataFrame) -> Optional[Statement]:
    """The table as a statement, or None when it is none, or when nothing says
    which way its amounts go."""
    if not 10 <= len(df) <= 500_000 or {CAME, WENT} <= set(df.columns):
        return None
    date = event_date(df, at_least=6)
    if date is None:
        return None
    balance = pick(df, "balance", kind="number", but=("opening", "minimum", "average", "credit", "loan"))
    for way in (_one_way_each, _told_by_a_word, _by_sign):
        found = way(df, balance)
        if found is not None:
            read, columns, said = found
            return Statement(*read(df), date, balance, read, columns, said)
    return None


# ── who it went to ────────────────────────────────────────

# Letters with the vowel signs of the Indian scripts, which are no letters to
# a regular expression: "किराया" came out in four pieces.
_LETTERS = r"(?:[^\W_]|[\u0900-\u0D7F])+"
_NAME = re.compile(_LETTERS + r"(?:[.&']" + _LETTERS + r")*")


# Cash from a machine, as Indian banks write it. "ATW-512967XXXXXX1234-
# S1ANMU12-MUMBAI" (HDFC) was money paid to somebody called Mumbai.
ATM = "ATM"
_ATM = re.compile(r"^\W*(?:to\s+)?(?:(?:atw|nwd|eaw)\b|atm[-/ :]+[\dx*])"
                  r"|\b(?:atm|nfs)\W*(?:wdl|wdr|wd|w/d|cash|withdrawal)\b", re.IGNORECASE)
_FEE = re.compile(r"\b(?:charges?|chgs?|fees?|gst)\b", re.IGNORECASE)


def as_printed(came: float, went: float) -> Tuple[float, float, float]:
    """(came in, went out, left), and the third is what the first two leave
    as they are printed: 679,144 less 447,074 was given as 232,071."""
    came, went = float(came), float(went)
    if max(came, went) >= 100:               # a smaller figure is printed with its decimals
        came, went = float(round(came)), float(round(went))
    return came, went, came - went


def _who(text) -> str:
    """"UPI-SWIGGY-swiggy@icici-412345678901-ORDER" → "SWIGGY": the first
    part that is neither a way of paying nor a reference."""
    if _ATM.search(str(text)) and not _FEE.search(str(text)):
        return ATM
    for part in re.split(r"[-/|:*;,\\]+|\s{2,}", str(text)):
        if "@" in part:
            continue
        ws = [w for w in _NAME.findall(part) if not any(ch.isdigit() for ch in w)]
        while ws and ws[0].casefold() in _HOW:
            ws.pop(0)
        while ws and ws[-1].casefold() in _HOW:
            ws.pop()
        name = " ".join(ws[:4])
        if len(name) >= 3:
            return name
    return ""


def _told(df: pd.DataFrame, but=()) -> Optional[str]:
    """The column that tells what a line was for. "Transaction type: Sale or
    Return" does not."""
    for phrase in _STORY:
        c = pick(df, phrase, kind="text", but=("type", "mode", "id", "code"))
        if c is not None and c not in but and df[c].nunique() > 2:
            return c
    return None


def payees(df: pd.DataFrame, st: Statement) -> Optional[pd.DataFrame]:
    """What went to whom ("paid", "times"), the most first, or None when the
    statement has no names that come back."""
    story = _told(df, st.columns)
    if story is None:
        return None
    spent = st.went.dropna()
    spent = spent[spent > 0]
    known = {t: _who(t) for t in df.loc[spent.index, story].dropna().unique()}
    who = df.loc[spent.index, story].map(known).fillna("")
    first = {}
    who = who.map(lambda w: first.setdefault(w.casefold(), w))      # "Swiggy" and "SWIGGY"
    table = spent.groupby(who).agg(["sum", "size"]).rename(columns={"sum": "paid", "size": "times"})
    named_part = table.drop(index="", errors="ignore")
    if len(named_part) < 2 or named_part["paid"].sum() < 0.5 * spent.sum() \
            or len(named_part) > 0.6 * len(spent):
        return None
    return named_part.sort_values("paid", ascending=False)


# ── what is said about it ─────────────────────────────────

def by_month(df: pd.DataFrame, st: Statement) -> pd.DataFrame:
    """What came in and went out in each month that the lines cover from
    start to end."""
    at = df[st.date].dt.to_period("M")
    start, end = covered(df[st.date])
    months = pd.period_range(start, end, freq="M") if start <= end else pd.PeriodIndex([], freq="M")
    return pd.DataFrame({CAME: st.came.groupby(at).sum(), WENT: st.went.groupby(at).sum()}).reindex(
        months, fill_value=0.0)


def _listed(names: List[str], most: int = 4) -> str:
    return ", ".join(names[:most]) + (" and {} more".format(len(names) - most) if len(names) > most else "")


def cash_insights(df: pd.DataFrame) -> Dict:
    """Insights, findings, risks and actions of a statement; empty for any
    other file."""
    out: Dict = {"insights": [], "findings": [], "risks": [], "opportunities": [], "actions": [],
                 "compared": set()}
    try:
        st = statement_of(df)
        if st is not None:
            _what_was_left(df, st, out)
            _how_low(df, st, out)
            _where_it_went(df, st, out)
    except Exception:
        logger.warning("reading the statement failed", exc_info=True)
    return out


def _what_was_left(df, st: Statement, out: Dict) -> None:
    from app.engines.chart_exporter import fmt_scaled
    from app.services.columns import period_name
    came, went, left = as_printed(st.came.sum(), st.went.sum())
    days = df[st.date].dropna()
    months = by_month(df, st)
    short = months[months[WENT] > months[CAME]]
    names = [period_name(m) for m in short.index]
    said = "{:,.0f} came in and {:,.0f} went out from {} to {}: {}.".format(
        came, went, _day(days.min()), _day(days.max()),
        "{:,.0f} was left over".format(left) if left >= 0 else
        "{:,.0f} more went out than came in".format(-left))
    each = ""
    if len(months) >= 2:
        each = ("In each of the {} whole months more came in than went out.".format(len(months)) if not names
                else "In {} of {} whole months more went out than came in: {}.".format(
                    len(names), len(months), _listed(names)))
        worst = (short[WENT] - short[CAME])
        if len(names) > 1:
            each += " Most in {}, by {:,.0f}.".format(period_name(worst.idxmax()), worst.max())
    bad = left < 0
    top = max(came, went)
    title = ("{} more went out than came in".format(fmt_scaled(-left, top)) if bad else
             "{} came in and {} went out: {} was left over".format(
                 *(fmt_scaled(v, top) for v in (came, went, left))))
    out["findings"] += [said] + ([each] if each else [])
    out["insights"].append(build_insight(
        title=title, problem=" ".join(filter(None, (said, each))),
        cause="The statement shows how much and when, not why.",
        evidence="{} {} in all.".format(st.said, count(int((st.came.notna() | st.went.notna()).sum()), "line")),
        action="1. List what has to be paid every month  2. Compare it with what surely comes in  "
               "3. {}".format("Decide what to cut or to postpone first" if bad else
                              "Decide how much of the rest to keep for the months that fall short"),
        impact="", severity="warning" if bad or len(names) > len(months) / 2 else "info",
        category="cash flow"))
    if bad:
        out["risks"].append("More went out than came in: the gap of {:,.0f} was paid from the balance "
                            "or from borrowed money.".format(-left))


def _day(t) -> str:
    return "{} {}".format(t.day, t.strftime("%b %Y"))


def _how_low(df, st: Statement, out: Dict) -> None:
    from app.engines.chart_exporter import fmt
    if st.balance is None or _follows(df[st.balance], st.came.fillna(0) - st.went.fillna(0)) != 1:
        return
    balance, when = df[st.balance].astype(float), df[st.date]
    known = balance.notna() & when.notna()
    balance, when = balance[known], when[known]
    low = float(balance.min())
    on = _day(when[balance.idxmin()])
    months = by_month(df, st)
    usual = float(months[WENT].mean()) if len(months) >= 2 else 0.0
    under = when[balance < 0].dt.normalize().nunique()
    if low >= 0 and (not usual or low >= 0.25 * usual):
        out["findings"].append("The balance was never below {:,.0f} ({}).".format(low, on))
        return
    if low < 0:
        title = "The balance was below zero on {}".format(count(int(under), "day"))
        problem = "It was lowest on {}, at {:,.0f}.".format(on, low)
    else:
        title = "The balance fell to {} on {}".format(fmt(low), on)
        problem = "That is {:.0f}% of the {:,.0f} that go out in a usual month.".format(
            low / usual * 100, usual)
    out["insights"].append(build_insight(
        title=title, problem=problem,
        cause="Payments and receipts do not fall on the same days: the balance can run low in a month "
              "that ends well.",
        evidence="Read from '{}', which follows from the amounts line by line.".format(st.balance),
        action="1. Look at what was paid in the days before  2. Ask for a later date for the largest of "
               "them  3. Keep one month of payments as a reserve",
        impact="", severity="high" if low < 0 else "warning", category="cash flow"))
    out["risks"].append(title + ".")


def _where_it_went(df, st: Statement, out: Dict) -> None:
    table = payees(df, st)
    if table is None:
        return
    spent = float(st.went.sum())
    share = table["paid"] / spent * 100
    top = table.index[0]
    listed = ", ".join("'{}' {:,.0f} ({:.0f}%)".format(n, table.loc[n, "paid"], share[n])
                       for n in table.index[:3])
    out["findings"].append("Most went to {}.".format(listed))
    if share.iloc[0] < 15:
        return
    out["insights"].append(build_insight(
        title="'{}' took {:.0f}% of what went out".format(top, share.iloc[0]),
        problem="Most went to {}.".format(listed),
        cause="Names are taken from '{}'; payments written in different words are counted "
              "apart.".format(_told(df, st.columns)) + (
                  " 'ATM' is cash taken out: the statement cannot show what it was spent on."
                  if ATM in table.index[:3] else ""),
        evidence="{} to {} in all.".format(count(int(table["times"].sum()), "payment"),
                                           count(len(table), "name")),
        action="1. Check that each of the largest is still needed  2. Ask for a better price where the "
               "amount comes back every month  3. Look for payments nobody can explain",
        impact="", severity="info", category="cash flow"))

