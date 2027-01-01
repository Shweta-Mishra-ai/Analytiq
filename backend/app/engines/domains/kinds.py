"""
domains/kinds.py — amounts of different kinds in one column.

A cash book lists income and expenses one below the other, with a column that
says which is which; a planning sheet, actual and budget; a statement, sales,
rent and net profit; a list of payments, rupees and dollars. Every engine adds
up the column of amounts it finds, so such a file had a "total amount" of
which 61% was income, and "rose 16%" when all of it grew together.

Here such a file is given the columns it would have had, had somebody made it
for a report: income beside expenses, budget beside actual, each figure of a
statement in a column of its own, one currency.

Each step looks at the table and says what has to be done to it, as a function
from a table to the new one and the sentences for the reader; None when the
amounts are of one kind.
"""
from __future__ import annotations

import logging
import re
import weakref
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from app.engines.domains.base import is_calendar_number, is_id_column, measure_columns
from app.engines.domains.plans import _MEASURES, _OUTGOING, _WHO, _comes_in
from app.services.columns import PLANS, covered, event_date, money_column, named, pick, words
from app.services.wording import count

logger = logging.getLogger(__name__)

Change = Callable[[pd.DataFrame], Tuple[pd.DataFrame, List[str]]]

_INCOME = {"income", "revenue", "sale", "sales", "receipt", "receipts", "earning", "earnings"}
_EXPENSE = {"expense", "expenses", "expenditure", "cost", "costs", "purchase", "purchases", "spending",
            "payment", "payments"}
_IN = {"credit", "cr", "in", "inflow", "cash in", "money in", "deposit", "received", "incoming"}
_OUT = {"debit", "dr", "out", "outflow", "cash out", "money out", "withdrawal", "paid", "outgoing"}
_NEITHER = {"transfer", "transfers", "contra", "opening balance", "closing balance"}
# The books of a business record a sale and later the money for it, and both
# are "in": the types of a day book are not added up at all.
_TWICE = (({"sale", "sales"}, {"receipt", "receipts", "received"}),
          ({"purchase", "purchases"}, {"payment", "payments", "paid"}))
_ENTRIES = _INCOME | _EXPENSE | _NEITHER | {"journal", "credit note", "debit note", "sales return",
                                            "purchase return", "opening", "voucher"}
_SOLD = {"sale", "sales", "sold", "invoice", "tax invoice"}
_BACK = {"return", "returns", "returned", "refund", "refunds", "refunded", "credit note", "sales return",
         "sale return"}
_ACTUAL = {"actual", "actuals"}
_MEANT = {"budget", "budgeted", "plan", "planned", "target", "forecast", "estimate", "estimated",
          "projected", "projection", "last year", "previous year", "prior year", "ly", "py"}
# What a business pays for, by the names of a statement's lines.
_COSTS = _OUTGOING + (
    "salary", "salaries", "wage", "rent", "electricity", "utility", "marketing", "advertising",
    "travel", "insurance", "depreciation", "interest", "repair", "maintenance", "purchase",
    "material", "freight", "fuel", "internet", "telephone", "audit", "charge", "cogs", "bonus",
    "training", "software", "subscription", "fee", "stationery", "transport", "packaging")
_RESULTS = ("profit", "ebitda", "ebit", "surplus", "net income", "operating income", "total", "subtotal",
            "gross margin", "net margin", "net loss", "balance")
_MONEY_WORDS = (("figure",), ("figures",), ("value",), ("total",), ("amount",))


# Tables found to need nothing. Eight engines ask about the same one for a
# report, and a third of a second each on 600,000 rows adds up.
_AS_IT_IS: Dict[int, tuple] = {}


def _seen(df: pd.DataFrame) -> bool:
    ref, columns = _AS_IT_IS.get(id(df), (None, None))
    return ref is not None and ref() is df and columns == tuple(df.columns)


def apart(df: pd.DataFrame, whole: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, List[str]]:
    """(the file with different amounts in columns of their own, a sentence
    for each thing that was done to it). `whole`: the file `df` is a part of,
    which decides: of the rows of income alone nothing tells that they are."""
    notes: List[str] = []
    whole = df if whole is None else whole
    if _seen(whole):
        return df, notes
    asked, key = whole, id(whole)
    for step in (_one_currency, _statement, _side_by_side, _a_column_each, _in_and_out, _spent_as_minus):
        try:
            change = step(whole)
            if change is not None:
                part = whole is not df
                df, said = change(df)
                whole = change(whole)[0] if part else df
                notes += said
        except Exception:
            logger.warning("telling amounts apart failed", exc_info=True)
    if whole is asked:
        _AS_IT_IS[key] = weakref.ref(asked, lambda _: _AS_IT_IS.pop(key, None)), tuple(asked.columns)
    return df, notes


def _plain(v) -> str:
    return re.sub(r"[\s_\-.:/]+", " ", str(v)).strip().casefold()


def _labels(df: pd.DataFrame, most: int) -> List[str]:
    """The columns of words with two to `most` different ones."""
    from app.services.dtypes import is_categorical_like
    return [c for c in df.columns if is_categorical_like(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            and not pd.api.types.is_numeric_dtype(df[c]) and 2 <= df[c].nunique() <= most]


def _amounts(df: pd.DataFrame) -> List[str]:
    from app.engines.chart_exporter import is_additive
    return [c for c in measure_columns(df) if is_additive(c) or words(c) in _MONEY_WORDS]


def _amount(df: pd.DataFrame) -> Optional[str]:
    """The one column of amounts, or None when there are several or none."""
    found = _amounts(df)
    if len(found) == 1:
        return found[0]
    money = money_column(df)[0]
    return money if words(money or "") in _MONEY_WORDS else None


def _quoted(names, most: int = 3) -> str:
    names = [str(n) for n in names]
    return ", ".join("'{}'".format(n) for n in names[:most]) + (", …" if len(names) > most else "")


# ── one currency ──────────────────────────────────────────

def _one_currency(df: pd.DataFrame) -> Optional[Change]:
    c = pick(df, "currency", "ccy", kind="text")
    # "Amount (INR)" beside "Amount": one of them is in the same money throughout.
    if c is None or not 2 <= df[c].nunique() <= 60 or not _amounts(df) or any(
            named(x, "inr", "usd", "eur", "gbp", "aed", "base", "converted", "local") for x in _amounts(df)):
        return None

    def change(d):
        several = d[c].nunique()
        if several < 2:
            return d, []
        main = d[c].value_counts().index[0]
        keep = d[c] == main
        return d[keep].drop(columns=[c]).reset_index(drop=True), [
            "The amounts are in {} currencies and cannot be added up: the figures are for the {} in "
            "'{}'.".format(several, count(int(keep.sum()), "row"), main)]
    return change


# ── a bank statement ──────────────────────────────────────

def _statement(df: pd.DataFrame) -> Optional[Change]:
    """Money in and money out by month, whatever the bank calls them."""
    from app.engines.domains.cash import CAME, WENT, statement_of
    st = statement_of(df)
    if st is None:
        return None
    months = _whole_months(df)

    def change(d):
        came, went = st.read(d)
        some = came.notna() | went.notna()
        out = d.drop(columns=st.columns).assign(**{CAME: came, WENT: went})[some].reset_index(drop=True)
        partly = []
        if months:
            out, partly = _by_month(out, [CAME, WENT], *months)
        return out, [st.said, *partly]
    return change


# ── actual beside budget ──────────────────────────────────

def _side_by_side(df: pd.DataFrame) -> Optional[Change]:
    amounts = _amounts(df)
    if not amounts or any(named(x, *PLANS) for x in amounts):
        return None
    for c in _labels(df, 6):
        values = {v: _plain(v) for v in df[c].dropna().unique()}
        did = [v for v, p in values.items() if p in _ACTUAL]
        meant = [v for v, p in values.items() if p in _MEANT]
        if len(did) != 1 or not meant or len(meant) + 1 < len(values):
            continue
        measures = measure_columns(df)
        keys = [k for k in df.columns if k != c and k not in amounts
                and (k not in measures or is_calendar_number(k, df[k]))]

        def beside(d):
            sums = d.groupby(keys + [c], observed=True, sort=False)[amounts].sum(min_count=1)
            wide = sums.unstack(c)
            return wide.reindex(columns=pd.MultiIndex.from_product([amounts, did + meant]))

        def only_actual(d):
            return d[d[c] == did[0]].drop(columns=[c]).reset_index(drop=True), [
                "The rows for {} in '{}' are left out of the figures: they are not actual "
                "results.".format(_quoted(meant), c)]

        def set_beside(d):
            wide = beside(d)
            wide.columns = [str(v) if words(a) in _MONEY_WORDS else "{} {}".format(v, a)
                            for a, v in wide.columns]
            return wide.reset_index(), [
                "{} and {} are rows of '{}': they were set side by side, not added up.".format(
                    _quoted(did), _quoted(meant), c)]

        if keys:
            wide = beside(df)
            if len(wide) >= 2 and wide[amounts[0]].notna().all(axis=1).mean() >= 0.6:
                return set_beside
        return only_actual
    return None


# ── a column for each figure ──────────────────────────────

def _a_column_each(df: pd.DataFrame) -> Optional[Change]:
    from app.engines.sheet_layout import different_figures
    a = _amount(df)
    if a is None or len(df) > 200_000 or [
            m for m in measure_columns(df) if not is_calendar_number(m, df[m])] != [a]:
        return None
    for c in _labels(df, 60):
        if not different_figures(pd.Series(df[c].dropna().unique(), name=c)):
            continue
        # What goes with the figure says nothing of the row: its unit, its group.
        own = df.groupby(c, observed=True)
        keys = [k for k in df.columns if k not in (a, c) and own[k].nunique().max() > 1]
        if not keys or df[keys].isna().any(axis=None) or df.duplicated(keys + [c]).any():
            continue
        wide = df.pivot(index=keys, columns=c, values=a)
        order = list(df[c].dropna().drop_duplicates())
        if len(wide) < 3 or wide.notna().mean(axis=None) < 0.8 or len({str(x) for x in order + keys}) \
                < len(order) + len(keys):
            continue

        def change(d):
            wide = d.pivot(index=keys, columns=c, values=a).reindex(columns=order).reset_index()
            wide.columns = [str(x) for x in wide.columns]
            if pd.api.types.is_datetime64_any_dtype(wide[str(keys[0])]):
                wide = wide.sort_values(str(keys[0]), kind="stable").reset_index(drop=True)
            return wide, ["The rows of '{}' are different figures ({}): each was read as a column of its "
                          "own.".format(c, _quoted(order))]
        return change
    return None


# ── what came in and what went out ────────────────────────

def _by_type(df, c) -> Optional[Dict]:
    """1 for a type of row that brings money in, -1 for one that takes it out,
    0 for a transfer; None when the column says something else."""
    values = {v: _plain(v) for v in df[c].dropna().unique()}
    ways = {v: 1 if p in _INCOME | _IN else -1 if p in _EXPENSE | _OUT else 0 if p in _NEITHER else None
            for v, p in values.items()}
    if None in ways.values() or not {1, -1} <= set(ways.values()):
        return None
    # Bought with a credit card is no money that came in.
    if set(values.values()) & {"credit", "debit"} and (
            named(c, "card", "payment", "method", "mode") or money_column(df)[1] == "Revenue"
            and not named(c, "type", "entry", "dr", "cr", "side", "direction")):
        return None
    return ways


def _by_line(df, c, a) -> Optional[Dict]:
    """The same for the lines of a statement: "Sales", "Rent", "Net profit",
    which is worked out from the others (0). Every line has to be one or the
    other by its name: "Consulting" can be earned and it can be paid."""
    found = [v for v in df[c].drop_duplicates() if pd.notna(v)]
    if len(found) < 3 or named(c, *_WHO, *_MEASURES):
        return None
    ways = {v: 0 if named(v, *_RESULTS) and not named(v, "tax", "interest") else
            1 if _comes_in(v) else -1 if named(v, *_COSTS) else None for v in found}
    several = [v for v, w in ways.items() if w == -1]
    if None in ways.values() or 1 not in ways.values() or not several \
            or len(several) < 2 and 0 not in ways.values():
        return None
    # Where costs are minus amounts the column adds up to what is left.
    amount = pd.to_numeric(df[a], errors="coerce")
    return None if 0 not in ways.values() and (amount < 0).mean() > 0.02 else ways


def _in_and_out(df: pd.DataFrame) -> Optional[Change]:
    a = _amount(df)
    if a is None:
        return None
    labels = _labels(df, 200)
    # A column that says "Income" or "Expense" outranks one of descriptions.
    for c in labels:
        values = {v: _plain(v) for v in df[c].dropna().unique()}
        said = set(values.values())
        if said <= _ENTRIES and any(said & sold and said & paid for sold, paid in _TWICE):
            return _each_type(df, c, a, list(values))
        back = [v for v, p in values.items() if p in _BACK]
        if back and any(p in _SOLD for p in values.values()) and set(values.values()) <= _BACK | _SOLD:
            return _given_back(df, c, a, back)
        ways = _by_type(df, c)
        if ways:
            return _split(df, c, a, ways, told=True)
    for c in labels:
        ways = _by_line(df, c, a)
        if ways:
            return _split(df, c, a, ways)
    return None


def _given_back(df, c, a, back) -> Optional[Change]:
    """Sales and returns in one column: what was sold, less what came back."""
    if not (df[c].isin(back) & (df[a] > 0)).any():
        return None
    name = "Net sales" if words(a) in _MONEY_WORDS and "Net sales" not in df.columns else a

    def change(d):
        rows, amount = d[c].isin(back), pd.to_numeric(d[a], errors="coerce")
        out = d.drop(columns=[c]).rename(columns={a: name})
        out[name] = amount.where(~rows, -amount.abs())
        sold, returned = float(amount[~rows].sum()), float(amount[rows].abs().sum())
        return out, ["Returns are counted against sales: of {:,.0f} sold, {:,.0f} came back{} ('{}' in "
                     "'{}').".format(sold, returned, ", {:.1f}%".format(returned / sold * 100) if sold > 0
                                     else "", _quoted(back).strip("'"), c)] if rows.any() else []
    return change


def _spent_as_minus(df: pd.DataFrame) -> Optional[Change]:
    """A list of expenses with all its amounts below zero: "'Travel' has the
    largest total amount (-35,754)" was said of what had cost the least."""
    a = _amount(df)
    if a is None or named(a, "profit", "income", "balance", "change", "variance", "difference") \
            or words(a) not in _MONEY_WORDS or "Expense" in df.columns:
        return None
    amount = pd.to_numeric(df[a], errors="coerce").dropna()
    if len(amount) < 10 or (amount < 0).mean() < 0.97 or (amount > 0).mean() > 0.03:
        return None

    def change(d):
        return d.assign(**{a: -pd.to_numeric(d[a], errors="coerce")}).rename(columns={a: "Expense"}), [
            "'{}' has minus figures only: they were read as money spent, without the minus.".format(a)]
    return change


def _each_type(df, c, a, types) -> Optional[Change]:
    names = {v: str(v).strip() for v in types}
    if set(names.values()) & set(df.columns) or len(set(names.values())) < len(names):
        return None
    months = _whole_months(df)

    def change(d):
        amount = pd.to_numeric(d[a], errors="coerce")
        out = d.drop(columns=[a, c]).assign(**{name: amount.where(d[c] == v, 0.0) for v, name in names.items()})
        out, partly = out[amount.notna() & d[c].notna()].reset_index(drop=True), []
        if months:
            out, partly = _by_month(out, list(names.values()), *months)
        return out, ["The amounts in '{}' are of different kinds, told apart by '{}' ({}): each has a "
                     "column of its own and they were not added up.".format(
                         a, c, _quoted(names.values())), *partly]
    return change


def _split(df, c, a, ways, told: bool = False) -> Optional[Change]:
    """`told`: the column says nothing but which way the money went, and with
    a column for each way it says nothing more."""
    came, went = [v for v, w in ways.items() if w == 1], [v for v, w in ways.items() if w == -1]
    left = [v for v, w in ways.items() if w == 0]
    if {_plain(v) for v in came + went} <= _IN | _OUT:
        names = ["{} amount".format(str(x[0]).strip().capitalize()) for x in (came, went)]
    else:
        names = ["Income", "Expense"]
    if set(names) & set(df.columns):
        return None
    # Costs may stand there as minus amounts; a refund of one then as a plus.
    amounts = pd.to_numeric(df[a], errors="coerce")
    minus = (amounts[df[c].map(ways) == -1] < 0).mean() > 0.5
    months = _whole_months(df)

    def change(d):
        way, amount = d[c].map(ways).astype(float), pd.to_numeric(d[a], errors="coerce")
        out = d.drop(columns=[a, c] if told else [a]).assign(**{
            names[0]: amount.where(way == 1, 0.0),
            names[1]: (-amount if minus else amount).where(way == -1, 0.0)})
        out = out[way.isin((1, -1)) & amount.notna()].reset_index(drop=True)
        notes = ["'{}' holds what came in and what went out, told apart by '{}': {:,.0f} and {:,.0f}. "
                 "They were not added up.".format(a, c, out[names[0]].sum(), out[names[1]].sum())]
        if left:
            notes.append("{} in '{}' {} {} and {} left out of the figures.".format(
                _quoted(left), c, "is" if len(left) == 1 else "are",
                "neither" if {_plain(v) for v in left} <= _NEITHER else "worked out from other rows",
                "is" if len(left) == 1 else "are"))
        if months:
            out, partly = _by_month(out, names, *months)
            notes += partly
        return out, notes
    return change


def _whole_months(df) -> Optional[tuple]:
    """(the date, the first and the last month that is there from start to
    end) of entries over at least four months."""
    date = event_date(df, at_least=6)
    if date is None or df[date].isna().any():
        return None
    start, end = covered(df[date])
    month = df[date].dt.to_period("M")
    return (date, start, end) if month[(month >= start) & (month <= end)].nunique() >= 4 else None


def _by_month(df, names, date, start, end) -> Tuple[pd.DataFrame, List[str]]:
    """The entries of a ledger as the totals of each month and label. "Revenue
    per record" of a list in which two rows of three are bills says nothing."""
    month = df[date].dt.to_period("M")
    whole = (month >= start) & (month <= end)
    labels = [c for c in df.columns if c not in names and c != date and not is_id_column(c, df[c])
              and not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])
              and 1 <= df[c].nunique() <= 60]
    d = df[whole].assign(**{date: month[whole].dt.start_time})
    return (d.groupby([date] + labels, observed=True, dropna=False, sort=True)[names].sum().reset_index(),
            [] if whole.all() else ["Months the data only partly covers are left out."])
