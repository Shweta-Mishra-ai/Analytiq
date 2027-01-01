"""
services/columns.py — what a column holds, by the words of its name and its
values.

Ten engines each looked for "month", "rep", "net" or "income" somewhere
inside a column's name. "MonthlyIncome" contains "month" and "income", so a
staff file was told that its revenue rises 985% over 1,199 periods;
"gross income" was taken for revenue and set against the cost of goods, a
critical margin of -1893%; "InternetService" contains "net", "repeat_visitor"
"rep", "arr_delay" "arr".

A name is read here as whole words, also where they are written together
("orderdate", "totalsales"), and a word that turns the figure into another
one ("tax amount", "sales target", "unit cost") rules it out. Every engine
asks this module, so they also agree with each other.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


# ── names as words ────────────────────────────────────────

# Written together often enough to take apart: "orderdate", "unitprice".
_PARTS = frozenset("""
    account actual address amount amt annual applicant average avg billing birth booking brand
    campaign card cash category channel charge charges city client close closed code company cost count
    country created cust customer daily date day days deal delivery department dept discount
    discounted due email emp employee end expense first fiscal full gross grand hire hired hour hours household id
    income invoice item job join joined joining key last lead level line list loan manager margin
    max mean member min mobile month monthly name net no num number of open order paid pay payment
    percent period phone plan price product profit promotion purchase qty quantity quarter
    quarterly rate rating region rep retail revenue role salary sale sales satisfaction score
    segment seller selling ship shipping signup sku spend staff start status stock store sub
    supplier target tax term time title total transaction txn type unit units user value vendor
    week weekly year yearly years
""".split())
_WHOLE = {"weekend"}
_SHORT = {"amt": "amount", "amts": "amount", "qty": "quantity", "cust": "customer",
          "dept": "department", "emp": "employee", "yr": "year", "yrs": "years", "mth": "month",
          "mo": "month",
          "mthly": "monthly", "txn": "transaction", "txns": "transactions", "trans": "transaction",
          "inv": "invoice", "prod": "product", "rev": "revenue", "hh": "household",
          "pct": "percent", "percentage": "percent", "avg": "average", "exp": "expense",
          "qtr": "quarter", "acct": "account", "mgr": "manager", "montly": "monthly",
          "tgt": "target", "bgt": "budget", "fcst": "forecast", "ach": "achieved",
          "workhour": "hour", "workhours": "hours", "manhours": "hours"}


def _taken_apart(word: str) -> list:
    if word in _PARTS or word in _WHOLE or len(word) < 5:
        return [word]
    best = {0: []}
    for end in range(2, len(word) + 1):
        for start in list(best):
            if word[start:end] in _PARTS:
                found = best[start] + [word[start:end]]
                if end not in best or len(found) < len(best[end]):
                    best[end] = found
    return best.get(len(word)) or [word]


@lru_cache(maxsize=20_000)
def _words(name: str) -> tuple:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2})", " ", name)
    out = []
    # "Achievement %" is a rate, "Achievement" beside a target an amount.
    for word in re.split(r"[^a-z0-9]+", spaced.lower().replace("%", " percent ")):
        stem = word.rstrip("0123456789")
        if stem in _SHORT or stem in _PARTS:          # BILL_AMT1, Sales2023
            word = stem
        out += [_SHORT.get(w, w) for w in _taken_apart(word) if w]
    return tuple(out)


def words(name) -> tuple:
    """"MonthlyIncome" -> ("monthly", "income"); "orderdate" -> ("order", "date")."""
    return _words(str(name))


def all_words(df: pd.DataFrame) -> set:
    return {w for c in df.columns for w in words(c)}


def _same(word: str, wanted: str) -> bool:
    """The same word, in the singular or the plural."""
    return (word == wanted or word == wanted + "s" or word + "s" == wanted
            or word == wanted + "es"
            or (word.endswith("ies") and word[:-3] + "y" == wanted))


@lru_cache(maxsize=100_000)
def _named(name: str, phrases: tuple) -> bool:
    ws = _words(name)
    for phrase in phrases:
        want = phrase.split()
        for i in range(len(ws) - len(want) + 1):
            if all(_same(w, k) for w, k in zip(ws[i:], want)):
                return True
    return False


def named(name, *phrases: str) -> bool:
    """Whether the name contains one of the phrases as whole words."""
    return _named(str(name), phrases)


# ── columns by name and kind ──────────────────────────────

def _is(df: pd.DataFrame, col, kind: str) -> bool:
    from app.engines.domains.base import is_id_column, measure_columns
    from app.services.dtypes import is_categorical_like
    s = df[col]
    if kind == "number":
        return bool(measure_columns(df[[col]]))
    if kind in ("text", "group"):
        return (is_categorical_like(s) and not pd.api.types.is_bool_dtype(s)
                and (kind == "text" or not is_id_column(col, s) and 2 <= s.nunique() <= 60))
    if kind == "date":
        return pd.api.types.is_datetime64_any_dtype(s)
    return True


def pick(df: pd.DataFrame, *phrases: str, kind: str = "", but: Iterable[str] = (),
         where: Optional[Callable] = None) -> Optional[str]:
    """The column named for one of these things, the phrases in order of
    preference; None when there is none. `kind`: "number" (a measure, not an
    identifier or a flag), "text", "group" (2 to 60 values), "date"."""
    but = tuple(but)
    for phrase in phrases:
        for c in df.columns:
            if (named(c, phrase) and not (but and named(c, *but)) and _is(df, c, kind)
                    and (where is None or where(c))):
                return c
    return None


# ── money ─────────────────────────────────────────────────

# With one of these, a figure is a rate, a count, a plan or a part.
RATES = ("per", "average", "mean", "median", "rate", "ratio", "percent", "share", "margin",
         "growth", "index", "score", "rating", "rank", "max", "maximum", "min", "minimum", "std",
         "change", "variance", "diff", "difference")
_COUNTS = ("number", "num", "no", "count", "quantity", "unit", "volume", "day", "id")
# What was meant to happen, not what did.
PLANS = ("budget", "budgeted", "target", "quota", "goal", "plan", "planned", "forecast")
NOT_THIS_PERIOD = ("previous", "prior", "last", "ly", "py")
# A running total grows by itself, and its months added up count the same sale
# again and again: a year-to-date column "rose 600%".
RUNNING = ("ytd", "mtd", "qtd", "cumulative", "running total", "running balance", "to date")
_NO_RESULT = PLANS + ("expected", "estimated", "projected") + NOT_THIS_PERIOD
_PART_OF_IT = ("tax", "vat", "gst", "discount", "refund", "return", "commission", "shipping",
               "freight", "fee", "tip")
_NOT_ALL = RATES + _COUNTS + _NO_RESULT + _PART_OF_IT
# Whose income it is: a salary or a household's, not a business's turnover.
PERSONAL = ("monthly", "annual", "yearly", "household", "family", "personal", "applicant",
            "coapplicant", "customer", "employee", "median", "capita", "salary", "parent")
_BY_NAME = ("revenue", "turnover", "gmv", "sales", "billing")
# What an amount may be called when it is what a sale comes to.
_OF_A_SALE = {"amount", "total", "value", "spend", "spent", "order", "invoice", "bill", "billed",
              "claim", "claimed",
              "line", "transaction", "purchase", "sale", "sales", "deal", "opportunity", "grand",
              "net", "gross",
              "sub", "price", "charge", "charges", "close", "closed", "paid", "payable", "due",
              "in", "the", "of",
              "usd", "inr", "eur", "gbp", "aed", "rs", "rupees", "dollars", "k", "m", "mn",
              "million", "thousand", "lakh", "lakhs", "cr", "crore", "crores", "000"}
_WITH_TAX = {"incl", "inc", "including", "with", "after", "excl", "excluding", "before", "ex"}
_TAXES = {"tax", "vat", "gst"}
_SOLD = ("order", "product", "item", "sku", "quantity", "price", "discount", "cart", "basket",
         "receipt", "sale", "revenue")
_PROSPECTS = {"lead", "leads", "company", "industry", "employees", "prospect"}
_SPENT = ("vendor", "supplier", "payee", "expense", "expenditure", "budget", "reimbursement",
          "procurement", "ledger", "gl", "cost center", "cost centre")
# Who and where sells. Nobody lists what they bought by salesperson or city
# and leaves out whom they bought it from.
_SELLS = ("salesperson", "salesman", "cashier", "buyer", "branch", "store", "outlet", "counter",
          "territory", "region", "city", "state", "zone", "district")


def is_rate(name) -> bool:
    """A figure per something, or already worked out from others: averaging
    it can make sense, adding it up cannot."""
    return named(name, *RATES, "price") or named(name, "unit cost")


def what_a_sale_comes_to(name) -> bool:
    """"Total", "Grand Total", "Invoice Value", "Total bill (incl. GST)"."""
    ws = set(words(name))
    if ws & _TAXES and ws & _WITH_TAX:
        ws -= _WITH_TAX | _TAXES                       # "Total (incl. GST)"
    return bool(ws & {"amount", "total", "value", "spend", "spent"}) and ws <= _OF_A_SALE


def _best(df: pd.DataFrame, fits: Callable) -> Optional[str]:
    """Of the measures that fit, the one named for the whole ("Global Sales"
    before "EU Sales"), then the plainest name, then the first. BILL_AMT1 to
    BILL_AMT6 are one figure at six times, and none of them is the total."""
    series = {ws for ws, n in Counter(words(c) for c in df.columns if str(c)[-1:].isdigit())
              .items() if n >= 3}
    found = [c for c in df.columns if fits(c) and words(c) not in series and _is(df, c, "number")
             and df[c].notna().sum() >= min(10, len(df) / 2)]
    return min(found, default=None, key=lambda c: (
        not named(c, "total", "global", "net", "overall", "grand"), len(words(c)),
        list(df.columns).index(c)))


def money_column(df: pd.DataFrame) -> Tuple[Optional[str], str]:
    """The money the rows are about and what to call its total: "Revenue",
    "Spend" for money going out, or plain "Amount" when nothing says which.
    (None, "") for a file without any: a loan amount, a salary and a sales
    target are not it, and neither is "Total" in a table of marks."""
    # In a list of companies their yearly revenue is a size, not our sales.
    size = ("annual", "yearly", "company") if all_words(df) & _PROSPECTS else ()
    found = (_best(df, lambda c: named(c, "revenue", "turnover", "gmv")
                   and not named(c, *_NOT_ALL, *size, "cost", "profit", "employee", "staff"))
             or _best(df, lambda c: named(c, "sales", "billing")
                      and not named(c, *_NOT_ALL, "cost", "profit", "price", "rep", "person",
                                    "team")))
    if found:
        return _latest(df, found), "Revenue"
    others = [c for c in df.columns if not what_a_sale_comes_to(c)]
    # Customers who come back make a list of sales; one row for each makes
    # a list of customers, whose card spending is not our revenue.
    who = customer_column(df)
    sold = (any(named(c, *_SOLD) for c in others)
            or who is not None and df[who].nunique() < 0.9 * df[who].notna().sum())
    out = any(named(c, *_SPENT) for c in others)
    amount = _best(df, what_a_sale_comes_to)
    if amount:
        whose = any(named(c, "customer", "client", "shopper", "sale") for c in others)
        if out and not whose:
            return amount, "Spend"
        # An invoice of a department may be one it got.
        ours = not any(named(c, "department", "dept") for c in others)
        if sold or named(amount, "sale", "order", "bill", "charge", "purchase") or (
                ours and named(amount, "invoice")):
            return amount, "Revenue"
        sells = any(named(c, *_SELLS) for c in others)
        if named(amount, "spend", "spent"):
            return amount, "Spend"
        costs = [c for c in others if named(c, "cost")]
        if costs:
            # "Branch, Total, Total Cost" is what was sold beside what it
            # cost; "Branch, Cost Type, Amount" is a list of costs.
            return amount, "Revenue" if sells and any(_is(df, c, "number") for c in costs) else "Spend"
        if named(amount, "amount", "invoice") or any(named(c, "invoice", "bill") for c in others):
            # Invoices sent or received? A shop's "Invoice No, Branch,
            # Salesperson, Total" was spending, and its growth bad news.
            bills = named(amount, "invoice") or any(named(c, "invoice", "bill") for c in others)
            return amount, "Revenue" if bills and ours and sells else "Amount"
    if pick(df, "cost", "expense", "expenditure", "cogs", kind="number", but=PERSONAL):
        income = _best(df, lambda c: named(c, "income") and not named(
            c, *_NOT_ALL, *PERSONAL, "net", "gross", "operating"))
        if income:
            return income, "Revenue"
        # A list of expenses had no headline figure, no trend and no forecast.
        # "Cost" beside a price or a stock is that of one piece, no spending.
        cost = cost_column(df)
        if cost and (named(cost, "expense", "expenditure") or event_date(df) is not None) and not any(
                named(c, "price", "stock", "quantity", "unit", "sku", "inventory") for c in others):
            return cost, "Spend"
    return None, ""


def revenue_column(df: pd.DataFrame) -> Optional[str]:
    """What the rows bring in, or None."""
    col, what = money_column(df)
    return col if what == "Revenue" else None


_WHOLE_COST = {"cost", "costs", "total", "of", "goods", "sold", "sales", "product", "production",
               "line", "net", "direct", "amount", "variable", "expense", "expenses",
               "expenditure", "cogs", "order", "usd", "inr", "eur", "gbp", "rs", "k", "mn",
               "lakh", "crore", "000"}


def cost_column(df: pd.DataFrame) -> Optional[str]:
    """What the revenue costs, all of it: "cogs", "cost", "total expense".
    Not a shipping or a unit cost: a margin worked out on a part is wrong."""
    return _latest(df, _best(df, lambda c: named(c, "cogs", "cost of goods", "cost of sales")
                             and set(_undated(c)) <= _WHOLE_COST)
                   or _best(df, lambda c: named(c, "cost", "expense", "expenditure")
                            and set(_undated(c)) <= _WHOLE_COST))


def _undated(c) -> tuple:
    """The words of a name without its period: "cost" of "Cost 2024"."""
    from app.engines.sheet_layout import period_in
    period = period_in(c)
    return words(period[2]) if period else words(c)


def _latest(df: pd.DataFrame, col: Optional[str]) -> Optional[str]:
    """Of "Sales 2023" and "Sales 2024" the later one."""
    from app.engines.domains.totals import latest
    return latest(df, col)


def profit_column(df: pd.DataFrame) -> Optional[str]:
    """The profit in money, not a margin: net before gross before plain;
    "gross income" and "net income" are profits too."""
    but = RATES + _NO_RESULT + ("tax", "loss")
    return _latest(df, pick(df, "net profit", "gross profit", "operating profit", "profit",
                            kind="number", but=but)
                   or pick(df, "net income", "gross income", "operating income", "ebitda", "ebit",
                           "earnings", "contribution", kind="number",
                           but=but + PERSONAL + ("weekly", "hourly")))


def as_rate(s: pd.Series) -> Optional[pd.Series]:
    """A discount as a fraction (0.2 for 20%), or None when the column is
    not a rate: 12.40 off is money unless the name says percent."""
    v = pd.to_numeric(s, errors="coerce").astype(float)
    known = v.dropna()
    if known.empty or known.min() < 0 or known.max() > 100:
        return None
    if known.max() <= 1:
        return v
    if named(s.name, "percent", "rate") or (known % 1 == 0).all():
        return v / 100
    return None


def discount_rate(df: pd.DataFrame) -> Tuple[Optional[str], Optional[pd.Series]]:
    """The discount column and its values as fractions; (None, None) when
    the file has none. "discounted_price" and "discount amount" are money."""
    col = pick(df, "discount percent", "discount rate", "discount", kind="number",
               but=("price", "amount", "mrp", "value", "cost", "average"),
               where=lambda c: as_rate(df[c]) is not None)
    return (col, as_rate(df[col])) if col else (None, None)


# ── who ───────────────────────────────────────────────────

_WHO = ("customer", "client", "buyer", "member", "user", "subscriber", "shopper", "guest",
        "account")
_WHICH = {"id", "key", "no", "num", "number", "code", "ref", "reference", "name", "uuid",
          "full", "the", "unique"}


def customer_column(df: pd.DataFrame, at_least: int = 1) -> Optional[str]:
    """The column that says which customer: "customer_id", "Customer",
    "Client Name". Not "Customer type": members and non-members were two
    customers, one of them with half of the revenue."""
    found = []
    for i, c in enumerate(df.columns):
        ws, s = words(c), df[c]
        who = [w for w in ws if any(_same(w, k) for k in _WHO)]
        if not who or not set(ws) - set(who) <= _WHICH or s.notna().sum() < at_least:
            continue
        if len(ws) == 1 and (who[0] == "account" or who[0].endswith("s")):
            continue                  # a ledger's account; "customers" is a count
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        if pd.api.types.is_float_dtype(s) and not (s.dropna() % 1 == 0).all():
            continue
        if s.nunique() >= 3 or len(s) < 20:
            found.append((not named(c, "customer", "client"), "name" in ws, i, c))
    return min(found)[3] if found else None


_ORDERS = ("order", "invoice", "transaction", "receipt", "basket", "bill", "booking")


def order_column(df: pd.DataFrame, exclude=()) -> Optional[str]:
    """The order or invoice each line belongs to: "Order ID", "InvoiceNo",
    "Sales Order Number". Not "Order Priority", which stands before the
    order number in many exports: 5,000 orders were counted as four."""
    n = len(df)
    for c in df.columns:
        ws, s = words(c), df[c]
        if c in exclude or not named(c, *_ORDERS):
            continue
        rest = {w for w in ws if not any(_same(w, k) for k in _ORDERS)}
        if not rest <= _WHICH | {"sales", "purchase", "po"} and not named(c, "customer order"):
            continue
        if len(ws) == 1 and ws[0].endswith("s") or named(c, *PERSONAL):
            continue                  # "Orders" is a count
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        if pd.api.types.is_float_dtype(s) and not (s.dropna() % 1 == 0).all():
            continue
        # An order of more than 200 lines on average is a position or a kind.
        if 1 < s.nunique() and s.notna().sum() <= 200 * s.nunique() and n:
            return c
    return None


# ── when ──────────────────────────────────────────────────

# Dates that mark when something began, not when an event happened: a trend
# over them plots a cohort artefact (tenure falls with hire date).
_BEGAN = ("hire", "hired", "birth", "birthday", "birthdate", "dob", "born", "join", "joined",
          "joining", "start", "started", "founded", "opened", "since")
# Dates of what follows the event, used when the file has no other.
_AFTERWARDS = ("ship", "shipped", "shipping", "delivery", "delivered", "due", "expected", "expiry",
               "expiration", "expires", "end", "ended", "close", "closed", "closing", "resolved",
               "returned", "return", "discharge", "updated", "update", "modified", "last", "next",
               "renewal", "payment", "paid", "registration", "registered", "signup")


def event_date(df: pd.DataFrame, at_least: int = 20) -> Optional[str]:
    """The date the rows happened on. The column with the fewest blanks used
    to be taken, and a customer's date of birth has none: a report covered
    "Jan 1960 to Dec 2004" and compared revenue by year of birth.

    `at_least` rows have one, or nearly all rows of a shorter file: a year in
    twelve rows, one a month, had no date and so no trend."""
    at_least = min(at_least, max(4, math.ceil(0.9 * len(df))))
    dates = {c: int(df[c].notna().sum()) for c in df.columns
             if pd.api.types.is_datetime64_any_dtype(df[c]) and not named(c, *_BEGAN)}
    dates = {c: n for c, n in dates.items() if n >= at_least}
    if not dates:
        return None
    filled = [c for c, n in dates.items() if n >= max(dates.values()) / 2]
    return next((c for c in filled if not named(c, *_AFTERWARDS)), filled[0])


_MONTHS = {m: i for i, names in enumerate(
    (("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",),
     ("jun", "june"), ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"),
     ("oct", "october"), ("nov", "november"), ("dec", "december")), 1) for m in names}
_MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                "Dec")


def _within(s: pd.Series, low: int, high: int) -> Optional[pd.Series]:
    """The column as whole numbers, when every value it has lies in the range."""
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return None
    n = pd.to_numeric(s, errors="coerce").astype("Float64")
    known = n[s.notna()]
    if known.empty or known.isna().any() or not known.between(low, high).all() \
            or not (known % 1 == 0).all():
        return None
    return n


def month_numbers(s: pd.Series) -> Optional[pd.Series]:
    """1 to 12 for a column of months, as names or as numbers; None otherwise."""
    if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
        text = s.astype("string").str.strip().str.lower().str.rstrip(".")
        n = text.map(_MONTHS).astype("Float64").fillna(
            pd.to_numeric(text, errors="coerce").astype("Float64"))
        if (n.isna() & text.notna()).any():
            return None                       # "Jan-23", or a "Total" below them
        s = n
    return _within(s, 1, 12)


def _quarters(s: pd.Series) -> Optional[pd.Series]:
    if pd.api.types.is_datetime64_any_dtype(s):
        return None
    text = s.astype("string").str.strip().str.replace(r"(?i)^(?:q|qtr|quarter)\s*", "", regex=True)
    return _within(text, 1, 4)


_YEAR = r"(?:FY|CY|AY)?\s*'?(\d{4}|\d{2})(?:\s*[-/–]\s*(?:\d{4}|\d{2}))?"
_YEAR_QUARTER = re.compile(r"^\s*" + _YEAR + r"[\s\-/,]*Q\s*([1-4])\s*$", re.I)
_QUARTER_YEAR = re.compile(r"^\s*Q\s*([1-4])[\s\-/,']*" + _YEAR + r"\s*$", re.I)
_YEAR_ONLY = re.compile(r"^\s*" + _YEAR + r"\s*$", re.I)
_NUMBERED = re.compile(r"^\s*(?:p|per|period|m|month|w|wk|week)\s*[-.]?\s*(\d{1,3})\s*$", re.I)


def _written_periods(s: pd.Series) -> Optional[pd.Series]:
    """"Q1 2023", "2023-Q1", "FY23-24" or "P01" as periods in the order of
    time."""
    if not (pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s)):
        return None
    if s.nunique() <= 400:
        numbers = {v: _NUMBERED.match(str(v)) for v in s.dropna().unique()}
        if numbers and all(numbers.values()):
            in_order = sorted(numbers, key=lambda v: int(numbers[v].group(1)))
            return s.astype(pd.CategoricalDtype(in_order, ordered=True))
    seen = {}
    for v in s.dropna().astype(str).unique():
        m = _YEAR_QUARTER.match(v)
        year, quarter = (m.group(1), m.group(2)) if m else (None, None)
        if not m and (m := _QUARTER_YEAR.match(v)):
            quarter, year = m.group(1), m.group(2)
        if not m and (m := _YEAR_ONLY.match(v)):
            year = m.group(1)
        if not m or len(seen) > 400:
            return None
        year = int(year) + (2000 if len(year) == 2 else 0)
        seen[v] = pd.Period(year=year, quarter=int(quarter), freq="Q") if quarter else year
    if not seen or len({type(p) for p in seen.values()}) > 1:
        return None
    return s.map(lambda v: seen.get(str(v)) if pd.notna(v) else None)


_A_YEAR = {"year", "fiscal", "financial", "calendar", "order", "sale", "sales", "sold", "report",
           "reporting", "invoice", "transaction", "the", "of", "fy"}


def periods(df: pd.DataFrame, most: int = 60) -> Optional[pd.Series]:
    """The period each row belongs to, in the order of time: the file's
    dates, by whole month or week when there are many; or its year with its
    month, quarter or week; or the months of a file about one year. None when
    the file has none: "month" somewhere in a name does not make one."""
    return _periods_from(df, most)[0]


def _periods_from(df: pd.DataFrame, most: int = 60) -> Tuple[Optional[pd.Series], List[str]]:
    """(the periods, the columns they are read from)."""
    date = event_date(df, at_least=6)
    if date is not None:
        d = df[date]
        # One date a month, its first or its last day, stands for the month.
        if (d.dt.is_month_start | d.dt.is_month_end)[d.notna()].all():
            return d.dt.to_period("M"), [date]
        if d.nunique() <= most:
            return d, [date]
        by_month = _whole(d, "M")
        return (by_month if by_month.nunique() >= 6 else _whole(d, "W")), [date]
    for c in df.columns:
        if named(c, "period", "quarter", "year", "fy", "month"):
            written = _written_periods(df[c])
            if written is not None and written.nunique() >= 2:
                return written, [c]
    year = pick(df, "year", "fy", where=lambda c: set(words(c)) <= _A_YEAR
                and _within(df[c], 1900, 2100) is not None)
    y = _within(df[year], 1900, 2100) if year is not None else None
    for word, read in (("month", month_numbers), ("quarter", _quarters),
                       ("week", lambda s: _within(s, 1, 53))):
        part = pick(df, word, where=lambda c: read(df[c]) is not None and df[c].nunique() >= 4)
        if part is None:
            continue
        p = read(df[part])
        if y is None:
            return (p, [part]) if word == "month" else (None, [])
        known = y.notna() & p.notna()
        out = pd.Series(None, index=df.index, dtype="object")
        for (a, b), rows in df[known].groupby([y[known], p[known]]).groups.items():
            out.loc[rows] = ("{:.0f}-W{:02.0f}".format(a, b) if word == "week" else
                             pd.Period(year=int(a), **{word: int(b)}, freq=word[0].upper()))
        return out, [year, part]
    return y, [year] if year is not None else []


_WEEKDAYS = {w[:k]: n for n, w in enumerate(("monday", "tuesday", "wednesday", "thursday", "friday",
                                             "saturday", "sunday")) for k in (3, len(w))}
_WEEKDAYS.update({"tues": 1, "weds": 2, "thur": 3, "thurs": 3})


def time_order(s: pd.Series) -> Optional[Dict]:
    """{value: its place in time} for a column of months, quarters, years or
    weekdays, in words or as numbers; None for any other. In the order of the
    alphabet a line of months ran from April to August to December."""
    from app.engines.domains.base import is_calendar_number
    if pd.api.types.is_datetime64_any_dtype(s):
        return None
    if pd.api.types.is_numeric_dtype(s):
        return {v: float(v) for v in s.dropna().unique()} if is_calendar_number(s.name, s) else None
    found = pd.Series(s.dropna().unique(), dtype="object")
    if not 2 <= len(found) <= 400:
        return None
    text = found.astype(str).str.strip().str.lower().str.rstrip(".")
    for names in (_MONTHS, _WEEKDAYS):
        if text.isin(names).all():
            return dict(zip(found, text.map(names).astype(float)))
    if text.str.fullmatch(r"(?:q|qtr|quarter)[\s\-]*[1-4]").all():
        return dict(zip(found, text.str[-1].astype(float)))
    if not named(s.name, "period", "quarter", "year", "fy", "month", "week"):
        return None                                   # "1001" is a shop, no year
    p = _written_periods(found)
    if p is None or p.isna().any():
        return None
    return dict(zip(found, p.cat.codes if isinstance(p.dtype, pd.CategoricalDtype) else
                    (getattr(v, "ordinal", v) for v in p)))


def period_column(df: pd.DataFrame) -> Optional[str]:
    """The one column that says which month, quarter or year a row belongs
    to; None without one, or where a year and a month stand apart."""
    source = _periods_from(df)[1]
    return source[0] if len(source) == 1 else None


def period_word(p: pd.Series) -> str:
    """What each of these periods is: "month", "quarter", "year", "week",
    "day", or "period" where nothing says."""
    known = p.dropna()
    if known.empty:
        return "period"
    if pd.api.types.is_datetime64_any_dtype(known):
        return "day"
    first = known.iloc[0]
    if isinstance(first, pd.Period):
        return {**_TIMES, "W": "week"}.get(first.freqstr[0], "period")
    if pd.api.types.is_number(first):
        return "month" if known.max() <= 12 else "year"
    return "period"


def dated(df: pd.DataFrame) -> pd.DataFrame:
    """The file with its year and its month as one date where it has no date
    of its own: columns "Year" and "Month" gave no trend and no forecast. A
    fiscal year is left alone: its April may lie in the calendar year before."""
    if event_date(df) is not None:
        return df
    p, source = _periods_from(df)
    if p is None or len(source) != 2 or named(source[0], "fiscal", "financial", "fy", "ay"):
        return df
    known = p.dropna()
    if known.empty or not all(isinstance(v, pd.Period) for v in known.unique()):
        return df
    starts = {v: v.start_time for v in known.unique()}
    return df.assign(**{source[1]: pd.to_datetime(p.map(starts))})


_TIMES = {"M": "month", "Q": "quarter", "Y": "year"}


@dataclass(frozen=True)
class Summary:
    """How a sheet of totals counts time: one row, or one for each region, a
    month, a quarter or a year."""
    unit: str
    at: pd.Series                # each row's place in time; a gap is a missing period
    names: Dict[int, str]        # what each place is called

    def last(self, k: int, before: int = 0) -> Optional[pd.Series]:
        """The rows of the latest `k` periods, `before` of them skipped; None
        when one of those is missing."""
        end = int(self.at.max()) - before
        rows = self.at.between(end - k + 1, end)
        return rows if self.at[rows].nunique() == k else None

    def row(self, of: Optional[pd.Series] = None) -> str:
        """What one row is: "month" where there is one a month (for each shop,
        given the column of shops), otherwise "row"."""
        again = (self.at.duplicated() if of is None else
                 pd.DataFrame({"at": self.at, "of": of}).duplicated())
        return "row" if again[self.at.notna()].any() else self.unit


def summary_of(df: pd.DataFrame) -> Optional[Summary]:
    """How the file sums up time, or None for one of single happenings. Read
    as such, a year of monthly figures was "12 records" with a "revenue per
    record", without a line by month or a comparison."""
    if not 4 <= len(df) <= 50_000:
        return None
    p, source = _periods_from(df)
    if p is None or p.isna().mean() > 0.1:
        return None
    known = p.dropna()
    if pd.api.types.is_datetime64_any_dtype(known):
        if known.nunique() != known.dt.to_period("M").nunique():
            return None                              # several dates in a month
        p, known = p.dt.to_period("M"), known.dt.to_period("M")
    unit = period_word(known)
    if unit not in _TIMES.values():
        return None
    place = (lambda v: v.ordinal) if isinstance(known.iloc[0], pd.Period) else int
    at = p.map(place, na_action="ignore")
    names = {place(v): period_name(v) for v in known.unique()}
    at = pd.to_numeric(at, errors="coerce").astype("Float64")
    if at.nunique() < 4 or _lists_things(df, source, at):
        return None
    if unit == "month":
        at, unit, names = _longer(at, names)
    # In the file's own words: "FY23-24", not 2023.
    if len(source) == 1 and not pd.api.types.is_datetime64_any_dtype(df[source[0]]):
        own = df[source[0]].astype("string").str.strip().groupby(at).first()
        names = {int(k): str(v) for k, v in own.items()}
    return Summary(unit, at, names)


def row_word(df: pd.DataFrame, of: Optional[str] = None) -> str:
    """What a sentence calls one row of the file: "record", or "month" in a
    sheet of monthly totals: "'North' sells 23% more per record than 'West'"
    was said of a sheet with a line a quarter for each region."""
    summary = summary_of(df)
    return "record" if summary is None else summary.row(df[of] if of else None)


def _lists_things(df: pd.DataFrame, source: List[str], at: pd.Series) -> bool:
    """Whether the rows are orders, films or cars that have a period, not the
    totals of one: each has its own name or number, or many share both their
    period and every label."""
    if order_column(df) is not None:
        return True
    labels = [c for c in df.columns if c not in source and _is(df, c, "text")]
    if any(df[c].nunique() >= max(4, 0.9 * len(df)) for c in labels):
        return True
    return bool(df[labels].assign(_at=at).duplicated().mean() > 0.02)


def _longer(at: pd.Series, names: Dict[int, str]) -> Tuple[pd.Series, str, Dict[int, str]]:
    """Months that always lie three or twelve apart are quarters or years."""
    places = sorted(int(v) for v in at.dropna().unique())
    steps = {b - a for a, b in zip(places, places[1:])}
    for size, unit in ((12, "year"), (3, "quarter")):
        if size in steps and all(s % size == 0 for s in steps):
            month = places[0] % 12                   # of the calendar year
            whole = unit == "year" and month in (0, 11) or unit == "quarter" and month % 3 != 1
            named_by = {(v - places[0]) // size:
                        period_name(pd.Period(ordinal=v, freq="M").asfreq("Y" if unit == "year" else "Q"))
                        if whole else names[v] for v in places}
            return (at - places[0]) // size, unit, named_by
    return at, "month", names


def covered(dates, freq: str = "M") -> Optional[Tuple[pd.Period, pd.Period]]:
    """The first and the last month (or week) that the dates cover from start
    to end, or None without dates: half a month is not a fall. The last can
    lie before the first.

    Up to three days may be missing at either end, or as many as usually pass
    between two of the file's dates. A monthly summary has one date for each
    month, the 1st as a rule, and its latest month was cut off as unfinished
    from the scorecard, the trends and the forecast."""
    d = pd.Series(pd.to_datetime(dates, errors="coerce")).dropna()
    if d.empty:
        return None
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    days = d.dt.normalize().drop_duplicates().sort_values()
    first, last = days.iloc[0], days.iloc[-1]
    # One date a quarter or a year stands for all of it.
    if freq == "M" and len(days) >= 3 and (days.dt.is_month_start.all() or days.dt.is_month_end.all()):
        months = days.dt.year * 12 + days.dt.month
        size = next((k for k in (12, 3) if (months.diff().dropna() % k == 0).all()), 1)
        starts = bool(days.dt.is_month_start.all())
        return (first.to_period("M") - (0 if starts else size - 1),
                last.to_period("M") + (size - 1 if starts else 0))
    grace = pd.Timedelta(days=3 if freq == "M" else 0)
    if len(days) > 1:
        usual = min(days.diff().quantile(0.9), pd.Timedelta(days=31))
        grace = max(grace, usual - pd.Timedelta(days=1))
    lo, hi = first.to_period(freq), last.to_period(freq)
    if first - lo.start_time > grace:
        lo += 1
    if hi.end_time.normalize() - last > grace:
        hi -= 1
    return lo, hi


def _whole(d: pd.Series, freq: str) -> pd.Series:
    """The month or week of each date, blank for one covered only in part."""
    lo, hi = covered(d, freq)
    p = d.dt.to_period(freq)
    return p.where((p >= lo) & (p <= hi))


def period_name(value) -> str:
    """A period as a reader writes it: "14 Mar 2024", "Mar 2024", "Q1 2024".
    `str()` gave "2023-07-01 00:00:00", a time nobody supplied."""
    if isinstance(value, pd.Timestamp):
        return value.strftime("%d %b %Y %H:%M" if value.hour or value.minute or value.second
                              else "%d %b %Y")
    if isinstance(value, pd.Period):
        kind = value.freqstr[0]
        if kind == "Q":
            return "Q{} {}".format(value.quarter, value.year)
        return (value.strftime("%b %Y") if kind == "M" else str(value.year) if kind == "Y"
                else value.start_time.strftime("%d %b %Y"))
    try:
        n = float(value)
    except (TypeError, ValueError):
        return str(value)
    return _MONTH_NAMES[int(n) - 1] if 1 <= n <= 12 and n % 1 == 0 else "{:g}".format(n)
