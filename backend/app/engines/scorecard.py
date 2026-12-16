"""
engines/scorecard.py — the business figures a report leads with.

A consulting deliverable opens with a handful of headline measures (revenue,
profit, margin, volume), how each moved against the prior period, and the
three to five messages the reader should leave with — each backed by a
figure and tied to an action. The report used to open with whichever
statistical finding scored highest (often a customer-recency quirk) and
never stated the size of the business, its growth or its margin.

Everything here is computed from the uploaded data and only for the columns
that exist; a dataset without a revenue-like measure gets no scorecard, not
an invented one. Comparisons between groups are tested before they are
called differences, and the period comparison is a fact about totals, not an
inference, so it is reported as such.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_REVENUE = ("revenue", "sales", "turnover", "gmv", "amount", "income", "billing")
_PROFIT = ("profit", "earnings", "ebit", "ebitda", "contribution")
_QTY = ("quantity", "qty", "units", "volume")
_DISCOUNT = ("discount",)
_CUSTOMER = ("customer", "client", "account", "buyer", "member")
_ORDER = ("order", "invoice", "transaction", "receipt", "booking")
_NOT_MONEY = ("pct", "percent", "rate", "ratio", "share", "count", "qty", "quantity",
              "units", "score", "rank", "id", "growth", "margin")


def _words(name: str) -> List[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name))
    return [w for w in re.split(r"[^a-z0-9]+", spaced.lower()) if w]


def _has(name: str, keys) -> bool:
    ws = _words(name)
    return any(w.startswith(k) or w == k for w in ws for k in keys)


def _measure(df: pd.DataFrame, keys, exclude=()) -> Optional[str]:
    from app.engines.domains.base import is_id_column
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        if _has(c, keys) and not _has(c, exclude) and not is_id_column(c, df[c]):
            if df[c].notna().sum() >= 10:
                return c
    return None


def _key_column(df: pd.DataFrame, keys) -> Optional[str]:
    """An identifier column (customer, order) used for counting."""
    from app.services.dtypes import is_text_dtype
    for c in df.columns:
        if _has(c, keys) and (_has(c, ("id", "code", "no", "number", "key", "ref"))
                              or is_text_dtype(df[c])):
            return c
    return None


@dataclass
class Metric:
    label: str
    kind: str                      # money | pct | count | number
    value: float
    prior: Optional[float] = None

    @property
    def change(self) -> Optional[float]:
        """Relative change for amounts; percentage points for a percentage."""
        if self.prior is None or not np.isfinite(self.prior):
            return None
        if self.kind == "pct":
            return (self.value - self.prior) * 100
        if self.prior == 0:
            return None
        return (self.value - self.prior) / abs(self.prior) * 100


@dataclass
class Message:
    title: str                     # the finding, stated as a sentence
    detail: str                    # the figures behind it
    action: str                    # what to do about it
    at_stake: float = 0.0          # revenue the finding concerns, for ranking
    kind: str = "info"
    # The revenue at_stake is a share of. Zero means all the records' revenue;
    # a change between periods is a share of the earlier period's revenue.
    base: float = 0.0
    lead: bool = False             # states where the business stands; shown first
    # The money acting on it could move, with how that figure was reached,
    # and how firm the finding is. Revenue concerned (at_stake) is not that:
    # a discount band with 1M of sales puts at most its lost margin in play.
    value: float = 0.0
    value_basis: str = ""
    evidence: str = ""


@dataclass
class Scorecard:
    revenue_col: Optional[str] = None
    profit_col: Optional[str] = None
    date_col: Optional[str] = None
    period: str = ""               # e.g. "12 months to Dec 2024"
    prior_period: str = ""
    metrics: List[Metric] = field(default_factory=list)
    messages: List[Message] = field(default_factory=list)
    total_revenue: float = 0.0
    # "Deal value" for a deal pipeline: its amount column counts open and
    # lost deals too, and was reported as "Revenue fell 9.3%".
    revenue_label: str = "Revenue"
    # Caveats printed under the scorecard (a measure recorded on only part
    # of the rows, say).
    notes: List[str] = field(default_factory=list)
    # Which column each measure is computed from, one sentence each
    # ("Revenue is the total of 'Sales'."): the key messages say "Revenue"
    # and the forecast and charts name 'Sales', and nothing said they were
    # the same figure.
    definitions: List[str] = field(default_factory=list)
    # The same sentences by the measure they define, for the dashboard's
    # KPI cards ("Periods" for the date column's).
    sources: dict = field(default_factory=dict)
    # Share of rows with a profit figure; margin is computed on those rows.
    profit_coverage: float = 1.0

    @property
    def has_comparison(self) -> bool:
        return bool(self.prior_period)


def fmt_value(m: Metric) -> str:
    from app.engines.chart_exporter import fmt
    if m.kind == "pct":
        return "{:.1f}%".format(m.value * 100)
    return fmt(m.value)


def fmt_change(m: Metric) -> str:
    ch = m.change
    if ch is None:
        return "—"
    if m.kind == "pct":
        return "{:+.1f} pp".format(ch)
    return "{:+.1f}%".format(ch)


# ── periods ──────────────────────────────────────────────────────────────

def last_complete_end(dates: pd.Series):
    """The exclusive end of the last whole calendar month the dates cover
    (to within its final three days), or None without dates."""
    d = pd.to_datetime(dates, errors="coerce")
    hi = d.max()
    if pd.isna(hi):
        return None
    month_end = hi + pd.offsets.MonthEnd(0)
    end = month_end if (month_end - hi).days <= 3 else hi - pd.offsets.MonthEnd(1)
    return end.normalize() + pd.Timedelta(days=1)


def period_bounds(dates: pd.Series):
    """(start, cut, end, label, prior label) of the latest complete
    comparison the dates allow: 12 months against the 12 before when they
    cover two years, otherwise 3 months against the 3 before when they cover
    six. Periods are whole calendar months, ending with the last month the
    dates cover to within its final three days, so the figures match what a
    reader totals by month. `end` is exclusive. None when they cover too
    little."""
    # English month names: the label is matched back to its catalog entry
    # when printed, and the month is translated there with the rest.
    def month_year(ts):
        return ts.strftime("%b %Y")
    d = pd.to_datetime(dates, errors="coerce")
    lo = d.min()
    end = last_complete_end(d)
    if pd.isna(lo) or end is None:
        return None
    for months, label in ((12, "12 months to {}"), (3, "3 months to {}")):
        cut = end - pd.DateOffset(months=months)
        start = cut - pd.DateOffset(months=months)
        if lo > start + pd.Timedelta(days=3):
            continue
        return (start, cut, end, label.format(month_year(end - pd.Timedelta(days=1))),
                label.format(month_year(cut - pd.Timedelta(days=1))))
    return None


def _periods(dates: pd.Series, bounds=None):
    """(current mask, prior mask, label, prior label) over `dates`, for the
    given bounds or the ones these dates allow. A filtered view passes the
    whole dataset's bounds: its own last row may fall a few days short of a
    month end, and its cards then compared different periods from the
    unfiltered ones."""
    bounds = bounds or period_bounds(dates)
    if not bounds:
        return None
    start, cut, end, label, prior_label = bounds
    d = pd.to_datetime(dates, errors="coerce")
    cur = (d >= cut) & (d < end)
    pri = (d >= start) & (d < cut)
    if cur.sum() < 10 or pri.sum() < 10:
        return None
    return cur, pri, label, prior_label


# ── scorecard ────────────────────────────────────────────────────────────

_REVENUE_NAME_WORDS = {"revenue", "sales", "sale", "income", "turnover", "gmv", "billing",
                       "billed", "receipts"}
_SPEND_CONTEXT = {"budget", "vendor", "vendors", "supplier", "suppliers", "payee", "expense",
                  "expenses", "expenditure", "spend", "spent", "cost", "costs", "ledger",
                  "gl", "invoice"}
_SALE_CONTEXT = {"customer", "customers", "client", "order", "orders", "product", "products",
                 "sku", "quantity", "qty", "units", "price", "discount"}


def _is_spending(df: pd.DataFrame, money_col: str) -> bool:
    """Money going out rather than coming in: an 'amount' beside a budget,
    vendor or expense account, with nothing that says sale. An expense file
    was reported as "Revenue grew 9.2%"."""
    from app.engines.data_loader import _name_words
    if _name_words(money_col) & _REVENUE_NAME_WORDS:
        return False
    words = set()
    for c in df.columns:
        words |= _name_words(c)
    return bool(words & _SPEND_CONTEXT) and not (words & _SALE_CONTEXT)


def revenue_column(df: pd.DataFrame) -> Optional[str]:
    """The column the scorecard reports as revenue (or deal value, or
    spend), or None. The report's exhibits lead with it too, so the charts
    show the measure the key messages are about."""
    return _measure(df, _REVENUE, exclude=_NOT_MONEY + _PROFIT + ("cost", "price"))


def build_scorecard(df: pd.DataFrame, bounds=None) -> Scorecard:
    """The scorecard of `df`. `bounds` (from period_bounds on the whole
    dataset) fixes the comparison periods for a filtered view."""
    sc = Scorecard()
    rev = revenue_column(df)
    if rev is None:
        return sc
    sc.revenue_col = rev
    try:
        from app.engines.domains.pipeline import detect_columns
        pc = detect_columns(df)
        if pc.usable and pc.amount == rev:
            sc.revenue_label = "Deal value"
    except Exception:
        logger.debug("pipeline check for the scorecard failed", exc_info=True)
    if sc.revenue_label == "Revenue" and _is_spending(df, rev):
        sc.revenue_label = "Spend"
    label = sc.revenue_label
    profit = _measure(df, _PROFIT, exclude=("pct", "percent", "rate", "ratio", "margin"))
    sc.profit_col = profit
    qty = _measure(df, _QTY, exclude=("price",))
    disc = _measure(df, _DISCOUNT, exclude=("amount", "value", "price", "cost"))
    customer = _key_column(df, _CUSTOMER)
    from app.engines.transactions import cancellation_mask, order_column
    order = order_column(df, exclude=(customer,)) or _key_column(df, _ORDER)
    dates = df.select_dtypes(include="datetime")
    if not dates.empty:
        sc.date_col = dates.notna().sum().idxmax()

    data = df.copy()
    data[rev] = pd.to_numeric(data[rev], errors="coerce")
    data = data[data[rev].notna()]
    sc.total_revenue = float(data[rev].sum())
    # Lines that reverse a sale: they net off revenue but are not orders.
    cancelled = cancellation_mask(data) if order else None
    data["_cancel"] = (cancelled if cancelled is not None
                       else pd.Series(False, index=data.index))

    def figures(part: pd.DataFrame) -> dict:
        r = float(part[rev].sum())
        out = {label: ("money", r)}
        if profit:
            pv = pd.to_numeric(part[profit], errors="coerce")
            p = float(pv.sum())
            out["Profit"] = ("money", p)
            # Margin over the rows that have a profit figure. Over all rows,
            # a profit column 45% blank counted the blanks as zero profit
            # against their full revenue: an 8.3% margin for a 12.5% business.
            r_rec = float(part.loc[pv.notna(), rev].sum())
            if r_rec > 0:
                out["Profit margin"] = ("pct", p / r_rec)
        # A cancellation invoice is not an order: counting "C489449" beside
        # 489449 put orders down 10% in a year they fell 4%.
        n_orders = part.loc[~part["_cancel"], order].nunique() if order else len(part)
        out["Orders" if order else "Records"] = ("count", float(n_orders))
        if n_orders:
            out["Average order value" if order else label + " per record"] = (
                "money", r / n_orders)
        if customer:
            out["Customers"] = ("count", float(
                part.loc[~part["_cancel"], customer].nunique()))
        if qty:
            out["Units"] = ("count", float(part[qty].sum()))
        if disc:
            rate = _as_rate(part[disc])
            if rate is not None and rate.notna().any():
                # The plain average over orders, as AVERAGE() gives it. It was
                # weighted by sales after the discount, which shrinks the
                # weight of exactly the deeply discounted orders: 6.8% shown
                # where every spreadsheet gives 7.5%.
                out["Average discount"] = ("pct", float(rate.mean()))
        return out

    if profit:
        recorded = pd.to_numeric(data[profit], errors="coerce").notna()
        sc.profit_coverage = float(recorded.mean()) if len(data) else 1.0
        if sc.profit_coverage < 0.98:
            sc.notes.append(
                "'{}' is recorded on {:.0f}% of rows; profit and margin are computed on "
                "those rows only.".format(profit, sc.profit_coverage * 100))

    periods = _periods(data[sc.date_col], bounds) if sc.date_col else None
    if periods:
        cur_mask, pri_mask, sc.period, sc.prior_period = periods
        cur, pri = figures(data[cur_mask]), figures(data[pri_mask])
        sc.metrics = [Metric(k, kind, v, pri.get(k, (kind, None))[1])
                      for k, (kind, v) in cur.items()]
    else:
        sc.metrics = [Metric(k, kind, v) for k, (kind, v) in figures(data).items()]
    pairs = _definitions(
        sc, rev, profit, order, customer, qty, disc,
        bool(order) and bool(data["_cancel"].any()), bool(periods))
    sc.definitions = [text for _, text in pairs]
    sc.sources = dict(pairs)

    try:
        _messages(sc, data, rev, profit, disc, customer, periods)
    except Exception:
        logger.warning("scorecard messages failed", exc_info=True)
    # The state of the business first (revenue and its change), then the
    # findings by the revenue they concern.
    sc.messages.sort(key=lambda m: (not m.lead, -m.at_stake))
    return sc


def _says_more(column: str, label: str) -> bool:
    """Whether a column's name is not just the measure's own label: 'Sales'
    for revenue needs saying; 'Profit' for profit does not."""
    def key(x):
        return re.sub(r"[^a-z]", "", x.lower())
    return key(column) != key(label)


def _definitions(sc, rev, profit, order, customer, qty, disc, cancels: bool,
                 periods: bool) -> list:
    """(measure, sentence) for each measure computed from a column whose
    name differs from the measure's, in the scorecard's order."""
    shown = {m.label for m in sc.metrics}
    out = []
    if _says_more(rev, sc.revenue_label):
        out.append((sc.revenue_label, "{} is the total of '{}'.".format(sc.revenue_label, rev)))
    if profit and "Profit" in shown and _says_more(profit, "Profit"):
        out.append(("Profit", "Profit is the total of '{}'.".format(profit)))
    if order and "Orders" in shown:
        out.append(("Orders", ("Orders are counted as distinct values of '{}', leaving out "
                               "cancellations." if cancels else
                               "Orders are counted as distinct values of '{}'.").format(order)))
    if customer and "Customers" in shown:
        out.append(("Customers",
                    "Customers are counted as distinct values of '{}'.".format(customer)))
    if qty and "Units" in shown and _says_more(qty, "Units"):
        out.append(("Units", "Units are the total of '{}'.".format(qty)))
    if disc and "Average discount" in shown:
        out.append(("Average discount",
                    "Average discount is the plain average of '{}' across records.".format(
                        disc)))
    if periods and sc.date_col:
        out.append(("Periods", "Periods are taken from '{}'.".format(sc.date_col)))
    return out


def _as_rate(s: pd.Series) -> Optional[pd.Series]:
    """A discount column as a fraction (0.2 for 20%), or None if it is not
    a rate (an amount in money would read as a 2,000% discount)."""
    v = pd.to_numeric(s, errors="coerce")
    if v.dropna().empty or v.min() < 0:
        return None
    if v.max() <= 1:
        return v
    if v.max() <= 100:
        return v / 100
    return None


def _messages(sc, data, rev, profit, disc, customer, periods):
    from app.engines.chart_exporter import fmt
    total = max(sc.total_revenue, 1e-9)
    by = {m.label: m for m in sc.metrics}

    # 1. Growth against the prior period, with the margin beside it.
    r = by.get(sc.revenue_label)
    if r and r.change is not None:
        up = r.change >= 0
        detail = "{} against {} in the {}.".format(fmt(r.value), fmt(r.prior), sc.prior_period)
        pm = by.get("Profit margin")
        if pm and pm.change is not None:
            detail += " Profit margin {} from {:.1f}% to {:.1f}%.".format(
                "rose" if pm.change > 0 else "fell" if pm.change < 0 else "held",
                pm.prior * 100, pm.value * 100)
        o, aov = by.get("Orders"), by.get("Average order value")
        if o and aov and o.change is not None and aov.change is not None:
            # Volume or value: the first question about any revenue change.
            detail += " Orders {} {:.1f}% and average order value {} {:.1f}%.".format(
                "rose" if o.change >= 0 else "fell", abs(o.change),
                "rose" if aov.change >= 0 else "fell", abs(aov.change))
        e = _growth_drivers(data, rev, periods)
        drivers = " ".join(e.sentences[1:]) if e else ""
        if drivers:
            detail += " " + drivers
        title = "{} {} {:.1f}% to {} in the {}".format(
            sc.revenue_label, "grew" if up else "fell", abs(r.change), fmt(r.value), sc.period)
        action = ("Confirm which segments carried the change before setting next year's "
                  "targets on it." if up else
                  "Find which segments account for the fall and whether it is volume or "
                  "price.")
        lead = _lead_segment(e, up)
        if lead:
            # The segments were found above; the step names them rather than
            # asking the reader to go and find what the report already found.
            column, segment, share, inner = lead
            where = ("'{}' ({:.0f}% of all the movement by '{}'{})".format(
                segment, share * 100, column,
                ", most of it in '{}'".format(inner) if inner else ""))
            action = ("Check that the rise in {} will repeat before setting next year's "
                      "targets on it.".format(where) if up else
                      "Review {} first: find whether it lost orders or order value, and "
                      "why.".format(where))
        kind = "positive" if up else "negative"
        # Is the change real? Not tested, a 10% fall in random data and one
        # 400,000 order that made a flat year read "grew 42%" were both
        # the report's first message.
        whale = _single_record(data, rev, periods, sc.date_col)
        pair = _monthly_pair(data, rev, sc.date_col, periods)
        # Naming one month needs enough records in each period for a month
        # to mean something: on 10 against 13 records it named "Jul 2025,
        # 119% of the change", which was chance.
        enough = int(periods[0].sum()) >= 30 and int(periods[1].sum()) >= 30
        month = (_single_month(pair[0], pair[1])
                 if pair and not whale and enough else None)
        if whale:
            v, when, share, without = whale
            title += ", most of it from one record"
            detail = (("One record of {} on {} is larger than the whole change. Without it, "
                       "the change is {:+.1f}%. ").format(fmt(v), when, without) if share >= 1 else
                      ("One record of {} on {} accounts for {:.0f}% of the change. Without it, "
                       "the change is {:+.1f}%. ").format(fmt(v), when, share * 100, without)
                      ) + detail
            action = ("Check whether this record is a one-off or business that will repeat "
                      "before planning on the change.")
            kind = "info"
        elif month:
            m, v, base, share = month
            from app.i18n import month_year
            title += ", most of it in one month"
            same = len(pair[0]) == 12
            detail = (("{} is larger than the whole change: {} against {} {}. ").format(
                month_year(m.to_timestamp()), fmt(v), fmt(base),
                "in the same month a year before" if same else "in an average month before")
                if share >= 1 else
                ("{} accounts for {:.0f}% of the change: {} against {} {}. ").format(
                month_year(m.to_timestamp()), share * 100, fmt(v), fmt(base),
                "in the same month a year before" if same
                else "in an average month before")) + detail
            action = ("Find what happened in that month (a promotion, a large order, a "
                      "data error) before treating the change as lasting.")
            kind = "info"
        elif not drivers and pair:
            p_value = _change_p_value(*pair)
            if p_value is not None and p_value >= 0.05:
                title += ", within its usual swings"
                detail = ("A change this size is within what this data's month-to-month "
                          "swings produce (p={:.2f}); treat it as a fluctuation, not a trend, "
                          "until more months confirm it. ").format(p_value) + detail
                action = "Watch the next months before acting on this change."
                kind = "info"
        sc.messages.append(Message(
            title=title, detail=detail, action=action,
            at_stake=abs(r.value - r.prior), kind=kind, lead=True,
            base=abs(r.prior)))

    # 1b. Returns and cancellations, which a net figure hides.
    msg = _returns_message(data, rev, periods, sc)
    if msg:
        sc.messages.append(msg)

    # 2. Discounting and margin.
    if disc and profit:
        msg = _discount_message(data, rev, profit, disc)
        if msg:
            sc.messages.append(msg)

    # 3. Where margin is made and lost.
    if profit:
        msg = _segment_margin_message(data, rev, profit)
        if msg:
            sc.messages.append(msg)

    # 4. Customer concentration.
    if customer:
        per = data.groupby(customer)[rev].sum().sort_values(ascending=False)
        per = per[per > 0]
        if len(per) >= 20:
            k = max(1, int(round(len(per) * 0.2)))
            share = float(per.iloc[:k].sum() / per.sum() * 100)
            if share >= 50:
                unnamed = float(data.loc[data[customer].isna(), rev].sum())
                caveat = ("" if unnamed / total < 0.05 else
                          " {:.0f}% of revenue is on lines with no customer and is "
                          "not in either figure.".format(unnamed / total * 100))
                span = _span_text(data)
                sc.messages.append(Message(
                    title="The top 20% of customers bring {:.0f}% of revenue".format(share),
                    detail="{:,} of {:,} customers account for {} of {}{}.{}".format(
                        k, len(per), fmt(per.iloc[:k].sum()), fmt(per.sum()),
                        " over " + span if span else "", caveat),
                    action="Put an account plan and a retention check on the largest "
                           "customers; losing a few would move the total.",
                    at_stake=float(per.iloc[:k].sum()) * 0.25, kind="warning",
                    value=float(per.iloc[0]),
                    value_basis="revenue of the largest customer, '{}'{}".format(
                        per.index[0], " over " + span if span else ""),
                    evidence="Measured: revenue by customer"))
    del total


def _span_text(data) -> str:
    dates = data.select_dtypes(include="datetime")
    if dates.empty:
        return ""
    col = dates.notna().sum().idxmax()
    lo, hi = dates[col].min(), dates[col].max()
    if pd.isna(lo) or pd.isna(hi):
        return ""
    from app.i18n import month_year
    return "{} to {}".format(month_year(lo), month_year(hi))


def _returns_message(data, rev, periods, sc) -> Optional[Message]:
    """What returns and cancellations took off gross sales. Net revenue is
    the right headline, but on its own it hides a returns rate that is the
    first thing a retailer's finance lead asks about."""
    from app.engines.chart_exporter import fmt
    part = data[periods[0]] if periods else data
    neg = part[rev] < 0
    # Negative sale lines are returns or credit notes even without a
    # cancellation marker; a file of 8% refunds said nothing about them.
    # More than 30% negative is not a sales ledger with returns.
    if not neg.any() or (not part["_cancel"].any() and neg.mean() > 0.30):
        return None
    returned = -float(part.loc[neg, rev].sum())
    gross = float(part.loc[~neg, rev].sum())
    if gross <= 0:
        return None
    rate = returned / gross * 100
    if rate < 1:
        return None
    where = sc.period if periods else "period covered"
    detail = ("Gross sales of {} less {} of returns and cancellations ({:,} lines) "
              "give net revenue of {}.").format(
                  fmt(gross), fmt(returned), int(neg.sum()), fmt(gross - returned))
    if periods:
        prior = data[periods[1]]
        pneg = prior[rev] < 0
        pgross = float(prior.loc[~pneg, rev].sum())
        if pgross > 0:
            prate = -float(prior.loc[pneg, rev].sum()) / pgross * 100
            detail += " The rate was {:.1f}% in the {}.".format(prate, sc.prior_period)
    return Message(
        title="Returns and cancellations took {:.1f}% off gross sales in the {}".format(
            rate, where),
        detail=detail,
        action="Break returns down by product and customer: a few lines usually "
               "carry most of the value, and each is either a quality, a "
               "description or an ordering problem.",
        at_stake=returned, kind="warning" if rate >= 5 else "info",
        value=returned, value_basis="value of returns and cancellations in the {}".format(where),
        evidence="Measured: totals of the return lines")


def _single_record(data, rev, periods, date_col):
    """(value, date text, share of the change, change without it in %) when
    one record supplies at least half of the period-on-period change and is
    ten times a typical record; else None."""
    if not periods:
        return None
    cur, pri = periods[0], periods[1]
    s_c = float(pd.to_numeric(data.loc[cur, rev], errors="coerce").sum())
    s_p = float(pd.to_numeric(data.loc[pri, rev], errors="coerce").sum())
    delta = s_c - s_p
    if not delta or not s_p:
        return None
    side = data[cur] if delta > 0 else data[pri]
    vals = pd.to_numeric(side[rev], errors="coerce").dropna()
    if len(vals) < 20:
        return None
    top = vals.idxmax()
    v = float(vals[top])
    if v <= 0 or v < 10 * float(vals.abs().median()) or v < 0.5 * abs(delta):
        return None
    without = ((s_c - v - s_p) / abs(s_p) if delta > 0
               else (s_c - (s_p - v)) / abs(s_p - v) if s_p - v else None)
    if without is None:
        return None
    when = ""
    if date_col and date_col in side.columns:
        ts = pd.to_datetime(side.loc[top, date_col], errors="coerce")
        if pd.notna(ts):
            when = "{} {}".format(ts.day, ts.strftime("%b %Y"))
    return v, when or "one date", v / abs(delta), without * 100


def _monthly_pair(data, rev, date_col, periods):
    """(current months, prior months, whole history) as monthly totals, or
    None. Months without a row count as zero."""
    if not periods or not date_col or date_col not in data.columns:
        return None
    frame = pd.DataFrame({"m": pd.to_datetime(data[date_col], errors="coerce").dt.to_period("M"),
                          "v": pd.to_numeric(data[rev], errors="coerce")}).dropna()
    if frame.empty:
        return None

    def by_month(mask):
        part = frame[mask.reindex(frame.index, fill_value=False)]
        if part.empty:
            return pd.Series(dtype=float)
        months = pd.period_range(part["m"].min(), part["m"].max(), freq="M")
        return part.groupby("m")["v"].sum().reindex(months, fill_value=0.0)

    c, p = by_month(periods[0]), by_month(periods[1])
    if len(c) < 2 or len(p) < 2:
        return None
    history = frame.groupby("m")["v"].sum()
    history = history.reindex(pd.period_range(history.index.min(), history.index.max(),
                                              freq="M"), fill_value=0.0)
    return c, p, history


def _single_month(c: pd.Series, p: pd.Series):
    """(month, its total, its comparison, share of the change) when one month
    carries at least 60% of the period-on-period change; else None. Twelve
    months are compared with the same months a year before; three with the
    prior months' average."""
    delta = float(c.sum()) - float(p.sum())
    if not delta:
        return None
    if len(c) == len(p) == 12:
        base = p.to_numpy()
    else:
        base = np.full(len(c), float(p.mean()) * len(p) / max(len(c), 1))
    d = c.to_numpy() - base
    k = int(np.argmax(d * np.sign(delta)))
    share = float(d[k]) / delta
    if share < 0.6:
        return None
    return c.index[k], float(c.iloc[k]), float(base[k]), share


def _change_p_value(c: pd.Series, p: pd.Series, history: pd.Series) -> Optional[float]:
    """Two-sided p-value that the current period's total differs from the
    prior one by more than chance.

    12 months against 12: a paired test on the same calendar months, so the
    season cancels. 3 against 3: the change against the month-to-month
    spread of the whole history (a robust estimate a trend or one shift does
    not inflate)."""
    from scipy import stats as st
    if len(c) == len(p) == 12:
        d = c.to_numpy() - p.to_numpy()
        sd = float(np.std(d, ddof=1))
        if sd <= 0:
            return None
        t = float(np.mean(d)) / (sd / np.sqrt(len(d)))
        return float(2 * st.t.sf(abs(t), df=len(d) - 1))
    diffs = np.diff(history.to_numpy())
    if len(diffs) >= 5:
        sigma = 1.4826 * float(np.median(np.abs(diffs - np.median(diffs)))) / np.sqrt(2)
        if sigma <= 0:
            sigma = float(np.std(diffs, ddof=1)) / np.sqrt(2)
        if sigma <= 0:
            return None
        z = (float(c.sum()) - float(p.sum())) / (sigma * np.sqrt(len(c) + len(p)))
        return float(2 * st.norm.sf(abs(z)))
    res = st.ttest_ind(c.to_numpy(), p.to_numpy(), equal_var=False)
    return float(res.pvalue) if np.isfinite(res.pvalue) else None


def _lead_segment(e, up: bool):
    """(column, segment, share of the movement, segment one level down or
    "") for the segment that carried a change, or None."""
    if e is None or not e.where or not e.where.contributions:
        return None
    c = e.where.contributions[0]
    if not c.delta or (c.delta > 0) != up:
        return None
    inner = ""
    if e.within and e.within.contributions and e.within_segment == c.segment:
        w = e.within.contributions[0]
        if w.delta and (w.delta > 0) == up:
            inner = str(w.segment)
    return e.where.column, str(c.segment), float(c.share), inner


def _growth_drivers(data, rev, periods):
    """Where the change came from: the grouping in which the fewest segments
    carry it, each segment's change tested against chance, and one level
    down inside the segment that moved most (engines/change_drivers.py).
    This used to name the largest rise and fall in one column picked by
    its name, whatever the size of the movement against chance."""
    if not periods:
        return None
    from app.engines.change_drivers import explain_periods
    try:
        e = explain_periods(data, rev, periods[0], periods[1], periods[2], periods[3],
                            where_only=True)
    except Exception:
        logger.warning("change explanation failed", exc_info=True)
        return None
    return e


def _main_category(data) -> Optional[str]:
    from app.engines.domains.base import is_id_column
    from app.services.dtypes import text_columns
    best = None
    for c in text_columns(data):
        n = data[c].nunique()
        words = _words(c)
        named = any(w in ("region", "segment", "category", "channel", "market",
                          "country", "division", "territory", "state") for w in words)
        # A named grouping may have many members (43 countries); the
        # largest rise and fall are still readable. An unnamed text column
        # with that many values is more likely a description.
        if 2 <= n <= (60 if named else 12) and not is_id_column(c, data[c]):
            score = 2 if named else 1
            if best is None or score > best[0]:
                best = (score, c)
    return best[1] if best else None


def _discount_message(data, rev, profit, disc) -> Optional[Message]:
    from scipy import stats as sc_stats
    from app.engines.chart_exporter import fmt
    rate = _as_rate(data[disc])
    if rate is None:
        return None
    sub = pd.DataFrame({"rate": rate, "rev": data[rev], "profit": data[profit]}).dropna()
    sub = sub[sub["rev"] > 0]
    if len(sub) < 60 or (sub["rate"] == 0).sum() < 20:
        return None
    bins = [-0.001, 0.0, 0.10, 0.20, 1.0]
    names = ["no discount", "up to 10%", "10–20%", "over 20%"]
    sub["band"] = pd.cut(sub["rate"], bins=bins, labels=names)
    g = sub.groupby("band", observed=True).agg(rev=("rev", "sum"), profit=("profit", "sum"),
                                                n=("rev", "size"))
    g = g[g["n"] >= 20]
    if "no discount" not in g.index or len(g) < 2:
        return None
    g["margin"] = g["profit"] / g["rev"]
    deepest = g.index[-1]
    base_m, deep_m = float(g.loc["no discount", "margin"]), float(g.loc[deepest, "margin"])
    gap_pp = (base_m - deep_m) * 100
    # The share is of all the revenue in the file. Margins need a profit
    # figure and a sale (not a return line), but the share computed over
    # only those rows printed "of 48.3M" under "Across all the records"
    # while every other page gave the total as 48.8M.
    revenue = pd.to_numeric(data[rev], errors="coerce")
    in_band = pd.cut(rate.reindex(data.index), bins=bins, labels=names) == deepest
    total_all = float(revenue.sum())
    band_all = float(revenue[in_band].sum())
    share = band_all / total_all * 100 if total_all > 0 else 0.0
    row_margin = sub["profit"] / sub["rev"]
    groups = [row_margin[sub["band"] == b].values for b in g.index]
    p = float(sc_stats.kruskal(*groups).pvalue)
    if gap_pp < 5 or share < 5 or p >= 0.05:
        return None
    # Losing money means a margin that is negative as printed: -0.04%
    # printed as "lose money: -0.0% margin", a headline that reads as an
    # error. Below that it is about break-even and says so.
    shown = round(deep_m * 100, 1)
    loses = shown < 0
    regained = gap_pp / 100 * float(g.loc[deepest, "rev"])
    title = ("Orders discounted {} lose money: {:.1f}% margin against {:.1f}% at full price"
             if loses else
             "Orders discounted {} only break even: {:.1f}% margin against {:.1f}% at full price"
             if shown == 0 else
             "Orders discounted {} earn {:.1f}% margin against {:.1f}% at full price")
    return Message(
        title=title.format(deepest, abs(shown) if shown == 0 else shown, base_m * 100),
        # The share is of every record in the file, not of the 12-month
        # window the headline above it uses; saying "of 48.8M" keeps the
        # two from being read against each other. A margin that rounds to
        # zero prints as 0.0%, not -0.0%.
        detail=("Across all the records, they carry {:.0f}% of revenue ({} of {}). "
                "Margin falls band by band: {}. "
                "This is an association across orders; it does not show what volume the "
                "discounts won.").format(
                    share, fmt(band_all), fmt(total_all),
                    " · ".join("{}: {:.1f}%".format(b, round(m * 100, 1) + 0.0)
                               for b, m in g["margin"].items())),
        action=("Require approval for discounts {} and test a lower cap on a subset of "
                "orders, measuring the volume lost against the margin regained."
                ).format(deepest),
        at_stake=float(g.loc[deepest, "rev"]), kind="negative" if loses else "warning",
        value=regained,
        value_basis=("margin regained if orders discounted {} earned the full-price margin "
                     "({:.1f} points on {})").format(deepest, gap_pp, fmt(g.loc[deepest, "rev"])),
        evidence="Tested: margins differ across discount bands ({})".format(_p_text(p)))


def _p_text(p: float) -> str:
    return "p<0.001" if p < 0.001 else "p={:.3f}".format(p)


def _segment_margin_message(data, rev, profit) -> Optional[Message]:
    from scipy import stats as sc_stats
    from app.engines.chart_exporter import fmt
    from app.services.stat_guards import bh_adjust
    from app.engines.domains.base import is_id_column
    from app.services.dtypes import text_columns
    sub = data[data[rev] > 0]
    tested = []
    for c in text_columns(sub):
        if not (2 <= sub[c].nunique() <= 12) or is_id_column(c, sub[c]):
            continue
        g = sub.groupby(c).agg(rev=(rev, "sum"), profit=(profit, "sum"), n=(rev, "size"))
        g = g[g["n"] >= 30]
        if len(g) < 2:
            continue
        g["margin"] = g["profit"] / g["rev"]
        rm = sub[profit] / sub[rev]
        groups = [rm[sub[c] == k].values for k in g.index]
        try:
            p = float(sc_stats.kruskal(*groups).pvalue)
        except ValueError:
            continue
        tested.append((c, g, p))
    if not tested:
        return None
    best = None
    for (c, g, _p), q in zip(tested, bh_adjust([t[2] for t in tested])):
        spread = float(g["margin"].max() - g["margin"].min()) * 100
        if q < 0.05 and spread >= 5 and (best is None or spread > best[0]):
            best = (spread, c, g, q)
    if not best:
        return None
    spread, c, g, q = best
    hi, lo = g["margin"].idxmax(), g["margin"].idxmin()
    overall = float(g["profit"].sum() / g["rev"].sum())
    lo_share = float(g.loc[lo, "rev"] / g["rev"].sum() * 100)
    return Message(
        title="Margin ranges from {:.1f}% in '{}' to {:.1f}% in '{}'".format(
            g.loc[lo, "margin"] * 100, lo, g.loc[hi, "margin"] * 100, hi),
        detail=("Across '{}', a {:.1f}-point spread; '{}' carries {:.0f}% of revenue ({})."
                ).format(c, spread, lo, lo_share, fmt(g.loc[lo, "rev"])),
        action=("Break '{}' down by product, price and discount to find what holds its "
                "margin down.").format(lo),
        at_stake=float(g.loc[lo, "rev"]), kind="warning",
        value=max(0.0, (overall - float(g.loc[lo, "margin"]))) * float(g.loc[lo, "rev"]),
        value_basis=("profit gained if '{}' earned the {:.1f}% margin of the business as a "
                     "whole, on its {} of revenue").format(lo, overall * 100, fmt(g.loc[lo, "rev"])),
        evidence="Tested: margins differ across '{}' ({}, adjusted for {} groupings "
                 "tested)".format(c, _p_text(q), len(tested)))


def priority(msg: Message, total_revenue: float) -> str:
    """High / Medium / Low by the share of revenue the finding concerns:
    of the earlier period's revenue for a change between periods (a 7.8%
    fall was "Low" as a share of four years of revenue), else of all the
    records' revenue."""
    share = msg.at_stake / max(msg.base or total_revenue, 1e-9)
    return "High" if share >= 0.20 else "Medium" if share >= 0.05 else "Low"
