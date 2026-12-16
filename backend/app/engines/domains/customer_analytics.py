"""
domains/customer_analytics.py — the customer-level analyses a client
expects to see in an e-commerce or transactional review, and previously
did not get: cohort retention, RFM segmentation, and revenue
concentration.

These are deliberately separate from ecommerce.py, which works at the
product and rating level. Everything here needs a customer identifier,
and several analyses need an order date as well; each returns silently
when its inputs are absent rather than substituting a weaker proxy.

Nothing here reports a figure it cannot support. Retention needs enough
customers per cohort to be a rate rather than an anecdote; concentration
needs enough customers for a share to mean anything. The thresholds are
stated at each site.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

from app.engines.domains.base import build_insight
from app.services.dtypes import is_text_dtype
from app.services.wording import count

logger = logging.getLogger(__name__)

from app.services.stat_guards import p_eq  # noqa: E402

# Below this a "rate" is an anecdote about a handful of people.
MIN_COHORT_CUSTOMERS = 25
MIN_CUSTOMERS = 50

_CUSTOMER_KW = ("customer_id", "customerid", "customer_key", "customer",
                "buyer_id", "user_id", "client_id", "account_id", "member_id")
_DATE_KW = ("order_date", "date", "created", "purchase", "timestamp",
            "invoice_date", "transaction_date")
_VALUE_KW = ("revenue", "amount", "sales", "total", "price", "value",
             "spend", "net_sales")


def _norm(col: str) -> str:
    return str(col).lower().replace(" ", "_").replace("-", "_")


def find_customer_col(df: pd.DataFrame) -> Optional[str]:
    """The column identifying who bought, if there is one.

    Matching is by name only. One row per value is not disqualifying — an
    already-aggregated customer table looks exactly like that, and
    concentration analysis is perfectly valid on it. What that grain does
    invalidate is retention, which is guarded at its own call site.
    """
    for c in df.columns:
        if not any(k in _norm(c) for k in _CUSTOMER_KW):
            continue
        if len(df[c].dropna()) < MIN_CUSTOMERS:
            continue
        return c
    return None


def find_date_col(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if not any(k in _norm(c) for k in _DATE_KW):
            continue
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
        if is_text_dtype(df[c]):
            try:
                parsed = pd.to_datetime(df[c], errors="coerce", format="mixed")
            except (ValueError, TypeError):
                continue
            if parsed.notna().mean() > 0.9:
                return c
    return None


def find_value_col(df: pd.DataFrame) -> Optional[str]:
    """What a customer spent per row. A unit price is not that: summed per
    customer it gave "revenue" of 3.0M on a book that sold 19.3M. With a
    quantity and a unit price and no amount, the upload adds a Revenue
    column (engines/transactions.py), which this finds."""
    from app.engines.transactions import revenue_column
    found = revenue_column(df)
    if found is not None:
        return found
    for c in df.columns:
        if "price" in _norm(c):
            continue
        if (any(k in _norm(c) for k in _VALUE_KW)
                and pd.api.types.is_numeric_dtype(df[c])
                and not any(x in _norm(c) for x in ("_id", "count", "qty", "quantity"))):
            return c
    return None


def _as_datetime(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s, errors="coerce", format="mixed")


# ══════════════════════════════════════════════════════════
#  COHORT RETENTION
# ══════════════════════════════════════════════════════════

def _reorder_window(work: pd.DataFrame, cust: str) -> tuple:
    """How many months out to measure retention, and the typical gap.

    Month 1 is the conventional window and the right one for a business
    people buy from monthly. On a quarterly reorder cycle it is not: every
    cohort scores 0% at month 1, and the report prints "retention averages
    0.0%, ranging 0.0% to 0.0%" for a book where every customer came back.
    That reads as a broken report, and it is the wrong measure rather than
    a wrong number.

    The window is the median gap between a customer's consecutive order
    months, capped at 6 — beyond that the cohorts in a normal extract are
    too young to have reached it.
    """
    months = (work.groupby(cust)["_month"]
              .apply(lambda s: sorted(set(s))))
    gaps = []
    for seq in months:
        if len(seq) < 2:
            continue
        gaps.extend((b - a).n for a, b in zip(seq, seq[1:]))
    if not gaps:
        return 1, 1
    typical = int(np.median(gaps))
    return max(1, min(typical, 6)), max(1, typical)

def _last_full_month(dates: pd.Series):
    """The last calendar month the dates cover in full: the final month
    counts when the data reaches within three days of its end (the same
    allowance the scorecard and the trend charts use)."""
    last = dates.max()
    month = last.to_period("M")
    if (month.end_time.normalize() - last.normalize()).days <= 3:
        return month
    return month - 1



def _cohort_trend_p(hits, sizes):
    """Two-sided p-value of the Cochran-Armitage test for a linear trend in
    the share of each cohort that returned, cohorts scored 0, 1, 2... in
    order. None when it cannot be computed (no variation at all)."""
    from scipy.stats import norm
    n = np.asarray(sizes, float)
    x = np.asarray(hits, float)
    t = np.arange(len(n), dtype=float)
    total = n.sum()
    if total <= 0 or len(n) < 3:
        return None
    p = x.sum() / total
    stat = float((t * (x - n * p)).sum())
    var = p * (1 - p) * float((n * t ** 2).sum() - (n * t).sum() ** 2 / total)
    if var <= 0:
        return None
    return float(2 * norm.sf(abs(stat) / np.sqrt(var)))


def _two_proportion_p(x1, n1, x2, n2):
    """Two-sided p-value that two pooled return shares differ."""
    from scipy.stats import norm
    if n1 <= 0 or n2 <= 0:
        return None
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se <= 0:
        return None
    return float(2 * norm.sf(abs(x1 / n1 - x2 / n2) / se))

def cohort_retention(df: pd.DataFrame, insights: List, findings: List,
                     risks: List, opps: List) -> None:
    """Do customers acquired in one month come back in later months?

    A blended repeat-purchase rate answers "do customers ever return"; it
    cannot say whether returns are improving or decaying, because a good
    old cohort and a bad new one average to something unremarkable.
    Grouping by acquisition month separates the two.

    Month 1 retention — the share of a cohort that ordered again in the
    month after acquisition — is the figure reported, because it is the
    one comparable across cohorts of different ages.
    """
    cust = find_customer_col(df)
    date = find_date_col(df)
    if not (cust and date):
        return
    try:
        work = df[[cust, date]].copy()
        work[date] = _as_datetime(work[date])
        work = work.dropna()
        n_customers = work[cust].nunique()
        if n_customers < MIN_CUSTOMERS:
            return
        # One row per customer means this is an aggregated customer table,
        # not an order log. Every cohort would return 0% — an artefact of
        # the grain, printed as though the customers had all churned.
        if len(work) < n_customers * 1.1:
            return

        work["_month"] = work[date].dt.to_period("M")
        first = work.groupby(cust)["_month"].min().rename("_cohort")
        work = work.join(first, on=cust)
        work["_age"] = ((work["_month"] - work["_cohort"])
                        .apply(lambda p: p.n if p is not pd.NaT else np.nan))

        cohort_size = work.groupby("_cohort")[cust].nunique()
        # Month 1 is the right window only for a business people buy from
        # monthly. On a quarterly reorder cycle every cohort returns 0% at
        # month 1, and "retention averages 0.0%, ranging 0.0% to 0.0%"
        # reads as a broken report rather than as the wrong measure.
        window, typical_gap = _reorder_window(work, cust)

        # Only cohorts that are what the rate says they are:
        #  * not the first month of the data: everyone already buying when
        #    the extract starts lands in it, so it is the existing customer
        #    base, not new customers, and its "retention" is the loyal
        #    base's. Comparing it with later cohorts reported a decline
        #    that was an artefact of where the extract began.
        #  * only cohorts whose return month the data covers in full. A
        #    return month cut off part-way (an extract ending on the 9th)
        #    counts a third of the returns and reads as a collapse.
        #  * cohorts large enough to give a rate.
        last_full = _last_full_month(work[date])
        first_month = work["_month"].min()
        usable = cohort_size[(cohort_size >= MIN_COHORT_CUSTOMERS)
                             & (cohort_size.index > first_month)
                             & (cohort_size.index + window <= last_full)]
        if len(usable) < 2:
            return
        cadence_note = (
            "" if window == 1 else
            " Measured at month {} rather than month 1 because customers here "
            "typically reorder about every {} months; a one-month window would "
            "report near-zero retention for a business that retains "
            "well.".format(window, typical_gap))

        m1, returned_n = {}, {}
        for cohort, size in usable.items():
            returned = work[(work["_cohort"] == cohort)
                            & (work["_age"] == window)][cust].nunique()
            m1[cohort] = returned / size * 100
            returned_n[cohort] = returned

        if len(m1) < 2:
            return
        rates = pd.Series(m1).sort_index()
        label = "Month-{}".format(window)
        overall = float(rates.mean())
        newest, oldest = float(rates.iloc[-1]), float(rates.iloc[0])
        drift = newest - oldest
        # First cohort against last compares different seasons: a cohort
        # won in October returns into the Christmas peak, one won in January
        # into the quietest month, and the gap between them was reported as
        # retention "improving 11.7 points". With more than a year of
        # cohorts, compare each with the same month a year earlier.
        yoy = None
        sizes = usable.reindex(rates.index).astype(float).values
        hits = pd.Series(returned_n).reindex(rates.index).astype(float).values
        trend_p = _cohort_trend_p(hits, sizes)
        if len(rates) >= 13:
            pairs = [(k, k - 12) for k in rates.index if (k - 12) in rates.index]
            if len(pairs) >= 3:
                recent = [k for k, _ in pairs]
                year_ago = [j for _, j in pairs]
                newest = float(rates[recent].mean())
                oldest = float(rates[year_ago].mean())
                drift = newest - oldest
                yoy = (year_ago[0], year_ago[-1], recent[0], recent[-1])
                trend_p = _two_proportion_p(
                    float(pd.Series(returned_n)[recent].sum()), float(usable[recent].sum()),
                    float(pd.Series(returned_n)[year_ago].sum()), float(usable[year_ago].sum()))

        findings.append(
            "{} retention averages {:.1f}% across {} monthly cohorts "
            "({:,} customers), ranging {:.1f}% to {:.1f}%.{}".format(
                label, overall, len(rates), int(usable.sum()),
                float(rates.min()), float(rates.max()), cadence_note))

        # A cohort trend is worth reporting when it is large enough to matter
        # and unlikely to be noise. The size test alone compared two cohorts
        # and ignored the rest: seven cohorts at 22-32% and a small last one
        # at 10% (3 of 30 customers) were reported as a HIGH-severity
        # decline. The trend must now also hold across every cohort,
        # weighted by its size (Cochran-Armitage), or across the paired
        # year-ago cohorts, at p < 0.05.
        if (abs(drift) >= 5 and len(rates) >= 3 and trend_p is not None
                and trend_p < 0.05):
            direction = "declined" if drift < 0 else "improved"
            sev = ("high" if drift <= -10 else "warning" if drift < 0 else "positive")
            detail = "; ".join(
                "{}: {:.1f}%".format(str(k), v) for k, v in rates.items())
            if yoy:
                basis = ("averaged over the cohorts of {} to {} against the same "
                         "months a year earlier ({} to {})").format(
                             yoy[2], yoy[3], yoy[0], yoy[1])
                first_label, last_label = "{}–{}".format(yoy[0], yoy[1]), \
                    "{}–{}".format(yoy[2], yoy[3])
            else:
                basis = "first cohort against the last"
                first_label, last_label = str(rates.index[0]), str(rates.index[-1])
            detail = detail + "; compared " + basis + (
                "; trend across cohorts weighted by size, p{}".format(p_eq(trend_p)))
            if drift < 0:
                risks.append(
                    "{} retention has {} {:.1f} points across the cohorts in "
                    "this data, from {:.1f}% ({}) to {:.1f}% ({}). Later cohorts "
                    "are returning less often than earlier ones.".format(
                        label, direction, abs(drift), oldest, first_label,
                        newest, last_label))
            else:
                opps.append(
                    "{} retention has {} {:.1f} points across cohorts, from "
                    "{:.1f}% to {:.1f}% — whatever changed for the later cohorts "
                    "is worth identifying and holding.".format(
                        label, direction, abs(drift), oldest, newest))

            insights.append(build_insight(
                title="{} retention {} from {:.1f}% to {:.1f}%".format(
                    label, direction, oldest, newest),
                problem="Customers acquired in {} returned within {} "
                        "{:.1f}% of the time; for {} it was {:.1f}%.".format(
                            first_label, count(window, "month"), oldest, last_label,
                            newest),
                cause="A cohort trend of this size normally follows a change in "
                      "acquisition mix, onboarding, or the offer itself. Which one "
                      "applies is not established by this data — it needs the "
                      "channel or campaign behind each cohort.",
                evidence="{} retention by cohort — {} (cohorts of "
                         "{}+ customers; the first month of the data, which "
                         "holds customers acquired before it, and cohorts "
                         "whose return month the data does not fully cover "
                         "are left out)".format(
                             label, detail, MIN_COHORT_CUSTOMERS),
                action="1. Split the weakest and strongest cohorts by acquisition "
                       "channel  2. Compare first-order contents between them  "
                       "3. Set the stronger cohort's rate as the retention target",
                impact="{} retention compounds: a {:.1f} point difference "
                       "persists through every later month of a cohort's life.".format(
                           label, abs(drift)),
                severity=sev, category="ecommerce_retention",
            ))
    except Exception:
        logger.warning("cohort retention failed", exc_info=True)


# ══════════════════════════════════════════════════════════
#  RFM SEGMENTATION
# ══════════════════════════════════════════════════════════

def rfm_segments(df: pd.DataFrame, insights: List, findings: List,
                 risks: List, opps: List) -> None:
    """Score customers on recency, frequency and monetary value.

    Scoring is by quintile within this dataset, so the segments are
    relative to the client's own book rather than to an outside standard
    that may not apply to their category. The segment that matters
    commercially is the one that used to buy and has stopped — it is
    both the largest recoverable value and invisible in any average.
    """
    from app.engines.chart_exporter import fmt, fmt_scaled
    cust = find_customer_col(df)
    date = find_date_col(df)
    value = find_value_col(df)
    if not (cust and date and value):
        return
    try:
        from app.engines.transactions import cancellation_mask, order_column
        order = order_column(df, exclude=(cust,))
        cols = [cust, date, value] + ([order] if order else [])
        work = df[cols].copy()
        work[date] = _as_datetime(work[date])
        work = work.dropna(subset=[cust, date, value])
        if work[cust].nunique() < MIN_CUSTOMERS:
            return
        cancelled = cancellation_mask(work)
        if cancelled is None:
            cancelled = pd.Series(False, index=work.index)
        placed = work[~cancelled]

        asof = work[date].max()
        span_years = (work[date].max() - work[date].min()).days / 365.25
        # Monetary is net of returns; frequency is orders placed — distinct
        # order numbers when the file has them (an order of twelve products
        # is one purchase, not twelve), never cancellations.
        agg = pd.DataFrame({
            "recency": placed.groupby(cust)[date].max().rsub(asof).dt.days,
            "frequency": (placed.groupby(cust)[order].nunique() if order
                          else placed.groupby(cust).size()),
            "monetary": work.groupby(cust)[value].sum(),
        }).dropna()
        agg = agg[agg["monetary"] > 0]
        if len(agg) < MIN_CUSTOMERS:
            return

        # Quintiles need enough distinct values to cut; frequency in
        # particular is often 1 for most of the book.
        def _score(series, ascending=True):
            try:
                ranked = series.rank(method="first", ascending=ascending)
                return pd.qcut(ranked, 5, labels=[1, 2, 3, 4, 5]).astype(int)
            except ValueError:
                return pd.Series(3, index=series.index)

        agg["r"] = _score(agg["recency"], ascending=False)   # recent = high
        agg["f"] = _score(agg["frequency"])
        agg["m"] = _score(agg["monetary"])

        champions = agg[(agg["r"] >= 4) & (agg["f"] >= 4) & (agg["m"] >= 4)]
        at_risk = agg[(agg["r"] <= 2) & (agg["f"] >= 4)]
        # High-value but lapsed — the recoverable money.
        lapsed_value = float(at_risk["monetary"].sum())
        total_value = float(agg["monetary"].sum())

        champ_share = (float(champions["monetary"].sum()) / total_value * 100
                       if total_value else 0)
        # What to do about the champions belongs with the figure: it was
        # also listed as an "opportunity" carrying the same numbers, so the
        # summary said it twice.
        findings.append(
            ("RFM segmentation of {:,} customers: {:,} champions (recent, frequent, "
             "high value; {:.0f}% of the base) contribute {:.0f}% of revenue and are the "
             "group to protect first in any pricing or service change; {:,} previously "
             "frequent customers have not returned recently.").format(
                len(agg), len(champions), len(champions) / len(agg) * 100, champ_share,
                len(at_risk))
            if len(champions) >= 10 else
            "RFM segmentation of {:,} customers: {:,} champions (recent, frequent, "
            "high value) contributing {:.0f}% of revenue; {:,} previously frequent "
            "customers have not returned recently.".format(
                len(agg), len(champions), champ_share, len(at_risk)))

        if len(at_risk) >= 10 and total_value > 0:
            share = lapsed_value / total_value * 100
            median_gap = float(at_risk["recency"].median())
            insights.append(build_insight(
                title="{:,} lapsed repeat customers hold {:.0f}% of revenue history".format(
                    len(at_risk), share),
                problem="{:,} customers who placed {:.0f}+ orders have not ordered for "
                        "a median of {:.0f} days.".format(
                            len(at_risk), float(at_risk["frequency"].median()), median_gap),
                cause="Lapse after repeat purchasing is usually a service, stock or "
                      "competitive event rather than a pricing one, but this data "
                      "records orders only — the reason is not in it.",
                evidence="Recency/frequency/monetary quintiles over {:,} customers; "
                         "at-risk = recency quintile 1-2 with frequency quintile 4-5. "
                         "Their historical revenue: {} of {} "
                         "({:.1f}%).".format(len(agg), fmt(lapsed_value), fmt(total_value),
                                             share),
                action="1. Export the at-risk list and check for open service issues  "
                       "2. Contact the top decile by historical value first  "
                       "3. Measure reactivation against a held-back control group",
                # On the scale of the figures above it ("0.92M" beside
                # "7.3M"), not "about 920,069".
                impact=(("Recovering a quarter of this group would return about "
                         "{} a year at their historical rate.").format(
                             fmt_scaled(lapsed_value * 0.25 / span_years, lapsed_value))
                        if span_years >= 1 else
                        ("Recovering a quarter of this group would return about "
                         "{}, their historical spend over the period "
                         "covered.").format(fmt_scaled(lapsed_value * 0.25, lapsed_value))),
                # The report's one rule for priority: High at 20% of revenue
                # or more. "share > 15" printed HIGH on the finding and
                # Medium beside the same 15% in the recommendations.
                severity="high" if share >= 20 else "warning",
                category="ecommerce_rfm", revenue_share=share / 100,
            ))
    except Exception:
        logger.warning("RFM segmentation failed", exc_info=True)


# ══════════════════════════════════════════════════════════
#  REVENUE CONCENTRATION
# ══════════════════════════════════════════════════════════

def revenue_concentration(df: pd.DataFrame, insights: List, findings: List,
                          risks: List, opps: List) -> None:
    """How much of the revenue rests on how few customers.

    Reported with a Gini coefficient alongside the top-decile share,
    because the two answer different questions: the share says how
    exposed the business is to a handful of accounts, the Gini says
    whether that is the shape of the whole book or one outlier.
    """
    cust = find_customer_col(df)
    value = find_value_col(df)
    if not (cust and value):
        return
    try:
        per = df.groupby(cust)[value].sum().sort_values(ascending=False)
        per = per[per > 0]
        n = len(per)
        if n < MIN_CUSTOMERS:
            return

        total = float(per.sum())
        top_n = max(1, int(round(n * 0.10)))
        top_share = float(per.iloc[:top_n].sum()) / total * 100

        # Gini over customer revenue: 0 = every customer spends the same,
        # 1 = one customer is the whole book.
        vals = np.sort(per.to_numpy(dtype=float))
        idx = np.arange(1, n + 1)
        gini = float((2 * (idx * vals).sum()) / (n * vals.sum()) - (n + 1) / n)

        unnamed = float(pd.to_numeric(df.loc[df[cust].isna(), value],
                                      errors="coerce").sum())
        whole = float(pd.to_numeric(df[value], errors="coerce").sum())
        caveat = ("" if whole <= 0 or unnamed / whole < 0.05 else
                  " Shares are of the revenue on lines with a customer "
                  "identifier; the {:.0f}% of revenue on lines without one "
                  "cannot be attributed.".format(unnamed / whole * 100))
        # A book that is not concentrated is a fact about this finding, not
        # an opportunity: listed as one, it repeated these figures.
        spread = ("" if top_share >= 50 else
                  " No single account dominates, but spend per customer is uneven: "
                  "most customers are small, so growth depends on the middle of the "
                  "book rather than the top." if gini >= 0.45 else
                  " No single account dominates.")
        findings.append(
            "Revenue concentration: the top 10% of customers ({:,} of {:,}) "
            "account for {:.0f}% of revenue (Gini {:.2f}).{}{}".format(
                top_n, n, top_share, gini, spread, caveat))

        if top_share >= 50:
            largest = float(per.iloc[0]) / total * 100
            risks.append(
                "{:.0f}% of revenue comes from {:,} customers, and the single "
                "largest is {:.1f}% on its own. Losing the top decile would remove "
                "{:.0f}% of revenue.".format(top_share, top_n, largest, top_share))
            insights.append(build_insight(
                title="Top 10% of customers hold {:.0f}% of revenue".format(top_share),
                problem="{:,} of {:,} customers account for {:.0f}% of revenue; the "
                        "largest single customer is {:.1f}%.".format(
                            top_n, n, top_share, largest),
                cause="Concentration at this level is normal in some categories and "
                      "a dependency in others. Which this is depends on contract "
                      "length and switching cost, neither of which is in this data.",
                evidence="Customer revenue Gini {:.2f} over {:,} customers; top "
                         "decile {:,.0f} of {:,.0f} total.".format(
                             gini, n, float(per.iloc[:top_n].sum()), total),
                action="1. Confirm contract cover on the top decile  2. Track the "
                       "share monthly rather than annually  3. Set a concentration "
                       "ceiling for the sales plan",
                impact="A single top-decile loss would remove roughly {:.1f}% of "
                       "revenue at current mix.".format(top_share / max(top_n, 1)),
                severity="high" if top_share >= 70 else "warning",
                category="ecommerce_concentration",
            ))
    except Exception:
        logger.warning("revenue concentration failed", exc_info=True)


def run_customer_analytics(df: pd.DataFrame, insights: List, findings: List,
                           risks: List, opps: List) -> None:
    """All three, in the order a reader would want them."""
    cohort_retention(df, insights, findings, risks, opps)
    rfm_segments(df, insights, findings, risks, opps)
    revenue_concentration(df, insights, findings, risks, opps)


# ══════════════════════════════════════════════════════════
#  CUSTOMER CHURN
# ══════════════════════════════════════════════════════════

_CHURN_WORDS = {"churn", "churned", "exited", "cancelled", "canceled", "lapsed",
                "attrited", "left", "lost", "unsubscribed"}
_YES = {"yes", "1", "1.0", "true", "y", "churned", "exited", "left", "cancelled",
        "canceled", "lost"}


def find_churn_col(df: pd.DataFrame) -> Optional[str]:
    """A yes/no column saying whether a customer left: 'Churn', 'churned',
    'Exited', 'is_cancelled'. Only two values, and one of them reads as yes."""
    from app.engines.data_loader import _name_words
    for col in df.columns:
        if not (_name_words(col) & _CHURN_WORDS):
            continue
        vals = df[col].dropna().astype(str).str.strip().str.lower()
        if vals.nunique() == 2 and vals.isin(_YES).any() and not vals.isin(_YES).all():
            return col
    return None


def customer_churn(df: pd.DataFrame, insights: List, findings: List,
                   risks: List, opps: List) -> None:
    """How many customers left and what separates them from those who
    stayed. The driver tests are the attrition engine's (each factor tested,
    corrected for the number tested); the words are about customers. A
    customer file used to be read as a workforce one: "1,020 of 3,000
    employees left", against an HR planning band."""
    col = find_churn_col(df)
    if col is None:
        return
    try:
        from app.engines.domains.hr import _run_attrition
        work = df.copy()
        work[col] = work[col].astype(str).str.strip().str.lower().isin(_YES).map(
            {True: "yes", False: "no"})
        work = work.rename(columns={col: "churned"}) if col != "churned" else work
        if "churned" in df.columns and col != "churned":
            return
        a = _run_attrition(work)
        if a is None or a.n_total < 30:
            return
        who = "customers"
        findings.insert(0, "Churn is {:.1f}%: {:,} of {:,} {} left.".format(
            a.rate, a.n_left, a.n_total, who))
        lead = a.top_drivers[0] if a.top_drivers else None
        if lead is None:
            findings.insert(1, "No factor in this data separates the customers who left "
                               "from those who stayed beyond chance.")
            return
        q = lead.get("q_value", lead.get("p_value", 1.0))
        qtxt = "q<0.001" if q < 0.001 else "q={:.3f}".format(q)
        if lead["type"] == "categorical":
            line = ("Churn is highest for '{}' = '{}': {:.0f}%, against {:.0f}% for '{}' "
                    "({}, corrected for the number of factors tested).").format(
                        lead["factor"], lead["worst_cat"], lead["worst_rate"],
                        lead["best_rate"], lead["best_cat"], qtxt)
        else:
            line = ("Customers who left had a {} '{}' ({:.2f} on average, against {:.2f} "
                    "for those who stayed; {}, corrected for the number of factors "
                    "tested).").format(lead["direction"], lead["factor"], lead["left_mean"],
                                       lead["stay_mean"], qtxt)
        findings.insert(1, line)
        evidence = "; ".join(
            ("'{}': {}".format(d["factor"], d["detail"])) for d in a.top_drivers[:4])
        value_col = find_value_col(df)
        impact = "{:,} customers left in this data.".format(a.n_left)
        if value_col and value_col in work.columns:
            lost = pd.to_numeric(work.loc[work["churned"] == "yes", value_col],
                                 errors="coerce").sum()
            total = pd.to_numeric(work[value_col], errors="coerce").sum()
            if total > 0 and lost > 0:
                impact = ("The customers who left account for {:.0f}% of '{}' in this "
                          "data.".format(lost / total * 100, value_col))
        insights.append(build_insight(
            title="Churn {:.1f}%: '{}' separates who leaves".format(a.rate, lead["factor"]),
            problem="{:,} of {:,} customers left ({:.1f}%).".format(a.n_left, a.n_total, a.rate),
            cause="These factors differ between customers who left and those who stayed. "
                  "That is an association: it shows where to look, not what caused it.",
            evidence=evidence,
            action="1. Look at the customers in the highest-churn group first  "
                   "2. Ask a sample of recent leavers why they left  "
                   "3. Test one change on that group against a held-back control",
            impact=impact,
            severity="high" if a.rate >= 20 else "warning", category="customer_churn"))
        # The group to act on: the strongest categorical driver, which the
        # summary's lead line may not be.
        group = next((d for d in a.top_drivers if d["type"] == "categorical"), None)
        if group is not None:
            gq = group.get("q_value", group.get("p_value", 1.0))
            risks.insert(0, "Customers with '{}' = '{}' churn at {:.0f}%, against {:.0f}% "
                            "for '{}' ({}).".format(
                                group["factor"], group["worst_cat"], group["worst_rate"],
                                group["best_rate"], group["best_cat"],
                                "q<0.001" if gq < 0.001 else "q={:.3f}".format(gq)))
    except Exception:
        logger.warning("customer churn analysis failed", exc_info=True)
