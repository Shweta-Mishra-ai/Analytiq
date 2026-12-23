"""
engines/pdf/domain_sections.py — sections that only apply to some domains.

Today: the appendix and the prepared-by line. Domain deep pages (finance
P&L, and the per-domain equivalents) belong here as they land.
"""
import logging
import re
from datetime import datetime

import numpy as np
import pandas as pd

from reportlab.lib.units import mm

logger = logging.getLogger(__name__)

from app.engines import periods
from app.engines.data_cleaner import filled_in
from app.engines.imprint import named, prepared_for
from app.engines.present import (count, join_and, label as _PL, plural,
                                 signed, truncate as _fit, value as _PV)

# Shared with the contents, which locates a section by matching
# this exact string. When the two drifted apart the appendix
# simply lost its page number.
APPENDIX_TITLE = "Appendix — Methodology, Sources & Glossary"

from app.engines.pdf.layout import said
from app.engines.pdf.primitives import (
    Paragraph, _sec, _gtable, _note, _panel, _clean, Gap, is_id_col,
)
from app.engines.report_blueprints import blueprint_for


# ══════════════════════════════════════════════════════════
#  APPENDIX
# ══════════════════════════════════════════════════════════

def _prepared_by_line(config: dict) -> str:
    """Who prepared the report, for the basis of preparation.

    A review deliverable is signed by the person or firm accountable for
    it. What produced the document is not the reader's concern and is
    named nowhere — the analyst's or consultancy's name is what belongs
    here, and it is the client's or freelancer's to set.
    """
    who = named(config, "prepared_by")
    if not who:
        return ""
    return " Prepared by {}, who is responsible for the analysis and the " \
           "conclusions drawn from it.".format(_clean(who))


def _appendix(story, s, T, config, CW, domain: str = "general",
              used_terms=None, cleaning_summary=None, df=None,
              source_table="source_table"):
    _sec(story, s, T, APPENDIX_TITLE)

    # This section is what a reviewing analyst reads to decide whether to
    # trust the rest. It states the tests actually applied and why each was
    # chosen — it does not describe the tooling that rendered the document,
    # which tells the reader nothing about validity.
    filled, where = filled_in(cleaning_summary)
    story.append(Paragraph("A. Analytical Method", s["h3"]))
    story.append(Paragraph(
        "Every figure in this report is computed directly from the supplied "
        "dataset. " + (
            "{:,} missing {} filled first, in {}, as the section on data "
            "preparation sets out; nothing else was estimated, or carried "
            "over from other engagements.".format(
                filled, plural(filled, "value was", "values were"),
                join_and([_PL(c) for c in where], limit=4))
            if filled else
            "No values are estimated, or carried over from other "
            "engagements."),
        s["body"]))
    story.append(Paragraph(
        "<b>Distributional testing.</b> Normality is assessed with Shapiro-Wilk "
        "(n≤5,000) and D'Agostino-Pearson, rather than assumed. The outcome "
        "determines which downstream test is used, so a non-normal column is "
        "never summarised with a statistic that presumes normality.",
        s["body"]))
    story.append(Paragraph(
        "<b>Association.</b> Pearson's r is used where both variables are "
        "approximately normal; Spearman's rank correlation otherwise. "
        "Correlations are reported with their p-value and sample size. "
        "Pairs that are mechanically related (a rate against its own "
        "numerator, a duplicated column) are excluded rather than presented "
        "as findings.",
        s["body"]))
    story.append(Paragraph(
        "<b>Group differences.</b> Two-group comparisons use Welch's t-test "
        "where the normality condition holds and Mann-Whitney U where it does "
        "not; comparisons across three or more groups use one-way ANOVA or "
        "Kruskal-Wallis on the same basis. Categorical association uses "
        "Chi-square with an expected-frequency check.",
        s["body"]))
    story.append(Paragraph(
        "<b>Outliers.</b> Flagged by the 1.5×IQR rule and cross-checked with "
        "the modified Z-score (Iglewicz &amp; Hoaglin), which is robust to "
        "skew. Outliers are reported, never silently removed — an extreme "
        "value is frequently the finding rather than an error.",
        s["body"]))
    story.append(Paragraph(
        "<b>Missing and duplicate records.</b> Completeness is measured per "
        "column and reported before any analysis. Records are not dropped "
        "to improve a result; where a test required complete cases, the "
        "excluded count is stated alongside it.",
        s["body"]))
    story.append(Paragraph(
        "<b>Judgement applied.</b> Where more than one treatment was "
        "defensible, the more conservative was taken: findings that did not "
        "survive correction for multiple testing were dropped rather than "
        "reported with a caveat, effect sizes below the level that would "
        "change a decision were left out, and no figure was carried into a "
        "conclusion that the underlying column could not support. Candidate "
        "findings withheld on that basis are counted in the findings "
        "section rather than removed silently.",
        s["body"]))
    story.append(Paragraph(
        "<b>Limitations.</b> Findings describe association within this "
        "dataset and the period it covers. They do not establish causation, "
        "and do not extrapolate beyond the observed range of each variable. "
        "Segment-level results with small denominators are marked as "
        "directional. Where a question could not be answered from the data "
        "supplied, this report says so rather than answering it from "
        "general expectation.",
        s["body"]))

    # With the method and not at the very end, where it was often all there
    # was on the last page.
    story.append(Gap(3*mm))
    story.append(_panel(Paragraph(
        "<b>Basis of preparation.</b> "
        "{}. All figures derive solely from the dataset "
        "supplied for this engagement and describe the period it covers. "
        "Statistical association is reported where present; it does not "
        "establish causation. Any external reference range cited is "
        "indicative and should be validated against the organisation's own "
        "sector and prior periods before it informs a decision. "
        "Recommendations assume the data is complete and accurate as "
        "supplied.{}".format(
            _clean(prepared_for(named(config, "client_name"),
                                datetime.now().strftime("%B %d, %Y"))),
            _prepared_by_line(config)),
        s["sm"]), T["bg_light"]))

    story.append(Paragraph("B. Quality Score Formula", s["h3"]))
    _gtable(story, T,
            ["Component", "Weight", "Description"],
            [["Completeness",  "60%", "% of non-missing cells"],
             ["Deduplication", "30%", "% of unique rows"],
             ["Column Health", "10%", "Avg per-column quality score"]],
            [CW*0.25, CW*0.15, CW*0.60])

    # Reference ranges are listed per detected domain. This list was
    # previously hardcoded to HR sources, so a finance or e-commerce report
    # cited SHRM attrition benchmarks and Gallup engagement data — an
    # immediate credibility failure for any reader who checks.
    # Sources come from the domain blueprint so a finance report cites
    # finance conventions and an HR report cites HR bodies — the previous
    # single list put SHRM and Gallup in the footer of every report
    # regardless of what it was about.
    _bp = blueprint_for(domain)
    from app.engines.pdf.narrative_sections import _has_reference_ranges
    _sources = list(_bp.references) or ([
        "Each published range is quoted with its source in Performance "
        "Against Published Ranges. Every other comparison is with this "
        "dataset's own distribution."]
        if _has_reference_ranges(domain, df) else [
        "No external benchmark set applies to this dataset's domain. All "
        "comparisons in this report are internal — each metric is measured "
        "against its own distribution within the supplied data."])
    story.append(Paragraph("C. Reference Ranges & Sources", s["h3"]))
    for src in _sources:
        story.append(Paragraph("\u2022&nbsp;&nbsp;" + src, s["bl"]))
    if _bp.reference_note:
        _note(
            story, s,
            _bp.reference_note)

    # D. The SQL lineage. It sat at pages five and six of the body, ahead
    # of every finding; a reader who wants it will look for it here, and
    # a reader who does not is no longer made to scroll past it.
    if cleaning_summary:
        from app.engines.pdf.lineage import _sql_lineage_block
        _sql_lineage_block(story, s, T, cleaning_summary, CW,
                           table=source_table)

    _glossary(story, s, T, CW, used_terms or _terms_in(story))


# ══════════════════════════════════════════════════════════
#  DOMAIN DEEP PAGES
#
#  A domain that can say something specific gets a page for it. Registered
#  on DomainSpec.deep_page so adding one for a new domain stays a
#  one-file change; domains without one simply do not get the section.
# ══════════════════════════════════════════════════════════


# How many rows of a period table a reader will actually use. Beyond
# this it stops being a summary: an unbounded one turned an eleven-page
# finance report into thirty-three, twenty-two of them a daily revenue
# extract with day-over-day changes of +1,886%.
PERIOD_ROWS = 14

# Above this many distinct periods, daily rows are rolled up.
PERIOD_ROLLUP_AT = 24


def _revenue_by_period(df, period_col, rev_col):
    """(revenue per period, the grain it was rolled up to or "").

    A date column holding two years of daily rows is not a set of
    reporting periods. Summed per day it produces hundreds of lines
    whose period-over-period change is noise — a business does not read
    "Tuesday was 1,886% up on Monday" as a finding.
    """
    series = df.groupby(period_col)[rev_col].sum()
    try:
        series = series.sort_index()
    except Exception:
        logger.debug("period index would not sort", exc_info=True)

    if len(series) <= PERIOD_ROLLUP_AT:
        return series, ""

    as_dates = pd.DatetimeIndex(periods.as_dates(series.index))
    if as_dates.isna().mean() > 0.2:
        # Not dates — a long list of labels. Nothing to roll up to, so
        # the caller's row cap is the only defence.
        return series, ""

    dated = pd.Series(series.values, index=as_dates).dropna()
    for rule, grain in (("MS", "calendar months"), ("QS", "quarters"),
                        ("YS", "years")):
        rolled = dated.resample(rule).sum()
        if len(rolled) <= PERIOD_ROLLUP_AT:
            fmt = {"MS": "%b %Y", "QS": "%b %Y", "YS": "%Y"}[rule]
            rolled.index = [d.strftime(fmt) for d in rolled.index]
            return rolled, grain
    rolled = dated.resample("YS").sum()
    rolled.index = [d.strftime("%Y") for d in rolled.index]
    return rolled, "years"


def _still_open(dates, grain) -> bool:
    """Whether the file stops part-way through its last period."""
    known = {"calendar months": "month", "quarters": "quarter",
             "years": "year"}
    if grain not in known:
        return False
    return periods.open_ends(periods.as_dates(dates), known[grain])[1]


def _finance_page(story, s, T, df, config, CW, profile=None):
    """The finance pages: a P&L, budget against actual, cost by category
    and revenue by period, each only where the file supports it.

    Every line names the column it was read from. "Net Profit" printed the
    sum of `gross_profit`, because both names contain the word, and with
    no column named beside it nobody could have seen why.
    """
    # Words that make a money column something other than an amount to add
    # up: a margin is not summed, and a cost centre is a code.
    NOT_AN_AMOUNT = ("margin", "pct", "percent", "%", "rate", "ratio",
                     "growth", "per_", "center", "centre", "code", "_id")

    def _find(keywords, exclude=(), numeric=True):
        """A column matching one of these words.

        `numeric` is not optional decoration: every value column found
        here is summed a few lines later, and matching on the name alone
        picked `cost_center` — a text column of "CC-100", "CC-200" — for
        `cost`. Summing it raised ValueError, the whole Finance Analysis
        section was dropped from the report, and the reader got a finance
        report with no finance page in it.
        """
        for c in df.columns:
            name = str(c).lower()
            if not any(k in name for k in keywords):
                continue
            if any(e in name for e in exclude):
                continue
            if numeric and (not pd.api.types.is_numeric_dtype(df[c])
                            or any(w in name for w in NOT_AN_AMOUNT)
                            or is_id_col(c, df[c])):
                continue
            return c
        return None

    from app.engines.pdf.performance_page import deep_page_title
    _sec(story, s, T, deep_page_title("finance"),
         "What the submitted file supports of a P&amp;L, a budget "
         "comparison, a cost breakdown and a revenue trend")

    rev_col    = _find(["revenue", "income", "turnover", "sales_amount"],
                       exclude=["net_income", "gross_income",
                                "operating_income"])
    cost_col   = _find(["cost", "cogs"])
    gross_col  = _find(["gross_profit", "gross_income"])
    profit_col = _find(["net_profit", "net_income", "profit"],
                       exclude=["gross", "operating"])
    budget_col = _find(["budget", "plan", "target", "forecast"])
    actual_col = _find(["actual"], exclude=["target", "budget"])
    # These two are read as labels, not measured, so they are the
    # exception to the numeric rule above.
    period_col = _find(["month", "quarter", "period", "year", "date"],
                       numeric=False)
    cat_col    = _find(["category", "department", "cost_center", "account",
                        "segment"], numeric=False)
    opex_col   = _find(["opex", "operating_expense", "overhead"])
    expense_col = _find(["expense", "spend", "expenditure"])
    val_col    = cost_col or expense_col or opex_col

    printed = False
    for part in (
            lambda: _profit_and_loss(story, s, T, df, CW, rev_col, cost_col,
                                     gross_col, opex_col, profit_col),
            lambda: _against_budget(
                story, s, T, df, CW, budget_col,
                actual_col or _nearest(df, budget_col, (
                    rev_col, cost_col, expense_col, opex_col)),
                period_col, cat_col),
            lambda: _cost_by_category(story, s, T, df, CW, cat_col, val_col),
            lambda: _revenue_trend(story, s, T, df, CW, period_col, rev_col)):
        # One table that cannot be made takes nothing else with it, and
        # the reason is for the log: a client's report is no place for
        # the text of a Python error.
        so_far = len(story)
        try:
            printed = bool(part()) or printed
        except Exception:
            del story[so_far:]
            logger.warning("a finance table was left out", exc_info=True)

    if not printed:
        story.append(Paragraph(
            "This file has no revenue, cost or budget column that these "
            "tables could be made from. The findings and statistics "
            "sections cover what it does support.", s["body"]))
        return
    _note(
        story, s,
        "Every amount is added up from the column named beside it, and no "
        "outside benchmark is applied. Have them checked by whoever keeps "
        "the accounts before they go into board papers.")


def _nearest(df, budget_col, candidates):
    """What a budget with no "actual" beside it is a budget *for*.

    It was always taken to be revenue, so a cost budget was compared with
    sales and every department was "300% over". Plans are set near what
    happens, so the column whose total lies nearest is the counterpart;
    none within a factor of two is no counterpart at all.
    """
    if not budget_col:
        return None
    planned = float(df[budget_col].sum())
    best, least = None, np.log(2)
    for col in candidates:
        if not col or col == budget_col:
            continue
        total = float(df[col].sum())
        if planned > 0 and total > 0:
            gap = abs(np.log(total / planned))
            if gap < least:
                best, least = col, gap
    return best


def _profit_and_loss(story, s, T, df, CW, rev_col, cost_col, gross_col,
                     opex_col, profit_col) -> bool:
    revenue = float(df[rev_col].sum()) if rev_col else 0.0
    rows = []

    def line(name, amount, origin, taken_off=False):
        share = "{:.1f}%".format(abs(amount) / revenue * 100) \
            if revenue else "\u2014"
        if amount < 0 and revenue:
            share = "\u2212" + share
        shown = "{:,.0f}".format(abs(amount))
        if taken_off:
            shown, share = "({})".format(shown), "({})".format(share)
        elif amount < 0:
            shown = "\u2212" + shown
        rows.append([name, shown, share, origin])

    gross = None
    if rev_col:
        line("Total Revenue", revenue, _PL(rev_col))
    if cost_col:
        cost = float(df[cost_col].sum())
        line("Direct Cost", cost, _PL(cost_col), taken_off=True)
        if rev_col:
            gross = revenue - cost
            line("<b>Gross Profit</b>", gross, "Revenue less direct cost")
    if gross is None and gross_col:
        gross = float(df[gross_col].sum())
        line("<b>Gross Profit</b>", gross, _PL(gross_col))
    if opex_col and opex_col != cost_col:
        opex = float(df[opex_col].sum())
        line("Operating Expenses", opex, _PL(opex_col), taken_off=True)
        if gross is not None:
            line("<b>Operating Profit</b>", gross - opex,
                 "Gross profit less operating expenses")
    if profit_col:
        line("<b>{}</b>".format("Net Profit" if "net" in
                                str(profit_col).lower() else "Profit"),
             float(df[profit_col].sum()), _PL(profit_col))
    if not rows:
        return False

    story.append(Paragraph("P&amp;L Summary", s["h3"]))
    _gtable(story, T, ["Line item", "Amount", "% of revenue", "From"], rows,
            [CW * 0.30, CW * 0.20, CW * 0.17, CW * 0.33])
    if gross is not None and revenue:
        _note(
            story, s,
            "Gross margin is {:.1f}%. Whether that is healthy depends on "
            "the trade: compare it with your own earlier periods.".format(
                gross / revenue * 100))
    return True


def _against_budget(story, s, T, df, CW, budget_col, actual_col, period_col,
                    cat_col) -> bool:
    if not budget_col or not actual_col or budget_col == actual_col:
        return False
    group = period_col or cat_col
    if not group:
        return False
    if period_col:
        planned, grain = _revenue_by_period(df, period_col, budget_col)
        actual, _ = _revenue_by_period(df, period_col, actual_col)
        # Two hundred labels that are not dates are no reporting periods;
        # the departments are the comparison, if there are any.
        if len(planned) > PERIOD_ROLLUP_AT and not grain and cat_col:
            group = cat_col
    if group == cat_col:
        planned = df.groupby(cat_col, observed=True)[budget_col].sum()
        actual = df.groupby(cat_col, observed=True)[actual_col].sum()

    both = pd.DataFrame({"plan": planned, "real": actual}).dropna()
    both = both[both["plan"] != 0]
    if len(both) < 2:
        return False
    both["gap"] = both["real"] - both["plan"]
    both["pct"] = both["gap"] / both["plan"].abs() * 100
    shown = both.reindex(both["pct"].abs().sort_values(
        ascending=False).index).head(12)

    plan, real = _PL(budget_col), _PL(actual_col)
    story.append(Paragraph("{} against {}".format(real, plan), s["h3"]))
    _gtable(story, T, [_PL(group), plan, real, "Difference", "%"],
            [[_fit(_PV(name), 34), "{:,.0f}".format(r["plan"]),
              "{:,.0f}".format(r["real"]), signed(r["gap"], 0),
              signed(r["pct"], 1, "%")] for name, r in shown.iterrows()],
            [CW * 0.30, CW * 0.18, CW * 0.18, CW * 0.18, CW * 0.16])
    over, under = int((both["pct"] > 10).sum()), int((both["pct"] < -10).sum())
    _note(
        story, s,
        "{}{} of {} are more than 10% over and {} more than 10% under. The "
        "10% line is a convention for what to look at first, not a "
        "limit.".format(
            "Largest gaps first; {} further rows are not shown. ".format(
                len(both) - len(shown)) if len(both) > len(shown)
            else "Largest gaps first. ", over, len(both), under))
    return True


def _cost_by_category(story, s, T, df, CW, cat_col, val_col) -> bool:
    if not cat_col or not val_col:
        return False
    cost = df.groupby(cat_col, observed=True)[val_col].sum().sort_values(
        ascending=False)
    total = float(cost.sum())
    if len(cost) < 2 or total <= 0:
        return False
    top = cost.head(10)
    story.append(Paragraph("{} by {}".format(_PL(val_col), _PL(cat_col)),
                           s["h3"]))
    _gtable(story, T, [_PL(cat_col), _PL(val_col), "Share", "Cumulative"],
            [[_fit(_PV(name), 40), "{:,.0f}".format(amount),
              "{:.1f}%".format(amount / total * 100),
              "{:.1f}%".format(float(top.iloc[:i + 1].sum()) / total * 100)]
             for i, (name, amount) in enumerate(top.items())],
            [CW * 0.40, CW * 0.24, CW * 0.18, CW * 0.18])
    note = "{} carries {:.1f}% of the total".format(
        _fit(_PV(top.index[0]), 60), float(top.iloc[0]) / total * 100)
    if len(cost) > 3:
        note += "; the largest three carry {:.1f}%".format(
            float(top.iloc[:3].sum()) / total * 100)
    if len(cost) > len(top):
        note += ". {} smaller ones are not listed".format(len(cost) - len(top))
    _note(
        story, s,
        _clean(note) + ".")
    return True


def _revenue_trend(story, s, T, df, CW, period_col, rev_col) -> bool:
    if not period_col or not rev_col:
        return False
    series, grain = _revenue_by_period(df, period_col, rev_col)
    if len(series) < 2:
        return False
    part = _still_open(df[period_col], grain)
    changes = series.pct_change().replace([np.inf, -np.inf], np.nan) * 100
    shown = series.tail(PERIOD_ROWS)
    rows = []
    for i, (name, amount) in enumerate(shown.items()):
        at = len(series) - len(shown) + i
        change = changes.iloc[at]
        last = part and at == len(series) - 1
        rows.append([
            _fit(_PV(name), 30) + (" (part)" if last else ""),
            "{:,.0f}".format(amount),
            "\u2014" if last or pd.isna(change)
            else signed(change, 1, "%")])

    story.append(Paragraph("{} by Period".format(_PL(rev_col)), s["h3"]))
    _gtable(story, T, ["Period", _PL(rev_col), "Change on the one before"],
            rows, [CW * 0.38, CW * 0.32, CW * 0.30])
    notes = []
    if grain:
        notes.append("Rolled up to {} from {} distinct dates.".format(
            grain, count(df[period_col].nunique())))
    if len(series) > len(shown):
        notes.append("The latest {} of {} periods.".format(
            len(shown), len(series)))
    if part:
        notes.append("The file stops part-way through the last one, so it "
                     "is not compared with the one before.")
    if notes:
        _note(
            story, s,
            " ".join(notes))
    return True


# ══════════════════════════════════════════════════════════
#  GLOSSARY
# ══════════════════════════════════════════════════════════

# Terms this report uses that carry a precise meaning a general business
# reader is not obliged to already know. Defined in the language of what
# the number lets you do, not the language of the method that produced it.
GLOSSARY = (
    ("AUC",
     "How well the model orders records by risk, from 0.5 (no better than "
     "shuffling them) to 1.0 (perfect order). It says nothing about how "
     "many records the model flags — that is the threshold."),
    ("Base rate",
     "How often the outcome occurs across the whole dataset. Every claim "
     "about a segment is only meaningful against it: a 20% churn rate in "
     "one region is good news if the base rate is 30%."),
    ("Baseline",
     "The score achieved by the most obvious guess — always predicting the "
     "commonest answer, or always predicting the average. A model that "
     "cannot beat it has found nothing, whatever its accuracy."),
    ("Calibration",
     "Whether a predicted probability matches observed reality: of the "
     "records scored at 30%, do roughly 30% record the outcome. An "
     "uncalibrated score still ranks correctly but cannot be quoted as a "
     "likelihood."),
    ("Confidence interval",
     "The range in which the true value plausibly sits, given that this is "
     "a sample rather than the whole population. A difference smaller than "
     "the interval is not evidence of a change."),
    ("Cross-validation",
     "Testing the model on data it was not trained on, repeatedly, so the "
     "reported accuracy reflects how it will behave on new records rather "
     "than how well it memorised the old ones."),
    ("Effect size",
     "How large a difference is, independent of how certain we are that it "
     "exists. Significance says a difference is real; effect size says "
     "whether it is worth acting on."),
    ("Hit rate (precision)",
     "Of the records the model flags, the share that actually record the "
     "outcome. This is what determines whether an intervention is worth "
     "its cost."),
    ("Lift",
     "How much better targeting by the model is than choosing at random. "
     "A lift of 2.5x means the same effort reaches two and a half times as "
     "many cases."),
    ("Missing not at random",
     "Data that is absent for a reason connected to what is being "
     "measured — a satisfaction score missing precisely for the people who "
     "left. Filling these gaps with an average erases the pattern."),
    ("p-value",
     "The chance of seeing a difference this large if there were really no "
     "difference at all. Below 0.05 by convention, though on a large "
     "sample almost everything clears it."),
    ("Recall",
     "Of all the records that record the outcome, the share the model "
     "finds. Raising it means casting a wider net, which lowers the hit "
     "rate — the trade-off is a budget decision."),
    ("Target leakage",
     "A field that is only filled in once the outcome is already known. It "
     "makes a model look excellent in testing and useless in practice, "
     "because the field is empty when a real prediction is needed."),
    ("Threshold",
     "The score above which a record is treated as at risk. Moving it "
     "trades hit rate against coverage; 0.5 is a convention, not a "
     "recommendation."),
)


# The words that come with a model. A reader who meets one of them is
# reading about the model and will meet the others.
_OF_A_MODEL = {"AUC", "Base rate", "Baseline", "Calibration",
               "Cross-validation", "Hit rate (precision)", "Lift", "Recall",
               "Target leakage", "Threshold"}


def _terms_in(story) -> list:
    """The glossary's terms that this report uses."""
    text = said(story).lower()
    used = [term for term, _ in GLOSSARY if term not in _OF_A_MODEL
            and term.lower() in text]
    if re.search(r"\bauc\b", text):
        used += sorted(_OF_A_MODEL)
    return used


def _glossary(story, s, T, CW, used_terms=None):
    """Define the terms the report actually used.

    Restricted to terms that appear in this report — a glossary listing
    concepts the reader never encountered is padding, and padding is how a
    document loses the reader's trust in the parts that matter.
    """
    lowered = {t.lower() for t in (used_terms or ())}
    entries = [e for e in GLOSSARY if e[0].lower() in lowered]
    if not entries:
        return
    story.append(Paragraph("Glossary", s["h3"]))
    _gtable(story, T, ["Term", "What it means"],
            [[term, definition] for term, definition in entries],
            [CW * 0.24, CW * 0.76])


def _domain_deep_page(story, s, T, df, config, CW, domain, profile=None):
    """Render the domain's deep page, if it has one.

    Looked up through the registry rather than an if/elif on domain name,
    so a new domain's page is wired by registering it.
    """
    try:
        from app.engines.domains.registry import spec_for
        page_fn = spec_for(domain).deep_page
    except Exception:
        logger.warning("deep-page lookup failed for domain %r", domain,
                       exc_info=True)
        return False
    so_far = len(story)
    try:
        if page_fn is not None:
            page_fn(story, s, T, df, config, CW, profile=profile)
        else:
            from app.engines.pdf.performance_page import (
                _domain_performance_page)
            _domain_performance_page(story, s, T, df, config, CW,
                                     profile=profile, domain=domain)
        return True
    except Exception:
        # All of it, and not a heading with whatever came before the fault.
        del story[so_far:]
        logger.warning("%s deep page failed — section omitted", domain,
                       exc_info=True)
        return False


def has_deep_page(domain: str) -> bool:
    """Whether this domain contributes a deep page. Checked before the
    contents page is written, so the contents never promises a section the
    report does not contain."""
    # Always true now: a domain without a bespoke page gets the generic
    # performance page, which is built from its own registered KPIs and
    # outcome. Kept as a function because the contents page asks.
    return True


# Wire the finance page onto its domain. Done here rather than in the
# registry because this module imports the registry; attaching from the
# other direction would be a cycle.
try:
    from app.engines.domains.registry import attach_deep_page
    attach_deep_page("finance", _finance_page)
except Exception:
    logger.warning("could not attach the finance deep page", exc_info=True)
