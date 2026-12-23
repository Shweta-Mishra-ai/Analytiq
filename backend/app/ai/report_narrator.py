"""
ai/report_narrator.py — the paragraph under a chart, and the wording of the
executive summary.

The figures come from engines/charts/figures.py, which is also what draws
the chart, so the words and the picture cannot disagree. A model, where one
is assigned, words the paragraph; it is given the figures and may not state
one that it was not given. Without a model, or when its reply breaks that
rule, the sentences written here are used.
"""

from __future__ import annotations
import re
import logging
import pandas as pd
from typing import Optional

logger = logging.getLogger(__name__)

from app.engines import present as _present
from app.engines.charts import figures
from app.engines.charts.style import reader as _reader
from app.engines.statistics import far_out

# ── Hallucination phrases ─────────────────────────────────
FAKE_PHRASES = [
    "customer satisfaction and sales revenue",
    "sales revenue tends to increase",
    "marketing spend and website traffic",
    "top-line growth", "sales targeted",
    "customer-centric initiatives",
    "as customer satisfaction increases",
    "net promoter score", "website traffic", "marketing spend",
]

# ── Inline column map (no external dependency needed) ─────
_COL_MAP = {
    "satisfaction_level":    "Employee Satisfaction Score",
    "last_evaluation":       "Last Performance Evaluation",
    "number_project":        "Number of Active Projects",
    "average_montly_hours":  "Average Monthly Hours Worked",
    "average_monthly_hours": "Average Monthly Hours Worked",
    "time_spend_company":    "Employee Tenure (Years)",
    "work_accident":         "Work Accident Rate",
    "left":                  "Employee Attrition",
    "attrition":             "Employee Attrition Rate",
    "promotion_last_5years": "Recent Promotions (Last 5 Years)",
    "dept":                  "Department",
    "department":            "Department",
    "salary":                "Salary Band",
    "discounted_price":      "Selling Price",
    "actual_price":          "Original Price (MRP)",
    "discount_percentage":   "Discount Percentage",
    "rating_count":          "Number of Customer Reviews",
    "rating":                "Customer Rating",
    "product_name":          "Product Name",
    "category":              "Product Category",
    "revenue":               "Revenue",
    "sales":                 "Sales Amount",
    "target":                "Sales Target",
    "profit":                "Profit",
    "margin":                "Profit Margin",
    "region":                "Sales Region",
}

def _domain_label(domain: str) -> str:
    """Prose label for a domain, from the registry — so a new domain does
    not silently narrate itself as "Business Analytics"."""
    from app.engines.domains.registry import label_for
    return label_for(domain)


from app.services.dtypes import text_columns


def clean_col(col: str) -> str:
    low = col.lower().strip()
    if low in _COL_MAP:
        return _COL_MAP[low]
    # Try prompt_builder if available
    try:
        from app.ai.prompt_builder import translate_column_name
        return translate_column_name(col)
    except Exception:
        logger.debug("clean_col: suppressed exception", exc_info=True)
    return " ".join(w.capitalize()
                    for w in col.replace("_", " ").replace("montly", "Monthly").split())


def _is_hallucinated(text: str, df: pd.DataFrame) -> bool:
    tl = text.lower()
    if any(p in tl for p in FAKE_PHRASES):
        return True
    real = [c.lower().replace("_", "") for c in df.columns]
    for inv in ["salesrevenue", "customerrevenue", "websitetraffic",
                "marketingspend", "operationalcost", "churnrate"]:
        if inv in tl.replace(" ", "").replace("_", ""):
            if not any(inv in r for r in real):
                return True
    return False


def _clean_output(text: str) -> str:
    text = re.sub(r"\bSales Targeted\b",       "targeted",      text, flags=re.IGNORECASE)
    text = re.sub(r"\bSales Representative\b", "representative", text, flags=re.IGNORECASE)
    for raw, clean in _COL_MAP.items():
        text = text.replace(f"'{raw}'", clean).replace(f'"{raw}"', clean)
    return text.strip()


# ══════════════════════════════════════════════════════════
#  THE FIGURES, AND THE SENTENCES MADE FROM THEM
#
#  The line above a chart already names the highest and the lowest, so the
#  paragraph below it says what that line does not: whether the difference
#  is real, where it comes from, and what to do about it.
# ══════════════════════════════════════════════════════════

def _bar_stats(df: pd.DataFrame, x: str, y: str) -> dict:
    shown = figures.by_group(df, x, y)
    if shown is None or len(shown.values) < 2:
        return {"ok": False, "metric_label": _present.label(y),
                "dimension_label": _present.label(x)}
    ends = shown.ends() or (shown.values.index[0], shown.values.index[-1])
    high, low = (float(shown.values[name]) for name in ends)
    stats = {
        "ok": True, "x_col": x, "y_col": y,
        "metric_label": shown.measure, "dimension_label": _present.label(x),
        "top": str(ends[0]), "top_val": high,
        "worst": str(ends[1]), "worst_val": low,
        "gap_pct": abs(high - low) / max(abs(low), 1e-9) * 100,
        "org_avg": shown.reference, "reference": shown.reference_label,
        "above_avg": int((shown.values > shown.reference).sum()),
        "n_groups": len(shown.values),
        "beyond_chance": shown.beyond_chance(),
        "write": _reader(shown.values, shown.share),
        "values": shown.values, "how": shown.how, "share": shown.share,
    }
    total = float(shown.values.sum())
    if shown.how == "sum" and total > 0 and float(shown.values.min()) >= 0:
        stats["of_total"] = high / total * 100
        stats["of_records"] = float(shown.counts[ends[0]]) / shown.records * 100
    return stats


def _fb_bar(s: dict) -> str:
    if not s.get("ok"):
        return ""
    top, worst = _present.value(s["top"]), _present.value(s["worst"])
    groups = "{} {} groups".format(s["n_groups"], s["dimension_label"])

    # Totals mostly follow how many records a group has. Whether a group
    # is larger or better is the first thing a reader should be told.
    if "of_total" in s:
        ratio = s["of_total"] / max(s["of_records"], 1e-9)
        lead = "{} holds {:.0f}% of the total across {}, from {:.0f}% of " \
               "the records".format(top, s["of_total"], groups,
                                    s["of_records"])
        if not s["beyond_chance"] or 0.9 <= ratio <= 1.1:
            return lead + ": it leads because it has more records, not " \
                "because each one is worth more. {}".format(
                    "To grow the others, look at their volume first.")
        if ratio > 1.1:
            return lead + ", so each of its records is also worth more than " \
                "in the other groups. Find what it does differently, and " \
                "test it in {}.".format(worst)
        return lead + ": it leads on volume, and each of its records is " \
            "worth less than in the other groups. Look at its pricing and " \
            "mix before its volume."

    gap = float(s["gap_pct"])
    write = s.get("write", _present.num)
    where = "{} of {} {} above the {} of {}.".format(
        s["above_avg"], groups, _present.plural(s["above_avg"], "is", "are"),
        str(s.get("reference", "Overall average")).lower(),
        write(s["org_avg"]))
    if not s.get("beyond_chance", True):
        return where + " Groups this size differ by about this much by " \
            "chance alone, so the order shown here may not hold in the next " \
            "batch of data."
    if gap >= 25:
        return where + " The difference is large enough to act on: find " \
            "what {} does differently, and test it in {}.".format(top, worst)
    if gap >= 10:
        return where + " The highest is {:.0f}% above the lowest. Check " \
            "whether that survives once group size and mix are accounted " \
            "for.".format(gap)
    return where + " The spread is narrow, {:.0f}% from lowest to highest, " \
        "and no group stands out.".format(gap)


def _hist_stats(df: pd.DataFrame, col: str) -> dict:
    shown = figures.spread(df, col)
    if shown is None:
        return {"ok": False, "metric_label": _present.label(col)}
    v = shown.values
    q1, median, q3 = (float(v.quantile(q)) for q in (0.25, 0.5, 0.75))
    reach, far = 1.5 * (q3 - q1), far_out(v)
    return {
        "ok": True, "col": col, "metric_label": _present.label(col),
        "mean": float(v.mean()), "median": median, "q1": q1, "q3": q3,
        "min": float(v.min()), "max": float(v.max()),
        "skew": float(v.skew()), "records": len(v),
        "above": int((far & (v > median)).sum()),
        "below": int((far & (v < median)).sum()),
        "high": q3 + reach, "low": q1 - reach,
        "write": _reader([q1, median, q3, float(v.mean())]),
    }


def _fb_hist(s: dict) -> str:
    if not s.get("ok"):
        return ""
    write = s["write"]
    text = "The middle half of the records lies between {} and {}. ".format(
        write(s["q1"]), write(s["q3"]))
    if abs(s["skew"]) > 0.5 and write(s["mean"]) != write(s["median"]):
        side = "high" if s["mean"] > s["median"] else "low"
        text += "A tail of {} values pulls the mean to {}, away from the " \
                "median of {}, so the median describes a typical record " \
                "better.".format(side, write(s["mean"]), write(s["median"]))
    else:
        text += "The mean ({}) and the median ({}) are close, so either " \
                "describes a typical record.".format(write(s["mean"]),
                                                     write(s["median"]))
    far = max((("above", s["above"], s["high"]),
               ("below", s["below"], s["low"])), key=lambda t: t[1])
    if far[1]:
        text += " {} {} {} {}, outside the usual range: check that {} " \
                "real before averaging.".format(
                    _present.count(far[1]),
                    _present.plural(far[1], "record lies", "records lie"),
                    far[0], write(far[2]),
                    _present.plural(far[1], "it is", "they are"))
    return text


def _trend_stats(df: pd.DataFrame, col: str, dates: str) -> dict:
    shown = figures.over_time(df, dates, col)
    if shown is None:
        return {"ok": False, "metric_label": _present.label(col)}
    v = shown.values
    first, second = shown.halves
    return {
        "ok": True, "col": col, "metric_label": shown.measure,
        "grain": shown.grain, "n": len(v), "values": v,
        "best": v.idxmax(), "best_val": float(v.max()),
        "worst": v.idxmin(), "worst_val": float(v.min()),
        "first_half": first, "second_half": second, "step": shown.step,
        "moved": shown.moved, "write": _reader(v, shown.share),
    }


def _fb_trend(s: dict) -> str:
    if not s.get("ok"):
        return ""
    write, grain, v = s["write"], s["grain"], s["values"]
    text = "The highest {} was {}, at {}, and the lowest {}, at {}.".format(
        grain, s["best"], write(s["best_val"]), s["worst"],
        write(s["worst_val"]))
    if s["n"] < 6 or not s["step"] > 0:
        return text
    if s["moved"]:
        text += " The latest, {}, stands at {}.".format(v.index[-1],
                                                        write(v.iloc[-1]))
    else:
        text += " Plan on the average rather than on the latest figure, " \
                "which is {}.".format(write(v.iloc[-1]))
    return text + " One {} usually differs from the next by about {}, so a " \
        "smaller change than that is not yet news.".format(
            grain, write(s["step"]))


def _fb_corr(df: pd.DataFrame) -> str:
    # The pairs the picture's own sentence names, the ones that hold by
    # arithmetic included: a paragraph about "one" and "the other" that
    # silently skipped to the next pair described cells nobody had named.
    matrix = figures.correlated(df)
    found = figures.pairs(matrix, least=figures.CLOSE, obvious=True)
    if not found:
        return "No pair reaches {} in either direction. Changing one of " \
               "these measures is unlikely to move another with it.".format(
                   figures.CLOSE)
    a, b, r = found[0]
    text = "Differences in {} account for about {:.0f}% of the differences " \
           "in {}. ".format(_present.label(a), r * r * 100,
                            _present.label(b))
    telling = figures.pairs(matrix, least=figures.CLOSE)
    if not telling:
        return text + "One is worked out from the other, so this says how " \
            "the file is built and not how the business behaves."
    if telling[0] != found[0]:
        c, d, q = telling[0]
        text += "One is worked out from the other, so the closest link that " \
                "says something is between {} and {} (r = {}). ".format(
                    _present.label(c), _present.label(d),
                    _present.signed(q, 2))
    return text + "This says they move together, not that one causes the " \
        "other: test it on a small group before planning around it."


# ══════════════════════════════════════════════════════════
#  PROMPT BUILDERS  (lazy imports — won't crash if pb missing)
# ══════════════════════════════════════════════════════════

def _build_chart_prompt(ctype: str, stats: dict, domain: str) -> str:
    """The request for a worded paragraph, holding every figure it may use."""
    from app.ai.prompt_builder import (
        BAR_CHART_PROMPT, DISTRIBUTION_CHART_PROMPT, LINE_CHART_PROMPT)

    if not stats.get("ok"):
        return ""
    write, label = stats["write"], _domain_label(domain)
    try:
        if ctype == "bar":
            facts = "Highest: '{}' = {} | Lowest: '{}' = {} | {}: {} | " \
                    "Highest is {:.0f}% above lowest | Above average: {} of " \
                    "{} groups | {}".format(
                        stats["top"], write(stats["top_val"]),
                        stats["worst"], write(stats["worst_val"]),
                        stats["reference"], write(stats["org_avg"]),
                        stats["gap_pct"], stats["above_avg"],
                        stats["n_groups"],
                        "The difference is larger than chance explains"
                        if stats["beyond_chance"] else
                        "The difference is within what chance alone produces: "
                        "say so, and recommend no action on it")
            if "of_total" in stats:
                facts += " | '{}' holds {:.0f}% of the total and {:.0f}% of " \
                         "the records".format(stats["top"], stats["of_total"],
                                              stats["of_records"])
            facts += " | All: " + ", ".join(
                "{} = {}".format(k, write(v))
                for k, v in stats["values"].head(15).items())
            return BAR_CHART_PROMPT.format(
                domain=label, metric_label=stats["metric_label"],
                dimension_label=stats["dimension_label"],
                raw_metric=stats["y_col"], raw_dimension=stats["x_col"],
                chart_data=facts)
        if ctype == "trend":
            facts = "By {} | First half average: {} | Second half average: " \
                    "{} | Highest: {} = {} | Lowest: {} = {} | Usual change " \
                    "from one {} to the next: {} | First: {} = {} | Last: " \
                    "{} = {} | {}".format(
                        stats["grain"], write(stats["first_half"]),
                        write(stats["second_half"]), stats["best"],
                        write(stats["best_val"]), stats["worst"],
                        write(stats["worst_val"]), stats["grain"],
                        write(stats["step"]), stats["values"].index[0],
                        write(stats["values"].iloc[0]),
                        stats["values"].index[-1],
                        write(stats["values"].iloc[-1]),
                        "The change between the halves is real"
                        if stats["moved"] else
                        "The change between the halves is within the usual "
                        "wobble: say that there is no lasting rise or fall")
            return LINE_CHART_PROMPT.format(
                domain=label, metric_label=stats["metric_label"],
                raw_metric=stats["col"], chart_data=facts)
        return DISTRIBUTION_CHART_PROMPT.format(
            domain=label, metric_label=stats["metric_label"],
            mean_val=write(stats["mean"]), median_val=write(stats["median"]),
            min_val=write(stats["min"]), max_val=write(stats["max"]))
    except Exception:
        logger.warning("could not write the %s request", ctype, exc_info=True)
        return ""


# ══════════════════════════════════════════════════════════
#  LLM CALLER
# ══════════════════════════════════════════════════════════

def _llm_call(prompt: str, groq_api_key: str = "",
              task: str = "chart_analysis",
              max_tokens: int = 350) -> Optional[str]:
    """Call LLM. Returns None silently on any failure."""
    if not prompt:
        return None
    try:
        from app.ai.llm_client import get_client
        client = get_client(groq_api_key)
        return client.chat_task(
            system     = ("Follow the exact format and rules specified. "
                          "Only cite numbers from the provided data. "
                          "Never invent figures or external company names."),
            user       = prompt,
            task       = task,
            max_tokens = max_tokens,
        )
    except Exception as e:
        logger.warning(f"LLM call failed [{task}]: {e}")
        return None


# ══════════════════════════════════════════════════════════
#  MAIN PUBLIC FUNCTIONS
# ══════════════════════════════════════════════════════════

def _worded(ctype: str, stats: dict, domain: str, groq_api_key: str,
            df: pd.DataFrame) -> str:
    """The model's paragraph, or "" where there is none that can be used."""
    prompt = _build_chart_prompt(ctype, stats, domain)
    raw = _llm_call(prompt, groq_api_key, "chart_analysis", 280)
    if not raw:
        return ""
    text = _clean_output(raw)
    if len(text) <= 50 or _is_hallucinated(text, df):
        return ""
    # It was asked to use the figures it was given. "Up 340%" beside a
    # chart that shows nothing of the kind is the one mistake a reader
    # cannot forgive, and asking is not a check.
    invented = {n for n in _figures_in(text)
                if n not in _figures_in(prompt)}
    if invented:
        logger.warning("chart paragraph states figures it was not given %s: "
                       "using the engine's wording", sorted(invented)[:4])
        return ""
    return text


def _figures_in(text: str) -> set:
    """Numbers as values, so "1,200" and "1200.0" are the same one. Counting
    words up to ten are how prose is written, not figures."""
    found = set()
    for n in _numbers_in(text):
        try:
            value = float(n.replace(",", ""))
        except ValueError:
            continue
        if not (value.is_integer() and value <= 10):
            found.add(round(value, 6))
    return found


def _spec_from_title(df: pd.DataFrame, title: str):
    """Which columns a chart was drawn from, for a caller that kept only its
    title. Compared without spaces or punctuation: "JobRole" is not part of
    "Job Role by Department", and falling through to the first text column
    captioned a chart of seven job roles with three departments."""
    from app.engines.charts import ChartSpec

    def flat(text) -> str:
        return re.sub(r"[^a-z0-9]", "", str(text).lower())

    said = flat(title)
    if "correlation" in said:
        return ChartSpec("correlation", None, None)
    numeric = df.select_dtypes(include="number").columns
    names = sorted((c for c in numeric if flat(c) and flat(c) in said),
                   key=lambda c: -len(flat(c)))
    if not names:
        return None
    if "overtime" in said and " over time" in title.lower() or "trend" in said:
        dates = df.select_dtypes(include=["datetime", "datetimetz"]).columns
        return ChartSpec("trend", names[0], dates[0]) if len(dates) else None
    after = flat(title.lower().split(" by ", 1)[1]) \
        if " by " in title.lower() else ""
    by = sorted((c for c in text_columns(df) if flat(c) and flat(c) in after),
                key=lambda c: -len(flat(c)))
    if by:
        return ChartSpec("bar", names[0], by[0])
    return ChartSpec("hist", names[0], None)


def generate_chart_narrative(
    df:           pd.DataFrame,
    chart_title:  str,
    groq_api_key: str = "",
    domain:       str = "general",
    spec=None,
) -> str:
    """The paragraph that goes with a chart, or "" when there is nothing to
    say about it. Never raises: a report without one paragraph is a report,
    and one that failed because of it is not."""
    try:
        spec = spec or _spec_from_title(df, chart_title)
        if spec is None:
            return ""
        if spec.kind == "correlation":
            return _fb_corr(df)
        if spec.kind == "bar":
            stats, own = _bar_stats(df, spec.dimension, spec.metric), _fb_bar
        elif spec.kind == "trend":
            stats = _trend_stats(df, spec.metric, spec.dimension)
            own = _fb_trend
        else:
            stats, own = _hist_stats(df, spec.metric), _fb_hist
        if not stats.get("ok"):
            return ""
        return _worded(spec.kind, stats, domain, groq_api_key, df) \
            or own(stats)
    except Exception:
        logger.warning("no paragraph for the chart %r", chart_title,
                       exc_info=True)
        return ""


# ══════════════════════════════════════════════════════════
#  EXECUTIVE SUMMARY POLISH
# ══════════════════════════════════════════════════════════

def polish_executive_summary(summary: str, df: "pd.DataFrame") -> str:
    """Improve the wording of the summary the engine already computed.

    Deliberately a *rewrite*, not a generation. The engine owns every
    number in this paragraph and the model is shown the finished text
    with one instruction: say the same thing better. That is the whole
    reason this is safe to do to the most scrutinised paragraph in the
    deliverable.

    Three guards, and the paragraph reverts to the engine's own wording
    if any of them trips:

    * no model is assigned to the task — which is the default, so a
      deployment that never opts in never sees a model touch this;
    * the reply mentions a metric the dataset does not contain, caught
      by the same check the chart narratives use;
    * the reply changes any number that was in the original. A rewrite
      that alters a figure has stopped being a rewrite.
    """
    text = (summary or "").strip()
    if not text:
        return summary

    from app.ai import routing
    from app.ai.llm_client import get_client
    if not routing.resolve_models("executive_summary"):
        return summary

    system = (
        "You improve the wording of an executive summary that has already "
        "been written from verified figures. Rules, all absolute: keep "
        "every number exactly as it appears; do not add a figure, a "
        "percentage or a claim that is not already there; do not remove a "
        "caveat; keep it to one paragraph of plain business English. "
        "Return only the rewritten paragraph.")

    try:
        rewritten = get_client().chat_task(
            system=system, user=text, task="executive_summary",
            max_tokens=600)
    except Exception:                              # noqa: BLE001
        logger.warning("executive summary polish failed", exc_info=True)
        return summary

    if not rewritten:
        return summary
    rewritten = _clean_output(rewritten)
    if _is_hallucinated(rewritten, df):
        logger.warning("executive summary polish mentioned a metric this "
                       "dataset does not have — keeping the engine's wording")
        return summary
    if _numbers_in(rewritten) != _numbers_in(text):
        logger.warning("executive summary polish changed a figure — keeping "
                       "the engine's wording")
        return summary
    return rewritten


def _numbers_in(text: str) -> set:
    """Every numeric literal in a piece of prose.

    Compared as a set rather than a sequence: reordering a sentence is a
    legitimate rewrite, inventing or dropping a figure is not.
    """
    return set(re.findall(r"\d[\d,]*\.?\d*", text or ""))
