"""
core/engines/general.py — General / unknown domain engine.
Handles any dataset without a detectable domain.
Provides outlier flagging, correlation surfacing, and generic opportunity detection.
"""
from __future__ import annotations
import logging
from typing import Dict, List

import pandas as pd

from app.engines.domains.base import build_insight
from app.engines.domains.general_depth import run_general_depth
from app.engines.chart_exporter import fmt_pair
from app.engines.outliers import is_discrete
from app.services.columns import money_column, named, words
from app.services.stat_guards import p_eq

logger = logging.getLogger(__name__)

# A segment gap has to clear one of these to be worth a client's attention:
# either the groups differ by a quarter, or by a quarter of the column's own
# spread. Below both, the difference is real and irrelevant.
MIN_SEGMENT_RATIO = 1.25


def _num(x: float) -> str:
    """A number as a reader writes it: 320, 1,250, 0.042 — never 3.2e+02."""
    x = float(x)
    if abs(x) >= 100:
        return "{:,.0f}".format(x)
    if abs(x) >= 1:
        return "{:,.2f}".format(x).rstrip("0").rstrip(".")
    return "{:.3g}".format(x)
MIN_SEGMENT_EFFECT = 0.25


def _quoted(names: List[str], most: int = 3) -> str:
    """'a', 'b', 'c': without an "and", which a translated sentence would
    keep in English."""
    return ", ".join("'{}'".format(n) for n in names[:most])


def _insights_general(df: pd.DataFrame, stats: Dict, corrs: List) -> Dict:
    from app.engines.domains.base import measure_columns
    findings, risks, opps, actions = [], [], [], []
    insights = []

    # Identifiers, flags and parts of a date are not measures.
    num_cols = measure_columns(df)
    analysable = [c for c in stats if c in num_cols]
    # A score or a count has a highest answer, not "a few large values".
    continuous = [c for c in num_cols if not is_discrete(df[c])]
    said = set()

    for col in analysable[:8]:
        st = stats.get(col, {})
        if not st:
            continue
        skew    = st.get("skew", 0)
        out_pct = st.get("outlier_pct", 0)
        mean    = st.get("mean", 0)
        median  = st.get("median", 0)

        if out_pct > 10:
            # More than a tenth of the values cannot all be entry errors:
            # that is a long tail (a minority of large orders, a few big
            # accounts), the shape of the data. Calling it a data-quality
            # risk told a retailer to "verify" every bulk order line.
            insights.append(build_insight(
                title="'{}' has a long tail: {:.0f}% of values are far from the "
                      "typical one".format(col, out_pct),
                problem="{:.0f}% of '{}' values lie outside Tukey's fences "
                        "adjusted for skew; the median is {}, the range {} to "
                        "{}.".format(out_pct, col, _num(median),
                                     _num(st.get("min", 0)), _num(st.get("max", 0))),
                cause="At this share the values are mostly the shape of the data, "
                      "not entry errors, though the most extreme few may be",
                evidence="{:.0f}% beyond Tukey's fences adjusted for skew (medcouple).".format(
                    out_pct),
                action="Check the most extreme records by hand; report the median "
                       "beside the mean and split any analysis of '{}' into typical "
                       "and large values.".format(col),
                impact="Averages that use '{}' describe the large values more than "
                       "the typical one.".format(col),
                severity="info", category="data_quality"
            ))
        if abs(skew) > 1.5 and col in continuous:
            said.add(col)
            # "Report median for this column" was a note to an analyst.
            average, typical = fmt_pair(mean, median)
            findings.append(
                ("'{}' has a few large values: its average ({}) is above the typical record "
                 "({})." if skew > 0 else
                 "'{}' has a few small values: its average ({}) is below the typical record "
                 "({}).").format(col, average, typical))

    # correlations() decides significance on the p adjusted for every pair it
    # tested; that is the p to quote. A pair that could be chance, or whose
    # link is arithmetic (units and revenue), is not a finding.
    from app.engines.story_engine import is_obvious_pair
    linked = [c for c in corrs if c.get("strength") in ("strong", "moderate")
              and c.get("significant") and not is_obvious_pair(c["col_a"], c["col_b"])]
    for corr in linked[:3]:
        q = corr.get("q", corr.get("p"))
        findings.append(
            "{} {} relationship: '{}' and '{}' (r={:.2f}, {})".format(
                corr["strength"].title(), corr["direction"], corr["col_a"], corr["col_b"],
                corr["r"], "adjusted p" + p_eq(q) if q is not None else "significant"))

    # ── Generic opportunity detection — works on ANY column names ────────────
    # Looks for P90/median uplift potential, high-variability improvement room
    for col in num_cols[:8]:
        try:
            s = df[col].dropna()
            if len(s) < 20:
                continue
            p10  = float(s.quantile(0.10))
            p50  = float(s.quantile(0.50))
            p90  = float(s.quantile(0.90))
            mean_v = float(s.mean())
            cv   = s.std() / abs(mean_v) * 100 if mean_v != 0 else 0

            # Uplift opportunity: large spread between P10 and P90
            if p50 > 0 and p90 / p50 >= 2.0 and cv > 40 and col in continuous \
                    and col not in said:
                # This called the 10th percentile "the bottom quartile" and
                # quoted the top-decile gap as the gain from lifting it.
                findings.append(
                    f"'{col}': the top 10% of rows are above {_num(p90)}, "
                    f"{p90/p50:.1f}× the median ({_num(p50)}); the bottom 10% are "
                    f"below {_num(p10)}."
                )
            # Most records at one value, usually zero. Not a fault of the
            # data: "potential data collection bias" was said of overtime
            # hours and of gifts, which most people simply do not have.
            shares = s.value_counts(normalize=True)
            top_val_pct = float(shares.iloc[0]) * 100
            if top_val_pct > 60 and s.nunique() > 3:
                findings.append(
                    f"'{col}' is {_num(shares.index[0])} on {top_val_pct:.0f}% of records, "
                    "so its average describes few of them."
                )
        except Exception:
            logger.warning("Opportunity check failed for %s", col, exc_info=True)

    # ── Segment-difference insight — works on ANY dataset ────────────────
    # Best categorical × numeric pair, tested with Kruskal-Wallis so the
    # report can say "segment X outperforms Y" with a defensible p-value.
    # Not split by a churn column: "'Churn' segments differ on tenure"
    # restated the churn analysis as a puzzle about which end is better.
    from app.engines.domains.customer_analytics import find_churn_col
    outcome = find_churn_col(df)
    seg, mixed = _best_segment_difference(
        df.drop(columns=[outcome]) if outcome else df, num_cols)
    if mixed:
        mixed = {**mixed, "lo_txt": _num(mixed["lo"]), "hi_txt": _num(mixed["hi"])}
        insights.append(build_insight(
            title="'{num}' gap between '{hi_seg}' and '{lo_seg}' reverses within "
                  "'{z}'".format(**mixed),
            problem=("Overall, median '{num}' is {hi_txt} in '{hi_seg}' against "
                     "{lo_txt} in '{lo_seg}', but within every '{z}' group with "
                     "enough records '{lo_seg}' is the higher of the two.".format(**mixed)),
            cause=("The overall gap comes from how the two are spread across '{z}' "
                   "(Simpson's paradox), not from a difference between them."
                   .format(**mixed)),
            evidence=("Pooled: Kruskal-Wallis {ptxt} after adjusting for {m} tests, "
                      "n={n:,}. Within '{z}': the order reverses in every group holding "
                      "10 or more of each.".format(**mixed)),
            action=("Compare '{hi_seg}' and '{lo_seg}' within each '{z}' group, never "
                    "on the pooled figure.".format(**mixed)),
            impact="",
            severity="warning", category="segmentation",
        ))
        findings.append(
            "'{hi_seg}' leads '{lo_seg}' on '{num}' overall but trails it within every "
            "'{z}' group: the pooled gap is a mix effect.".format(**mixed))
    if seg:
        seg = {**seg, "lo_txt": _num(seg["lo"]), "hi_txt": _num(seg["hi"])}
        # NOTE: neutral highest/lowest labels — whether high is good or bad
        # depends on the metric (revenue vs delay), which we cannot know here.
        mix = _is_product_mix(seg["cat"])
        evidence = ("Kruskal-Wallis H={h:.1f}, {ptxt} after adjusting for {m} tests, "
                    "{k} groups, n={n:,}. "
                    "Highest: '{hi_seg}' (median {hi_txt}) | Lowest: '{lo_seg}' "
                    "(median {lo_txt}).".format(**seg))
        spending = money_column(df) == (seg["num"], "Spend")
        if mix:
            # Product groups differ in what they sell for. Headlined as
            # "segments differ significantly", it read as a performance gap.
            insights.append(build_insight(
                title=("'{num}' per record differs by '{cat}' (spending mix)" if spending
                       else "'{num}' per record differs by '{cat}' (price mix)").format(**seg),
                problem=("Median '{num}' ranges from {lo_txt} in '{lo_seg}' to {hi_txt} "
                         "in '{hi_seg}' across '{cat}' groups.".format(**seg)),
                # Expense categories do not "sell for" anything: the price-mix
                # sentence read oddly on a budget file.
                cause=("Between spending categories this mostly reflects what each one "
                       "pays for, not how well it is managed." if spending else
                       "Between product groups this mostly reflects what each sells for, "
                       "not how well it performs."),
                evidence=evidence,
                action=("Compare the '{cat}' groups on margin, volume or growth rather "
                        "than on value per record.".format(**seg)),
                impact="",
                severity="info", category="segmentation",
            ))
        else:
            insights.append(build_insight(
                title="'{cat}' Segments Differ Significantly on '{num}'".format(**seg),
                problem=("Median '{num}' ranges from {lo_txt} in '{lo_seg}' to {hi_txt} "
                         "in '{hi_seg}' — a {ratio:.1f}× spread across '{cat}' segments."
                         .format(**seg)),
                cause="A gap this size is unlikely to be chance. What causes it is not "
                      "in the data.",
                evidence=evidence,
                action=("Find out what separates '{hi_seg}' from '{lo_seg}', and check "
                        "whether the gap holds once record size or volume is allowed for."
                        .format(**seg)),
                impact="",
                severity="warning", category="segmentation",
            ))
        # Which end is weak depends on the metric: the lowest-delay segment is
        # the strong one. Unknown direction gets neutral wording.
        from app.engines.benchmarking import metric_direction
        direction = metric_direction(seg["num"], df[seg["num"]])
        if _is_product_mix(seg["cat"]):
            # Product categories differ in what they sell for; "'Office
            # Supplies' trails on sales" was a price difference reported as
            # an underperformance risk.
            findings.append(
                ("Median '{num}' per record differs across '{cat}' ({lo_txt} in "
                 "'{lo_seg}' to {hi_txt} in '{hi_seg}'); between spending categories this "
                 "mostly reflects what each one pays for, not how well it is managed."
                 if spending else
                 "Median '{num}' per record differs across '{cat}' ({lo_txt} in "
                 "'{lo_seg}' to {hi_txt} in '{hi_seg}'); between product groups this "
                 "mostly reflects what each sells for, not how well it performs.")
                .format(**seg))
        elif direction:
            weak, strong = ((seg["lo_seg"], seg["hi_seg"]) if direction > 0
                            else (seg["hi_seg"], seg["lo_seg"]))
            weak_v, strong_v = ((seg["lo_txt"], seg["hi_txt"]) if direction > 0
                                else (seg["hi_txt"], seg["lo_txt"]))
            risks.append(
                "'{}' trails on '{}' ({} vs {} in '{}'), a statistically significant "
                "{:.1f}× gap.".format(weak, seg["num"], weak_v, strong_v, strong, seg["ratio"]))
        else:
            risks.append(
                "'{cat}' segments differ on '{num}' ({lo_txt} in '{lo_seg}' vs {hi_txt} "
                "in '{hi_seg}'), a statistically significant {ratio:.1f}× gap — decide "
                "which end is desirable before acting.".format(**seg))

    # ── Concentration (Pareto) risk on categorical columns ───────────────
    for col in df.select_dtypes(include=["object", "string"]).columns[:6]:
        try:
            vc = df[col].dropna().value_counts(normalize=True)
            if 3 <= len(vc) <= 500 and float(vc.iloc[0]) > 0.5:
                findings.append(
                    "Concentration: {:.0f}% of records fall in a single '{}' value "
                    "('{}'). Aggregate metrics are dominated by this segment — "
                    "report it separately.".format(
                        float(vc.iloc[0]) * 100, col, str(vc.index[0])[:40]))
        except Exception:
            logger.warning("concentration check failed for %s", col, exc_info=True)

    # ── Trend, outlier concentration, segment sufficiency ────
    run_general_depth(df, insights, findings, risks, opps)

    # Each only where the data shows the reason for it.
    odd = [c for c in analysable if stats.get(c, {}).get("outlier_pct", 0) > 1]
    if odd:
        actions.append("Check the most extreme values of {} by hand before relying on an "
                       "average.".format(_quoted(odd)))
    if said:
        actions.append("Quote the median rather than the average for {}.".format(
            _quoted([c for c in analysable if c in said])))
    if seg and not _is_product_mix(seg["cat"]):
        actions.append("Find out what separates '{hi_seg}' from '{lo_seg}' on "
                       "'{num}'.".format(**seg))
    return {"findings": findings, "risks": risks, "opportunities": opps,
            "actions": actions, "insights": insights}


def _is_product_mix(cat: str) -> bool:
    """Whether a categorical column groups products (whose value per record
    differs by price) rather than units that perform (regions, teams)."""
    return named(cat, "product", "category", "subcategory", "sku", "item", "brand", "line")


# Words that say what a column belongs to, not what it measures.
_SHARED = {"total", "average", "monthly", "annual", "number", "customer", "product", "order",
           "employee", "item", "sales", "unit"}


def _is_obvious_segment_pair(cat: str, num: str) -> bool:
    """True for mechanically-obvious pairings a senior analyst would never
    headline: age/tenure by seniority-level/role (older people hold senior
    roles), or a metric grouped by a near-synonym of itself. Statistically
    significant but worthless as a finding — 'managers are older than interns'.
    """
    if (named(num, "age", "tenure", "years", "experience")
            and named(cat, "level", "grade", "band", "seniority", "rank", "role", "title",
                      "position", "designation", "job")):
        return True
    # A metric grouped by its own bands ("income" by "Income Category"). The
    # first six letters were compared, so price per product was left out
    # wherever the two were called "product_price" and "product_line".
    own = {w for w in words(num) if len(w) >= 4} - _SHARED
    return bool(own) and named(cat, *own) and named(
        cat, "category", "band", "group", "range", "bucket", "level", "class", "tier", "bin",
        "segment", *own - {"age"}) and set(words(cat)) >= own


def _reverses_within(df: pd.DataFrame, seg: dict, min_rows: int = 10) -> str | None:
    """Another column within every group of which the two segments trade
    places: '{hi_seg}' leads overall but '{lo_seg}' leads in each group.
    Returns that column, or None. At least two groups must hold enough of
    both segments for the comparison to mean anything."""
    cat, num, hi, lo = seg["cat"], seg["num"], seg["hi_key"], seg["lo_key"]
    sub = df[df[cat].astype("string").isin([hi, lo])]
    for z in df.select_dtypes(include=["object", "string"]).columns:
        if z == cat or not 2 <= df[z].nunique(dropna=True) <= 8:
            continue
        try:
            compared, reversed_ = 0, 0
            for _, g in sub[[z, cat, num]].dropna().groupby(z, observed=True):
                a = g.loc[g[cat].astype("string") == hi, num]
                b = g.loc[g[cat].astype("string") == lo, num]
                if len(a) < min_rows or len(b) < min_rows:
                    continue
                compared += 1
                reversed_ += float(b.median()) > float(a.median())
            if compared >= 2 and reversed_ == compared:
                return str(z)
        except Exception:
            logger.warning("reversal check failed (%s)", z, exc_info=True)
    return None


def _best_segment_difference(df: pd.DataFrame, num_cols: List[str]
                             ) -> tuple[dict | None, dict | None]:
    """
    The measure and grouping with the largest difference between groups that
    is more than chance and large enough to act on, as a dict of display
    fields; and the largest one that reverses within another column
    (Simpson's paradox). None for either when there is none.

    Every measure is compared across every grouping by the same test as on
    the other pages, with p adjusted for all of them. The first five
    groupings and six measures of the file were compared, up to twelve
    groups each: 45 shops with very different sales were not.
    """
    from app.engines.domains.base import group_columns
    from app.engines.eda_engine import compare_groups
    pairs, tested, _ = compare_groups(df, num_cols, group_columns(df))
    best = reversal = None
    for r in pairs:                          # the largest effect first
        if best and reversal:
            break
        cat, num = r.group_col, r.numeric_col
        if not r.is_significant or r.p_value >= 0.01 or _is_obvious_segment_pair(str(cat), str(num)):
            continue
        large = {name: g for name, g in r.group_stats.items() if g["n"] >= 15}
        n = sum(g["n"] for g in large.values())
        if len(large) < 2 or n < 60:
            continue
        lo_key = min(large, key=lambda k: large[k]["median"])
        hi_key = max(large, key=lambda k: large[k]["median"])
        lo, hi = large[lo_key]["median"], large[hi_key]["median"]
        if hi == lo:
            continue
        ratio = abs(hi / lo) if lo != 0 else float("inf")

        # Significance alone is not a finding. On a few hundred rows
        # Kruskal-Wallis returns p<0.001 for a 6% median difference, and
        # the report then says one segment "underperforms" over a gap nobody
        # would act on — often produced by a handful of outliers in the
        # other group. The effect has to be large enough to matter as well
        # as unlikely enough to be real.
        spread = float(df[num].std())
        if spread <= 0 or (ratio < MIN_SEGMENT_RATIO
                           and abs(hi - lo) / spread < MIN_SEGMENT_EFFECT):
            continue
        cand = {
            "cat": cat, "num": num, "h": r.statistic, "ptxt": "p" + p_eq(r.p_value),
            "m": tested, "k": len(large), "n": n,
            "lo_seg": lo_key[:30], "hi_seg": hi_key[:30], "lo_key": lo_key, "hi_key": hi_key,
            "lo": lo, "hi": hi, "ratio": min(ratio, 999.0),
        }
        # A gap that reverses inside every group of another column is a mix
        # effect; headlined, it named the wrong segment as the weak one.
        z = _reverses_within(df, cand)
        if z:
            reversal = reversal or {**cand, "z": z}
        else:
            best = best or cand
    return best, reversal


# ══════════════════════════════════════════════════════════
#  ANOMALY DETECTION
# ══════════════════════════════════════════════════════════

