import logging
import pandas as pd
from typing import List, Dict

logger = logging.getLogger(__name__)




def _totals_differ(df: pd.DataFrame, cat: str, num: str) -> bool:
    """Whether a group total leads for a reason other than chance: a total
    is (rows × value per row), so either the row counts must depart from an
    even split (chi-square) or the values per row must differ between the
    groups (Kruskal-Wallis)."""
    from scipy import stats as _sc
    sub = df[[cat, num]].dropna()
    counts = sub[cat].value_counts()
    try:
        p_counts = float(_sc.chisquare(counts.values).pvalue) if len(counts) >= 2 else 1.0
    except ValueError:
        p_counts = 1.0
    groups = [g[num].values for _, g in sub.groupby(cat) if len(g) >= 3]
    try:
        p_vals = float(_sc.kruskal(*groups).pvalue) if len(groups) >= 2 else 1.0
    except ValueError:
        p_vals = 1.0
    return min(p_counts, p_vals) < 0.025       # two tests, Bonferroni


def generate_insights(df: pd.DataFrame) -> List[Dict]:
    insights  = []
    from app.engines.domains.base import group_columns, labels_as_text, measure_columns
    from app.engines.domains.over_time import _better
    from app.services.columns import event_date
    from app.services.stat_guards import HEADLINE_P
    from app.services.wording import once
    df = labels_as_text(df)
    num_cols  = measure_columns(df)
    # Groups with something to compare: a share "across 1,200 narrations" is none.
    cat_cols  = group_columns(df)

    # The size of the file is not an insight; it was the first card of every
    # list ("Dataset has 1,300 rows and 5 columns"). The upload page and the
    # report's data note state it.

    # ── 2. Numeric variability and trend ──────────────────
    # "Over time" needs a time axis. This used to compare the first and
    # second half of the rows in file order, so any file not sorted by date
    # got a headline like "'salary' has increased over time" about nothing
    # but row order. The trend is now measured along a date column, sorted,
    # and skipped when there is none.
    time_col = event_date(df)
    for col in num_cols[:3]:
        s = df[col].dropna()
        if len(s) < 2:
            continue

        mean = s.mean()
        cv = s.std() / abs(mean) if mean != 0 else 0
        if cv > 1:
            insights.append({
                "title": f"High variability in '{col}'",
                "body":  f"Values range from {s.min():,.1f} to {s.max():,.1f}.",
                "type":  "warning",
                "icon":  "📊"
            })

        if time_col is None:
            continue
        series = (df[[time_col, col]].dropna().sort_values(time_col)[col])
        if len(series) < 10:
            continue
        mid    = len(series) // 2
        first  = series.iloc[:mid].mean()
        second = series.iloc[mid:].mean()
        if first == 0:
            continue
        change = (second - first) / abs(first) * 100

        # A 15% swing between halves is ordinary on small or noisy data, so
        # the halves must also differ by more than chance (Mann-Whitney,
        # Bonferroni over the columns checked).
        try:
            from scipy.stats import mannwhitneyu
            p_half = float(mannwhitneyu(series.iloc[:mid], series.iloc[mid:]).pvalue)
        except ValueError:
            p_half = 1.0
        if abs(change) > 15 and p_half < HEADLINE_P / max(len(num_cols[:3]), 1):
            direction = "higher" if change > 0 else "lower"
            # Costs that rise are no good news, and of many a measure nobody
            # can say which way is good.
            better = _better(col, s)
            good = None if not better else (change > 0) == (better > 0)
            insights.append({
                "title": f"Average '{col}' is {direction} in the later half of the period",
                "body":  (f"{change:+.1f}% in the second half of the "
                          f"'{time_col}' range versus the first."),
                "type":  "info" if good is None else "positive" if good else "negative",
                "icon":  "📈" if change > 0 else "📉"
            })

    # ── 3. Top category ───────────────────────────────────
    # Totals only of a measure that adds up: the total of a price or an age
    # is no figure anyone can use. Any other is compared by its typical value.
    from app.engines.chart_exporter import adds_up
    summed = next((c for c in num_cols if adds_up(df, c)), None)
    if cat_cols and num_cols and not summed:
        from app.engines.eda_engine import compare_groups
        for g in compare_groups(df, num_cols[:1], cat_cols[:1])[0]:
            differs = g.is_significant and g.effect_label != "Negligible"
            insights.append({
                "title": (f"'{num_cols[0]}' {'differs by' if differs else 'is much the same across'} "
                          f"'{cat_cols[0]}'"),
                "body":  g.interpretation,
                "type":  "info",
                "icon":  "📊"
            })
    if cat_cols and summed:
        try:
            grp     = df.groupby(cat_cols[0])[summed].sum()
            total   = df[summed].sum()
            # A share only means something when every part is non-negative.
            top_two = grp.nlargest(2)
            # ...and naming a "largest" only means something when it leads:
            # on a tie idxmax just returns whichever group sorts first.
            if (len(grp) >= 2 and total > 0 and (grp >= 0).all()
                    and top_two.iloc[0] > top_two.iloc[1]):
                top     = grp.idxmax()
                pct     = grp.max() / total * 100
                if _totals_differ(df, cat_cols[0], summed):
                    insights.append({
                        "title": once(f"'{top}' has the largest total {summed}"),
                        "body":  (f"{pct:.1f}% of the total across {len(grp)} "
                                  f"'{cat_cols[0]}' values."),
                        "type":  "info",
                        "icon":  "🏆"
                    })
                else:
                    # A leader by a margin chance would produce is not one.
                    insights.append({
                        "title": f"'{summed}' is spread about evenly across "
                                 f"'{cat_cols[0]}'",
                        "body":  (f"'{top}' has the most ({pct:.1f}% of the total "
                                  f"across {len(grp)} values), but neither the "
                                  f"number of rows nor the values per row differ "
                                  f"between them by more than chance."),
                        "type":  "info",
                        "icon":  "📊"
                    })
        except Exception:
            logger.warning("generate_insights: suppressed exception", exc_info=True)

    # ── 4. Strong correlation ─────────────────────────────
    from app.engines.domains.base import correlations, from_one_to_the_next
    from app.engines.story_engine import _first_meaningful_corr
    best = _first_meaningful_corr(correlations(df))
    if best:
        insights.append({
            "title": f"Strong correlation: '{best['col_a']}' & '{best['col_b']}'",
            "body":  (f"These columns are {best['direction']}ly correlated"
                      f"{from_one_to_the_next(best)} (r = {best['r']:.2f})."),
            "type":  "info",
            "icon":  "🔗"
        })

    return insights
