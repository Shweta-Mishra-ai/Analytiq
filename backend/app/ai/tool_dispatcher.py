"""
What a question in chat (or a connector's `query`) is answered with: the
model names a tool and columns, the figures and the words come from here.
"""
import logging
import pandas as pd

from app.engines.chart_exporter import fmt, is_additive
from dataclasses import dataclass
from typing import Optional, Any
from app.engines import chart_engine
from app.services.dtypes import is_categorical_like
from app.services.filters import FilterError, matches
from app.services.stat_guards import series_move

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    success: bool
    text_output: Optional[str]       = None
    figure: Optional[Any]            = None
    dataframe: Optional[pd.DataFrame] = None
    error: Optional[str]             = None
    explanation: str                 = ""


def dispatch(df: pd.DataFrame, tool: str, params: dict, explanation: str = "") -> ToolResult:
    REGISTRY = {
        "aggregate":       _aggregate,
        "filter":          _filter,
        "top_n":           _top_n,
        "describe_column": _describe_col,
        "correlation":     _correlation,
        "count_values":    _count_values,
        "plot_bar":        _plot_bar,
        "plot_line":       _plot_line,
        "plot_scatter":    _plot_scatter,
        "plot_histogram":  _plot_histogram,
        "plot_pie":        _plot_pie,
        "plot_heatmap":    _plot_heatmap,
        "none":            _no_tool,
    }

    if tool not in REGISTRY:
        return ToolResult(
            success=False,
            error=f"Unknown tool '{tool}'.",
            explanation=explanation
        )

    try:
        result             = REGISTRY[tool](df, params)
        result.explanation = explanation
        return result
    except KeyError as e:
        missing = e.args[0] if e.args else ""
        # A parameter the model left out raised the same KeyError as a wrong
        # column, and was reported as "Column not found: 'value'".
        if isinstance(missing, str) and missing not in df.columns and missing not in (
                str(v) for v in (params or {}).values()):
            return ToolResult(
                success=False,
                error=f"The request was missing '{missing}' for '{tool}'.",
                explanation=explanation)
        return ToolResult(
            success=False,
            error=f"Column not found: {e}. Available: {list(df.columns)}",
            explanation=explanation
        )
    except (chart_engine.ChartError, FilterError) as e:
        return ToolResult(success=False, error=str(e), explanation=explanation)
    except Exception as e:
        return ToolResult(
            success=False,
            error=f"Error: {str(e)}",
            explanation=explanation
        )


# ── DATA TOOLS ────────────────────────────────────────────

_WHAT = {"sum": "total", "mean": "average", "median": "median", "count": "count of",
         "max": "highest", "min": "lowest"}


def _aggregate(df, p):
    grp = p["group_col"]
    val = p["value_col"]
    agg = p.get("agg_func", "sum")
    # The model chooses this string and pandas looks it up by name, so it
    # is held to the functions the prompt offers.
    if agg not in _WHAT:
        return ToolResult(success=False, error=f"Unsupported aggregation '{agg}'")
    res    = chart_engine.aggregate(df, grp, val, agg)
    period = res.attrs.get("period")
    text   = _finding(df, res, grp, val, agg)
    # The latest periods, or the highest groups.
    latest = period or res.attrs.get("in_time")
    shown  = res.tail(15) if latest else res.head(15)
    more   = f"- … and {len(res) - 15:,} {'before that' if latest else 'more'}\n" if len(res) > 15 else ""
    lines  = [f"- {_group(g, period)}: {fmt(v)}\n" for g, v in zip(shown[grp], shown[val])]
    listed = (more + "".join(lines)) if latest else ("".join(lines) + more)
    return ToolResult(success=True, text_output=(text + "\n\n" + listed).strip(), dataframe=res)


def _group(g, period=None) -> str:
    """A group's name as a reader writes it: March 2024, 9 and not 9.0."""
    if period:
        return chart_engine.period_name(g, period)
    return "{:,.10g}".format(g) if isinstance(g, float) else str(g)


def _finding(df, res, grp, val, agg) -> str:
    """What the figures per group say, as an analyst would lead with it."""
    if len(res) < 2:
        return ""
    what, period = _WHAT[agg], res.attrs.get("period")
    if period:
        def at(row):
            return "{} {} {}".format(fmt(row[val]), "on" if period == "day" else "in",
                                     _group(row[grp], period))
        first, last, top = res.iloc[0], res.iloc[-1], res.loc[res[val].idxmax()]
        named = f"The {what} {val} per {period}"
        move = series_move(res[val])
        if move and move.ends > 1:
            by = "" if move.pct is None else f" {move.pct:.0f}%"
            text = (f"{named} **{'rose' if move.last > move.first else 'fell'}{by}**: "
                    f"{fmt(move.first)} on average over the first {move.ends} {period}s, "
                    f"{fmt(move.last)} over the last {move.ends}. Its highest is {at(top)}.")
        elif move or len(res) < 4:
            text = (f"{named} went from **{at(first)}** to **{at(last)}**, "
                    f"with its highest, {at(top)}.")
        else:
            low = res.loc[res[val].idxmin()]
            text = f"{named} shows no clear trend: it ranged from **{at(low)}** to **{at(top)}**."
        left_out = res.attrs.get("left_out")
        return text + (f" ({left_out[0].upper()}{left_out[1:]}.)" if left_out else "")
    top, low = res.loc[res[val].idxmax()], res.loc[res[val].iloc[::-1].idxmin()]
    of = "" if is_categorical_like(df[grp]) else f"{grp} "          # "quantity 9", not "9"
    text = (f"**{of}{_group(top[grp])}** has the highest {what} {val} ({fmt(top[val])}) and "
            f"**{of}{_group(low[grp])}** the lowest ({fmt(low[val])}), across {len(res):,} "
            f"{grp} groups.")
    p_val = _groups_differ_p(df, grp, val, agg)
    if p_val is not None and p_val >= 0.05:
        # The ranking was stated as a finding however small the gaps.
        text += (f" The gaps are within what chance produces (p={p_val:.2f}), so "
                 f"this order should not be relied on.")
    return text


def _groups_differ_p(df, grp, val, agg):
    """p-value for "the groups differ" on the quantity the ranking used:
    values per row for mean/median/max/min, row counts for count, either for
    a sum (a total is rows × value per row). None when it cannot be tested."""
    from scipy import stats as sc
    sub = df[[grp, val]].dropna() if agg != "count" else df[[grp]].dropna()
    tests = []
    try:
        if agg in ("count", "sum"):
            counts = sub[grp].value_counts()
            if len(counts) >= 2:
                tests.append(float(sc.chisquare(counts.values).pvalue))
        if agg != "count" and pd.api.types.is_numeric_dtype(sub[val]):
            groups = [g[val].values for _, g in sub.groupby(grp) if len(g) >= 3]
            if len(groups) >= 2:
                tests.append(float(sc.kruskal(*groups).pvalue))
    except ValueError:
        return None
    if not tests:
        return None
    return min(1.0, min(tests) * len(tests))          # Bonferroni over the two


_OPERATORS = {">": "gt", "<": "lt", ">=": "gte", "<=": "lte", "==": "eq", "=": "eq",
              "!=": "ne", "contains": "contains"}


def _filter(df, p):
    col, op, val = p["column"], p["operator"], p["value"]
    if op not in _OPERATORS:
        return ToolResult(success=False, error=f"Unknown operator: {op}")
    try:
        filtered = df[matches(df[col], _OPERATORS[op], val)]
    except (TypeError, ValueError, OverflowError) as e:
        if isinstance(e, FilterError):
            raise
        kind = "dates" if pd.api.types.is_datetime64_any_dtype(df[col]) else "numbers"
        raise FilterError(f"{col} holds {kind}, and '{val}' is not one.") from e
    share = len(filtered) / max(len(df), 1) * 100
    return ToolResult(
        success=True,
        text_output=(f"**{len(filtered):,}** of {len(df):,} rows ({share:.0f}%) have "
                     f"{col} {op} {val}."),
        dataframe=filtered
    )


def _top_n(df, p):
    col = p["sort_col"]
    n   = int(p.get("n", 10))
    asc = bool(p.get("ascending", False))
    res = df.sort_values(col, ascending=asc).head(n)
    text = f"The {len(res):,} rows with the {'lowest' if asc else 'highest'} {col}"
    if len(res) and pd.api.types.is_numeric_dtype(res[col]):
        text += f", from {fmt(res[col].iloc[0])} to {fmt(res[col].iloc[-1])}"
    return ToolResult(success=True, text_output=text + ".", dataframe=res)


def _describe_col(df, p):
    name  = p["column"]
    s     = df[name]
    c     = s.dropna()
    blank = len(s) - len(c)
    tail  = f" {blank:,} rows are blank." if blank else ""
    if pd.api.types.is_datetime64_any_dtype(s) and len(c):
        text = (f"{name} runs from **{c.min().date()}** to **{c.max().date()}** "
                f"({c.nunique():,} different dates).")
    elif pd.api.types.is_numeric_dtype(s) and len(c):
        q1, med, q3 = (float(v) for v in c.quantile([0.25, 0.5, 0.75]))
        text = (f"A typical {name} is **{fmt(med)}** (the median); half the rows lie "
                f"between {fmt(q1)} and {fmt(q3)}, and the full range is {fmt(c.min())} to "
                f"{fmt(c.max())}.")
        if med and abs(c.mean() - med) / abs(med) > 0.1:
            higher = c.mean() > med
            text += (f" The average, {fmt(c.mean())}, is {'higher' if higher else 'lower'}: the "
                     f"{'large' if higher else 'small'} values lie further from the middle.")
    elif len(c):
        vc = c.value_counts()
        text = (f"{name} has {len(vc):,} different values; the most common is "
                f"**{vc.index[0]}** ({vc.iloc[0] / len(c) * 100:.0f}% of rows).")
        if len(vc) > 1:
            text += " Next: " + ", ".join(
                f"{k} ({v / len(c) * 100:.0f}%)" for k, v in vc.iloc[1:5].items()) + "."
    else:
        text = f"{name} is empty."
    return ToolResult(success=True, text_output=text + tail)


def _correlation(df, p):
    a, b      = p["col_a"], p["col_b"]
    for c in (a, b):
        if is_categorical_like(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]):
            raise chart_engine.ChartError(
                f"A correlation is between two numbers, and {c} does not hold numbers. Ask for "
                f"an average by {c} instead.")
    if a == b:
        raise chart_engine.ChartError("A column always moves with itself: pick two different ones.")
    both      = df[[a, b]].dropna()
    n         = len(both)
    if n < 3 or both[a].nunique() < 2 or both[b].nunique() < 2:
        # A constant or near-empty column gave r = nan, which fell through
        # every comparison to "move in opposite directions slightly".
        return ToolResult(success=True, text_output=(
            f"A correlation between {a} and {b} cannot be measured: one of them has "
            f"fewer than two different values on the {n:,} rows where both are filled."))
    # Rank correlation, as the pages and the report quote it. Pearson's gave
    # the same two columns a second figure.
    from app.engines.domains.base import correlation, from_one_to_the_next
    r, p_val, n, pair = correlation(df, a, b)
    over = from_one_to_the_next(pair)
    why  = (" Their changes are compared, because two lines that both rise over time look alike "
            "whatever they are about." if over else "")
    if n < 10:
        # Three points in a row are in order one time in three by chance.
        text = (f"There is no reliable link between {a} and {b} in this data: {n:,} rows are "
                f"too few to tell one from chance (r = {r:.2f}).")
    elif p_val >= 0.05:
        # r = 0.45 on five rows is chance; the size alone was reported.
        text = (f"There is no reliable link between {a} and {b} in this data"
                f"{over and ' in how they change' + over} "
                f"(r = {r:.2f}, p = {p_val:.2f}, {n:,} rows).{why}")
    elif abs(r) < 0.2:
        text = (f"{a} and {b} are barely related in this data (r = {r:.2f}, "
                f"{n:,} rows).")
    else:
        how = "closely" if abs(r) > 0.7 else "somewhat" if abs(r) > 0.4 else "slightly"
        way = "rise together" if r > 0 else "move in opposite directions"
        text = (f"{a} and {b} {way} {how}{over} (r = {r:.2f}, {n:,} rows). That is a link, "
                f"not proof that one causes the other.{why}")
    return ToolResult(success=True, text_output=text)


def _count_values(df, p):
    vc             = df[p["column"]].value_counts()
    counts         = vc.head(20).reset_index()
    counts.columns = [p["column"], "count"]
    text = (f"{p['column']} has {len(vc):,} different values; **{vc.index[0]}** is the most "
            f"common ({vc.iloc[0]:,} rows)." if len(vc) else f"{p['column']} is empty.")
    return ToolResult(success=True, text_output=text, dataframe=counts)


# ── CHART TOOLS ───────────────────────────────────────────
# Each chart comes with the sentence its figures support. The model's own
# line is written before they are known.

def _figures_for(df, p, x, y):
    """(figures per group, their name, the chart's title) for a chart of `y`
    by `x`. Without a stated way to combine rows, they are added up only when
    a total means something: a bar chart of unit prices showed their sum."""
    if not y:
        y  = "records" if x != "records" else "rows"
        df = pd.DataFrame({x: df[x], y: 1})
        agg, name = "count", "Records"
    else:
        agg = p.get("agg")
        if agg not in _WHAT:
            agg = ("count" if is_categorical_like(df[y]) else "sum" if is_additive(y) else "mean")
        name = f"{_WHAT[agg]} {y}"
        name = name[0].upper() + name[1:]
    res = chart_engine.aggregate(df, x, y, agg)
    return df, res, y, agg, name, f"{name} by {res.attrs.get('period') or x}"


def _plot_bar(df, p):
    x = p["x"]
    df, res, y, agg, name, title = _figures_for(df, p, x, p.get("y"))
    text = _finding(df, res, x, y, agg)
    if not res.attrs.get("period") and len(res) > chart_engine.MAX_BARS:
        late = res.attrs.get("in_time")
        left_out = f"{chart_engine.MAX_BARS} {'latest' if late else 'highest'} of {len(res):,}"
        res = res.tail(chart_engine.MAX_BARS) if late else res.head(chart_engine.MAX_BARS)
        res.attrs["left_out"] = left_out
    return ToolResult(success=True, text_output=text,
                      figure=chart_engine.make_bar(res, x, y, title, name))


def _plot_line(df, p):
    x, y = p["x"], p["y"]
    if x != y and not is_categorical_like(df[x]) and not pd.api.types.is_datetime64_any_dtype(
            df[x]) and df[x].nunique() > 200:
        return _plot_scatter(df, p)          # a line through every record is a scribble
    df, res, y, agg, name, title = _figures_for(df, p, x, y)
    return ToolResult(success=True, text_output=_finding(df, res, x, y, agg),
                      figure=chart_engine.make_line(res, x, y, title, name=name))


def _plot_scatter(df, p):
    x, y, color = p["x"], p["y"], p.get("color") or None
    figure = chart_engine.make_scatter(df, x, y, color if color in df.columns else None,
                                       f"{y} against {x}")
    numbers = x != y and not any(is_categorical_like(df[c]) or
                                 pd.api.types.is_datetime64_any_dtype(df[c]) for c in (x, y))
    text = _correlation(df, {"col_a": x, "col_b": y}).text_output if numbers else None
    return ToolResult(success=True, text_output=text, figure=figure)


def _plot_histogram(df, p):
    col, bins = p["column"], p.get("nbins")
    bins = min(max(int(bins), 1), 200) if isinstance(bins, (int, float)) else 30
    about = _count_values if is_categorical_like(df[col]) else _describe_col
    return ToolResult(success=True, text_output=about(df, {"column": col}).text_output,
                      figure=chart_engine.make_histogram(df, col, bins, f"Distribution of {col}"))


def _plot_pie(df, p):
    x, y = p["names_col"], p.get("values_col")
    if y and not is_categorical_like(df[y]) and (
            not is_additive(y) if p.get("agg") not in _WHAT else p["agg"] not in ("sum", "count")):
        bar = _plot_bar(df, {**p, "x": x, "y": y})
        bar.text_output = (f"{y} does not add up to a whole that could be shared out, so this is "
                           f"a bar chart. " + (bar.text_output or ""))
        return bar
    df, res, y, agg, name, title = _figures_for(df, p, x, y)
    whole, top = float(res[y].sum()), res.iloc[0]
    named = "records" if name == "Records" else f"{_WHAT[agg]} {y}"
    text = (f"**{_group(top[x])}** has the largest share of {named}: {top[y] / whole * 100:.0f}%."
            if whole else "")
    return ToolResult(success=True, text_output=text,
                      figure=chart_engine.make_pie(res, x, y, title))


def _plot_heatmap(df, p):
    from app.engines.chart_exporter import _measures
    from app.engines.domains.base import correlations
    from app.engines.story_engine import is_obvious_pair
    cols   = _measures(df)[:12]
    figure = chart_engine.make_heatmap(df, cols)
    linked = [e for e in correlations(df, min_r=0.2, of=cols) if e["significant"]]
    told   = [e for e in linked if not is_obvious_pair(e["col_a"], e["col_b"])
              and abs(e["r"]) < 0.99]
    text   = ("The closest link that does not follow from what the columns are is between "
              "{col_a} and {col_b} (r = {r:.2f}).".format(**told[0]) if told else
              "The only measures that move together are ones that follow from each other, such as "
              "{col_a} and {col_b}.".format(**linked[0]) if linked else
              "No two of these measures move together enough to matter.")
    return ToolResult(success=True, text_output=text, figure=figure)


def _no_tool(df, p):
    return ToolResult(
        success=True,
        text_output=("I couldn't match that to this data. Try naming the columns, for "
                     "example \"average salary by department\".")
    )
