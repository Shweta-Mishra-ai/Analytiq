import logging
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Any
from app.engines import chart_engine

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
        return ToolResult(
            success=False,
            error=f"Column not found: {e}. Available: {list(df.columns)}",
            explanation=explanation
        )
    except Exception as e:
        return ToolResult(
            success=False,
            error=f"Error: {str(e)}",
            explanation=explanation
        )


# ── DATA TOOLS ────────────────────────────────────────────

def _aggregate(df, p):
    grp = p["group_col"]
    val = p["value_col"]
    agg = p.get("agg_func", "sum")

    res  = df.groupby(grp)[val].agg(agg).reset_index()
    res  = res.sort_values(val, ascending=False)
    text = f"**{agg.capitalize()} of `{val}` by `{grp}`:**\n"
    for _, row in res.head(15).iterrows():
        text += f"- **{row[grp]}**: {row[val]:,.2f}\n"
    return ToolResult(success=True, text_output=text, dataframe=res)


def _filter(df, p):
    col = p["column"]
    op  = p["operator"]
    val = p["value"]

    if op == ">":        mask = df[col] > float(val)
    elif op == "<":      mask = df[col] < float(val)
    elif op == "==":     mask = df[col].astype(str) == str(val)
    elif op == "!=":     mask = df[col].astype(str) != str(val)
    elif op == "contains":
        mask = df[col].astype(str).str.contains(str(val), case=False, na=False)
    else:
        return ToolResult(success=False, error=f"Unknown operator: {op}")

    filtered = df[mask]
    return ToolResult(
        success=True,
        text_output=f"**{len(filtered):,} rows** match `{col} {op} {val}`.",
        dataframe=filtered
    )


def _top_n(df, p):
    col = p["sort_col"]
    n   = int(p.get("n", 10))
    asc = bool(p.get("ascending", False))
    res = df.sort_values(col, ascending=asc).head(n)
    return ToolResult(
        success=True,
        text_output=f"**Top {n} rows by `{col}`:**",
        dataframe=res
    )


def _describe_col(df, p):
    s     = df[p["column"]]
    lines = [
        f"**Column: `{p['column']}`**",
        f"- Type: `{s.dtype}`",
        f"- Non-null: {s.notna().sum():,} / {len(s):,}",
        f"- Unique values: {s.nunique():,}",
    ]
    if pd.api.types.is_numeric_dtype(s):
        c = s.dropna()
        lines += [
            f"- Mean: {c.mean():,.2f}",
            f"- Median: {c.median():,.2f}",
            f"- Std Dev: {c.std():,.2f}",
            f"- Min: {c.min():,} | Max: {c.max():,}",
        ]
    else:
        top5 = s.value_counts().head(5)
        lines.append(f"- Top values: {', '.join(str(v) for v in top5.index.tolist())}")
    return ToolResult(success=True, text_output="\n".join(lines))


def _correlation(df, p):
    from app.engines.statistics import correlation_strength, correlation_table
    both      = df[[p["col_a"], p["col_b"]]].dropna()
    r         = correlation_table(both, both.columns).iloc[0, 1]
    strength  = correlation_strength(r)
    direction = "positive" if r > 0 else "negative"
    return ToolResult(
        success=True,
        text_output=(
            f"**Correlation: `{p['col_a']}` & `{p['col_b']}`**\n\n"
            f"r = **{r:.3f}** — {strength} {direction} correlation."
        )
    )


def _count_values(df, p):
    counts         = df[p["column"]].value_counts().head(20).reset_index()
    counts.columns = [p["column"], "count"]
    return ToolResult(
        success=True,
        text_output=f"**Value counts for `{p['column']}`:**",
        dataframe=counts
    )


# ── CHART TOOLS ───────────────────────────────────────────

# What one figure for a whole period can be, and what to call it.
_PER_PERIOD = {"sum": "total", "mean": "average", "median": "median",
               "max": "highest", "min": "lowest", "count": "number"}


def _plot_bar(df, p):
    return ToolResult(success=True,
        figure=chart_engine.make_bar(df, p["x"], p["y"], p.get("title", "")))

def _plot_line(df, p):
    x, y, title = p["x"], p["y"], p.get("title", "")
    if (pd.api.types.is_datetime64_any_dtype(df[x])
            and pd.api.types.is_numeric_dtype(df[y])
            and df[x].duplicated().any()):
        # Several rows share a date. A line through every one of them goes
        # up and down between the orders of a single day and shows no
        # trend at all, so it is one figure for each period.
        from app.engines import periods
        from app.engines.chart_exporter import _agg_for_metric
        grain = p.get("grain") or periods.for_a_chart(df[x])
        how = p.get("agg_func") or _agg_for_metric(str(y), df[y])[0]
        if grain in periods.GRAINS and how in _PER_PERIOD:
            each, left_out = periods.grouped(df[x], df[y], grain, how)
            if len(each) >= 2:
                said = "{} of {}, by {}".format(
                    _PER_PERIOD[how].capitalize(), y, grain)
                note = said + "."
                if left_out:
                    note += " Left out as only partly in the file: {}.".format(
                        ", ".join(left_out))
                frame = pd.DataFrame({x: each.index, y: each.to_numpy()})
                return ToolResult(success=True, text_output=note,
                                  figure=chart_engine.make_line(
                                      frame, x, y, title or said))
    return ToolResult(success=True,
        figure=chart_engine.make_line(df, x, y, title))

def _plot_scatter(df, p):
    return ToolResult(success=True,
        figure=chart_engine.make_scatter(df, p["x"], p["y"], p.get("color"), p.get("title", "")))

def _plot_histogram(df, p):
    return ToolResult(success=True,
        figure=chart_engine.make_histogram(df, p["column"], int(p.get("nbins", 30)), p.get("title", "")))

def _plot_pie(df, p):
    return ToolResult(success=True,
        figure=chart_engine.make_pie(df, p["names_col"], p["values_col"], p.get("title", "")))

def _plot_heatmap(df, p):
    return ToolResult(success=True,
        figure=chart_engine.make_heatmap(df))

def _no_tool(df, p):
    return ToolResult(
        success=True,
        text_output="I couldn't find a matching analysis. Try rephrasing your question."
    )
