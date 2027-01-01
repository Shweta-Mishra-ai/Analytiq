"""
api/charts.py — Power BI-style dashboard endpoints.
Every endpoint accepts a `filters` list so all tiles cross-filter together.
Charts are returned as Plotly JSON (rendered by react-plotly on the frontend).
"""
from __future__ import annotations
import logging
import math

from typing import List, Literal, Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.engines import chart_engine
from app.services.auth import current_owner
from app.services.dataset_store import store
from app.services.filters import FilterError, apply_filters, field_catalog
from app.services.serialize import to_jsonable

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/charts", tags=["charts"])


class FilterSpec(BaseModel):
    column: str
    op: str = "eq"
    value: object = None


class ChartRequest(BaseModel):
    type: str                       # bar|line|area|scatter|histogram|pie|heatmap|rate|table
    x: Optional[str] = None
    y: Optional[str] = None
    color: Optional[str] = None
    # A closed set: the value is looked up as a pandas method by name, so an
    # open string let a request call arbitrary resampler/groupby attributes.
    agg: Literal["sum", "mean", "count", "median", "min", "max"] = "sum"
    nbins: int = Field(30, ge=1, le=500)
    top_n: int = Field(20, ge=1, le=1000)
    title: str = ""
    filters: List[FilterSpec] = Field(default_factory=list)
    # Drawn from the table with amounts of different kinds in columns of their
    # own, as the opening tiles are chosen.
    apart: bool = False


class FiltersBody(BaseModel):
    filters: List[FilterSpec] = Field(default_factory=list)


def _df(owner: str, ds_id: str, filters: List[FilterSpec] | None = None) -> pd.DataFrame:
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    try:
        return apply_filters(df, [f.model_dump() for f in (filters or [])])
    except FilterError as e:
        raise HTTPException(422, str(e))


def _apart(owner: str, ds_id: str, filters: List[FilterSpec] | None = None) -> pd.DataFrame:
    """The rows the filters leave, read as the report reads them: income and
    expenses, actual and budget each in a column of its own."""
    from app.engines.domains.kinds import apart
    df = _df(owner, ds_id, filters)
    return apart(df, _df(owner, ds_id) if filters else None)[0]


@router.get("/{ds_id}/fields")
def fields(ds_id: str, owner: str = Depends(current_owner)):
    df = _df(owner, ds_id)
    return {"fields": field_catalog(df)}


@router.post("/{ds_id}/kpis")
def kpis(ds_id: str, body: FiltersBody, owner: str = Depends(current_owner)):
    """Headline figures for the current filters.

    A measure is totalled only when adding it up means something (revenue,
    units, hours); salary, age or a score is averaged. The cards used to
    read "Σ age" and "Σ tenure_years" — sums nobody can use.
    """
    from app.engines.chart_exporter import _label, _measures, _mid, _outcome, fmt, is_additive
    rows = len(_df(owner, ds_id, body.filters))
    df = _apart(owner, ds_id, body.filters)
    business, period = _scorecard_cards(df, _apart(owner, ds_id) if body.filters else None)
    if business:
        return {"kpis": to_jsonable(business), "period": period}
    cards = [{"label": "Rows", "value": rows, "format": "int",
              "sub": "after filters" if body.filters else "in the dataset"}]
    out = _outcome(df) if len(df) else None
    if out:
        col, y, event = out
        cards.append({"label": "{} rate".format(_label(col)),
                      "value": round(float(y.mean()) * 100, 1), "format": "pct",
                      "sub": "{:,} of {:,} are '{}'".format(int(y.sum()), int(y.notna().sum()), event)})
    # Ranked measures first; then any other number that is not an identifier
    # or a flag (a constant revenue column still has a total).
    from app.engines.domains.base import measure_columns
    ranked = _measures(df)
    rest = [c for c in measure_columns(df)
            if c not in ranked and (not out or c != out[0])]
    # Six cards fill one row on a wide screen: rows, the outcome rate when
    # there is one, the leading measures, and missing values.
    for col in (ranked + rest)[:3 if out else 4]:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if not len(s):
            continue
        if is_additive(col):
            cards.append({"label": "Total {}".format(_mid(_label(col))),
                          "value": float(s.sum()), "format": "num",
                          "sub": "average {}".format(fmt(float(s.mean())))})
        else:
            cards.append({"label": "Average {}".format(_mid(_label(col))),
                          "value": float(s.mean()), "format": "num",
                          "sub": "median {}".format(fmt(float(s.median())))})
    missing = round(float(df.isna().mean().mean()) * 100, 1) if df.size else 0.0
    cards.append({"label": "Missing values", "value": missing, "format": "pct",
                  "sub": "of all cells"})
    return {"kpis": to_jsonable(cards)}


_CARD_ORDER = ("Revenue", "Deal value", "Spend", "Amount", "Profit", "Profit margin", "Orders",
               "Records", "Months", "Quarters", "Years", "Average order value",
               *("{} per {}".format(what, each) for what in ("Revenue", "Deal value", "Spend", "Amount")
                 for each in ("record", "month", "quarter", "year")),
               "Average discount",
               "Customers", "Units")


def _compact(v: float) -> str:
    """565,528 → 565.5K, as the cards print their own figures."""
    a = abs(v)
    if a >= 1e6:
        return "{:.1f}M".format(v / 1e6)
    if a >= 1e4:
        return "{:.1f}K".format(v / 1e3)
    return "{:,.4g}".format(v)


def _scorecard_cards(df: pd.DataFrame, whole: pd.DataFrame = None):
    """The report's headline measures as cards, each with its change on the
    prior period, so the dashboard and the PDF state the same figures. Empty
    when the data has no revenue-like measure."""
    from app.engines.scorecard import build_scorecard, period_bounds
    from app.services.columns import event_date
    try:
        bounds = None
        if whole is not None:
            date = event_date(whole)
            if date is not None:
                bounds = period_bounds(whole[date])
        sc = build_scorecard(df, bounds, filtered=whole is not None)
    except Exception:
        logger.warning("scorecard for KPI cards failed", exc_info=True)
        return [], ""
    if not sc.metrics:
        return [], ""
    by = {m.label: m for m in sc.metrics}
    cards = []
    # How much of its plan was reached comes right after the amount itself; a
    # file about nothing else shows all it has.
    plan = [m.label for m in sc.metrics if m.label.endswith((" reached", " used"))]
    order = [*_CARD_ORDER[:4], *plan, *_CARD_ORDER[4:]] if sc.revenue_col else list(by)
    for label in order:
        m = by.get(label)
        if m is None:
            continue
        card = {"label": label,
                "value": round(m.value * 100, 1) if m.kind == "pct" else m.value,
                "format": "pct" if m.kind == "pct" else ("int" if m.kind == "count" else "num"),
                "sub": sc.period if sc.has_comparison else "all records"}
        ch = m.change
        if ch is not None:
            card["delta"] = round(ch, 1) + 0.0                 # never "-0.0"
            card["delta_unit"] = "pp" if m.kind == "pct" else "%"
            way = m.way
            card["delta_good"] = (ch > 0) == (way > 0) if way and abs(ch) >= 0.05 else None
        if ch is not None or m.prior and math.isfinite(m.prior):
            prior = ("{:.1f}%".format(m.prior * 100) if m.kind == "pct" else _compact(m.prior))
            card["sub"] = ("vs {} {}".format(prior, sc.prior_period if sc.prior_period.startswith(
                               ("last ", "the ")) else "in " + sc.prior_period) if sc.beside else
                           "vs {} prior {}".format(prior, sc.prior_period.split(" to ")[0])
                           if " to " in sc.prior_period else
                           "vs {} in the {}".format(prior, sc.prior_period))
        if label in sc.sources:
            # Which column the figure is computed from ("Revenue is the
            # total of 'Sales'."), as the PDF's scorecard states it.
            card["source"] = sc.sources[label]
        if label in ("Profit", "Profit margin") and sc.profit_coverage < 0.98:
            card["sub"] += " · recorded on {:.0f}% of rows".format(sc.profit_coverage * 100)
        cards.append(card)
        if len(cards) == 6:
            break
    period = ("" if not sc.has_comparison else
              "{} against {}".format(sc.period, sc.prior_period) if sc.beside else
              "{} against the {} before".format(sc.period, sc.prior_period.split(" to ")[0])
              if " to " in sc.prior_period else
              "{} against the {}".format(sc.period, sc.prior_period))
    return cards, period


def auto_tiles(df: pd.DataFrame) -> List[dict]:
    """The dashboard's opening tiles, chosen the way the report's charts are:
    an outcome as a rate, a measure totalled only when that means something
    and averaged otherwise, a trend only over a date things happened on (not
    a hire or birth date), and a correlation grid only when something
    correlates. The tiles used to sum the first numeric column — salary,
    tenure — by the first text column and draw a pie of the sums.
    """
    from app.engines.chart_exporter import (_event_date, _group_column, _label,
                                            _measures, _mid, _outcome, is_additive)
    from app.engines.domains.totals import earlier, parts_of
    from app.services.columns import period_column, summary_of
    # Of "Sales 2023" and "Sales 2024" the later one.
    past = earlier(df)
    measures = _measures(df)
    measures = [m for m in measures if m not in past] or measures
    out = _outcome(df)
    # The outcome is what the tiles break down, never a way to group it:
    # "Attrition rate by attrition" is 0% and 100%.
    skip = (out[0],) if out else ()
    group = _group_column(df, exclude=skip)
    second = _group_column(df, exclude=skip + (group,)) if group else None
    date = _event_date(df)
    if out:
        measures = [m for m in measures if m != out[0]]

    def agg(m):
        return "sum" if is_additive(m) else "mean"

    def word(m):
        return "Total" if is_additive(m) else "Average"

    def name(col):
        return _mid(_label(col))

    parts = [c for c in parts_of(df) if df[c].nunique() <= 60] if not out and summary_of(df) is None else []
    if parts and measures:
        # A bar for each of the eight cities: how eight totals are
        # distributed is no question.
        alone = any(not df[c].duplicated().any() for c in parts)
        return [{"id": "t{}".format(i), "type": "bar", "x": g, "y": m, "agg": "sum" if alone else agg(m),
                 "title": "{} by {}".format(_label(m) if alone else "{} {}".format(word(m), name(m)), name(g))}
                for i, (m, g) in enumerate([(m, g) for m in measures[:3] for g in parts[:2]][:6], 1)]
    tiles = []
    if out and group:
        tiles.append({"title": "{} rate by {}".format(_label(out[0]), name(group)),
                      "type": "rate", "x": group, "y": out[0]})
    if measures and group:
        m = measures[0]
        tiles.append({"title": "{} {} by {}".format(word(m), name(m), name(group)),
                      "type": "bar", "x": group, "y": m, "agg": agg(m)})
    if measures and date:
        m = measures[0]
        tiles.append({"title": "{} {} over time".format(word(m), name(m)),
                      "type": "line", "x": date, "y": m, "agg": agg(m)})
    elif measures and summary_of(df) is not None and (when := period_column(df)):
        # "Jan", "Q1 2024" or a year as a number: no date, but a line.
        for m in measures[:3]:
            tiles.append({"title": "{} {} by {}".format(word(m), name(m), name(when)),
                          "type": "line", "x": when, "y": m, "agg": agg(m)})
    if out and second:
        tiles.append({"title": "{} rate by {}".format(_label(out[0]), name(second)),
                      "type": "rate", "x": second, "y": out[0]})
    if measures and summary_of(df) is not None:
        # How the totals of 24 months are distributed is no question.
        for m in measures[1:3] if date else []:
            tiles.append({"title": "{} {} over time".format(word(m), name(m)),
                          "type": "line", "x": date, "y": m, "agg": agg(m)})
    elif measures:
        tiles.append({"title": "Distribution of {}".format(name(measures[0])),
                      "type": "histogram", "x": measures[0]})
    if len(measures) > 1 and (second or group):
        m, g = measures[1], second or group
        tiles.append({"title": "{} {} by {}".format(word(m), name(m), name(g)),
                      "type": "bar", "x": g, "y": m, "agg": agg(m)})
    if len(measures) >= 3:
        from app.engines.domains.base import correlations
        if any(e["significant"] for e in correlations(df, min_r=0.3, of=measures[:8])):
            tiles.append({"title": "How the measures relate", "type": "heatmap"})
    for i, t in enumerate(tiles, 1):
        t["id"] = "t{}".format(i)
    return tiles[:6]


@router.get("/{ds_id}/auto-tiles")
def auto_tiles_route(ds_id: str, owner: str = Depends(current_owner)):
    from app.engines.domains.kinds import apart
    df = _df(owner, ds_id)
    read = apart(df)[0]
    # A tile says which table it is drawn from; the page's own charts, made
    # from the columns of the file, are drawn from the file.
    return {"tiles": [dict(t, apart=read is not df) for t in auto_tiles(read)]}


@router.post("/{ds_id}/recommend")
def recommend(ds_id: str, body: FiltersBody, owner: str = Depends(current_owner)):
    """The opening tiles, rendered."""
    df = _apart(owner, ds_id, body.filters)
    charts = []
    for t in auto_tiles(df):
        req = ChartRequest(type=t["type"], x=t.get("x"), y=t.get("y"),
                           agg=t.get("agg", "sum"), title=t["title"])
        try:
            charts.append({"title": t["title"], "figure": _figure(df, req)})
        except HTTPException:
            continue
    return {"charts": charts}


@router.post("/{ds_id}/build")
def build(ds_id: str, req: ChartRequest, owner: str = Depends(current_owner)):
    df = (_apart if req.apart else _df)(owner, ds_id, req.filters)
    if df.empty:
        raise HTTPException(422, "No rows match the current filters")
    if req.type == "table":
        try:
            grouped = (chart_engine.aggregate(df, req.x, req.y, req.agg, req.top_n)
                       if req.x and req.y else df.head(req.top_n))
        except KeyError as e:
            raise HTTPException(422, f"Column not found: {e}")
        except chart_engine.ChartError as e:
            raise HTTPException(422, str(e))
        from app.services.serialize import df_records
        return {"table": df_records(grouped, req.top_n)}
    return {"figure": _figure(df, req)}


def _rate_figure(df: pd.DataFrame, req: ChartRequest):
    """Share of rows with the outcome (left, churned, returned) per group,
    with the overall rate drawn across for reference."""
    from app.engines.predictive import _to_binary
    if not req.x or not req.y:
        raise HTTPException(422, "x and y are required")
    if req.x not in df.columns or req.y not in df.columns:
        raise KeyError(req.x if req.x not in df.columns else req.y)
    coded = _to_binary(df[req.y])
    if coded is None:
        raise HTTPException(422, f"'{req.y}' is not a two-value outcome")
    y, event = coded
    y = y.where(df[req.y].notna())
    tmp = pd.DataFrame({req.x: df[req.x].astype(str).where(df[req.x].notna()), "y": y}).dropna()
    if tmp.empty:
        raise HTTPException(422, f"No rows have both '{req.x}' and '{req.y}'")
    g = tmp.groupby(req.x)["y"].agg(["mean", "size"])
    g = g[g["size"] >= 5].sort_values("mean", ascending=False).head(req.top_n)
    label = "% '{}'".format(event)
    grouped = pd.DataFrame({req.x: g.index, label: (g["mean"] * 100).round(1).values})
    overall = float(tmp["y"].mean() * 100)
    with chart_engine.PLOTLY_LOCK:
        fig = chart_engine.make_bar(grouped, req.x, label, req.title)
        fig.add_hline(y=overall, line_dash="dash", line_color="#94A3B8",
                      annotation_text="overall {:.0f}%".format(overall),
                      annotation_position="top right",
                      annotation_font=dict(size=11, color="#94A3B8"),
                      annotation_bgcolor="rgba(16,18,21,0.85)")
    return fig


def _figure(df: pd.DataFrame, req: ChartRequest) -> dict:
    t = req.type
    try:
        if t == "rate":
            fig = _rate_figure(df, req)
        elif t == "histogram":
            fig = chart_engine.make_histogram(df, req.x or req.y, req.nbins, req.title)
        elif t == "heatmap":
            from app.engines.chart_exporter import _measures
            fig = chart_engine.make_heatmap(df, _measures(df)[:8])
        elif t == "scatter":
            fig = chart_engine.make_scatter(df, req.x, req.y, req.color, req.title)
        elif t in ("bar", "line", "area", "pie"):
            if not req.x or not req.y:
                raise HTTPException(422, "x and y are required")
            if t == "pie" and req.agg not in ("sum", "count"):
                raise HTTPException(
                    422, f"A pie shows shares of a total, and a {req.agg} is not a "
                         f"share of anything — use sum or count, or a bar chart")
            # A pie needs every group: its slices are shares of the whole, so
            # trimming to the top N first would misstate every percentage.
            grouped = chart_engine.aggregate(df, req.x, req.y, req.agg,
                                             None if t == "pie" else req.top_n)
            if t == "bar":
                fig = chart_engine.make_bar(grouped, req.x, req.y, req.title)
            elif t == "pie":
                fig = chart_engine.make_pie(grouped, req.x, req.y, req.title)
            else:
                fig = chart_engine.make_line(grouped, req.x, req.y, req.title, fill=t == "area")
        else:
            raise HTTPException(422, f"Unknown chart type '{t}'")
    except KeyError as e:
        raise HTTPException(422, f"Column not found: {e}")
    except chart_engine.ChartError as e:
        raise HTTPException(422, str(e))
    return chart_engine.as_json(fig)
