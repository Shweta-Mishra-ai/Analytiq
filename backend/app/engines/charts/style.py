"""
engines/charts/style.py — how a chart looks, and what its axes mean.

Split out of chart_exporter.py, which had grown to 1,217 lines covering
three unrelated jobs: how a chart looks, how it is drawn, and which
charts are worth drawing at all. Every change to any of them touched the
same file.

This half is the one that decides presentation: the surface, the axis
labels, the reference lines, how a number is written, and — the part that
is not really styling — which aggregate a metric deserves. Summing a
satisfaction score is meaningless and averaging revenue hides the total,
so `_agg_for_metric` lives here with the naming rules it depends on.
figures.py works out what a chart shows; plots.py draws it.
"""
from __future__ import annotations

import functools
import io
import logging
import math
import os
import re
from contextvars import ContextVar

import matplotlib
matplotlib.use("Agg")                      # no display; PNG bytes only
from matplotlib import font_manager        # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure       # noqa: E402

from app.engines.palette import (          # noqa: E402
    PRINT, SCREEN, SINGLE_DARK, SINGLE_LIGHT)
# A column is called the same thing in the chart as in the text around it.
from app.engines.present import label as _pretty  # noqa: E402
from app.engines.present import words_in as _words_in  # noqa: E402

logger = logging.getLogger(__name__)


# ── The report's own typeface ─────────────────────────────
# A figure set in DejaVu on a page set in Carlito reads as pasted in from
# somewhere else. Registered once, for every figure this process draws.
_FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "..", "..", "..", "assets", "fonts")
_FACE = "DejaVu Sans"
for _name in ("Carlito-Regular.ttf", "Carlito-Bold.ttf"):
    try:
        font_manager.fontManager.addfont(os.path.join(_FONTS, _name))
        _FACE = "Carlito"
    except Exception:
        logger.warning("chart typeface %s is not here; figures fall back",
                       _name)
matplotlib.rcParams["font.family"] = [_FACE, "DejaVu Sans"]
# A price band of "$0 - $50" is a name. Read as mathematics it came out in
# italics without its dollar signs.
matplotlib.rcParams["text.parse_math"] = False


def _is_grouping_column(df, col, max_unique=25) -> bool:
    """True if `col` is a genuine categorical grouping dimension — not an
    ID column that happens to have a 'reasonable' cardinality by coincidence.

    A '2 <= nunique <= max_unique' cardinality check alone isn't enough:
    for a small dataset, a pure ID column (one row per group, e.g.
    EmployeeID with 18 unique values across 18 rows) can land inside that
    window just as easily as a real category with 18 real groups. The
    'pick the column with the biggest between-group spread' selection
    logic then actively PREFERS ID columns, since 1-row groups produce
    artificially extreme min/max spread — this isn't a rare edge case,
    it reproduces on any dataset small enough that len(df) is itself
    under ~30-40 rows.

    Requires actual grouping: on average, each category must cover more
    than one row (nunique meaningfully less than row count), on top of
    the existing absolute-cardinality bound.
    """
    try:
        nun = df[col].nunique(dropna=True)
    except Exception:
        return False
    if not (2 <= nun <= max_unique):
        return False
    # Average group size must be > 1 for this to be a real grouping
    # dimension rather than a near-1:1 identifier.
    if nun > max(len(df) * 0.8, 1):
        return False
    return True



_SCORE_KEYWORDS = {"satisfaction", "rating", "score", "evaluation", "performance",
                   "sentiment", "nps", "csat", "quality", "health", "level", "index"}

# Metrics where TOTALING across a group answers a real question — genuine
# volume/monetary flow, not a per-entity attribute. Everything else defaults
# to mean now (see _agg_for_metric below) since most per-row numeric columns
# in a dataset are attributes of an entity (age, tenure, years-since-X,
# distance, num-of-Y) where a group SUM is meaningless — e.g. 'Total Years
# Since Last Promotion: 1,320' or 'Total Num Companies Worked: 887' say
# nothing interpretable, whereas 'Total Revenue' or 'Total Units Sold' do.
_SUM_KEYWORDS = ("revenue", "sales", "amount", "spend", "quantity",
                 "transaction", "volume", "headcount", "profit", "expense",
                 "expenditure", "budget", "turnover", "total")
# Short enough to turn up inside another word: "discount" is not a count
# and "accountability" is not a cost, so these must be a word of their own.
_SUM_WORDS = {"units", "orders", "count", "counts", "qty", "cost", "costs",
              "cogs", "opex"}
# An amount that is already per something, or a proportion of something.
# "Total Unit Price: 48,220" is the sum of a price list.
_PER_KEYWORDS = ("price", "margin", "percent", "pct", "average", "growth")
_PER_WORDS = {"unit", "per", "avg", "mean", "median", "rate", "ratio",
              "share", "days", "years", "hours", "age"}


def _is_share(series) -> bool:
    """A column of yes and no, kept as 1 and 0. Its average is the share
    of records that said yes, which is how a reader should be told it."""
    try:
        found = set(series.dropna().unique().tolist())
    except Exception:
        return False
    return len(found) == 2 and found <= {0, 1}


def _tick_budget(n_ticks: int, base: int = 14) -> int:
    """How many characters a tick label can take, given how many there are.

    A fixed budget cut "Research & Development" to "Research & De..." on a
    chart with three bars and an inch of room under each. Fewer bars, more
    room.
    """
    if n_ticks <= 3:
        return max(base, 26)
    if n_ticks <= 5:
        return max(base, 20)
    if n_ticks <= 8:
        return max(base, 16)
    return base


def _axis_label(y_col: str, agg_func: str) -> str:
    """Name the axis after what was actually computed."""
    prefix = "Average " if agg_func == "mean" else "Total "
    return prefix + _pretty(y_col)


def _reference_line(df, y_col: str, agg, agg_func: str):
    """The comparison line on a grouped bar chart, and what to call it.

    Taking the mean of the group means gives an average of averages: on
    an income chart with 627, 701 and 142 people in the three groups it
    read 8,311 where the actual average income was 8,583 — and the table
    of the same figures on the same page said 8,583. Averaging a mean
    across groups weights a group of 142 the same as one of 701.
    """
    try:
        if agg_func == "mean":
            return float(df[y_col].mean()), "Overall average"
        # For a summed metric the group totals have no overall mean to
        # compare against; the average group total is the honest line,
        # named as such.
        return float(agg[y_col].mean()), "Average per group"
    except Exception:
        logger.debug("reference line failed for %r", y_col, exc_info=True)
        return float(agg[y_col].mean()), "Average"


def _agg_for_metric(y_col: str, series=None):
    """Single source of truth for how a metric is aggregated across a category.

    Score/rating metrics (0-1 or 1-5 scales) are averaged — a *total* of a
    rating is meaningless. Genuine volume/monetary metrics (revenue, spend,
    units, headcount) are summed — a total answers a real business question.
    Everything else (the common case: per-entity attributes like age, tenure,
    distance, years-since-X) is averaged too, since summing an attribute
    across a group produces a number with no interpretable meaning. BOTH the
    chart renderer AND the pair-selection logic call this, so the category a
    chart highlights can never disagree with the aggregation the narrative
    describes. Given the column as well as its name, a yes/no flag is read
    as a rate whatever it is called. Returns (agg_func, is_score).
    """
    name, words = str(y_col).lower(), _words_in(y_col)
    # "Rating Count" is how many there were, not how good they were.
    if words and words[-1] in ("count", "counts", "qty"):
        return "sum", False
    if any(kw in name for kw in _SCORE_KEYWORDS):
        return "mean", True
    if series is not None and _is_share(series):
        return "mean", False
    if _PER_WORDS.intersection(words) or any(
            kw in name for kw in _PER_KEYWORDS):
        return "mean", False
    added_up = bool(_SUM_WORDS.intersection(words)) or any(
        kw in name for kw in _SUM_KEYWORDS)
    return ("sum" if added_up else "mean"), False


def _look(theme_name: str) -> dict:
    """The surface and inks of a theme, from the palette the page uses.

    Deriving both from one place is what stops a figure being painted
    #0e0f1a and pasted onto a page painted #0B0F14, where it reads as a
    rectangle stuck on rather than part of the report.
    """
    dark = theme_name == "Dark Tech"
    surface = SCREEN if dark else PRINT
    return {
        "paper": surface["surface"], "ink": surface["ink"],
        "soft": surface["ink_soft"], "rule": surface["rule"],
        "quiet": surface["surface_alt"],
        # One measure is one series, and one series wears one colour.
        "mark": SINGLE_DARK if dark else SINGLE_LIGHT,
        "dark": dark,
    }


# The width of the printed column, in inches. A figure drawn at the size
# it is printed keeps its type at the size it was set: drawn at ten inches
# and squeezed into seven, an 8-point label arrived as five and a half.
WIDE = 6.85


class Drawing(bytes):
    """A chart as a PNG that can be drawn again at another height.

    A page with a little less room than a chart wants could only scale
    the picture down, and its type went with it. Drawn again, the bars are
    thinner and the words the size they were.
    """

    least = 0.0             # the shortest it can be drawn, in inches
    _draw = None
    _made: dict = {}

    def at(self, height: float):
        """The same chart at about this many inches, or None."""
        if self._draw is None:
            return None
        # Steps of a twentieth of an inch: a report is laid out twice, and
        # the second time asks for what the first one did.
        step = max(self.least, math.floor(height * 20 + 1e-6) / 20)
        if step not in self._made:
            asked = _HEIGHT.set(step)
            try:
                self._made[step] = self._draw()
            except Exception:
                logger.warning("could not draw a chart at %.2f in", step,
                               exc_info=True)
                self._made[step] = None
            finally:
                _HEIGHT.reset(asked)
        return self._made[step]


# The height a chart is being drawn again at; 0 for the one it likes.
_HEIGHT: ContextVar = ContextVar("chart_height", default=0.0)


def redrawable(make):
    """For a function that draws a chart: what it returns can be drawn
    again, from the same data, at another height."""
    @functools.wraps(make)
    def draw(*args, **kw):
        png = make(*args, **kw)
        if isinstance(png, Drawing) and png._draw is None:
            png._draw = lambda: make(*args, **kw)
            png._made = {}
        return png
    return draw


def _canvas(look: dict, height: float, width: float = WIDE,
            fixed: float = 0.62, least: float = 0.62):
    """A figure and its axes, made without pyplot: that keeps a list of
    open figures for the whole process, and reports are built in threads.

    `fixed` is the part of the height its words take, and `least` how much
    of the rest it can do with.
    """
    shortest = fixed + least * max(height - fixed, 0)
    if _HEIGHT.get():
        height = min(height, max(_HEIGHT.get(), shortest))
    fig = Figure(figsize=(width, height), layout="constrained")
    fig.shortest = shortest
    FigureCanvasAgg(fig)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03)
    fig.patch.set_facecolor(look["paper"])
    ax = fig.add_subplot()
    ax.set_facecolor(look["paper"])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, labelsize=8, colors=look["soft"], pad=4)
    ax.set_axisbelow(True)
    return fig, ax


def reader(values, share: bool = False):
    """One way of writing these numbers, used for all of them.

    "980,000" beside "1.20m" and "9.50" beside "10.2" make the reader do
    the conversion the chart was meant to save.
    """
    if share:
        return lambda v: "{:.1f}%".format(float(v) * 100 + 0.0)
    known = [float(v) for v in values if v == v]
    top = max((abs(v) for v in known), default=0.0)
    for size, short in ((1e9, "bn"), (1e6, "m")):
        if top >= size:
            return lambda v, size=size, short=short: "{:,.2f}{}".format(
                float(v) / size + 0.0, short)
    if top >= 100 or all(v.is_integer() for v in known):
        places = 0
    elif top >= 1:
        places = 1 if top >= 10 else 2
    else:
        places = min(6, max(3, 2 - int(math.floor(math.log10(top)))))
    return lambda v: "{:,.{}f}".format(round(float(v), places) + 0.0, places)


def fig_to_bytes(fig, dpi: int = 200, said: str = "") -> bytes:
    """The figure as a PNG, carrying the sentence that goes with it.

    What a chart shows is text on the page, where it can be read aloud,
    searched and copied. It used to be drawn into the picture as well as
    printed above it. It travels in the file so that whatever places the
    picture, a report or a slide, prints the same words.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi,
                metadata={"Title": said} if said else None)
    png = Drawing(buf.getvalue())
    png.least = float(getattr(fig, "shortest", 0.0))
    return png
