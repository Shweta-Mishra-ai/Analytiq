"""
engines/pdf/data_sections.py — the sections that show the numbers.

Data preparation (including the SQL lineage block), dataset overview,
statistics, BI, chart pages and recommendations.
"""
import logging
import math
import re

from reportlab.lib.units import mm
from reportlab.platypus import TableStyle

logger = logging.getLogger(__name__)

from app.engines import present as _P
from app.engines.domains.base import is_clock
from app.engines.present import (label as _PL, num as _PN, first_step, plain,
                                 truncate as _fit, value as _PV)

from app.engines.pdf.theme import _c
from app.engines.pdf.primitives import (
    Paragraph, _sec, _kpi_row, _narrative_box, _gtable, _facts, _table,
    _panel, _clean, _exhibit, _exhibit_source, _exhibit_label, _figure,
    _note, _numbered, _source_line, Gap, is_id_col,
)
from app.services.dtypes import fields_by_kind


# ══════════════════════════════════════════════════════════
#  DATASET OVERVIEW
# ══════════════════════════════════════════════════════════

# How many measures a table of statistics lists before it turns into an
# extract.
MEASURES = 12


def _dataset_overview(story, s, T, df, profile, CW):
    _sec(story, s, T, "Dataset Overview & Descriptive Statistics",
         "Column breakdown and statistical summary")

    kinds = fields_by_kind(df)
    _gtable(story, T, ["Type", "Count", "Fields"],
            [[name.capitalize(), len(cols),
              _P.join_and([_PL(c) for c in cols], limit=8)]
             for name, cols in kinds.items() if cols],
            [CW*0.18, CW*0.10, CW*0.72])

    if has_measures(df):
        story.append(Paragraph("Descriptive Statistics", s["h3"]))
        _measures_table(story, s, T, df, CW)


def _measures(df) -> list:
    # A row number has an average, and it says nothing; nor does the
    # quartile of a yes and a no.
    return [c for c in fields_by_kind(df)["numeric"]
            if not is_id_col(c, df[c]) and not is_clock(c)
            and df[c].nunique(dropna=True) > 2]


def has_measures(df) -> bool:
    return bool(_measures(df))


def _measures_table(story, s, T, df, CW):
    measures = _measures(df)
    desc = df[measures].describe()
    _gtable(story, T,
            ["Measure", "Mean", "Std dev", "Lowest", "Lower quarter",
             "Median", "Upper quarter", "Highest"],
            [[_PL(c)] + [_PN(desc.loc[stat, c]) for stat in
                         ("mean", "std", "min", "25%", "50%", "75%", "max")]
             for c in measures[:MEASURES]],
            [CW * 0.23] + [CW * 0.11] * 7)
    _further(story, s, len(measures) - MEASURES)

    skewed = []
    for col in measures[:MEASURES]:
        try:
            if abs(float(df[col].skew())) > 1.0:
                skewed.append(_PL(col))
        except Exception:
            logger.debug("skew check failed on %s", col, exc_info=True)
    if skewed:
        _note(story, s,
              "{} {} most of {} values bunched at one end. The median says "
              "what a typical record holds; the mean does not.".format(
                  _P.join_and(skewed, limit=4),
                  "has" if len(skewed) == 1 else "have",
                  "its" if len(skewed) == 1 else "their"))


def _further(story, s, left_out: int):
    if left_out > 0:
        _note(story, s, "{} further {} not listed here.".format(
            left_out, "measure is" if left_out == 1 else "measures are"))


# ══════════════════════════════════════════════════════════
#  STATISTICAL ANALYSIS
# ══════════════════════════════════════════════════════════

def _estimates_block(story, s, T, df, CW):
    """Headline averages with the uncertainty that belongs to them.

    "Average order value is 412" and "412, and on this sample it could
    reasonably be anywhere from 388 to 436" support different decisions.
    A point estimate printed alone invites the reader to treat sampling
    noise as a change worth acting on.
    """
    from app.engines.charts.style import _is_share
    try:
        from app.engines.eda_depth import key_estimates, proportion_with_ci
        estimates = key_estimates(df, max_results=5)
    except Exception:
        logger.warning("estimates block failed", exc_info=True)
        return
    if not estimates:
        return

    def row(e):
        # The average of a yes and a no is the share that said yes, and
        # "Returned: 0.099" is not how anybody says it.
        if _is_share(df[e.column]):
            rate, low, high = proportion_with_ci(
                int(df[e.column].sum()), e.n)
            return ["{} rate".format(_PL(e.column)), "{:.1f}%".format(rate),
                    "{:.1f}% to {:.1f}%".format(low, high),
                    "\u00b1 {:.1f} pp".format((high - low) / 2),
                    _P.count(e.n)]
        write = _alike((e.value, e.ci_low, e.ci_high), e.margin)
        return [_PL(e.column), write(e.value),
                "{} to {}".format(write(e.ci_low), write(e.ci_high)),
                "\u00b1 {}".format(write(e.margin)), _P.count(e.n)]

    _exhibit(story, s, T, "Headline measures and their 95% confidence "
                          "intervals")
    _gtable(story, T, ["Measure", "Mean", "95% confidence interval",
                       "Margin", "Records"], [row(e) for e in estimates],
            [CW * 0.28, CW * 0.16, CW * 0.26, CW * 0.15, CW * 0.15])
    _exhibit_source(story, s, T,
                    "Computed from the submitted dataset; intervals from "
                    "the t distribution, and for rates by Wilson's method.")
    _note(story, s,
          "The interval is the range in which the true average plausibly "
          "sits, given this sample. A difference smaller than the margin is "
          "not evidence of a change.")


def _alike(values, margin):
    """One way of writing a figure, its range and its margin, in which the
    margin is not nothing: "1.23m, 1.23m to 1.23m, \u00b1 0.00m"."""
    from app.engines.charts.style import reader
    write = reader(values)
    if margin > 0 and not re.search("[1-9]", write(margin)):
        places = max(0, -math.floor(math.log10(margin)))
        return lambda v: "{:,.{}f}".format(float(v), places)
    return write


def _stats_section(story, s, T, stats_report, CW):
    if stats_report is None: return
    _sec(story, s, T, "Statistical Analysis",
         "Distribution, normality, correlations")

    # How to read this section. It used to be a warning box shouting in
    # capitals — "NOT causation, NOT magnitude of effect" — which reads
    # as a tool defending itself rather than a document explaining
    # itself, and told a reader without the vocabulary nothing at all.
    story.append(_panel(Paragraph(
        "<b>How to read the figures below.</b> "
        "A correlation describes how closely two columns move together, "
        "and nothing more. An r of \u22120.35 does not mean one column changes "
        "the other by 35%: it means the two share about 12% of their "
        "variation, and that they move in opposite directions when they "
        "move. Neither the direction nor the strength says which one is "
        "the cause — that question cannot be answered from this data "
        "alone, and this report does not attempt it.",
        s["body"]), T["bg_light"]))
    story.append(Gap(2*mm))

    # Distribution summary
    col_stats = getattr(stats_report, "column_stats", {})
    rows = [row for row in (_distribution_row(col, cs)
                            for col, cs in col_stats.items()) if row]
    if rows:
        story.append(Paragraph("Distribution Summary", s["h3"]))
        story.append(Paragraph(
            "Whether each column's values cluster around their average or "
            "trail off to one side. It decides which figure is the fair "
            "one to quote: where the values trail off, the average is "
            "pulled away from what a typical record actually shows, and "
            "the median is the honest summary.", s["intro"]))
        _gtable(story, T,
                ["Measure", "Median", "Mean", "Shape", "Outliers",
                 "Which to quote"],
                rows[:MEASURES],
                [CW * x for x in (0.22, 0.12, 0.12, 0.17, 0.10, 0.27)])
        _further(story, s, len(rows) - MEASURES)

    # Correlations
    corrs = getattr(stats_report, "correlations", [])
    sig = [c for c in corrs if getattr(c, "is_significant", False)
           and abs(c.r) >= 0.15]
    if sig:
        story.append(Paragraph("Relationships Between Columns", s["h3"]))
        rows = [[_PL(c.col_a), _PL(c.col_b), _P.signed(c.r, 2),
                 _p_value(getattr(c, "p_value", 0)),
                 c.strength.capitalize(), "{:.0f}%".format(c.r ** 2 * 100),
                 "Together" if c.r > 0 else "Opposite ways"]
                for c in sig[:6]]
        _gtable(story, T,
                ["Column", "Column", "r", "p", "Strength",
                 "Variation shared", "They move"],
                rows, [CW*x for x in [0.21, 0.21, 0.08, 0.10, 0.13, 0.14,
                                      0.13]])
        if any(getattr(c, "method", "") == "spearman" for c in sig[:6]):
            _note(story, s,
                  "r is Pearson's where both columns are close to a normal "
                  "distribution, and Spearman's rank correlation where one "
                  "of them is not.")
    elif corrs:
        # "Nothing here" is an answer, and a reader who finds no table
        # should not have to wonder whether it was looked at. Why there
        # is nothing differs: on a dozen records even an r of 0.5 is what
        # chance does.
        best = max(corrs, key=lambda c: abs(c.r))
        by_chance = (abs(best.r) >= 0.3
                     and not getattr(best, "is_significant", False))
        story.append(Paragraph("Relationships Between Columns", s["h3"]))
        story.append(Paragraph(
            "{} The closest are {} and {} (r = {}).".format(
                "There are too few records here to tell a link between two "
                "columns from chance." if by_chance else
                "No two of these columns move together closely enough to act "
                "on.",
                _PL(best.col_a), _PL(best.col_b), _P.signed(best.r, 2)),
            s["body"]))


def _p_value(p) -> str:
    """"0.0" is not a probability anybody measured."""
    p = float(p or 0)
    return "< 0.001" if p < 0.001 else "{:.3f}".format(p)


def _distribution_row(col, cs):
    """One measure's shape, and which of its two averages to quote."""
    if getattr(cs, "mean", None) is None:
        return None
    # A column holding one value has no distribution to describe.
    # "Employee Count: Non-normal | approximately symmetric" is three
    # statements about a column of 1s.
    if getattr(cs, "std", None) == 0:
        return None
    # A flag is a rate, not a shape. Describing `won` as "Non-normal |
    # heavily right-skewed | Outliers: 0" was three true statements that
    # told the reader nothing and implied a tail that does not exist.
    if getattr(cs, "is_binary", False):
        lo, hi = getattr(cs, "binary_values", (0.0, 1.0))
        rate = getattr(cs, "binary_rate", None) or 0.0
        return [_PL(col), "\u2014", "\u2014", "Two values", "\u2014",
                "{:g} in {:.1f}% of records, {:g} in the rest".format(
                    hi, rate, lo)]

    skew = getattr(cs, "skewness", None) or 0.0
    side = "high" if skew > 0 else "low"
    if abs(skew) < 0.5:
        shape, quote = "Even", "The mean is a fair summary"
    else:
        shape = ("Long tail of {} values" if abs(skew) >= 1
                 else "Leans to {} values").format(side)
        quote = ("The median: {} {} values pull the mean {}".format(
            "a few" if abs(skew) < 2 else "many unusually", side,
            "up" if skew > 0 else "down"))
    return [_PL(col), _PN(getattr(cs, "median", None)),
            _PN(getattr(cs, "mean", None)), shape,
            _P.count(getattr(cs, "outlier_count_iqr", 0) or 0), quote]


# ══════════════════════════════════════════════════════════
#  BUSINESS INTELLIGENCE
# ══════════════════════════════════════════════════════════

def _bullet(s, T, text):
    return Paragraph(
        '<font color="{}"><b>\u2022</b></font>&nbsp;&nbsp;{}'.format(
            T["accent"], text), s["bl"])


def _bi_section(story, s, T, bi_report, CW):
    if bi_report is None: return
    _sec(story, s, T, "Business Intelligence",
         "Benchmarking, cohort analysis, segment performance")

    brief = getattr(bi_report, "executive_brief", "")
    if brief:
        _narrative_box(story, s, T, brief)

    # Benchmarks
    bms = getattr(bi_report, "benchmarks", [])
    if bms:
        story.append(Paragraph("Benchmarking Summary", s["h3"]))
        rows = [[_PL(bm.column), _PN(bm.mean), _PN(bm.median),
                 _PN(bm.top_10_pct), _PN(bm.bottom_10_pct),
                 bm.benchmark_label.split("—")[0].strip()]
                for bm in bms[:4]]
        _gtable(story, T,
                ["Metric","Mean","Median","Top 10%","Bottom 10%","Variation"],
                rows, [CW*x for x in [0.24,0.13,0.13,0.13,0.13,0.24]])

    # Cohorts
    sig_c = [c for c in getattr(bi_report, "cohorts", [])
             if c.is_significant]
    if sig_c:
        story.append(Paragraph("Significant Cohort Differences", s["h3"]))
        for c in sig_c[:3]:
            story.append(_bullet(s, T, c.interpretation))

    # Key insights
    ki = getattr(bi_report, "key_insights", [])
    if ki:
        story.append(Paragraph("Key Business Insights", s["h3"]))
        for ins in ki[:5]:
            story.append(_bullet(s, T, ins))


# ══════════════════════════════════════════════════════════
#  CHART PAGE
# ══════════════════════════════════════════════════════════

def _chart_page(story, s, T, img_bytes, title, narrative, num, CW,
                source: str = "", df=None, spec=None):
    """One chart, the reading of it, and the figures it was drawn from."""
    after = [Paragraph(p, s["body"]) for p in plain(narrative)]
    if df is not None and spec is not None:
        # The number the chart is about to be given.
        label = _numbered(T, s.get("_exhibit", {"n": 0})["n"] + 1,
                          "{}: the figures".format(title))
        after += _chart_figures(s, T, df, spec, CW, label)
    source = source or "Computed from the submitted dataset."
    if img_bytes:
        try:
            _figure(story, s, T, img_bytes, title, CW, source=source,
                    after=after, toc=True)
            return
        except Exception:
            logger.warning("could not place the chart %r", title,
                           exc_info=True)
    # No picture, and still an exhibit: what is said about it stands.
    _, line = _exhibit_label(s, T, title, toc=True)
    story.extend([line, _source_line(T, source, keep=1), *after,
                  Gap(4 * mm)])


def _chart_figures(s, T, df, spec, CW, label=None) -> list:
    """The numbers the chart was drawn from.

    A bar reaching a little past another bar is a claim the reader has to
    take on trust; the figures beside it are what let them check it, and
    what they will paste into their own deck. It also gives each group's
    row count, which the chart cannot show — a bar built on eleven
    records looks exactly like one built on four hundred.

    The first column is what the bars show. The table gave the mean of
    every group whatever they were, under bars that were totals.
    """
    from app.engines.charts.style import _agg_for_metric, _is_share, reader
    try:
        if spec.kind != "bar" or not spec.metric or not spec.dimension:
            return []
        if spec.metric not in df.columns or spec.dimension not in df.columns:
            return []
        grouped = df.groupby(spec.dimension, observed=True)[spec.metric]
        table = grouped.agg(["sum", "mean", "median", "count"]).dropna()
        if table.empty or len(table) > 15:
            return []
        how, _ = _agg_for_metric(spec.metric, df[spec.metric])
        table = table.sort_values(how, ascending=False)
        overall = float(df[spec.metric].mean())
        total = float(table["sum"].sum())
        share = _is_share(df[spec.metric])

        # A mean and how far it is from the overall one are read together,
        # so they are written to the same place: "6.72" stood beside
        # "\u22120.013".
        number = reader([overall, *table["mean"], *table["median"]],
                        share=share)

        def against(x):
            if share:
                return _P.signed((x - overall) * 100, 1, " pp")
            return _P.signed(x - overall, write=number)

        if how == "sum":
            amount = reader(table["sum"])
            heads = ["Total", "Share", "Mean", "Records"]
            figures = [[amount(r["sum"]),
                        "{:.1f}%".format(r["sum"] / total * 100)
                        if total > 0 else "\u2014",
                        number(r["mean"]), _P.count(r["count"])]
                       for _, r in table.iterrows()]
            note = "Total {} across all groups.".format(amount(total))
        elif share:
            heads = ["Rate", "vs overall", "Records"]
            figures = [[number(r["mean"]), against(r["mean"]),
                        _P.count(r["count"])] for _, r in table.iterrows()]
            note = "Overall rate {}.".format(number(overall))
        else:
            heads = ["Mean", "vs overall", "Median", "Records"]
            figures = [[number(r["mean"]), against(r["mean"]),
                        number(r["median"]), _P.count(r["count"])]
                       for _, r in table.iterrows()]
            note = "Overall mean {}.".format(number(overall))
        first = 0.36
        widths = [CW * first] + [CW * (1 - first) / len(heads)] * len(heads)
        printed = _table(T, [_PL(spec.dimension)] + heads,
                         [[_fit(_PV(name), 40)] + row
                          for name, row in zip(table.index, figures)], widths)
        if label is not None:
            printed.call(label, cut_only=False)
        items = [Gap(2 * mm), printed]
        _note(items, s, "{} A group's figure is only as steady as its "
                        "record count: read the small ones as "
                        "directional.".format(note))
        return items
    except Exception:
        logger.warning("could not tabulate the figures behind %r",
                       getattr(spec, "metric", "?"), exc_info=True)
        return []


# ══════════════════════════════════════════════════════════
#  RECOMMENDATIONS
# ══════════════════════════════════════════════════════════

def plan_of_action(actions, insights=None) -> tuple:
    """What to do as (priority, action, because) rows, most urgent first,
    and after them the good practice that answers no finding."""
    # Rows come from the findings themselves, so the action and the
    # evidence beside it are the pair the engine actually produced. The
    # first attempt matched them on shared words and cited an income
    # finding next to an overtime action — the same guessing that
    # captioned one chart with another chart's narrative.
    ordered, seen = [], set()
    rank = {"critical": 0, "high": 1, "warning": 2}
    for ins in sorted(insights or [],
                      key=lambda i: rank.get(
                          str(getattr(i, "severity", "")).lower(), 3)):
        step = first_step(getattr(ins, "action", ""))
        if not step or _same(step) in seen:
            continue
        seen.add(_same(step))
        severity = str(getattr(ins, "severity", "")).lower()
        ordered.append((
            "CRITICAL" if severity == "critical"
            else "SHORT TERM" if severity in ("high", "warning")
            else "LONG TERM",
            step,
            str(getattr(ins, "problem", "")) or str(getattr(ins, "title", "")),
        ))

    # Then the standalone recommendations. The ones made from a finding
    # carry its title behind a dash; that is the "because", and with it
    # left in the text the same action was listed twice.
    practice = []
    for action in (actions or []):
        # A priority is one only where the action opens with it. The word
        # was looked for anywhere in the text, so an action about
        # "critical roles" was marked critical.
        said = re.match(r"\s*\[(CRITICAL|SHORT TERM|LONG TERM)\]\s*(.*)",
                        str(action), re.S)
        priority, text = said.groups() if said else ("LONG TERM", str(action))
        text, _, because = text.strip().partition(" — addresses: ")
        # "Compare Free against Pro: 3.1x between them" is the finding over
        # again, and it is in the plan as one.
        if _same(text) in seen or (ordered and text.startswith("Compare ")):
            continue
        seen.add(_same(text))
        (ordered if because else practice).append((priority, text, because))

    # Good practice that answers no finding is not part of the plan the
    # findings make: it stood in it with a dash for its reason. It is the
    # plan only where there is no other.
    if not ordered:
        ordered, practice = practice, []
    ordered.sort(key=lambda row: ("CRITICAL", "SHORT TERM",
                                  "LONG TERM").index(row[0]))
    return ordered, practice


def _recommendations(story, s, T, actions, CW, insights=None,
                     title="Recommendations & Action Plan"):
    """The action plan, as something a client can run a meeting from.

    This page used to be a list of sentences: what to do, and nothing
    else. An action with no evidence beside it is an opinion, and one
    with nowhere to write an owner and a date is a suggestion nobody
    picks up. Each row now carries the finding it answers, and leaves the
    two columns only the client can fill.
    """
    _sec(story, s, T, title,
         "Each action, the finding behind it, and space to assign it")

    ordered, practice = plan_of_action(actions, insights)
    if not ordered:
        story.append(Paragraph(
            "No action met the evidence threshold for inclusion. That is a "
            "result rather than an omission: the analysis ran and found "
            "nothing it could recommend on this data alone.", s["body"]))
        return

    table = _table(
        T, ["Priority", "Action", "Because", "Owner", "By when"],
        [[priority, _clean(text),
          _clean(_fit(because, 150)) if because else "\u2014", "", ""]
         for priority, text, because in ordered[:9]],
        [CW * x for x in (0.12, 0.35, 0.31, 0.11, 0.11)], severity_col=0)
    # The two blank columns are meant to be written in, on paper or on
    # screen, so they are boxed rather than left to read as an empty cell
    # someone forgot to fill.
    table.setStyle(TableStyle([
        ("INNERGRID", (3, 1), (-1, -1), 0.4, _c(T["border"])),
        ("BOX",       (3, 1), (-1, -1), 0.4, _c(T["border"])),
        ("TOPPADDING",    (0, 1), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 8),
    ]))
    story.extend([table, Gap(3*mm)])
    _note(story, s,
          "Owner and date are left for you to assign — the analysis can say "
          "what to do and why, not who should do it. {}onfirm with the "
          "people who know the process before acting.".format(
              "Every action rests solely on the dataset provided; c"
              if all(because for _, _, because in ordered[:9]) else "C"))

    if practice:
        story.append(Paragraph("Also worth doing", s["h3"]))
        story.append(Paragraph(
            "Usual for this kind of data, and not tied to one finding "
            "above.", s["intro"]))
        for _, text, _ in practice[:4]:
            story.append(_bullet(s, T, _P.sentence(_clean(text))))


def _same(text: str) -> str:
    """Two wordings of one action, apart from case, spaces and stops."""
    return " ".join(str(text).lower().split()).rstrip(" .")


# ══════════════════════════════════════════════════════════
#  DATA GOVERNANCE
# ══════════════════════════════════════════════════════════

_SENSITIVITY_ORDER = {"special": 0, "direct": 1, "pseudonymous": 2,
                      "quasi-identifier": 3, "none": 4}


def _governance_section(story, s, T, record, CW, integrity=None):
    """What the data is, where it came from, and who it could identify.

    The half of a deliverable a client's data owner asks for, usually
    after the analysis has already been circulated.
    """
    _sec(story, s, T, "Data Governance",
         "Provenance, classification, and re-identification risk")

    facts = [("Source", record.source_file or "Supplied dataset"),
             ("Received", record.ingested_at or "—"),
             ("Scope", "{} rows x {} columns".format(_P.count(record.rows),
                                                     record.columns))]
    if record.retention:
        facts.append(("Retention", record.retention))
    _facts(story, T, [[k, v] for k, v in facts], [CW * 0.26, CW * 0.74])

    # What this classification requires of whoever holds the file.
    if record.obligations:
        story.append(Paragraph("What this means for handling", s["h3"]))
        story.append(_panel([Paragraph(_clean(item), s["body"])
                             for item in record.obligations], T["bg_light"]))
        story.append(Gap(2*mm))

    risk = record.reidentification
    if risk is not None:
        story.append(Paragraph("Re-identification risk", s["h3"]))
        _kpi_row(story, s, T, [
            {"label": "SMALLEST GROUP", "value": "{:,}".format(risk.k_min),
             "sub": "{} sharing a profile".format(risk.unit),
             "color": T["negative"] if risk.k_min < 5 else T["positive"]},
            {"label": "UNIQUE " + risk.unit.upper(),
             "value": "{:,}".format(risk.unique_rows),
             "sub": "{}% of the file".format(risk.unique_pct),
             "color": T["negative"] if risk.unique_pct >= 5
                      else T["positive"]},
            {"label": "RISK", "value": risk.verdict, "sub": "on these fields",
             "color": {"High": T["negative"], "Moderate": T["warning"]}
                      .get(risk.verdict, T["positive"])},
        ], CW)
        story.append(Paragraph(
            "Measured as k-anonymity over {}: how many {} share each "
            "combination of those fields. A group of one is a person who "
            "can be picked out by anyone holding the same facts about them, "
            "whether or not a name column is present.".format(
                _P.join_and([_PL(c) for c in risk.quasi_identifiers],
                            limit=4), risk.unit),
            s["note"]))

    # The data dictionary. Sensitive columns first, because they are what
    # the page is read for.
    if record.dictionary:
        story.append(Paragraph("Data dictionary", s["h3"]))
        ordered = sorted(record.dictionary,
                         key=lambda c: (_SENSITIVITY_ORDER.get(c.sensitivity, 4),
                                        c.name))
        _gtable(story, T,
                ["Field", "Type", "Role", "Sensitivity", "Complete",
                 "Distinct", "Example"],
                [[_clean(col.label), _kind_of(col.dtype), col.role,
                  "\u2014" if col.sensitivity == "none" else
                  '<font color="{}"><b>{}</b></font>'.format(
                      T["negative"] if col.sensitivity in
                      ("direct", "special") else T["warning"],
                      col.sensitivity),
                  "{:.0f}%".format(col.completeness_pct),
                  _P.count(col.distinct),
                  _clean(_fit(col.example, 22))] for col in ordered[:40]],
                [CW * x for x in (0.20, 0.135, 0.11, 0.155, 0.11, 0.095,
                                  0.195)])
        if len(record.dictionary) > 40:
            _note(story, s,
                  "{} further columns are not listed here; the full "
                  "dictionary is available from the API."
                  .format(len(record.dictionary) - 40))

    if record.lineage:
        story.append(Paragraph("What was done to the data", s["h3"]))
        for step in record.lineage[:12]:
            story.append(_bullet(s, T, _clean(str(step))))

    if record.retention_note:
        _note(story, s, _clean(record.retention_note))

    if integrity:
        _integrity_block(story, s, T, integrity, CW)


def _kind_of(dtype) -> str:
    """What a column holds, in words: "int64" is a word for programmers."""
    said = str(dtype).lower()
    for start, words in (("int", "Whole number"), ("uint", "Whole number"),
                         ("float", "Number"), ("bool", "Yes / no"),
                         ("date", "Date"), ("time", "Duration")):
        if said.startswith(start):
            return words
    return "Text"


_VERDICT_WORDING = {
    "intact": ("Verified",
               "The figures in this report were computed from the data as "
               "received. Every change made to it between upload and "
               "analysis is recorded below."),
    "unaccounted": ("Unverified",
                    "The working copy of the data does not match any "
                    "recorded change, so at least one modification was made "
                    "outside the audited path. Treat the figures in this "
                    "report as unconfirmed until the data is re-uploaded."),
    "tampered": ("Audit trail broken",
                 "The record of changes has been edited or truncated since "
                 "it was written. The data itself still matches what was "
                 "received, but its history can no longer be relied on."),
    "compromised": ("Failed",
                    "The stored copy of the uploaded data no longer matches "
                    "the digest taken when it was received. Do not rely on "
                    "any figure in this report."),
    "unverifiable": ("Not tracked",
                     "This dataset predates integrity tracking, so its "
                     "history cannot be checked. Re-upload it to bring it "
                     "under the audit trail."),
}


def _integrity_block(story, s, T, integrity, CW):
    """Where the numbers came from and whether anything moved them.

    A report is an assertion about someone's business, and the reader has
    no way to check it against the source. This is the page that makes
    the assertion falsifiable: the digest of the file as received, the
    digest of the data the figures were computed from, and the list of
    every step in between. Anyone holding the original file can recompute
    the first hash themselves and see whether it matches.
    """
    record = integrity.get("record") or {}
    verdict = integrity.get("verdict") or {}
    audit = integrity.get("audit") or []
    manifest = integrity.get("manifest") or {}

    story.append(Paragraph("Data integrity", s["h3"]))

    label, wording = _VERDICT_WORDING.get(
        verdict.get("verdict", ""), ("Unknown", ""))
    good = bool(verdict.get("intact"))
    story.append(Paragraph(
        '<font color="{}"><b>{}</b></font> — {}'.format(
            T["positive"] if good else T["negative"], label, _clean(wording)),
        s["body"]))

    facts = []
    if record.get("source_sha256"):
        facts.append(("Source file digest (SHA-256)",
                      _grouped(record["source_sha256"])))
    if record.get("source_bytes"):
        facts.append(("Source file size",
                      "{} bytes".format(_P.count(record["source_bytes"]))))
    if record.get("raw_digest"):
        facts.append(("Data as received", _grouped(record["raw_digest"])))
    if record.get("active_digest"):
        facts.append(("Data analysed", _grouped(record["active_digest"])))
    if facts:
        _facts(story, T,
               [[k, '<font face="Courier" size=8>{}</font>'.format(v)]
                for k, v in facts], [CW * 0.26, CW * 0.74])
        _note(story, s,
              "Digests are shown in groups of eight for readability; the "
              "spaces are not part of the value.{}".format(
                  " The source digest is taken from the uploaded bytes "
                  "before parsing, so anyone holding the original file can "
                  "recompute it and confirm this report was built from that "
                  "file and no other." if record.get("source_sha256")
                  else ""))

    if audit:
        story.append(Paragraph("Chain of custody", s["h3"]))
        _gtable(story, T, ["#", "When", "Event", "Detail"],
                [[str(entry.get("seq", "")), _fmt_ts(entry.get("at")),
                  _clean(str(entry.get("event", ""))).title(),
                  _clean(_audit_detail(entry))] for entry in audit[-15:]],
                [CW * x for x in (0.06, 0.24, 0.12, 0.58)])
        if len(audit) > 15:
            _note(story, s,
                  "The {} earlier entries are omitted here; the full trail "
                  "is available from the API.".format(len(audit) - 15))
        _note(story, s,
              "Each entry carries the hash of the one before it, so an "
              "entry that was removed or altered after the fact breaks the "
              "chain and is reported rather than hidden.")

    if manifest:
        story.append(Paragraph("Computed with", s["h3"]))
        parts = [f"{k.replace('_', '-')} {v}" for k, v in manifest.items()
                 if v and v != "unavailable"]
        story.append(Paragraph(
            _clean(", ".join(parts)) + ". Version numbers are recorded "
            "because they move results: a quantile, a solver default or a "
            "tie-break rule can change between releases, and a figure that "
            "cannot be reproduced on the same versions has not been "
            "reproduced.", s["note"]))


def _grouped(digest: str, size: int = 8) -> str:
    """A 64-character hex string has no spaces, so a table cell cannot
    wrap it — it overflows the column silently. Grouping gives the
    renderer break points and gives the reader something checkable by
    eye."""
    digest = str(digest or "")
    return " ".join(digest[i:i + size] for i in range(0, len(digest), size))


def _fmt_ts(value) -> str:
    from datetime import datetime, timezone
    try:
        return datetime.fromtimestamp(float(value), timezone.utc).strftime(
            "%d %b %Y %H:%M UTC")
    except (TypeError, ValueError):
        return "—"


def _audit_detail(entry: dict) -> str:
    detail = entry.get("detail") or {}
    if not isinstance(detail, dict) or not detail:
        return "—"
    parts = []
    for key, value in detail.items():
        counted = {"rows": "row", "columns": "column", "steps": "step"}.get(key)
        # The digest of the file is printed in full in the table above it.
        if value in (None, "", [], ()) or key == "file_digest":
            continue
        if isinstance(value, (list, tuple)):
            value = len(value)
            counted = counted or "item"
        if counted:
            parts.append("{} {}".format(_P.count(value),
                                        _P.plural(value, counted)))
        elif key == "filename":
            parts.append(str(value))
        else:
            parts.append("{}: {}".format(_PL(str(key)), value))
    return ", ".join(parts[:4]) or "\u2014"
