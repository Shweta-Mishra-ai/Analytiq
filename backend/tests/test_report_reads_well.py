"""
How a report reads: every finding once and under its own heading, the most
serious first, no claim that chance may explain, no page left half empty, and
a Hindi report that can be searched and copied.
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from _marketing_data import marketing_df

from app import i18n
from app.engines import pdf_builder
from app.engines.chart_exporter import _trend_caption, build_report_charts, tick_labels
from app.engines.domains.sales_performance import cycle_by_outcome, rep_win_rates
from app.engines.report_blueprints import BLUEPRINTS, group_insights, sections_of
from app.engines.scorecard import build_scorecard, fmt_change
from app.engines.story_engine import detect_domain, generate_story


def _days(r, n, days=729):
    return pd.Timestamp("2023-01-01") + pd.to_timedelta(r.integers(0, days, n), "D")


def _sales(n=2500, margin=None, seed=1):
    """Orders that lose money where the discount is high."""
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"Order Date": _days(r, n), "Region": r.choice(["North", "South", "East", "West"], n),
                       "Discount": r.choice([0, .1, .2, .3], n), "Sales": r.gamma(4, 60, n).round(2)})
    df["Profit"] = (df["Sales"] * (margin or .22 - df["Discount"]) + (0 if margin else r.normal(0, 6, n))).round(2)
    return df


def _staff(n=900, hit=.34, seed=2):
    r = np.random.default_rng(seed)
    late = r.choice(["Yes", "No"], n, p=[.3, .7])
    return pd.DataFrame({"Employee ID": [f"E{i:04d}" for i in range(n)],
                         "Department": r.choice(["Sales", "IT", "HR", "Finance"], n), "Overtime": late,
                         "Age": r.integers(21, 60, n), "Monthly Income": r.normal(6000, 1500, n).round(),
                         "Job Satisfaction": r.integers(1, 5, n),
                         "Attrition": np.where(r.random(n) < np.where(late == "Yes", hit, .10), "Yes", "No")})


def _costs(seed=3):
    """24 months of bills; IT is 30% over its budget."""
    r = np.random.default_rng(seed)
    rows = [(d, k, 100_000, round(1e5 * (1.3 if k == "IT" else 1) * r.normal(1, .05)))
            for d in pd.date_range("2023-01-01", periods=24, freq="MS") for k in ("HR", "IT", "Legal", "Ops")]
    return pd.DataFrame(rows, columns=["Month", "Department", "Budget", "Actual"])


FILES = {"sales": _sales, "staff": _staff, "costs": _costs, "campaigns": marketing_df}


class _Report:
    """A report as the app makes it: its bytes, its text by page, and the
    blocks it was laid out from."""

    def __init__(self, df, language):
        from fastapi.testclient import TestClient
        from pypdf import PdfReader
        from app.main import app
        client, kept, bind = TestClient(app), [], pdf_builder._bind_headings
        i18n.clear_misses()
        with pytest.MonkeyPatch.context() as m:
            m.setattr(pdf_builder, "_bind_headings", lambda story: kept.append(bind(story)) or kept[-1])
            r = client.post("/api/datasets/upload",
                            files={"file": ("t.csv", df.to_csv(index=False).encode(), "text/csv")})
            r = client.post(f"/api/reports/{r.json()['meta']['dataset_id']}/pdf", json={"language": language})
        assert r.status_code == 200, r.text[:300]
        self.misses, self.pdf, self.blocks = i18n.misses(), r.content, kept[-1]
        self.pages = [" ".join(p.extract_text().split()) for p in PdfReader(io.BytesIO(self.pdf)).pages]
        self.text = " ".join(self.pages)

    def as_read(self) -> str:
        """The text as Chrome's reader gives it: pypdf shows Hindi by the
        signs of the font."""
        import pypdfium2
        doc = pypdfium2.PdfDocument(self.pdf)
        return " ".join(" ".join(page.get_textpage().get_text_range() for page in doc).split())


@pytest.fixture(scope="module")
def report():
    made = {}

    def get(name, language="en") -> _Report:
        if (name, language) not in made:
            made[name, language] = _Report(FILES[name](), language)
        return made[name, language]
    return get


# ── the pages ─────────────────────────────────────────────

@pytest.mark.parametrize("name", list(FILES))
def test_blocks_kept_together_hold_no_other_such_block(report, name):
    """ReportLab gives the inner one a height of 16 million points: the
    findings of every report began on a new page, half of the last one empty."""
    from reportlab.platypus import KeepTogether
    kept = [b for b in report(name).blocks if isinstance(b, KeepTogether)]
    assert kept and not any(isinstance(x, KeepTogether) for b in kept for x in b._content)


@pytest.mark.parametrize("name", list(FILES))
def test_no_page_is_left_half_empty(report, name):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(report(name).pdf)
    for i in range(2, len(doc) - 1):                # after the contents, before the last
        page = np.asarray(doc[i].render(scale=0.4).to_pil().convert("L"))
        body = page[int(len(page) * .07):int(len(page) * .93)]
        used = np.nonzero((body < 250).any(axis=1))[0].max() / len(body)
        assert used > 0.6, f"page {i + 1} of {len(doc)} is {used:.0%} full"


# ── one finding, one place ────────────────────────────────

def test_the_most_serious_finding_is_in_the_summary_and_once_only(report):
    r = report("sales")
    card = next(i for i in generate_story(_sales()).top_insights if i.severity in ("critical", "high"))
    summary = r.pages[2]
    assert summary.count(card.title) == 1, (card.title, summary[:900])
    assert f"• {card.title}" not in r.text          # not a second time, as a risk


def test_every_kind_of_finding_has_a_section():
    """One without stood under the first heading there was: a channel's cost
    per conversion under "Relationships & Drivers"."""
    of = {"hr": "hr", "finance": "finance", "ecommerce": "ecommerce", "sales": "sales",
          "sales_performance": "sales", "pipeline": "sales", "marketing": "marketing"}
    seen = 0
    for path in (Path(pdf_builder.__file__).parent / "domains").glob("*.py"):
        for kind in re.findall(r'category(?:: str)? ?= ?"([^"]+)"', path.read_text(encoding="utf-8")):
            if (path.stem, kind) == ("base", "general"):
                continue                            # what a card is called before it is given a kind
            for domain in [of[path.stem]] if path.stem in of else BLUEPRINTS:
                seen += 1
                assert any(kind in s.categories for s in sections_of(BLUEPRINTS[domain])), (domain, path.stem, kind)
    assert seen > 60


def _card(kind, severity):
    return SimpleNamespace(category=kind, severity=severity, title=kind)


def test_what_only_informs_comes_after_what_calls_for_something():
    """The findings on sales that lose money opened on the size of an order."""
    grouped = group_insights(BLUEPRINTS["sales"], [
        _card("revenue", "info"), _card("regional", "warning"), _card("segmentation", "critical"),
        _card("profitability", "high"), _card("cash flow", "info")])
    assert [s.key for s, _ in grouped] == ["profitability", "coverage", "bookings", "cash"]
    assert [i.severity for i in grouped[1][1]] == ["critical", "warning"]


# ── the figures ───────────────────────────────────────────

def test_a_margin_that_did_not_move_is_held_not_fallen():
    """"Profit margin fell from 20.0% to 20.0%", "-0.0 pp"."""
    sc = build_scorecard(_sales(margin=.2))
    assert "Profit margin held at 20.0%." in sc.messages[0].detail
    assert fmt_change(next(m for m in sc.metrics if m.label == "Profit margin")) == "0.0 pp"
    assert "-0.0" not in " ".join(fmt_change(m) for m in sc.metrics)


@pytest.mark.parametrize("values,said", [
    ((0, 250_000, 500_000, 750_000, 1_000_000, 1_250_000), ["0", "0.25M", "0.50M", "0.75M", "1.00M", "1.25M"]),
    ((0, 50_000, 100_000), ["0", "50,000", "100,000"]),
    ((0, 0.5, 1, 1.5, 2), ["0", "0.5", "1.0", "1.5", "2.0"]),
    ((-1e9, 0, 1e9), ["-1B", "0", "1B"]), ((3, 3), ["3", "3"]), ((), [])])
def test_the_labels_of_an_axis_share_a_unit(values, said):
    """Equal steps read "750,000, 1.0M, 1.2M, 1.5M, 1.8M"."""
    assert tick_labels(values) == said


def test_the_labels_of_a_percent_axis():
    assert tick_labels((0, .5, 1, 1.5), percent=True) == ["0%", "0.5%", "1.0%", "1.5%"]
    assert tick_labels((-20, 0, 20), percent=True, signed=True) == ["-20%", "0%", "+20%"]


MONTHS = [f"{m} 2024" for m in "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()]


def test_a_line_that_goes_nowhere_is_not_told_by_two_of_its_months():
    """"Rose 31% from Jan 2024 to Dec 2024" of a line without a trend."""
    flat = _trend_caption("Sales", pd.Series([100, 131, 96, 120, 99, 118, 104, 125, 97, 122, 101, 131.]), MONTHS)
    assert flat == "Sales shows no clear trend: it ranged from 96 (Mar 2024) to 131 (Feb 2024)."
    rise = _trend_caption("Sales", pd.Series(np.linspace(1e6, 2e6, 12)), MONTHS)
    assert re.match(r"Sales rose \d\d%: 1\.\dM on average over the first 3 months, 1\.\dM over the last 3\. "
                    r"The highest month was Dec 2024 \(2\.0M\)\.$", rise), rise


# ── the exhibits ──────────────────────────────────────────

def test_a_campaign_report_shows_what_a_conversion_cost_and_what_came_back():
    """Its exhibits were the average clicks and conversions of a row."""
    cpa, roas, *rest = build_report_charts(marketing_df(), domain="marketing")
    assert (cpa.kind, roas.kind) == ("cpa", "roas")
    assert re.match(r"A conversion cost [\d.,]+ through (LinkedIn|TikTok) and [\d.,]+ through Email\. "
                    r"Overall it was [\d.,]+\.", cpa.caption), cpa.caption
    assert roas.caption.startswith("Every unit spent on Email brought in ")
    assert "chance" not in cpa.caption + roas.caption
    # Conversions add up; an average conversion per row says nothing.
    assert not any("Average conversions" in c.title or "Average clicks" in c.title for c in rest)


def test_campaigns_that_are_all_alike_are_not_told_apart():
    r = np.random.default_rng(4)
    n = 400
    clicks = r.integers(200, 900, n)
    won = r.binomial(clicks, .05)
    df = pd.DataFrame({"Date": _days(r, n, 180), "Campaign": r.choice([f"Camp {k}" for k in range(6)], n),
                       "Impressions": clicks * 40, "Clicks": clicks, "Spend": (clicks * .8).round(2),
                       "Conversions": won, "Revenue": won * 30})
    charts = {c.kind: c for c in build_report_charts(df, domain="marketing")}
    for kind in {"cpa", "roas"} & set(charts):
        assert charts[kind].caption.endswith("Differences this size are common by chance.")
    assert list(charts)[0] not in ("cpa", "roas")           # what shows something stands first


def test_who_is_over_budget_is_drawn_not_only_told():
    chart = next(c for c in build_report_charts(_costs(), domain="finance") if c.kind == "budget")
    assert re.match(r"IT is (29|30|31)% over budget; the others run from [+-]\d\.\d% to [+-]\d\.\d%\. Overall, "
                    r"actual is \+\d\.\d% against budget\.", chart.caption), chart.caption


# ── what may be chance is told as that ────────────────────

def _first(make, tested, low=.01, high=.05):
    """The first random file whose groups differ with a p between the two."""
    for seed in range(400):
        df = make(np.random.default_rng(seed))
        if low <= tested(df) < high:
            return df
    raise AssertionError("no such file")


def _by(df, group, measure):
    return stats.kruskal(*(g for _, g in df.groupby(group)[measure])).pvalue


def _caption(df, kind, *columns):
    return next(c for c in build_report_charts(df, max_charts=9) if c.kind == kind and c.columns == columns).caption


def test_an_exhibit_does_not_call_one_in_twenty_more_than_chance():
    """12 of 100 random staff files were told that their "groups differ by
    more than chance would explain", at p=0.03."""
    def made(r, n=300):
        return pd.DataFrame({"City": r.choice(["Pune", "Agra", "Kochi"], n), "Score": r.normal(50, 9, n).round(1),
                             "Amount": r.normal(900, 90, n).round()})
    one = _caption(_first(made, lambda d: _by(d, "City", "Score"))[["City", "Score"]], "by_group", "Score", "City")
    assert re.match(r"Average score runs from [\d.]+ in \w+ to [\d.]+ in \w+, a difference that could still be "
                    r"chance \(Kruskal-Wallis p=0\.0[1-5]\)\.", one), one
    assert "more than chance" not in one
    two = _caption(_first(made, lambda d: _by(d, "City", "Amount"))[["City", "Amount"]], "by_group", "Amount", "City")
    assert "Individual amount values differ between groups, but that could still be chance" in two
    assert "more than chance" not in two


def _rate_p(df, group, outcome):
    return stats.chi2_contingency(pd.crosstab(df[group], df[outcome])).pvalue


def test_a_department_is_not_the_worst_by_a_narrow_chance(client):
    def made(r):
        return _staff(400, hit=.10, seed=int(r.integers(1e6)))
    df = _first(made, lambda d: _rate_p(d, "Department", "Attrition"))
    text = _Report(df, "en").text
    assert "HIGHEST DEPARTMENT" not in text
    assert re.search(r"The differences between departments could still be chance \(chi-square p=0\.0[1-5]\); the "
                     r"ranking should not be relied on", text)


def _deals(r, n=400):
    made = _days(r, n, 300)
    return pd.DataFrame({"Deal ID": range(n), "Sales Rep": r.choice(["Asha", "Ben", "Chen", "Dana", "Eli"], n),
                         "Created Date": made, "Close Date": made + pd.to_timedelta(r.integers(10, 120, n), "D"),
                         "Stage": r.choice(["Closed Won", "Closed Lost"], n, p=[.4, .6])})


def _run(what, df):
    cards, findings, risks, opps = [], [], [], []
    what(df, cards, findings, risks, opps)
    return cards, " ".join(findings), risks + opps


def test_no_rep_is_named_in_a_review_for_what_may_be_chance():
    found = named = 0
    for seed in range(200):                          # files in which all sell alike
        cards, findings, rest = _run(rep_win_rates, _deals(np.random.default_rng(seed)))
        named += bool(cards or rest)
        if "with 5 reps compared at once, a gap of this size could still be chance" in findings:
            found += 1
            assert not cards and not rest
    assert found >= 1 and named <= 4, (found, named)


def test_slow_deals_are_no_signal_when_it_may_be_chance():
    said = 0
    for seed in range(150):
        cards, findings, rest = _run(cycle_by_outcome, _deals(np.random.default_rng(seed), 90))
        if "could still be chance, so it is not yet a signal" in findings:
            said += 1
            assert not cards and not rest
    assert said >= 2


def test_the_card_on_leavers_needs_more_than_the_table():
    """The table lists a factor at p=0.03, with its p; the summary's first
    sentence does not rest on it."""
    from app.engines.domains.base import AttritionAnalysis
    factor = dict(factor="Overtime", type="categorical", detail="", strength=.2)
    a = AttritionAnalysis(20, 20, 100, "", [dict(factor, q_value=.03)], {}, {}, 0, 0, "", "")
    assert a.lead is None
    a.top_drivers.append(dict(factor, factor="Age", q_value=.002))
    assert a.lead["factor"] == "Age"
    story = generate_story(_staff())
    assert story.attrition.lead["factor"] == "Overtime" and "'Overtime' is 'Yes'" in story.executive_summary


def test_rising_costs_are_no_good_news_on_the_insights_page():
    from app.engines.insight_engine import generate_insights
    n = 400
    day, rise = pd.date_range("2023-01-01", periods=n), np.linspace(100, 200, n)
    kind = {c: next(i["type"] for i in generate_insights(pd.DataFrame({"Date": day, c: rise + np.arange(n) % 7}))
                    if "later half" in i["title"]) for c in ("Shipping Cost", "Revenue", "Temperature")}
    assert kind == {"Shipping Cost": "negative", "Revenue": "positive", "Temperature": "info"}


# ── the Hindi report ──────────────────────────────────────

@pytest.mark.parametrize("name", list(FILES))
def test_the_hindi_report_leaves_nothing_in_english(report, name):
    assert report(name, "hi").misses == {}


def test_the_hindi_report_can_be_searched_and_copied(report):
    """1,587 characters of one report were private signs of its font, and
    "East" was set with an old-style joined "st". Read as Chrome reads it:
    pypdf does not know the text a PDF gives for joined letters."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(report("sales", "hi").pdf)
    text = " ".join(doc[i].get_textpage().get_text_range() for i in range(len(doc)))
    assert not [c for c in text if 0xE000 <= ord(c) <= 0xF8FF or ord(c) in (0xFFFD, 0)]
    for word in ("East", "South", "राजस्व", "लाभ", "कार्यकारी सारांश", "सुझाव"):
        assert word in text, word
    assert len(re.findall(r"[\u0900-\u097F]+ [\u0900-\u097F]+", text)) > 300      # words with spaces between


# ── what is read once ─────────────────────────────────────

@pytest.mark.parametrize("values,share", [
    (["1,200", " ₹300 ", "15%", "$4.5"], 1.0), (["12", "12", "12", "n/a"], .75), (["", " ", None, "7"], 1.0),
    (["North", "South", None], 0.0), ([None, ""], 0.0), ([], 0.0), ([1, 2.5, "x", "x"], .5)])
def test_how_many_of_a_column_are_numbers(values, share):
    """Each text is read once and counted as often as it stands there: reading
    600,000 regions one by one took a second and a half a column."""
    from app.engines.readiness import _numeric_share
    assert _numeric_share(pd.Series(values, dtype=object)) == share


def test_campaigns_add_up_to_the_whole():
    from app.engines.domains.marketing import analyse
    df = marketing_df()
    df.loc[3, "Spend"] = np.nan
    rep = analyse(df)
    for rows in (rep.by_channel, rep.by_campaign):
        for field in ("spend", "impressions", "clicks", "conversions", "revenue"):
            assert sum(getattr(r, field) for r in rows) == pytest.approx(getattr(rep.total, field))
        assert [r.spend for r in rows] == sorted((r.spend for r in rows), reverse=True)


# ── what a careful reader stumbles over ───────────────────

def test_total_and_average_are_told_apart():
    """"'Sales' shows no trend" stood below "Revenue grew 48%": the one is
    about what an order is worth, the other about all of them."""
    r = np.random.default_rng(8)
    k = np.repeat(np.arange(24), np.linspace(60, 130, 24).astype(int))
    df = pd.DataFrame({"Order Date": pd.Timestamp("2023-01-01") + pd.to_timedelta(k * 30.4 + r.uniform(0, 29, len(k)), "D"),
                       "Region": r.choice(["North", "South"], len(k)), "Sales": r.gamma(6, 200, len(k)).round(2)})
    story = generate_story(df)
    assert re.match(r"Revenue grew \d+\.\d%", build_scorecard(df).messages[0].title)
    assert any(f.startswith("Average 'Sales' shows no trend") for f in story.key_findings), story.key_findings


def _targets():
    r = np.random.default_rng(5)
    rows = [(m, k, t, 500_000, round(500_000 * (.78 if k == "South" else 1) * r.normal(1, .05)))
            for m in pd.date_range("2024-01-01", periods=12, freq="MS") for k in ("North", "South", "East") for t in "AB"]
    return pd.DataFrame(rows, columns=["Month", "Region", "Team", "Sales Target", "Actual Sales"])


def test_one_target_for_all_is_no_useless_column():
    """"1 column holds a single value (Sales Target) and adds nothing to the
    analysis", in a report whose main finding is measured against it."""
    from app.engines.data_profiler import profile_dataset
    from app.engines.readiness import assess_readiness
    df = _targets()
    assert "single value" not in " ".join(profile_dataset(df).recommendations)
    assert not assess_readiness(df).issues
    df["Country"] = "India"
    assert "1 column holds a single value (Country)" in " ".join(profile_dataset(df).recommendations)


@pytest.mark.parametrize("a,b,said", [
    (1_131_000, 985_370, ("1.1M", "0.99M")), (863_834, 1_124_000, ("0.86M", "1.1M")),
    (2_400_000, 9_300, ("2.4M", "9,300")), (1_200_000_000, 950_000_000, ("1.2B", "0.95B")),
    (985_370, 811_700, ("985,370", "811,700")), (-1_300_000, 400_000, ("-1.3M", "0.40M"))])
def test_two_figures_side_by_side_share_a_unit(a, b, said):
    from app.engines.chart_exporter import fmt_pair
    assert fmt_pair(a, b) == said


def test_no_sign_before_nothing():
    from app.engines.chart_exporter import _off
    assert [_off(x) for x in (0, .04, -.04, .06, -2.44)] == ["0.0%", "0.0%", "0.0%", "+0.1%", "-2.4%"]


def test_ordinary_values_are_not_called_unusual():
    """Of files with 30 rows and ten columns of plain noise every second one
    was told of values "far outside the rest of the column"."""
    from app.engines.data_profiler import profile_dataset

    def told(df):
        return "unusual value" in " ".join(profile_dataset(df).recommendations)
    noise = [pd.DataFrame(np.random.default_rng(s).normal(100, 15, (30, 10)).round(1)).add_prefix("M") for s in range(20)]
    assert sum(map(told, noise)) <= 1
    for df in noise[:5]:
        df.loc[[3, 9, 17], "M4"] *= 10                # typed with a zero too many
        assert told(df)


def _branches():
    r = np.random.default_rng(5)
    rows = [(k, m, round(v * r.normal(1, .06))) for k, v in {"Mumbai": 340_000, "Delhi": 210_000, "Chennai": 160_000,
            "Pune": 120_000}.items() for m in pd.date_range("2024-01-01", periods=6, freq="MS")]
    return pd.DataFrame(rows, columns=["Branch", "Month", "Sales"])


def test_a_sheet_by_branch_says_who_holds_how_much():
    """Under "nothing here stands out by more than chance" stood, two pages
    on, that one branch sells 2.8 times as much as another."""
    assert any(re.match(r"Sales by 'Branch': 'Mumbai' 4\d%, 'Delhi' 2\d%, ", f) for f in
               generate_story(_branches()).key_findings)
    text = _Report(_branches(), "en").text
    assert "only the differences between groups stand out by more than chance" in text
    assert "nothing here stands out" not in text and "larger than chance" in text


def test_a_picture_gives_way_before_the_page_does():
    """A chart a few millimetres too tall left half a page empty."""
    from PIL import Image as Pic
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer

    def laid(before):
        """(pages, width of the picture) when `before` points stand above it."""
        png = io.BytesIO()
        Pic.new("RGB", (400, 200), "red").save(png, "PNG")
        shown = Image(io.BytesIO(png.getvalue()), width=400, height=200)
        out = io.BytesIO()
        doc = SimpleDocTemplate(out, pagesize=(500, 500), leftMargin=6, rightMargin=6, topMargin=6, bottomMargin=6)
        head = Paragraph("Exhibits", ParagraphStyle("h", fontSize=10, leading=20, keepWithNext=1))
        doc.multiBuild(pdf_builder._bind_headings(
            [Spacer(1, before), head, pdf_builder._Exhibit([shown, Spacer(1, 14)])]))
        return doc.page, round(shown.drawWidth), round(shown.drawHeight)
    room = 500 - 2 * 12 - 20                          # the frame keeps 6 points on each side as well
    assert laid(room - 214) == (1, 400, 200)          # fits
    assert laid(room - 202) == (1, 400, 200)          # but for the space below it
    pages, wide, high = laid(room - 170)              # 30 points too tall
    assert pages == 1 and 166 <= high < 172 and wide == pytest.approx(2 * high, abs=1)
    assert laid(room - 120) == (2, 400, 200)          # it would have to give up too much


def test_a_name_that_begins_with_total_is_not_totalled_twice():
    """Of a column 'Total Revenue' the exhibits, tiles and cards spoke of the
    "Monthly total total revenue"."""
    from fastapi.testclient import TestClient
    from app.main import app
    r = np.random.default_rng(3)
    n = 900
    df = pd.DataFrame({"Date": pd.Timestamp("2023-01-01") + pd.to_timedelta(np.sort(r.integers(0, 700, n)), "D"),
                       "Branch": r.choice(list("ABC"), n), "Total": r.gamma(4, 50, n).round(2),
                       "Total Cost": r.gamma(4, 30, n).round(2), "Average Rating": r.normal(4, .3, n).round(1)})
    client = TestClient(app)
    r = client.post("/api/datasets/upload", files={"file": ("t.csv", df.to_csv(index=False).encode(), "text/csv")})
    at = "/api/charts/" + r.json()["meta"]["dataset_id"]
    named = [t["title"] for t in client.get(at + "/auto-tiles").json()["tiles"]] + [
        k["label"] for k in client.post(at + "/kpis", json={"filters": []}).json()["kpis"]]
    report = _Report(df, "en").text
    assert not re.search(r"(?i)total total|average average", " | ".join(named) + report)
    assert {"Total by branch", "Total over time"} <= set(named), named
    assert re.search(r"Monthly total (shows|rose|fell)", report)
    hindi = _Report(df, "hi").as_read()
    assert "मासिक कुल" in hindi and "कुल कुल" not in hindi and "औसत औसत" not in hindi


@pytest.mark.parametrize("text,said", [
    ("Monthly total total revenue", "Monthly total revenue"), ("'South' has the largest total total.", "'South' has the largest total."),
    ("Average avg. price by region", "Average price by region"), ("Average total cost", "Average total cost"),
    ("Total average order value", "Total average order value"), ("कुल कुल राजस्व", "कुल राजस्व")])
def test_said_once(text, said):
    from app.services.wording import once
    assert once(text) == said


FEMININE = ("बिक्री", "आय", "राशि", "लागत", "मात्रा", "संख्या", "कीमत")


def test_hindi_verbs_suit_any_measure_and_sentences_end_as_hindi_does():
    """"बिक्री 80% बढ़ा" and "… के बीच हैं." headed exhibits; "बेहतर सारांश है
    है" stood below one."""
    masculine = r"(बढ़ा|घटा|रहा|हुआ|था)(?=[\s,:;।]|$)"
    open_name = r"(?:\{what\}|\{measure\}|'\{v\d+\}'|^\{v1\})(?:\{by\})?(?: \{\w+\}%?| \(\{\w+\}\))* "
    for tpl in i18n.catalog("hi").by_english.values():
        assert not re.search(open_name + masculine, tpl.target), tpl.target
    r = np.random.default_rng(6)
    growing = pd.DataFrame({"Order Date": pd.Timestamp("2023-01-01") + pd.to_timedelta(np.sort(r.triangular(0, 729, 730, 2400)), "D"),
                            "Region": r.choice(["North", "South"], 2400), "Sales": r.gamma(3, 400, 2400).round(2)})
    sheet = pd.DataFrame({"Particulars": ["Revenue", "Cost of goods sold", "Gross profit", "Salaries", "Rent", "Net profit"],
                          "FY24": [24_500_000, 14_210_000, 10_290_000, 4_100_000, 1_200_000, 4_990_000],
                          "FY23": [20_800_000, 11_440_000, 9_360_000, 3_350_000, 1_200_000, 4_810_000]})
    for df in (growing, sheet):
        text = _Report(df, "hi").as_read()
        assert not re.search("(?:{}) [\\d.,]+% {}".format("|".join(FEMININE), masculine), text)
        assert not re.search(r"(?<!\S)([ऀ-ॿ]+) \1(?![ऀ-ॿ])", text)
        assert not re.search(r"[ऀ-ॿ]{2}\.(?=\s)", text), re.search(r".{40}[ऀ-ॿ]{2}\.(?=\s)", text)
        assert ("मासिक कुल बिक्री में" if df is growing else "के बीच हैं।") in text


def test_what_the_scorecard_adds_up_is_added_up_everywhere():
    """A shop's 'Total' was its revenue in the scorecard, and every exhibit,
    tile and forecast showed the average invoice. In a table of marks the
    same name is no money."""
    from app.api.charts import auto_tiles
    from app.engines.forecast import monthly_series
    r = np.random.default_rng(3)
    n = 1500
    shop = pd.DataFrame({"Invoice No": [f"I{i}" for i in range(n)], "Date": pd.date_range("2023-01-01", periods=n, freq="12h"),
                         "Branch": r.choice(list("ABC"), n, p=[.6, .3, .1]), "Total": r.gamma(4, 50, n).round(2)})
    assert build_scorecard(shop).metrics[0].label == "Revenue"
    measure, how, monthly = monthly_series(shop)
    assert (measure, how) == ("Total", "total") and monthly.sum() > shop["Total"].sum() * .8
    titles = [c.title for c in build_report_charts(shop)]
    assert titles[:2] == ["Monthly total", "Total by branch"]
    assert all(t["agg"] == "sum" for t in auto_tiles(shop) if t.get("y") == "Total")
    marks = pd.DataFrame({"Student": [f"S{i}" for i in range(n)], "Class": r.choice(["8A", "8B", "9A"], n),
                          "Maths": r.integers(20, 100, n), "Physics": r.integers(20, 100, n), "Total": r.integers(60, 200, n)})
    assert not any(t.startswith("Total") for t in [c.title for c in build_report_charts(marks)] + [
        t["title"] for t in auto_tiles(marks)])
