"""
Sheets of totals: a row a month, a quarter or a year, or one for each product
or region. Each holds one planted movement, or none. Twelve such rows are a
year of a business, not a sample of twelve records.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
import pytest

from app import i18n
from app.engines.change_drivers import explain_change_or_reason
from app.engines.chart_exporter import build_report_charts, fmt_pair
from app.engines.data_loader import load_file
from app.engines.forecast import forecast
from app.engines.readiness import assess_readiness
from app.engines.scorecard import build_scorecard
from app.engines.story_engine import generate_story
from app.services.columns import summary_of
from app.services.uploads import FileShim


def _months(n, start="2023-01-01"):
    return pd.date_range(start, periods=n, freq="MS")


def _line(n, level, growth=0.0, noise=.02, seed=1):
    r = np.random.default_rng(seed)
    return (level * (1 + growth) ** np.arange(n) * r.normal(1, noise, n)).round()


def _loaded(df):
    """As the app reads the file."""
    return load_file(FileShim("t.csv", df.to_csv(index=False).encode())).df


def _titles(df):
    return [i.title for i in generate_story(df).top_insights]


def _products(n=18, toaster=-.025, kettle=.025, mixer=0.0):
    return pd.concat([pd.DataFrame({"Month": _months(n), "Product": name,
                                    "Units": _line(n, level, growth, seed=k)})
                      for k, (name, level, growth) in enumerate((
                          ("Toaster", 240, toaster), ("Kettle", 300, kettle),
                          ("Mixer", 100, mixer)))], ignore_index=True)


# ── what is a sheet of totals ─────────────────────────────

@pytest.mark.parametrize("name,values,unit", [
    ("Month", list(_months(12)), "month"),
    ("Month", list(_months(12).strftime("%b-%y")), "month"),
    ("Month", list(_months(12).strftime("%B")), "month"),
    ("Quarter", ["Q%d %d" % (k % 4 + 1, 2022 + k // 4) for k in range(12)], "quarter"),
    ("Year", list(range(2012, 2024)), "year"),
    ("Financial Year", ["FY%d-%d" % (y, y + 1) for y in range(12, 24)], "year"),
])
def test_a_row_a_period_is_a_sheet_of_totals(name, values, unit):
    df = _loaded(pd.DataFrame({name: values, "Revenue": _line(12, 1e5)}))
    s = summary_of(df)
    assert s is not None and s.unit == unit and len(s.names) == 12
    three = pd.concat([df.assign(Region=k) for k in "ABC"], ignore_index=True)
    assert summary_of(three).unit == unit


def test_lists_of_things_are_not():
    r = np.random.default_rng(0)
    orders = pd.DataFrame({"Order ID": range(300), "Amount": r.gamma(2, 50, 300),
                           "Date": r.choice(pd.date_range("2024-01-01", periods=200), 300)})
    films = pd.DataFrame({"Title": ["Film %d" % k for k in range(20)], "Year": range(2000, 2020),
                          "Rating": r.uniform(4, 9, 20)})
    assert summary_of(orders) is None and summary_of(films) is None


_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


@pytest.mark.parametrize("months", [
    _NAMES + ["Total"], [a[:3] + "/" + b[:3] for a, b in zip(_NAMES, _NAMES[1:] + _NAMES[:1])],
    _NAMES[:6] + ["7", "8", "9", "10", "n/a", "12"], _NAMES[:6] + ["", "", ""] + _NAMES[9:],
    ["Month %d" % k for k in range(1, 13)], [m[:3] + "'24" for m in _NAMES],
], ids=["total", "pairs", "mixed", "blanks", "numbered", "apostrophe"])
def test_whatever_stands_in_the_month_column(client, months):
    """"Total" below the months ended the findings with a TypeError."""
    amounts = _line(len(months), 1e5, noise=.05)
    df = pd.DataFrame({"Month": months, "Revenue": amounts, "Expenses": (amounts * .7).round()})
    assert generate_story(_loaded(df)).headline
    r = client.post("/api/datasets/upload", files={"file": ("t.csv", df.to_csv(index=False).encode())})
    ds = r.json()["meta"]["dataset_id"]
    for page in ("insights", "bi", "eda", "stats", "outlook"):
        assert client.get(f"/api/analytics/{ds}/{page}").status_code == 200, page


# ── where the figures went ────────────────────────────────

@pytest.mark.parametrize("months,said", [(18, "18 months"), (30, "30 months")])
def test_what_moved_is_the_headline(months, said):
    """Visitors that nearly doubled were "No finding stands out": only the
    first money column was looked at, as an average record."""
    df = pd.DataFrame({"Month": _months(months), "Signups": _line(months, 300, noise=.05, seed=2),
                       "Visitors": _line(months, 12000, .035)})
    story = generate_story(df)
    assert story.headline.startswith("Visitors rose ") and story.headline.endswith(" over " + said)
    assert not any("Signups" in i.title for i in story.top_insights)
    assert any(f.startswith("No clear trend over the " + said) for f in story.key_findings)
    first = build_report_charts(df)[0]
    assert first.kind == "trend" and first.columns[0] == "Visitors"


def test_a_rate_goes_from_one_figure_to_another():
    df = pd.DataFrame({"Month": _months(20), "Bounce rate": np.linspace(41, 52, 20).round(1)})
    title, = _titles(df)
    assert title.startswith("Bounce rate went from 4") and "%" not in title
    assert any("Bounce rate went from" in r for r in generate_story(df).business_risks)


def test_lines_that_pull_apart():
    """The total stands still while one product replaces another."""
    df = _products()
    story = generate_story(df)
    title = story.top_insights[0].title
    assert title.startswith("'Toaster' fell ") and " over 18 months while 'Kettle' rose " in title
    assert any("'Kettle' went from" in f and "of all units" in f for f in story.key_findings)
    first = build_report_charts(df)[0]
    assert first.kind == "lines_apart" and first.caption.startswith(title + ".")
    assert "18–18" not in " ".join(c.caption for c in build_report_charts(df))


def test_lines_that_all_go_one_way_do_not():
    assert not any("while" in t or "against the total" in t
                   for t in _titles(_products(toaster=.03, kettle=.03, mixer=.03)))


def test_less_of_a_bad_thing_is_good():
    df = pd.DataFrame({"Month": _months(18), "Complaints": _line(18, 400, -.04)})
    card, = generate_story(df).top_insights
    assert card.title.startswith("Complaints fell") and card.severity == "positive"
    df["Complaints"] = _line(18, 200, .04)
    assert generate_story(df).top_insights[0].severity == "high"


@pytest.mark.parametrize("kind", ["even", "counts", "season", "lines"])
def test_chance_is_no_movement(kind):
    told = 0
    for seed in range(25):
        r, n = np.random.default_rng(seed), 24
        season = .3 * np.sin(2 * np.pi * (np.arange(n) + r.integers(12)) / 12)
        if kind == "lines":
            df = pd.concat([pd.DataFrame({"Month": _months(n), "Product": "P%d" % k,
                                          "Units": (500 * r.normal(1, .1, n)).round()})
                            for k in range(6)], ignore_index=True)
        else:
            df = pd.DataFrame({"Month": _months(n), **{
                c: r.poisson(5, n) if kind == "counts" else
                (1000 * (1 + season * (kind == "season")) * r.normal(1, .08, n)).round()
                for c in ("Visitors", "Calls", "Complaints", "Trips")}})
        told += any(" rose " in t or " fell " in t or "broke from" in t for t in _titles(df))
    assert told <= 3


# ── months out of line ────────────────────────────────────

def test_a_month_that_doubled_and_a_season_that_turned():
    n = 18
    df = pd.DataFrame({"Month": _months(n), "Orders": _line(n, 1000, noise=.04)})
    df.loc[11, "Orders"] *= 2
    assert any("'Orders' in Dec 2023 broke from" in t for t in _titles(df))
    summer = 1000 * (1 + .3 * np.sin(2 * np.pi * np.arange(n) / 12))
    df["Orders"] = summer.round()
    assert not any("broke from" in t for t in _titles(df))


def test_a_one_off_month_is_not_carried_forward():
    df = pd.DataFrame({"Month": _months(20), "Sales": _line(20, 1e5, noise=.02)})
    df.loc[17, "Sales"] *= 4
    f = forecast(df)
    assert [w for *_, w in f.one_offs] == ["isolated"]
    assert all(80_000 < p.value < 120_000 for p in f.points)


# ── costs, revenue and the margin ─────────────────────────

def _accounts(revenue=0.0, costs=0.0, n=18, level=.7, noise=.01):
    return pd.DataFrame({"Month": _months(n), "Revenue": _line(n, 5e5, revenue, noise),
                         "Expenses": _line(n, 5e5 * level, costs, noise, seed=3)})


def test_costs_that_outgrow_revenue():
    """The report asked the reader to "check whether revenue rose with it",
    called the margin stable, and gave the average of 31% and 5%."""
    story = generate_story(_accounts(costs=.018))
    assert story.headline.startswith("Costs outgrow revenue: +")
    assert "no clear trend in revenue" in story.headline
    said = " ".join(story.key_findings + story.business_risks + story.opportunities)
    assert "The margin of the last 4 months is " in said
    assert "is stable" not in said and "check whether revenue" not in said


def test_a_margin_that_fell_is_not_stable():
    """Revenue falls, costs stay: no cost is growing."""
    story = generate_story(_accounts(revenue=-.012))
    assert any(i.title.startswith("Margin fell from ") for i in story.top_insights)
    assert not any("is stable" in o for o in story.opportunities)


def test_a_steady_margin_is():
    story = generate_story(_accounts())
    assert any(o.startswith("Margin is stable at ") for o in story.opportunities)
    assert not any("Margin fell" in i.title or "swings" in i.title for i in story.top_insights)


def _fixed_and_variable(n=40, fixed=2e4, rate=.6):
    r = np.random.default_rng(2)
    revenue = 1e5 * r.normal(1, .12, n)
    return pd.DataFrame({"Month": _months(n), "Revenue": revenue.round(),
                         "Expenses": ((fixed + rate * revenue) * r.normal(1, .02, n)).round()})


def test_what_a_month_costs_whatever_it_sells():
    said = " ".join(generate_story(_fixed_and_variable()).key_findings)
    found = re.search(r"Cost structure: (\d+)% of every unit .* ([\d,]+) of fixed cost per month", said)
    assert 54 <= int(found[1]) <= 66 and 14_000 < int(found[2].replace(",", "")) < 26_000
    # Three regions a month: still what the month costs.
    parts = pd.concat([_fixed_and_variable().assign(Region=k) for k in "ABC"], ignore_index=True)
    assert "of fixed cost per month" in " ".join(generate_story(parts).key_findings)


def test_two_lines_that_both_grow_are_no_cost_structure():
    """Revenue up 2% and costs up 1% a month lay on a line of their own:
    "40% variable, with a fixed cost of ..."."""
    said = " ".join(generate_story(_accounts(revenue=.02, costs=.01, n=40, noise=.02)).key_findings)
    assert "Cost structure" not in said and "Break-even" not in said


# ── what a row is ─────────────────────────────────────────

def test_a_row_of_totals_is_a_month_not_a_record():
    df = _accounts(costs=.0, n=20).assign(Profit=lambda d: d.Revenue - d.Expenses)
    assert any("no month made a loss" in f for f in generate_story(df).key_findings)
    df.loc[[3, 9], "Profit"] = -5000
    assert any(r.startswith("2 of 20 months made a loss (10.0%)") for r in generate_story(df).business_risks)
    two = pd.concat([df.assign(Region=k) for k in "AB"], ignore_index=True)
    assert any("4 of 40 rows (10.0%) made a loss" in f for f in generate_story(two).key_findings)


def _by(col, sizes, n=24, measure="Sales"):
    return pd.concat([pd.DataFrame({"Month": _months(n), col: name,
                                    measure: _line(n, size, noise=.08, seed=k)})
                      for k, (name, size) in enumerate(sizes.items())], ignore_index=True)


@pytest.mark.parametrize("col,measure", [("Region", "Sales"), ("Product", "Units"), ("Branch", "Amount")])
def test_a_smaller_line_is_no_weaker_one(col, measure):
    """"'North' sells 3 times as much per record as 'West'" headed a sheet of
    monthly totals, with advice on what West should learn from it."""
    df = _by(col, {"North": 3e5, "South": 2e5, "West": 1e5}, measure=measure)
    story = generate_story(df)
    said = " ".join([i.title for i in story.top_insights] + story.key_findings + story.opportunities)
    assert "times as much" not in said and "differs by" not in said and "median" not in said
    assert any("North has the largest total" in c.caption for c in build_report_charts(df))


def test_a_rate_of_each_region_is_still_compared():
    df = _by("Region", {"North": 80, "South": 78, "West": 52}, measure="Avg satisfaction score")
    assert any("Avg satisfaction score" in t and "'West'" in t for t in _titles(df))


def test_people_are_compared_by_the_month():
    df = _by("Sales Rep", {"Ana": 2e5, "Ben": 1.6e5, "Chen": 1.1e5, "Dev": 8e4, "Eva": 5e4}, n=12)
    title, = [t for t in _titles(df) if "times as much" in t]
    assert title.startswith("'Ana' sells ") and title.endswith(" times as much per month as 'Eva'")


# ── this period against the last ──────────────────────────

def _quarters(n=12, **lines):
    q = ["Q%d %d" % (k % 4 + 1, 2022 + k // 4) for k in range(n)]
    return pd.concat([pd.DataFrame({"Quarter": q, "Region": name, "Revenue": _line(
        n, 1e5, noise=.02, seed=k) * np.where(np.arange(n) >= n - 4, much, 1)})
        for k, (name, much) in enumerate(lines.items())], ignore_index=True)


def test_quarters_are_compared_with_the_year_before():
    df = _quarters(North=1, South=.6, East=1)
    sc = build_scorecard(df)
    assert (sc.period, sc.prior_period) == ("4 quarters to Q4 2024", "4 quarters to Q4 2023")
    assert [m.label for m in sc.metrics] == ["Revenue", "Revenue per quarter"]
    change, reason = explain_change_or_reason(df)
    assert reason is None and [c.segment for c in change.where.contributions] == ["South"]
    assert "no date column" not in str(explain_change_or_reason(_quarters(A=1, B=1))[1])


def test_a_year_is_compared_with_the_year_before():
    sc = build_scorecard(pd.DataFrame({"Year": range(2014, 2024), "Sales": _line(10, 1e6, .05)}))
    assert (sc.period, sc.prior_period) == ("year 2023", "year 2022")
    assert [m.label for m in sc.metrics] == ["Revenue"]


def test_a_step_of_a_long_rise_is_no_fluctuation():
    """"Sales rose 58% over 10 years" stood beside "treat it as a
    fluctuation, not a trend" about the last of them."""
    df = pd.DataFrame({"Year": range(2014, 2024), "Sales": _line(10, 1e6, .05, noise=.03, seed=5)})
    assert any("Sales rose" in t for t in _titles(df))
    messages = build_scorecard(df).messages
    assert not any("usual swings" in m.title or "fluctuation" in m.detail for m in messages)


def test_a_small_shop_is_not_an_ailing_one():
    from app.engines.bi_engine import run_bi
    df = pd.concat([pd.DataFrame({"Year": range(2016, 2024), "Store": k, "Sales": _line(8, much, .06)})
                    for k, much in (("Delhi", 12e5), ("Surat", 4e5))], ignore_index=True)
    bi = run_bi(df)
    assert not bi.segments and not bi.root_causes
    assert "attention" not in bi.executive_brief


# ── how it is printed ─────────────────────────────────────

def test_two_amounts_never_print_alike():
    assert fmt_pair(1_572_191, 1_602_546) == ("1.57M", "1.60M")
    assert fmt_pair(1_000_400, 1_001_900) == ("1.000M", "1.002M")
    assert fmt_pair(1_000_000, 1_600_000) == ("1.0M", "1.6M")
    assert fmt_pair(2e6, 2e6) == ("2.0M", "2.0M")


def test_twelve_months_are_ready_to_analyse():
    ready = assess_readiness(pd.DataFrame({"Month": _months(12), "Sales": _line(12, 1e5)}))
    assert ready.ready
    few = assess_readiness(pd.DataFrame({"Month": _months(5), "Sales": _line(5, 1e5)}))
    assert few.ready and any("5 months of totals" in i.issue for i in few.issues)


@pytest.mark.parametrize("df", [
    _products(), _accounts(costs=.018), _accounts(revenue=-.012), _quarters(North=1, South=.6, East=1),
    pd.DataFrame({"Year": range(2014, 2024), "Sales": _line(10, 1e6, .05)}),
    _fixed_and_variable().assign(Profit=lambda d: d.Revenue - d.Expenses),
    _by("Sales Rep", {"Ana": 2e5, "Ben": 1.6e5, "Chen": 1.1e5, "Dev": 8e4, "Eva": 5e4}, n=12),
], ids=["products", "costs", "margin", "quarters", "years", "fixed", "reps"])
def test_the_hindi_report_is_in_hindi(client, df):
    """Every sentence, and the months on the cover: they were drawn in a font
    without them, and "जन 2023 – जून 2024" read "2023 – 2024"."""
    from pypdf import PdfReader
    r = client.post("/api/datasets/upload", files={"file": ("t.csv", df.to_csv(index=False).encode())})
    ds = r.json()["meta"]["dataset_id"]
    i18n.clear_misses()
    r = client.post(f"/api/reports/{ds}/pdf", json={"language": "hi"})
    assert r.status_code == 200 and dict(i18n.misses()) == {}
    pages = [p.extract_text() for p in PdfReader(io.BytesIO(r.content)).pages]
    if "Month" in df:
        assert "जन" in pages[0]
    assert "18–18" not in " ".join(pages)
