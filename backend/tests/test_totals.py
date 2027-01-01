"""
Sheets of totals: a row for each city or product, and two years side by side.

A sheet with "Sales 2023" beside "Sales 2024" took 2023 for its revenue, was
"not ready to analyse: only 8 rows", opened its dashboard with a histogram of
eight totals, and never said what had changed from the one year to the other.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from app import i18n
from app.engines.chart_exporter import _mid, build_report_charts
from app.engines.domains.totals import (changes, earlier, held_totals, latest, parts_of,
                                        same_figure, statement_lines, totals_insights)
from app.engines.readiness import assess_readiness
from app.engines.scorecard import Metric, build_scorecard
from app.engines.story_engine import detect_domain, generate_story

CITY = ["Pune", "Delhi", "Agra", "Surat", "Kochi", "Indore", "Jaipur", "Patna"]
WAS = [100_000, 120_000, 110_000, 90_000, 125_000, 95_000, 105_000, 115_000]
# A quarter more everywhere, and 30% less in Agra.
NOW = [125_000, 150_000, 77_000, 112_500, 156_250, 118_750, 131_250, 143_750]
LINES = ["Sales", "Cost of goods sold", "Gross profit", "Salaries", "Rent", "Marketing", "Total expenses",
         "Net profit"]
FY23 = [5_000_000, 2_900_000, 2_100_000, 900_000, 240_000, 200_000, 1_340_000, 760_000]
FY24 = [5_600_000, 3_400_000, 2_200_000, 980_000, 240_000, 410_000, 1_630_000, 570_000]


def _two(was="Sales 2023", now="Sales 2024", before=WAS, after=NOW, by="City", names=CITY, **more):
    return pd.DataFrame({by: names, was: before, now: after, **more})


def _statement():
    return _two("FY 2022-23", "FY 2023-24", FY23, FY24, "Particulars", LINES)


def _said(df) -> str:
    """Everything the report says of a file, its exhibits included."""
    s = generate_story(df)
    cards = [x for i in s.top_insights for x in (i.title, i.problem, i.evidence, i.impact)]
    return "\n".join([s.headline, s.executive_summary, *cards, *s.key_findings, *s.business_risks,
                      *s.opportunities, *(c.title + ". " + c.caption for c in
                                          build_report_charts(df, domain=detect_domain(df)[0]))])


def _metrics(df) -> dict:
    return {m.label: m for m in build_scorecard(df).metrics}


# ── what changed between two years ────────────────────────

def test_who_fell_while_the_total_rose_leads_the_report():
    s = generate_story(_two())
    assert s.headline == "Sales of 'Agra' fell 30% from 2023 to 2024: 33,000 less"
    assert s.executive_summary.startswith("Sales rose 18% from 2023 to 2024. Sales of 'Agra' fell 30%")
    first = s.top_insights[0]
    assert "'Agra' comes to 77,000 in 'Sales 2024', against 110,000 in 'Sales 2023'." in first.problem
    assert first.impact == "Without 'Agra', the change is +25.0%."
    assert first.severity in ("high", "warning") and any("Agra" in r for r in s.business_risks)
    assert any(o.startswith("Sales rose 18%") for o in s.opportunities)


def test_the_later_year_is_the_revenue_and_the_earlier_one_what_it_is_held_against():
    sc = build_scorecard(_two())
    m = {x.label: x for x in sc.metrics}
    assert (m["Revenue"].value, m["Revenue"].prior) == (sum(NOW), sum(WAS))
    assert (sc.period, sc.prior_period, sc.beside) == ("2024", "2023", True)
    assert not {"Records", "Revenue per record"} & set(m)         # a city is no record of a sale
    assert round(m["Revenue"].change, 1) == 18.0


@pytest.mark.parametrize("was,now,then,later", [
    ("2023 Sales", "2024 Sales", "2023", "2024"),
    ("Sales FY23", "Sales FY24", "FY23", "FY24"),
    ("Sales (2022-23)", "Sales (2023-24)", "2022-23", "2023-24"),
    ("Sales 1999", "Sales 2000", "1999", "2000"),
    ("Sales Jan", "Sales Feb", "Jan", "Feb"),
    ("Sales Q4 2023", "Sales Q1 2024", "Q4 2023", "Q1 2024"),
    ("Sales last year", "Sales this year", "last year", "this year"),
    ("Sales LY", "Sales", "last year", "this year"),
    ("Sales PY", "Sales CY", "last year", "this year"),
    ("Previous month sales", "Current month sales", "last month", "this month"),
    ("Sales previous", "Sales current", "the period before", "this period")])
def test_the_two_periods_are_found_however_they_are_written(was, now, then, later):
    for df in (_two(was, now), _two(was, now)[["City", now, was]]):       # whichever comes first
        x, = changes(df)
        assert (x.before, x.after, x.was, x.now) == (was, now, then, later)
        assert x.what.lower() == "sales" and x.good == 1
        assert _metrics(df)["Revenue"].value == sum(NOW)


def test_of_three_years_the_latest_two_are_compared():
    df = _two().assign(**{"Sales 2022": [v * 2 for v in WAS]})
    x, = changes(df)
    assert (x.before, x.after) == ("Sales 2023", "Sales 2024")
    assert latest(df, "Sales 2022") == "Sales 2024" and earlier(df) == {"Sales 2022", "Sales 2023"}
    assert "Sales 2022" not in " ".join(c.title for c in build_report_charts(df, domain="sales"))


def test_columns_called_only_by_the_year_are_the_total():
    s = generate_story(_two("2022", "2023", by="Country"))
    assert s.executive_summary.startswith("The total rose 18% from 2022 to 2023.")
    total = _metrics(_two("2022", "2023", by="Country"))["Total"]
    assert (total.value, total.prior, total.way) == (sum(NOW), sum(WAS), 0)     # nobody says more is good


def test_profit_beside_sales_is_told_too():
    df = _two(**{"Profit 2023": [v // 5 for v in WAS], "Profit 2024": [v * 3 // 20 for v in NOW]})
    s = generate_story(df)
    assert s.executive_summary.startswith("Sales rose 18% from 2023 to 2024. Profit fell 12% from 2023 to 2024.")
    m = _metrics(df)
    assert round(m["Profit margin"].value, 3) == 0.15 and round(m["Profit margin"].prior, 3) == 0.2


def test_a_group_that_moved_as_the_total_did_is_not_singled_out():
    df = _two(after=[round(v * 0.8) for v in WAS])
    s = generate_story(df)
    assert s.headline == "Sales fell 20% from 2023 to 2024"
    assert not any(c in s.headline + "".join(s.business_risks) for c in CITY)
    chart = next(c for c in build_report_charts(df, domain="sales") if c.kind == "change")
    assert chart.caption.startswith("All 8 changed by about as much, -20.0%.")


def test_no_change_is_no_minus_zero():
    same, hardly = _said(_two(after=WAS)), _said(_two(after=[*WAS[:-1], WAS[-1] - 2000]))
    assert "Sales did not change from 2023 to 2024" in same
    assert "Sales hardly changed from 2023 to 2024 (-0.2%)" in hardly
    assert "-0.0%" not in same and "rose 0%" not in same + hardly and "fell 0%" not in same + hardly


def test_more_spending_is_bad_news():
    df = _two("Expense Jan", "Expense Feb", by="Department", names=["HR", "IT", "Legal", "Ops", "Admin", "Sales",
                                                                     "Finance", "Support"],
              before=[50_000] * 8, after=[50_000, 50_000, 90_000] + [50_000] * 5)
    s = generate_story(df)
    assert "'Legal' rose 80% from Jan to Feb: 40,000 more" in s.headline
    assert not s.opportunities and any("Legal" in r for r in s.business_risks)
    spend = _metrics(df)["Spend"]
    assert spend.way == -1 and (spend.value, spend.prior) == (440_000, 400_000)


def test_from_a_loss_to_a_profit_there_is_no_percentage():
    df = _two("Profit 2023", "Profit 2024", [-3000, -900, -1500, 500, 100, 200, 250, 150],
              [300, 900, 600, 600, -100, 220, 300, 220], by="Branch")
    said = _said(df)
    assert "Profit went from -4,200 in 2023 to 3,040 in 2024" in said
    assert "Profit of 'Kochi' went from 100 in 2023 to -100 in 2024" in said
    assert "Agra +2,100 (from -1,500 to 600)" in said and "Agra -" not in said
    assert "changed most, by 3,300 more" in said                 # the exhibit is in amounts
    assert Metric("Profit", "money", 3040, -4200).change is None
    assert Metric("Profit", "money", -5040, -4200).change == pytest.approx(-20)      # a larger loss


def test_the_year_before_is_no_measure_that_moves_together_with_this_one():
    rng = np.random.default_rng(3)
    n = 60
    was = (1e5 * rng.normal(1, 0.3, n)).round()
    df = pd.DataFrame({"Store": [f"S{k:03d}" for k in range(n)], "Sales 2023": was,
                       "Sales 2024": (was * rng.normal(1.1, 0.02, n)).round()})
    assert same_figure("Sales 2023", "Sales 2024") and same_figure("Sales", "Sales LY")
    assert not same_figure("Sales 2023", "Profit 2023") and not same_figure("Sales", "Units")
    assert "move together" not in _said(df)


# ── what is not compared ──────────────────────────────────

_r = np.random.default_rng(0)


@pytest.mark.parametrize("df", [
    pd.DataFrame({"Country": CITY, "2022": np.linspace(2.5, 9.1, 8).round(1), "2023": np.linspace(3, 8, 8).round(1)}),
    pd.DataFrame({"City": CITY, "Price 2023": [90, 80, 70, 75, 60, 88, 91, 77],
                  "Price 2024": [95, 85, 75, 70, 66, 90, 99, 80]}),
    pd.DataFrame({"Region": CITY, "Growth rate 2023": [3, 4, 5, 6, 7, 8, 9, 2],
                  "Growth rate 2024": [4, 5, 6, 7, 8, 9, 2, 3]}),
    pd.DataFrame({"Student": [f"S{k}" for k in range(40)], "Marks 2023": _r.integers(30, 99, 40),
                  "Marks 2024": _r.integers(30, 99, 40)}),
    pd.DataFrame({"City": _r.choice(CITY, 60), "Q1": _r.integers(1, 6, 60), "Q2": _r.integers(1, 6, 60)}),
    pd.DataFrame({"Item": CITY, "Weight before": WAS, "Weight after": NOW}),
    pd.DataFrame({"City": CITY, "Sales": WAS, "Units": NOW})],
    ids=["shares", "prices", "rates", "marks", "questions", "before and after", "two measures"])
def test_rates_prices_and_answers_are_not_added_up(df):
    assert changes(df) == []
    assert "from 2022 to 2023" not in _said(df) and "from 2023 to 2024" not in _said(df)


# ── a statement with two years ────────────────────────────

def test_the_lines_of_a_statement_have_no_total():
    df = _statement()
    column, ways = statement_lines(df)
    assert column == "Particulars"
    assert (ways["Sales"], ways["Salaries"], ways["Net profit"], ways["Total expenses"]) == (1, -1, 1, 0)
    said, s = _said(df), generate_story(df)
    assert "The total" not in said and "comes to 15," not in said
    assert s.headline == "'Net profit' fell 25% from FY 2022-23 to FY 2023-24: 190,000 less"
    assert s.executive_summary.startswith("'Sales' rose 12% from FY 2022-23 to FY 2023-24: 600,000 more.")
    assert "'Net profit' was 15.2% of 'Sales' in FY 2022-23 and 10.2% in FY 2023-24." in s.key_findings
    # Goods cost 17% more for 12% more sales; marketing doubled.
    assert any(r.startswith("'Marketing' rose 105%") for r in s.business_risks)
    m = _metrics(df)
    assert list(m) == ["Sales", "Net profit"] and m["Net profit"].way == 1


@pytest.mark.parametrize("by,names", [
    ("Department", ["Sales", "Marketing", "HR", "IT", "Legal", "Rent", "Travel", "Support"]),
    ("Cost centre", ["Sales", "Marketing", "HR", "IT", "Legal", "Finance", "Admin", "Support"]),
    ("Head", ["Sales", "Marketing", "HR", "IT", "Legal", "Finance", "Admin", "Support"]),
    ("Head", ["Salaries", "Rent", "Travel", "Power", "Internet", "Repairs", "Audit fee", "Insurance"]),
    ("City", CITY)])
def test_departments_and_costs_can_be_added_up(by, names):
    df = _two("FY23", "FY24", by=by, names=names)
    assert statement_lines(df) is None
    assert generate_story(df).executive_summary.startswith("The total rose 18% from FY23 to FY24.")


def test_a_list_of_costs_counts_a_rise_as_bad():
    costs = ["Salaries", "Rent", "Travel", "Power", "Internet", "Repairs", "Audit fee", "Insurance"]
    df = _two("FY23", "FY24", by="Head", names=costs)
    assert changes(df)[0].good == -1 and _metrics(df)["Total"].way == -1
    assert any("The total rose 18%" in r for r in generate_story(df).business_risks)


# ── totals without a second period ────────────────────────

GRID = pd.DataFrame([{"Region": a, "Product": b, "Sales": 1000 * (4 - i) + 100 * k, "Units": 10 + k}
                     for i, a in enumerate(["North", "South", "East", "West"])
                     for k, b in enumerate(["Pens", "Books", "Bags"])])


def test_a_grid_of_totals_says_who_brings_most():
    assert parts_of(GRID) == ["Region", "Product"] and held_totals(GRID) == "12 rows"
    s = generate_story(GRID)
    total, north = int(GRID["Sales"].sum()), int(GRID.query("Region == 'North'")["Sales"].sum())
    assert s.headline == "'North' has the largest total sales: {:,}, {:.0f}% of {:,}".format(
        north, north / total * 100, total)
    assert "per record" not in _said(GRID) and "per transaction" not in _said(GRID)
    assert set(_metrics(GRID)) == {"Revenue", "Units"}


def test_a_list_of_sales_is_no_sheet_of_totals():
    orders = pd.DataFrame({"Order ID": range(1, 61), "City": _r.choice(CITY, 60),
                           "Product": _r.choice(["Pens", "Books"], 60), "Amount": _r.normal(900, 200, 60).round()})
    assert parts_of(orders) == [] and held_totals(orders) == ""
    customers = pd.DataFrame({"Customer": [f"C{k}" for k in range(24)], "Sales": range(500, 524)})
    assert held_totals(customers) == ""


def test_eight_totals_are_no_sample_of_eight():
    totals, orders = assess_readiness(_two()), assess_readiness(pd.DataFrame({
        "Order ID": range(1, 9), "City": ["Pune", "Delhi"] * 4, "Amount": WAS}))
    assert totals.ready and not any("only 8 rows" in i.issue for i in totals.issues)
    assert not orders.ready and any("only 8 rows" in i.issue for i in orders.issues)
    assert generate_story(_two()).analysis_confidence == \
        "8 rows of totals: they show where the figures went, not why."


# ── the dashboard and the report ──────────────────────────

def _upload(client, df):
    r = client.post("/api/datasets/upload", files={"file": ("t.csv", df.to_csv(index=False).encode())})
    assert r.status_code == 200, r.text
    return r.json()["meta"]["dataset_id"]


def _cards(client, ds, filters=()):
    got = client.post(f"/api/charts/{ds}/kpis", json={"filters": list(filters)}).json()
    return {c["label"]: c for c in got["kpis"]}, got.get("period")


def test_the_cards_hold_this_year_against_last(client):
    cards, period = _cards(client, _upload(client, _two()))
    assert cards["Revenue"]["value"] == sum(NOW) and cards["Revenue"]["delta"] == 18.0
    assert cards["Revenue"]["sub"] == "vs 860.0K in 2023" and cards["Revenue"]["delta_good"] is True
    assert period == "2024 against 2023"
    cards, period = _cards(client, _upload(client, _two("Sales last year", "Sales this year")))
    assert cards["Revenue"]["sub"] == "vs 860.0K last year" and period == "this year against last year"


def test_one_city_keeps_its_comparison_under_a_filter(client):
    ds = _upload(client, _two())
    cards, _ = _cards(client, ds, [{"column": "City", "op": "eq", "value": "Agra"}])
    assert cards["Revenue"]["value"] == 77_000 and cards["Revenue"]["delta"] == -30.0


def test_a_card_from_a_loss_to_a_profit_names_both(client):
    df = _two("Profit 2023", "Profit 2024", [-3000, -900, -1500, 500, 100, 200, 250, 150],
              [300, 900, 600, 600, -100, 220, 300, 220], by="Branch")
    cards, _ = _cards(client, _upload(client, df))
    assert cards["Profit"]["sub"] == "vs -4,200 in 2023" and "delta" not in cards["Profit"]


def test_the_dashboard_opens_with_a_bar_for_each_city(client):
    ds = _upload(client, _two())
    tiles = client.get(f"/api/charts/{ds}/auto-tiles").json()["tiles"]
    assert [(t["type"], t["title"]) for t in tiles] == [("bar", "Sales 2024 by city")]
    fig = client.post(f"/api/charts/{ds}/build", json=dict(tiles[0], filters=[])).json()["figure"]
    assert len(fig["data"][0]["x"]) == 8
    tiles = client.get(f"/api/charts/{_upload(client, GRID)}/auto-tiles").json()["tiles"]
    assert [t["title"] for t in tiles][:2] == ["Total sales by region", "Total sales by product"]
    assert not any(t["type"] == "histogram" for t in tiles)


def _pdf_text(client, ds, lang="en"):
    from pypdf import PdfReader
    r = client.post(f"/api/reports/{ds}/pdf", json={"language": lang})
    assert r.status_code == 200, r.text[:200]
    return " ".join(" ".join(p.extract_text() for p in PdfReader(io.BytesIO(r.content)).pages).split())


def test_the_report_of_a_statement_averages_nothing(client):
    text = _pdf_text(client, _upload(client, _statement()))
    assert "'Net profit' fell 25%" in text and "Performance scorecard" in text
    assert "ready to analyse" in text and "not ready" not in text
    # The mean of revenue, rent and profit is no figure.
    for gone in ("Descriptive statistics", "Statistical Analysis", "How spread out each measure is"):
        assert gone not in text, gone


@pytest.mark.parametrize("df", [_two(), _statement(), GRID, _two("2022", "2023", by="Country"),
                                _two("Sales LY", "Sales", after=WAS)],
                         ids=["two years", "statement", "grid", "only years", "no change"])
def test_the_hindi_report_leaves_nothing_in_english(client, df):
    i18n.clear_misses()
    _pdf_text(client, _upload(client, df), "hi")
    assert i18n.misses() == {}


def test_a_title_keeps_the_period_as_it_is_written():
    assert _mid("Sales FY23") == "sales FY23" and _mid("Expense Jan") == "expense Jan"
    assert _mid("Revenue LY") == "revenue LY" and _mid("Net revenue") == "net revenue"


def test_a_broken_sheet_costs_only_its_own_findings(monkeypatch, caplog):
    import app.engines.domains.totals as totals
    monkeypatch.setattr(totals, "changes", lambda df: 1 / 0)
    assert totals_insights(_two())["insights"] == [] and "sheet of totals failed" in caplog.text
