"""
What was planned beside what came of it: a budget, a target, a quota or an
estimate, in any kind of file. Each file holds one planted gap, or none, or is
one that is easily misread: a plan repeated on every row it covers, months
still to come, a profit and loss sheet, a list of unlike measures.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from app import i18n
from app.engines.change_drivers import explain_change
from app.engines.chart_exporter import build_report_charts
from app.engines.domains import plans
from app.engines.forecast import _monthly_source
from app.engines.scorecard import build_scorecard
from app.engines.story_engine import generate_story
from app.services.columns import covered, named, profit_column


def _titles(story, *categories):
    return [i.title for i in story.top_insights
            if i.category in (categories or ("target", "finance_budget"))]


def _said(story) -> str:
    parts = [story.headline, story.executive_summary, *story.key_findings, *story.business_risks,
             *story.opportunities, *story.recommended_actions]
    for i in story.top_insights:
        parts += [i.title, i.problem, i.cause, i.evidence, i.action, i.impact]
    return " ".join(str(p) for p in parts)


def _captions(df, domain="general") -> str:
    return " ".join(c.title + ": " + c.caption for c in build_report_charts(df, domain=domain))


# ── in any kind of file ───────────────────────────────────

def _file(plan, result, by, much, seed=2, n=600):
    r = np.random.default_rng(seed)
    who, p = r.choice(["A1", "B2", "C3", "D4"], n), r.gamma(5, 2000, n)
    return pd.DataFrame({by: who, plan: p.round(),
                         result: (p * np.where(who == "A1", much, 1) * r.normal(1, .1, n)).round()})


@pytest.mark.parametrize("plan,result,by,much,title", [
    ("Target", "Sales", "Region", .75, r"'A1' is 2\d% short of its target: [\d,]+ less than planned"),
    ("Quota", "Sales", "Sales Rep", .75, r"'A1' is 2\d% short of its quota: "),
    ("target_sales", "actual_sales", "store", .75, r"'A1' is 2\d% short of its target: "),
    ("Budget", "Actual", "Region", 1.3, r"'A1' is (29|3\d)% over budget: "),
    ("Budgeted Cost", "Actual Cost", "Project", 1.3, r"'A1' is (29|3\d)% over budget: "),
    ("Estimated Hours", "Actual Hours", "Project", 1.5, r"'A1' is (4|5)\d% over its estimate: "),
    ("planned_units", "actual_units", "machine", .75, r"'A1' is 2\d% below its plan: "),
    ("forecast", "actual", "sku", 1.3, r"'A1' is (29|3\d)% above its forecast: "),
])
def test_who_is_furthest_from_plan_is_the_headline(plan, result, by, much, title):
    """Only a finance file by department was asked; the others had their
    medians compared, or "No finding stands out" over a region 30% off."""
    story = generate_story(_file(plan, result, by, much))
    assert re.match(title, _titles(story)[0]), _titles(story)
    assert "'A1'" in story.headline
    kept = generate_story(_file(plan, result, by, 1.0))
    assert not _titles(kept), _titles(kept)


def test_an_estimate_and_what_it_was_made_for_are_no_relationship():
    """"'Estimated Hours' and 'Actual Hours' move together (r=0.87)"."""
    df = _file("Estimated Hours", "Actual Hours", "Project", 1.5)
    assert "move together" not in _said(generate_story(df))
    assert plans.one_thing("Estimated Hours", "Actual Hours")
    assert not plans.one_thing("Estimated Hours", "Actual Cost")


def test_what_is_called_a_budget_or_a_target_is_not_always_a_plan():
    r = np.random.default_rng(3)
    films = pd.DataFrame({"title": ["F%d" % i for i in range(300)], "genre": r.choice(list("ABC"), 300),
                          "budget": r.gamma(2, 2e7, 300).round(), "revenue": r.gamma(2, 5e7, 300).round()})
    model = pd.DataFrame({"f1": r.normal(0, 1, 300), "f2": r.normal(5, 2, 300),
                          "target": r.normal(100, 20, 300)})
    lakhs = pd.DataFrame({"Region": list("NSEW"), "Budget (lakh)": [12, 15, 9, 20],
                          "Actual": [1250000, 1490000, 880000, 2100000]})
    for df in (films, model, lakhs):
        assert plans.plan_of(df) is None
        assert not _titles(generate_story(df))


def test_a_target_of_few_points_keeps_its_decimals():
    """"1 less than planned" of 4.1 against 4.8."""
    df = pd.DataFrame({"Team": list("ABC"), "Target": [4.8, 4.8, 4.5], "Actual": [4.1, 4.9, 4.4]})
    assert _titles(generate_story(df))[0] == "'A' is 15% short of its target: 0.70 less than planned"


# ── a plan repeated on the rows it covers ─────────────────

def _deals(seed=5, n=600):
    """A year's quota on every deal. Rep 3 reaches about half of it, the
    others are near theirs."""
    r = np.random.default_rng(seed)
    who, amount = r.choice(["Rep %d" % i for i in range(8)], n), r.gamma(3, 2000, n).round()
    each = pd.Series(amount).groupby(who).sum()
    quota = {k: round(v / (.55 if k == "Rep 3" else 1)) for k, v in each.items()}
    return pd.DataFrame({"Date": pd.Timestamp("2024-01-01") + pd.to_timedelta(r.integers(0, 366, n), "D"),
                         "Sales Rep": who, "Quota": [quota[k] for k in who], "Sales": amount})


@pytest.mark.parametrize("change", [lambda d: d, lambda d: d.drop(columns="Date"),
                                    lambda d: d.assign(Date=d["Date"] + pd.DateOffset(months=3))],
                         ids=["calendar year", "no dates", "April to March"])
def test_a_quota_on_every_deal_is_counted_once(change):
    """Added up for each deal, a team at quota stood at 13% of it."""
    df = change(_deals())
    found = plans.find(df)
    assert found.once == ("Sales Rep", "") and len(found.rows) == 8
    assert .85 < found.came / found.planned < 1
    story = generate_story(df)
    assert _titles(story)[0].startswith("'Rep 3' is 45% short of its quota")
    assert "'Quota' repeats on the rows of each 'Sales Rep': it is counted once for each." in _said(story)


def test_a_years_quota_is_not_missed_by_four_months_of_deals():
    df = _deals()
    assert plans.find(df[df["Date"] < "2024-05-01"]) is None


def test_a_months_target_on_each_day_is_counted_once_a_month():
    r = np.random.default_rng(6)
    size, rows = {"S1": 1e5, "S2": 1.5e5, "S3": 9e4}, []
    for store, target in size.items():
        for day in pd.date_range("2024-01-01", "2024-06-12"):
            got = r.gamma(20, target / 30.4 / 20 * (.7 if store == "S2" else 1))
            rows.append((day, store, target * (1 + .05 * (day.month % 3)), got))
    df = pd.DataFrame(rows, columns=["Date", "Store", "Target", "Sales"])
    found = plans.find(df)
    assert found.once == ("Store", "month")
    assert len(found.rows) == 15                         # June has 12 days: left out
    assert found.left_out == ["Months the data only partly covers are left out."]
    assert _titles(generate_story(df))[0].startswith("'S2' is 3")
    # Its own target for each day, instead.
    daily = plans.find(df.assign(Target=(df["Target"] / 30).round()))
    assert daily.once is None and len(daily.rows) == len(df)


def test_one_target_for_the_company_is_drawn_beside_its_months():
    days, r = pd.date_range("2024-01-01", "2024-06-30"), np.random.default_rng(7)
    df = pd.DataFrame({"Date": days, "Target": np.where(days.month < 4, 300000, 330000),
                       "Sales": r.normal(10000, 900, len(days)).round()})
    assert plans.find(df).once == ("", "month")
    said = _captions(df, "sales")
    assert "Monthly total sales against target" in said and "It was above target in" in said
    reached = next(m for m in build_scorecard(df).metrics if m.label == "Target reached")
    assert .85 < reached.value < 1.05 < reached.prior * 1.1              # the target rose in April
    # Of a part of the days, the month's target is not theirs.
    part = build_scorecard(df[df["Date"].dt.dayofweek < 5], filtered=True)
    assert "Target reached" not in [m.label for m in part.metrics]


# ── months still to come ──────────────────────────────────

def _year_so_far(blank, months="dates"):
    r, rows = np.random.default_rng(8), []
    for m in pd.date_range("2024-01-01", periods=12, freq="MS"):
        for d, b in (("IT", 5e4), ("HR", 2e4), ("Sales", 7e4)):
            rows.append((m, d, b, round(b * r.normal(1, .03)) if m.month <= 6 else blank))
    df = pd.DataFrame(rows, columns=["Month", "Department", "Budget", "Actual"])
    return df if months == "dates" else df.assign(Month=df["Month"].dt.strftime("%b"))


@pytest.mark.parametrize("blank", [0, np.nan])
@pytest.mark.parametrize("months", ["dates", "names"])
def test_months_still_to_come_are_no_result(blank, months):
    """"Monthly total actual fell: 142,832 … 0 over the last 2"."""
    df = _year_so_far(blank, months)
    story = generate_story(df)
    note = "18 rows have a plan for after {} but no result yet, and are left out.".format(
        "Jun 2024" if months == "dates" else "Jun")
    assert note in " ".join(story.key_findings)
    assert not _titles(story), _titles(story)               # on budget so far
    assert " fell" not in _said(story) + _captions(df, "finance")
    card = build_scorecard(df)
    used = next(m for m in card.metrics if m.label == "Budget used")
    assert .97 < used.value < 1.03 and note in card.notes


def test_the_forecast_goes_on_from_the_last_result():
    r, months = np.random.default_rng(9), pd.date_range("2022-01-01", periods=36, freq="MS")
    came = np.where(np.arange(36) < 30, r.normal(1e5, 4e3, 36).round(), 0)
    df = pd.DataFrame({"Month": months, "Target": 1e5, "Revenue": came})
    monthly = _monthly_source(df)[2]
    assert len(monthly) == 30 and monthly.iloc[-1] > 8e4
    change = explain_change(df)
    assert change is None or change.current > 0


# ── rows that cannot be added up ──────────────────────────

def _statement(**much):
    """A profit and loss sheet by month."""
    r, rows = np.random.default_rng(10), []
    for m in pd.date_range("2024-01-01", periods=12, freq="MS"):
        for line, b in (("Revenue", 1e6), ("Cost of sales", 4e5), ("Salaries", 2e5),
                        ("Marketing", 8e4), ("Rent", 5e4)):
            rows.append((m, line, b, round(b * much.get(line, 1) * r.normal(1, .01))))
    return pd.DataFrame(rows, columns=["Month", "Account", "Budget", "Actual"])


def test_a_statement_is_judged_line_by_line():
    """More revenue than budgeted counted as overspending, and revenue was
    "55% of the total" of revenue and costs."""
    df = _statement(Revenue=.92, Marketing=1.35)
    story = generate_story(df)
    big, small = _titles(story)
    assert re.match(r"'Marketing' is 3[456]% over budget", big), big
    assert re.match(r"'Revenue' is [89]% short of its budget", small), small
    text = _said(story) + _captions(df, "finance")
    assert "'Actual' comes to" not in text and "of the total" not in text and "Monthly total" not in text
    better = generate_story(_statement(Revenue=1.25))
    assert len(_titles(better)) == 1
    assert re.match(r"'Revenue' is 2[456]% above its budget", _titles(better)[0]), _titles(better)
    assert better.top_insights[0].severity == "positive" and not better.business_risks


def test_costs_written_as_minus_amounts_are_costs():
    df = _statement(Revenue=.92, Marketing=1.35)
    minus = df["Account"] != "Revenue"
    df.loc[minus, ["Budget", "Actual"]] *= -1
    titles = _titles(generate_story(df))
    assert re.match(r"'Marketing' is 3[456]% over budget", titles[0]), titles


def test_unlike_measures_have_no_total():
    df = pd.DataFrame({"KPI": ["Customer satisfaction", "Defects", "Revenue", "On-time delivery rate",
                               "Average handling time", "NPS"],
                       "Target": [90, 20, 1000000, 95, 300, 50],
                       "Actual": [78, 34, 1040000, 93, 290, 41]})
    story = generate_story(df)
    assert _titles(story)[0] == "'Defects' is 70% over its target: 14 more than planned"
    assert "'Actual' comes to" not in _said(story)
    assert build_scorecard(df).metrics == []


def test_a_sales_department_is_no_line_of_income():
    df = pd.DataFrame({"Department": ["Sales", "HR", "IT", "Ops"], "Budget": [500, 200, 300, 900],
                       "Actual": [690, 198, 305, 890]})
    assert _titles(generate_story(df))[0].startswith("'Sales' is 38% over budget")


def test_running_totals_are_not_added_up():
    """"Monthly average ytd actual rose 600%"."""
    months = pd.date_range("2024-01-01", periods=12, freq="MS")
    df = pd.DataFrame([(m, d, b * (i + 1), b * (i + 1) * 1.1) for i, m in enumerate(months)
                       for d, b in (("IT", 5e4), ("HR", 2e4))],
                      columns=["Month", "Department", "YTD Budget", "YTD Actual"])
    assert plans.plan_of(df) is None
    text = _said(generate_story(df)) + _captions(df, "finance")
    assert " rose" not in text and "Monthly" not in text


# ── the months a file covers ──────────────────────────────

def _months(freq, periods=30):
    return pd.Series(pd.date_range("2023-01-01", periods=periods, freq=freq))


@pytest.mark.parametrize("freq", ["MS", "ME"])
def test_a_summary_by_month_covers_its_latest_month(freq):
    """Dated on the 1st, every such file lost its latest month."""
    first, last = covered(_months(freq))
    assert (str(first), str(last)) == ("2023-01", "2025-06")
    r = np.random.default_rng(11)
    df = pd.DataFrame({"Month": _months(freq), "Revenue": np.r_[r.normal(1e5, 500, 29), 1.5e5].round()})
    assert build_scorecard(df).period == "12 months to Jun 2025"
    assert len(_monthly_source(df)[2]) == 30


def test_a_month_with_half_its_days_is_not_covered():
    days = pd.Series(pd.date_range("2023-01-20", "2023-06-12"))
    first, last = covered(days)
    assert (str(first), str(last)) == ("2023-02", "2023-05")
    # A shop closed on the last two days of the month still covers it.
    first, last = covered(pd.Series(pd.date_range("2023-01-02", "2023-06-28")))
    assert (str(first), str(last)) == ("2023-01", "2023-06")


# ── which column is which ─────────────────────────────────

def test_the_profit_is_this_periods_profit():
    r = np.random.default_rng(12)
    for other in ("Previous Profit", "Expected Profit", "Last Year Profit", "Budgeted Profit"):
        df = pd.DataFrame({"Revenue": r.normal(100, 5, 50), other: r.normal(10, 1, 50)})
        assert profit_column(df) is None, other
        assert profit_column(df.assign(Profit=r.normal(12, 1, 50))) == "Profit"


def test_short_names_of_plans_are_read():
    for name in ("Tgt", "Sales Tgt", "BGT", "Fcst"):
        assert named(name, *plans.PLANS), name
    assert not named("Targeted Segment Budgerigar", "budget")


# ── in Hindi ──────────────────────────────────────────────

@pytest.mark.parametrize("df", [_deals(), _statement(Revenue=.92, Marketing=1.35), _year_so_far(0),
                                _file("Estimated Hours", "Actual Hours", "Project", 1.5)],
                         ids=["quota", "statement", "year so far", "hours"])
def test_a_hindi_report_has_the_plan_in_hindi(client, df):
    up = client.post("/api/datasets/upload",
                     files={"file": ("plan.csv", df.to_csv(index=False).encode())})
    i18n.clear_misses()
    r = client.post("/api/reports/{}/pdf".format(up.json()["meta"]["dataset_id"]),
                    json={"language": "hi"})
    assert r.status_code == 200, r.text[:300]
    assert not i18n.misses(), i18n.misses()
