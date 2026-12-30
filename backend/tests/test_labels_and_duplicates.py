"""
What a column or a row is, decided once for every page: shop 7 is a name and
not a quantity, a month is not averaged, and two people who gave the same
answers are two people.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from app.engines.data_cleaner import auto_clean
from app.engines.data_loader import load_file
from app.engines.domains.base import (
    group_columns, is_id_column, labels_as_text, measure_columns)
from app.engines.readiness import assess_readiness
from app.services.duplicates import Repeats, repeated_rows
from app.services.uploads import FileShim


def _loaded(df: pd.DataFrame) -> pd.DataFrame:
    return load_file(FileShim("f.csv", df.to_csv(index=False).encode())).df


# ── rows that are alike, and copies ───────────────────────

@pytest.fixture(scope="module")
def survey():
    rng = np.random.default_rng(1)
    return pd.DataFrame({f"question_{i}": rng.integers(1, 6, 2000) for i in range(1, 5)})


@pytest.fixture(scope="module")
def orders():
    rng = np.random.default_rng(2)
    n = 3000
    return pd.DataFrame({
        "region": rng.choice(["N", "S", "E"], n), "units": rng.integers(1, 9, n),
        "customer": rng.integers(1000, 3000, n), "amount": rng.gamma(2, 400, n).round(2)})


def test_the_same_four_answers_from_two_people_are_kept(survey):
    """Auto-clean deleted 1,187 of these 2,000 people."""
    alike = int(survey.duplicated().sum())
    assert alike > 1000
    assert repeated_rows(survey) == Repeats(copies=0, alike=alike)
    cleaned, report = auto_clean(survey)
    assert len(cleaned) == 2000 and report.duplicates_removed == 0
    assert any("records can be alike" in a.action for a in report.actions)
    ready = assess_readiness(survey)
    assert ready.ready and not [i for i in ready.issues if "duplicate" in i.issue]


def test_orders_exported_twice_are_removed(orders):
    twice = pd.concat([orders, orders.sample(100, random_state=0)], ignore_index=True)
    assert repeated_rows(twice) == Repeats(copies=100)
    cleaned, report = auto_clean(twice)
    assert len(cleaned) == 3000 and report.duplicates_removed == 100
    assert [i.blocking for i in assess_readiness(twice).issues if "duplicate" in i.issue] == [True]


def test_a_few_repeats_are_mentioned_but_do_not_stop_the_analysis(orders):
    """Two rows in 1,500 made a file of grade A "not ready to analyse"."""
    few = pd.concat([orders, orders.iloc[:2]], ignore_index=True)
    found = [i for i in assess_readiness(few).issues if "duplicate" in i.issue]
    assert [i.blocking for i in found] == [False]
    assert "2 duplicate rows" in found[0].issue and assess_readiness(few).ready


def test_a_column_edited_after_the_copy_does_not_hide_the_copy_that_is_left(orders):
    numbered = orders.assign(order_no=np.arange(3000))
    twice = pd.concat([numbered, numbered], ignore_index=True)
    twice.loc[:2999, "amount"] = np.nan
    twice.loc[0, "amount"] = orders.amount[0]                    # one pair is still equal
    assert repeated_rows(twice) == Repeats(copies=1)


def test_rows_with_lists_in_them_can_be_compared():
    df = pd.DataFrame({"tags": [["a"], ["a"], ["b"]], "n": [1, 1, 2]})
    assert repeated_rows(df).copies == 1
    assert repeated_rows(df.iloc[:1]) == Repeats() == repeated_rows(pd.DataFrame())


# ── codes, flags and calendar numbers ─────────────────────

@pytest.fixture(scope="module")
def shops():
    """45 shops of very different size, numbered; the rest is chance."""
    rng = np.random.default_rng(3)
    n = 6000
    shop = rng.integers(1, 46, n)
    size = np.linspace(5_000, 50_000, 46)
    return _loaded(pd.DataFrame({
        "Store": shop, "Dept No": rng.integers(1, 9, n), "ProductKey": rng.integers(200, 2500, n),
        "ship-postal-code": rng.integers(110001, 855117, n), "Year": rng.integers(2019, 2024, n),
        "Month": rng.integers(1, 13, n), "IsHoliday": rng.integers(0, 2, n),
        "Weekly_Sales": (size[shop] * rng.gamma(9, 1 / 9, n)).round(2),
        "Temperature": rng.normal(60, 15, n).round(1)}))


def test_only_quantities_are_measures(shops):
    assert measure_columns(shops) == ["Weekly_Sales", "Temperature"]
    assert group_columns(shops) == ["Store", "Dept No", "Year", "Month", "IsHoliday"]


def test_every_page_compares_the_numbered_shops_and_averages_no_code(shops):
    from app.engines.bi_engine import run_bi
    from app.engines.eda_engine import run_eda
    from app.engines.insight_engine import generate_insights
    from app.engines.stats_engine import analyze
    from app.engines.story_engine import generate_story
    means = shops.groupby("Store").Weekly_Sales.mean()
    top, low = means.idxmax(), means.idxmin()

    bi = run_bi(shops)
    assert (bi.cohorts[0].metric_col, bi.cohorts[0].cohort_col) == ("Weekly_Sales", "Store")
    assert (bi.cohorts[0].best_cohort, bi.cohorts[0].worst_cohort) == (top, low)
    assert {b.column for b in bi.benchmarks} == {"Weekly_Sales", "Temperature"}
    eda = run_eda(shops)
    assert eda.numeric_cols == ["Weekly_Sales", "Temperature"]
    assert any("'Store'" in f and "highest" in f for f in eda.key_findings)
    assert analyze(shops).numeric_cols == ["Weekly_Sales", "Temperature"]
    assert not any("Holiday" in i["title"] or "Month" in i["title"] for i in generate_insights(shops))
    assert "'Weekly_Sales' by 'Store': the median" in generate_story(shops).headline


def test_an_even_split_is_not_reported_as_a_finding(shops):
    """"The largest 2 of 8 groups hold 26% of it": an even split is 25%."""
    from app.engines.bi_engine import run_bi
    bi = run_bi(shops)
    assert bi.pareto and not any(p.pareto_holds for p in bi.pareto)
    assert not any("spread across" in i for i in bi.key_insights)


@pytest.mark.parametrize("name, values, calendar", [
    ("Order Month", range(1, 13), True), ("month_no", range(1, 13), True), ("Hour", range(24), True),
    ("fiscal_year", range(2015, 2025), True), ("OrderYear", [2020, 2021, 2022], True),
    ("Quarter", [1, 2, 3, 4], True),
    ("months", range(1, 13), False),              # a duration
    ("Months in stock", range(1, 13), False), ("years_at_company", range(1, 13), False),
    ("Month", range(100, 160), False),            # not a month
    ("day_rate", range(1, 20), False), ("weekly_hours", range(20, 50), False),
])
def test_what_is_a_part_of_a_date(name, values, calendar):
    from app.engines.domains.base import is_calendar_number
    assert is_calendar_number(name, pd.Series(list(values) * 20)) is calendar


def test_a_flag_is_a_yes_or_no_and_not_any_two_numbers():
    df = pd.DataFrame({"promo": [0, 1] * 50, "answer": [1, 2] * 50, "member": [True, False] * 50,
                       "price": [100.0, 200.0] * 50})
    assert measure_columns(df) == ["price"]
    shown = labels_as_text(df)
    assert set(shown.promo) == {"0", "1"} and set(shown.member) == {"Yes", "No"}
    assert shown.price.equals(df.price) and df.promo.dtype.kind == "i"       # the file is untouched


def test_a_role_the_user_confirmed_wins(client):
    from test_column_roles import _save, _stores, _upload
    df = _stores().assign(month=lambda d: d.branch, floor=lambda d: d.branch)
    ds = _upload(client, df)
    numeric = client.get(f"/api/analytics/{ds}/stats").json()["numeric_cols"]
    assert "floor" in numeric and not {"branch", "month"} & set(numeric)
    assert _save(client, ds, {"month": {"role": "measure", "direction": 0},
                              "branch": {"role": "measure", "direction": 0},
                              "floor": {"role": "category"}}).status_code == 200
    numeric = client.get(f"/api/analytics/{ds}/stats").json()["numeric_cols"]
    assert {"month", "branch"} <= set(numeric) and "floor" not in numeric


def test_a_text_code_that_names_groups_is_one_and_a_reference_is_not():
    rng = np.random.default_rng(4)
    regions = pd.Series(rng.choice(["R1", "R2", "R3"], 300))
    assert not is_id_column("region_code", regions)
    assert is_id_column("order_code", pd.Series([f"A{i}" for i in range(300)]))


# ── what the report says ──────────────────────────────────

@pytest.fixture(scope="module")
def staff():
    """Overtime triples leaving; nothing else has anything to do with it."""
    rng = np.random.default_rng(3)
    n = 1500
    overtime = rng.random(n) < .28
    left = rng.random(n) < np.where(overtime, .35, .08)
    df = pd.DataFrame({f"code_{i}": rng.choice(list("ABC"), n) for i in range(7)})
    return df.assign(OverTime=np.where(overtime, "Yes", "No"), Age=rng.integers(18, 60, n),
                     MonthlyIncome=rng.gamma(4, 1500, n).round(),
                     Attrition=np.where(left, "Yes", "No"))


def test_the_exhibits_follow_the_finding(staff):
    """They led with "OverTime rate by code 0" (p = 0.70)."""
    from app.engines.chart_exporter import build_report_charts
    first = build_report_charts(staff, domain="hr")[0]
    rates = staff.groupby("OverTime").Attrition.apply(lambda a: (a == "Yes").mean() * 100)
    assert first.title == "Attrition rate by overtime"
    assert f"highest in Yes ({rates['Yes']:.0f}%), lowest in No ({rates['No']:.0f}%)" in first.caption


def test_one_figure_for_one_fact(staff):
    """The same report said 10% and 11% for the staff without overtime."""
    from app.engines.story_engine import generate_story
    story = generate_story(staff)
    rates = staff.groupby("OverTime").Attrition.apply(lambda a: (a == "Yes").mean() * 100)
    yes, no = f"{rates['Yes']:.0f}%", f"{rates['No']:.0f}%"
    card = next(i for i in story.top_insights if "OverTime" in i.title)
    assert yes in card.title and no in card.title
    assert f"{yes}, against {no}" in story.executive_summary
    assert "No finding" not in story.headline


@pytest.mark.parametrize("name, label", [
    ("MonthlyIncome", "Monthly income"), ("OverTime", "Overtime"), ("tenure_years", "Tenure years"),
    ("YearsAtCompany", "Years at company"), ("SKU", "SKU"), ("GMV", "GMV"), ("Unit Price", "Unit Price"),
])
def test_column_names_read_as_words(name, label):
    from app.engines.chart_exporter import _label
    assert _label(name) == label


def test_what_people_earn_is_not_added_up_but_income_is():
    from app.engines.chart_exporter import is_additive
    assert not is_additive("MonthlyIncome") and not is_additive("applicant_income")
    assert is_additive("income") and is_additive("net_income")


@pytest.mark.parametrize("a, b, shown", [
    (17.3, 7.56, ("17.30", "7.56")), (6.01, 2.0, ("6.01", "2.00")), (0.104, 0.028, ("0.104", "0.028")),
    (120.4, 80.2, ("120", "80.2")), (1200.0, 900.0, ("1,200", "900")), (5.0, 2.0, ("5", "2")),
])
def test_two_figures_are_given_at_one_precision(a, b, shown):
    from app.engines.chart_exporter import fmt_pair
    assert fmt_pair(a, b) == shown


def test_a_small_difference_in_an_ab_test_is_not_rounded_away():
    from app.engines.ab_test_engine import run_continuous_test
    rng = np.random.default_rng(5)
    a, b = (pd.Series(rng.normal(mean, 0.00005, 4000)) for mean in (0.000412, 0.000431))
    r = run_continuous_test(a, b)
    assert r.is_significant
    assert r.absolute_diff == pytest.approx(b.mean() - a.mean(), rel=.01)
    assert (r.mean_a, r.mean_b) == pytest.approx((a.mean(), b.mean()), rel=.001)
    assert 0 < r.ci_lower < r.absolute_diff < r.ci_upper
