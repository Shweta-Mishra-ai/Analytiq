"""
What the business page and the staff report say about a file: nothing about
pure chance, the main thing about a file with something in it, and the figures
of the groups they name.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.engines.bi_engine import (
    _generate_key_insights, analyze_cohort, analyze_root_cause,
    analyze_segment_health, run_bi)


# ── chance is not a finding ───────────────────────────────

def _noise(seed, rows=300, measures=10, groups=4):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f"measure_{i}": rng.gamma(2, 10, rows) for i in range(measures)})
    for i in range(groups):
        df[f"group_{i}"] = rng.choice(list("ABCD"), rows)
    return df


def test_random_tables_rarely_get_a_root_cause():
    """More than half of them did. Up to one in twenty is what testing at 5%
    allows; 6 of 60 or more would happen by luck less than one time in twenty."""
    named = sum(bool(analyze_root_cause(_noise(s), "measure_0").drivers) for s in range(60))
    assert named <= 6


def test_random_staff_files_rarely_get_an_attrition_driver():
    from app.engines.domains.hr import _run_attrition
    named = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        df = _noise(seed, 400).assign(attrition=rng.choice(["Yes", "No"], 400, p=[.16, .84]))
        named += bool(_run_attrition(df).top_drivers)
    assert named <= 6


def test_no_segment_of_a_random_file_needs_attention():
    for seed in range(25):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({"branch": rng.choice(list("ABCDEFGH"), 200),
                           "revenue": rng.gamma(3, 100, 200), "complaints": rng.poisson(2, 200)})
        assert not any("attention" in i for i in run_bi(df).key_insights), seed


# ── the main thing in a file is found, wherever it is ─────

@pytest.fixture(scope="module")
def staff():
    """Leavers work overtime three times as often; overtime is the eighth text
    column, and only the first six were looked at."""
    rng = np.random.default_rng(3)
    n = 1500
    overtime = rng.random(n) < .28
    left = rng.random(n) < np.where(overtime, .35, .08)
    df = pd.DataFrame({f"code_{i}": rng.choice(list("ABC"), n) for i in range(7)})
    return df.assign(OverTime=np.where(overtime, "Yes", "No"), Age=rng.integers(18, 60, n),
                     Attrition=np.where(left, "Yes", "No"))


def test_an_attrition_driver_is_found_in_any_column_and_the_headline_names_it(staff):
    from app.engines.domains.hr import _run_attrition
    from app.engines.story_engine import generate_story
    top, *others = _run_attrition(staff).top_drivers
    assert (top["factor"], top["worst_cat"], others) == ("OverTime", "Yes", [])
    rates = staff.groupby("OverTime").Attrition.apply(lambda a: (a == "Yes").mean() * 100)
    assert (top["worst_rate"], top["best_rate"]) == pytest.approx((rates["Yes"], rates["No"]),
                                                                  abs=.06)
    story = str(generate_story(staff))
    assert f"highest where 'OverTime' is 'Yes': {rates['Yes']:.0f}%, against" in story
    assert "specific cohort" not in story


def test_the_value_a_group_has_more_of_is_named_not_its_most_common(staff):
    """'No' is most common among leavers too: "'No' makes up 57%" says nothing."""
    df = staff.assign(tenure_score=np.where(staff.Attrition == "Yes", 1.0, 5.0)
                      + np.random.default_rng(0).normal(size=len(staff)))
    found = analyze_root_cause(df.drop(columns="Attrition"), "tenure_score")
    top = found.drivers[0]
    assert (top["factor"], top["key_category"]) == ("OverTime", "Yes")
    assert top["low_pct"] > top["high_pct"] and "'Yes'" in found.interpretation


def test_the_largest_difference_is_compared_whichever_columns_it_is_in():
    rng = np.random.default_rng(4)
    n = 900
    region = rng.choice(["North", "South", "East", "West"], n)
    df = pd.DataFrame({"status": rng.choice(["Delivered", "Returned"], n),
                       "warehouse": rng.choice(["W1", "W2"], n), "region": region,
                       "unit_price": rng.gamma(5, 40, n), "items": rng.integers(1, 9, n)})
    df["revenue"] = df.unit_price * df["items"] * np.where(region == "South", 1.6, 1)
    r = run_bi(df)
    first = r.cohorts[0]
    assert (first.metric_col, first.cohort_col, first.best_cohort) == ("revenue", "region", "South")
    means = df.groupby("region").revenue.mean()
    assert first.gap_pct == pytest.approx((means.max() / means.min() - 1) * 100, abs=.1)
    assert any("'South'" in i and "revenue" in i for i in r.key_insights)


# ── the figures belong to the groups they are given for ───

def test_the_lowest_of_many_groups_is_quoted_with_its_own_figure():
    """With twenty groups the lowest was given the fifteenth group's average."""
    df = pd.DataFrame({"shop": np.repeat([f"S{i:02d}" for i in range(1, 21)], 10),
                       "sales": np.repeat(np.arange(1, 21) * 100.0, 10) + np.tile([-1., 1.], 100)})
    r = analyze_cohort(df, "shop", "sales")
    assert len(r.cohorts) == 20
    assert (r.worst_cohort, r.cohorts[-1]["mean"], r.gap_pct) == ("S01", 100, 1900)
    assert "20.0 times as high" in r.interpretation


def test_a_group_without_values_and_a_group_at_zero_are_no_percentage():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"team": np.repeat(["a", "b", "c"], 40), "bonus": rng.gamma(9, 10, 120)})
    df.loc[df.team == "c", "bonus"] = np.nan
    r = analyze_cohort(df, "team", "bonus")
    assert {g["name"] for g in r.cohorts} == {"a", "b"} and "nan" not in r.interpretation
    df["bonus"] = np.where(df.team == "a", df.bonus, 0.0)
    r = analyze_cohort(df, "team", "bonus")
    assert r.gap_pct is None and r.matters
    assert "0%" not in r.interpretation and "a gap larger than chance" in r.interpretation


def test_a_gap_made_by_a_few_extreme_values_is_not_repeated_as_a_finding():
    rng = np.random.default_rng(6)
    typical = np.r_[rng.normal(50, 5, 200), rng.normal(60, 5, 200)]
    typical[:4] = 5000                                           # four orders lift team a's average
    df = pd.DataFrame({"team": np.repeat(["a", "b"], 200), "order_value": typical})
    r = run_bi(df)
    c = r.cohorts[0]
    assert c.best_cohort == "a" and c.is_significant and not c.matters
    assert "only because of a few extreme values" in c.interpretation
    assert not any("highest in 'a'" in i for i in r.key_insights)


def test_a_gap_that_turns_round_within_every_group_of_another_column():
    """Simpson's paradox: branch A earns more on average only because it has
    most of the large accounts; for each size of account B earns more."""
    rng = np.random.default_rng(7)
    size = np.r_[np.repeat("large", 400), np.repeat("small", 100),
                 np.repeat("large", 100), np.repeat("small", 400)]
    branch = np.repeat(["A", "B"], 500)
    earned = np.where(size == "large", 1000, 200) + np.where(branch == "B", 60, 0)
    df = pd.DataFrame({"branch": branch, "account_size": size,
                       "revenue": earned + rng.normal(0, 20, 1000)})
    c = next(c for c in run_bi(df).cohorts if c.cohort_col == "branch")
    assert c.best_cohort == "A" and not c.matters
    assert "Simpson's paradox" in c.interpretation


# ── only what adds up is added up ─────────────────────────

@pytest.mark.parametrize("name, adds_up", [
    ("revenue", True), ("units_sold", True), ("total_cost", True), ("hours", True),
    ("unit_cost", False), ("unit price", False), ("revenue_per_user", False),
    ("avg_order_value", False), ("profit_margin", False), ("satisfaction_score", False),
])
def test_rates_and_averages_have_no_total(name, adds_up):
    from app.engines.chart_exporter import is_additive
    assert is_additive(name) is adds_up


def test_the_share_of_the_total_is_only_of_what_has_one():
    rng = np.random.default_rng(8)
    df = pd.DataFrame({"product": rng.choice([f"P{i}" for i in range(10)], 600),
                       "unit_cost": rng.gamma(3, 10, 600), "revenue": rng.gamma(2, 50, 600)})
    assert {p.value_col for p in run_bi(df).pareto} == {"revenue"}


def test_an_unremarkable_file_is_not_dressed_up():
    """No headline about the size of a gap that chance produces."""
    insights, brief = _generate_key_insights(run_bi(_noise(1)))
    assert not any("highest in" in i for i in insights)
    assert analyze_segment_health(_noise(1), "group_0", ["measure_1"]) == []
