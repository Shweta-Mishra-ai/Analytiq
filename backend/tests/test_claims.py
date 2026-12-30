"""
tests/test_claims.py — a report says what the data shows, no more and no less.

Reports said "no trend" of amounts that had risen by 70%, listed a steady loss
as an opportunity ("can be used as a planning assumption"), called rising
costs good news, warned of manipulated figures in ordinary amounts, and gave
staff files of random numbers a critical finding. The rates measured here are
over sets of generated files, so a check that got looser shows up as a count.
"""
import re

import numpy as np
import pandas as pd
import pytest

from app.engines.domains.finance import (_detect_finance_cols, _finance_benford,
                                         _finance_margin_volatility, _finance_revenue_trend)
from app.engines.domains.general_depth import trend_over_time
from app.engines.eda_engine import run_eda
from app.engines.health_engine import build_insights
from app.engines.readiness import find_personal_data
from app.engines.scorecard import _segment_margin_message
from app.engines.story_engine import generate_story
from app.services.stat_guards import fit_trend


def _run(fn, *args):
    out = {"insights": [], "findings": [], "risks": [], "opportunities": []}
    fn(*args, out["insights"], out["findings"], out["risks"], out["opportunities"])
    return out


def _dates(rng, n, days, start="2023-01-01"):
    return pd.Series(pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, n), "D"))


# ══════════════════════════════════════════════════════════
#  Trends
# ══════════════════════════════════════════════════════════

def _amounts(seed, factor=lambda x: 1.0, n=1200, days=720):
    """Amounts as uneven as real ones (the largest are many times the typical
    one), times a factor that depends on how far into the period they are."""
    rng = np.random.default_rng(seed)
    d = _dates(rng, n, days)
    x = ((d - d.min()).dt.days / days).to_numpy()
    return d, rng.gamma(2, 900, n) * factor(x)


def test_a_rise_of_70_percent_is_found_and_told_as_that():
    """A line through the single records explains 7% of such amounts, and was
    printed as "no trend beyond ordinary variation (R²=0.07, p<0.001)"; the
    line's own ends would have made it +119%."""
    found = [fit_trend(*_amounts(s, lambda x: np.where(x >= .5, 1.7, 1))) for s in range(30)]
    assert all(t.moved and t.last > t.first for t in found)
    assert np.median([t.pct for t in found]) == pytest.approx(70, abs=6)


@pytest.mark.parametrize("kind", ["amounts", "heavy", "wobble", "profit"])
def test_no_trend_is_seen_where_there_is_none(kind):
    seen = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        if kind == "amounts":
            d, v = _amounts(seed)
        else:
            n = 20_000 if kind == "wobble" else 1200
            d = _dates(rng, n, 720)
            month = ((d.dt.year - 2023) * 12 + d.dt.month - 1).to_numpy()
            v = {"heavy": lambda: rng.lognormal(6, 1.6, n),
                 # Months that differ a little make thousands of records look
                 # like proof when each record counts by itself.
                 "wobble": lambda: rng.gamma(2, 900, n) * (1 + rng.normal(0, .08, 24))[month],
                 "profit": lambda: rng.normal(5, 200, n)}[kind]()
        seen += fit_trend(d, v).moved
    assert seen <= 4


def test_dates_and_numbers_of_every_kind():
    d = pd.Series(pd.date_range("2024-01-01", periods=300))
    rising = fit_trend(d.dt.tz_localize("Asia/Kolkata"),
                       pd.Series(np.arange(300)).astype("Int64").mask(np.arange(300) % 7 == 0))
    assert rising.moved and rising.unit == "month"
    flat = fit_trend(d, np.full(300, 5.0))
    assert not flat.moved and (flat.p, flat.r2, flat.pct) == (1.0, 0.0, 0.0)
    assert fit_trend(d[:9], np.arange(9.0)) is None                       # too few records
    assert fit_trend(pd.Series([d[0], d[1]] * 100), np.arange(200.0)) is None    # two days
    assert fit_trend(d[:80], np.arange(80.0)).unit == "week"


def _trend_card(name, up=True, days=720):
    d, v = _amounts(3, lambda x: 1 + x if up else 2 - x, days=days)
    out = _run(trend_over_time, pd.DataFrame({"entry_date": d, name: v.round(2)}))
    return out, out["insights"][0]


def test_rising_costs_are_no_opportunity():
    out, card = _trend_card("support cost")
    assert card.severity in ("high", "warning") and out["risks"] and not out["opportunities"]
    out, card = _trend_card("satisfaction score")
    assert card.severity == "positive" and out["opportunities"] and not out["risks"]
    # Nothing says whether more of this is better: stated, not judged.
    out, card = _trend_card("reading")
    assert card.severity == "info" and not out["risks"] and not out["opportunities"]
    out, card = _trend_card("reading", up=False)
    assert card.severity == "warning" and out["risks"]


def test_a_year_of_data_may_be_a_season():
    assert "it may be a season" in _trend_card("reading", days=340)[1].cause
    assert "season" not in _trend_card("reading")[1].cause


def test_the_exploration_page_and_the_report_see_the_same():
    d, v = _amounts(3, lambda x: 1 + x)
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"date_of_birth": _dates(rng, len(d), 15_000, "1960-01-01"),
                       "order_date": d, "amount": v.round(2)})
    # The page took the first date column, and followed amounts over dates of birth.
    page = run_eda(df).time_series
    assert [t.date_col for t in page] == ["order_date"]
    assert _run(trend_over_time, df)["findings"][0].startswith("'amount' is rising")
    assert page[0].trend == "Upward trend"
    flat = df.assign(amount=_amounts(4)[1].round(2))
    assert "no trend" in _run(trend_over_time, flat)["findings"][0]
    assert run_eda(flat).time_series[0].trend == "No significant trend"


def test_stationarity_is_judged_on_years_of_months_only():
    """Of 24 months of plain noise, four in ten were "Stationary: no"."""
    def verdicts(months):
        for seed in range(12):
            v = np.random.default_rng(seed).normal(100, 10, months)
            df = pd.DataFrame({"month_end": pd.date_range("2005-01-31", periods=months, freq="ME"),
                               "reading": v.round(2)})
            yield run_eda(df).time_series[0].is_stationary
    assert set(verdicts(24)) == {None}
    assert list(verdicts(120)).count(True) >= 11


# ══════════════════════════════════════════════════════════
#  Finance
# ══════════════════════════════════════════════════════════

def _finance(fn, df):
    return _run(fn, df, _detect_finance_cols(df), {})


def _margins(margins):
    rng = np.random.default_rng(5)
    revenue = rng.uniform(80_000, 120_000, len(margins))
    return pd.DataFrame({"period": [f"P{i:02d}" for i in range(len(margins))],
                         "revenue": revenue.round(2),
                         "cost": (revenue * (1 - np.asarray(margins) / 100)).round(2)})


def test_a_steady_loss_is_not_an_opportunity():
    out = _finance(_finance_margin_volatility, _margins([-21.0, -22, -21, -22, -21, -22] * 6))
    assert not out["opportunities"]
    assert any("negative in 36 of 36 periods" in r for r in out["risks"])
    out = _finance(_finance_margin_volatility, _margins([31.0, 32, 31, 32, 31, 32] * 6))
    assert out["opportunities"] and not out["risks"]


def test_a_revenue_trend_needs_more_than_a_hint():
    seen = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({"period": [f"P{i:02d}" for i in range(24)],
                           "revenue": rng.normal(1e6, 1e5, 24).round()})
        text = " ".join(_finance(_finance_revenue_trend, df)["findings"])
        seen += "is rising" in text or "is falling" in text
    assert seen <= 4


ORDINARY = {
    "gamma": lambda r, n: r.gamma(1, 9000, n), "narrow": lambda r, n: r.lognormal(8.5, .5, n),
    "uniform": lambda r, n: r.uniform(1, 50_000, n),
    "two kinds": lambda r, n: np.where(r.random(n) < .5, r.lognormal(5, .5, n),
                                       r.lognormal(10, .7, n)),
    "price list": lambda r, n: r.choice([99, 149, 499, 999, 4999], n) * r.integers(1, 4, n),
}


def _first_digits(values):
    return _finance(_finance_benford, pd.DataFrame({"revenue": np.round(values, 2)}))


@pytest.mark.parametrize("kind", ORDINARY)
def test_ordinary_amounts_raise_no_suspicion(kind):
    """Wages, prices and amounts around one size never follow the first-digit
    law; each was reported as a sign of manipulated figures."""
    warned = [bool(_first_digits(ORDINARY[kind](np.random.default_rng(s), 2000))["insights"])
              for s in range(15)]
    assert sum(warned) <= 1


def test_amounts_piled_up_below_a_limit_do():
    rng = np.random.default_rng(2)
    spread = 10 ** rng.uniform(0, 5, 4000)
    piled = np.where(rng.random(4000) < .2, rng.uniform(4800, 4999, 4000), spread)
    assert not _first_digits(spread)["insights"]
    assert _first_digits(piled)["insights"]


# ══════════════════════════════════════════════════════════
#  Margins, staff, people
# ══════════════════════════════════════════════════════════

def _sales(seed, online_margin=None, n=1200):
    r = np.random.default_rng(seed)
    price = r.choice([9.33, 47.45, 81.73, 154.06, 205.7, 437.2, 668.27], n)
    cost = r.choice([6.92, 31.79, 56.67, 90.93, 117.11, 263.33, 502.54], n)
    units = r.integers(1, 9000, n)
    df = pd.DataFrame({"Region": r.choice(["Asia", "Europe", "Africa"], n),
                       "Channel": r.choice(["Online", "Offline"], n),
                       "Priority": r.choice(list("HMLC"), n), "Revenue": units * price})
    margin = 1 - cost / price
    if online_margin is not None:
        margin = np.where(df.Channel == "Online", online_margin, .30) + r.normal(0, .12, n)
    return df.assign(Profit=df.Revenue * margin)


def test_margins_differ_only_where_they_do():
    """Profit over revenue moves with one large order, so four random tables
    in a hundred had "Margin ranges from 16% to 45%"."""
    assert sum(_segment_margin_message(_sales(s), "Revenue", "Profit") is not None
               for s in range(80)) <= 4
    for s in range(10):
        found = _segment_margin_message(_sales(s, .18), "Revenue", "Profit")
        assert "in 'Online' to" in found.title


def _staff(seed, n=1200, by_score=0.0):
    r = np.random.default_rng(seed)
    score = r.integers(1, 6, n)
    left = r.random(n) < .16 + by_score * (score <= 2)
    return pd.DataFrame({"EmployeeID": np.arange(n), "Department": r.choice(["A", "B", "C"], n),
                         "PayBand": r.choice(["low", "medium", "high"], n),
                         "JobSatisfaction": score, "YearsAtCompany": r.integers(0, 30, n),
                         "Attrition": np.where(left, "Yes", "No")})


def test_random_staff_files_have_no_critical_finding():
    """Four questions at p < 0.05 each: about one random file in seven had a
    card marked critical."""
    critical = [i.title for s in range(60) for i in generate_story(_staff(s)).top_insights
                if i.severity == "critical"]
    assert len(critical) <= 3, critical


def test_what_drives_exits_comes_before_the_average():
    story = generate_story(_staff(1, by_score=.3))
    assert re.match(r"Of the least satisfied employees \d+% left, against \d+% of the rest",
                    story.headline), story.headline


def test_a_gap_between_chance_and_proof_is_told_as_that():
    """0.01 < p < 0.05 read "at about the same rate as everyone else", and so
    did a group that left clearly less often."""
    def impact(low, rest, n=1000):
        left = np.r_[np.arange(400) < 4 * low, np.arange(n - 400) < 6 * rest]
        df = pd.DataFrame({"Department": ["A", "B"] * (n // 2), "EmployeeID": np.arange(n),
                           "JobSatisfaction": np.r_[np.tile([1, 2], 200),
                                                    np.tile([3, 4, 5], 200)],
                           "Attrition": np.where(left, "Yes", "No")})
        return next(i.impact for i in generate_story(df).top_insights
                    if i.category == "satisfaction")
    assert "about the same rate" in impact(16, 16)
    assert "could still be chance" in impact(21, 15)
    assert "less often than everyone else" in impact(8, 20)
    assert "the measured cost of low satisfaction" in impact(40, 10)


def test_the_health_report_reads_promotions_the_right_way_round():
    """0 in "YearsSinceLastPromotion" is someone promoted this year."""
    r = np.random.default_rng(4)
    n = 2000
    promoted = r.random(n) < .3
    years = np.where(promoted, 0, r.integers(1, 9, n))
    left = r.random(n) < np.where(promoted, .05, .30)
    base = pd.DataFrame({"Department": r.choice(["A", "B"], n), "EmployeeID": np.arange(n),
                         "Attrition": np.where(left, "Yes", "No")})
    since = build_insights(base.assign(YearsSinceLastPromotion=years), "hr")
    assert not [c for c in since if c["tag"] == "PROMOTION"]
    card = next(c for c in build_insights(base.assign(promotion_last_5years=promoted.astype(int)),
                                          "hr") if c["tag"] == "PROMOTION")
    assert card["title"].startswith("Employees without a recent promotion leave at 3")


def test_personal_data_is_people_not_services():
    n = 400
    df = pd.DataFrame({"PhoneService": ["Yes", "No"] * 200, "contact": ["cellular", "none"] * 200,
                       "Phone": [f"98{i:08d}" for i in range(n)], "Surname": ["Rao", "Das"] * 200,
                       "Email Address": [f"a{i}@example.com" for i in range(n)],
                       "Email Opt In": ["Y", "N"] * 200, "amount": np.arange(n)})
    assert sorted(find_personal_data(df)) == ["Email Address", "Phone", "Surname"]


def test_a_flat_year_is_called_flat():
    """"Revenue fell 0.0% to 136,022, most of it from one record"."""
    from app.engines.scorecard import build_scorecard
    d = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    v = np.where(d.year == 2023, 100.0, 100.2)
    v[-20] += 60
    first = build_scorecard(pd.DataFrame({"Order Date": d, "Sales": v})).messages[0]
    assert first.title.startswith("Revenue was flat at 36,") and first.kind == "info"
    assert "record" not in first.title + first.detail


def test_the_insights_page_does_not_cheer_a_change_that_is_chance():
    """The report called the same change "within its usual swings"; the page
    showed "+23.9%" in green."""
    from app.api.analytics import _outlook
    from app.engines.scorecard import build_scorecard

    def sales(seed, last=1.0):
        r = np.random.default_rng(seed)
        d = _dates(r, 1200, 730)
        return pd.DataFrame({"Order Date": d, "Region": r.choice(["N", "S"], 1200),
                             "Sales": (r.gamma(1, 230, 1200)
                                       * np.where(d >= "2024-01-01", last, 1)).round(2)})
    calm = 0
    for seed in range(24):
        df = sales(seed)
        why = _outlook(df)["why"]
        first = build_scorecard(df).messages[0].title
        if why is None or "within its usual swings" not in first:
            continue
        if why["period"] not in first:      # a group that moved in the latest month
            continue
        calm += 1
        assert why["better"] == 0
        assert "month-to-month swings produce" in why["sentences"][-1]
    assert calm >= 4
    grown = _outlook(sales(1, last=2.0))["why"]
    assert grown["better"] == 1 and "swings" not in " ".join(grown["sentences"])
