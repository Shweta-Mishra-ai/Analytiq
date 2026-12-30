"""
Two measures that merely both move over time look linked whatever they are
about: in 97 of 100 monthly files of unrelated measures the report stated a
"strong relationship". Where rows follow each other in time, their changes
from one to the next are compared instead.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader

from app import i18n
from app.engines.chart_exporter import build_report_charts
from app.engines.domains.base import correlation, correlations
from app.engines.story_engine import generate_story
from app.services.time_steps import steps_of


def _trending(seed, n=24, freq="MS", shops=1, walk=False):
    """Unrelated measures, each on its own way up or down."""
    r = np.random.default_rng(seed)
    out = []
    for shop in range(shops):
        t = np.arange(n)
        lines = {}
        for name in ("Tickets", "Rainfall", "Clicks"):
            slope = r.choice([-1, 1]) * r.uniform(.01, .03) * 24 / n
            lines[name] = 1000 * (np.exp(np.cumsum(r.normal(0, .05, n))) if walk else
                                  (1 + slope) ** t * r.normal(1, .03, n))
        out.append(pd.DataFrame({"Date": pd.date_range("2023-01-01", periods=n, freq=freq),
                                 "Shop": "S%d" % shop, **lines}))
    df = pd.concat(out, ignore_index=True)
    return df if shops > 1 else df.drop(columns="Shop")


@pytest.mark.parametrize("df,unit", [
    (_trending(0), "month"), (_trending(0, 200, "D"), "day"), (_trending(0, 60, "W"), "week"),
    (_trending(0, shops=4), "month"),
])
def test_rows_that_follow_each_other(df, unit):
    steps = steps_of(df)
    shops = df["Shop"].nunique() if "Shop" in df else 1
    assert steps.unit == unit and len(steps.rows) == len(df) - shops
    # In whatever order the file has them.
    mixed = df.sample(frac=1, random_state=3).reset_index(drop=True)
    assert len(steps_of(mixed).rows) == len(steps.rows)
    a, b = (s.changes(d, ["Clicks"])["Clicks"].sort_values().to_numpy()
            for s, d in ((steps, df), (steps_of(mixed), mixed)))
    np.testing.assert_allclose(a, b)


def test_orders_and_people_do_not():
    r = np.random.default_rng(1)
    orders = pd.DataFrame({"Date": r.choice(pd.date_range("2024-01-01", periods=300), 2000),
                           "Amount": r.gamma(2, 50, 2000), "Quantity": r.integers(1, 9, 2000)})
    people = pd.DataFrame({"Hired": r.choice(pd.date_range("2010-01-01", periods=3000), 400),
                           "Salary": r.normal(50, 9, 400), "Age": r.integers(20, 60, 400)})
    assert steps_of(orders) is None and steps_of(people) is None


@pytest.mark.parametrize("much", [dict(), dict(walk=True), dict(n=120, freq="D"),
                                  dict(n=120, freq="D", walk=True), dict(shops=5)])
def test_lines_that_only_move_are_not_linked(much):
    linked = sum(any(e["significant"] and abs(e["r"]) >= .25 for e in correlations(_trending(k, **much)))
                 for k in range(60))
    assert linked <= 7                                # 5% of 60, and its own chance


def test_a_real_link_is_still_found():
    found = 0
    for seed in range(20):
        df = _trending(seed)
        r = np.random.default_rng(100 + seed)
        df["Visits"] = df["Clicks"] * .3 * r.normal(1, .01, len(df))
        found += any({e["col_a"], e["col_b"]} == {"Clicks", "Visits"} and e["significant"]
                     for e in correlations(df))
    assert found == 20


def test_without_dates_nothing_changes():
    r = np.random.default_rng(5)
    x = r.normal(size=300)
    df = pd.DataFrame({"a": x, "b": x + r.normal(size=300)})
    rho, p, n, about = correlation(df, "a", "b")
    from scipy import stats
    want = stats.spearmanr(df["a"], df["b"])
    assert abs(rho - want.statistic) < 1e-9 and n == 300 and p < 1e-9 and about["step"] == ""


def test_every_page_says_what_was_compared(client):
    df = _trending(3)
    df["Visits"] = (df["Clicks"] * .3 * np.random.default_rng(9).normal(1, .01, len(df))).round(1)
    said = " ".join(generate_story(df).key_findings)
    assert "'Clicks' and 'Visits' from one month to the next" in said
    exhibit, = [c for c in build_report_charts(df, max_charts=9) if c.kind == "correlation"]
    assert "from one month to the next" in exhibit.caption
    from app.engines.eda_engine import analyze_vif, run_eda
    from app.engines.stats_engine import analyze
    assert any(c.step == "month" and "from one month to the next" in c.label
               for c in analyze(df).correlations)
    eda = run_eda(df)
    assert "from one month to the next" in " ".join(c.interpretation for c in eda.correlations)
    # Rainfall "largely repeats what other columns already say": it only rose too.
    assert {v.feature for v in eda.multicollinearity if v.verdict != "OK"} == {"Clicks", "Visits"}
    # Ten rows are explained by any nine columns of noise.
    few = pd.DataFrame(np.random.default_rng(1).normal(size=(12, 9)), columns=list("abcdefghi"))
    assert analyze_vif(few) == []


def test_the_health_report_says_it_in_both_languages(client):
    df = _trending(3)
    r = client.post("/api/datasets/upload", files={"file": ("t.csv", df.to_csv(index=False).encode())})
    ds = r.json()["meta"]["dataset_id"]
    for language, said in (("en", "changes from one month to the next"), ("hi", "माह-दर-माह")):
        i18n.clear_misses()
        r = client.post(f"/api/reports/{ds}/health-pdf", json={"language": language})
        assert r.status_code == 200 and dict(i18n.misses()) == {}
        text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(r.content)).pages)
        assert said in " ".join(text.split())
