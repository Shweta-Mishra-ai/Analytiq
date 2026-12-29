"""
Figures describe every row of a file, however long, and links are looked for
between every pair of columns, however many. Where only part of the rows is
used (training a model, the dots of a scatter chart), the result says so.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from app.services.serialize import to_jsonable

N = 60_000


@pytest.fixture(scope="module")
def long_table():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "row_no": np.arange(1, N + 1) * 3,                      # an identifier with gaps in it
        "region": rng.choice(["North", "South", "East"], N, p=[.5, .3, .2]),
        "spend": rng.gamma(2, 50, N).round(2),
        "visits": rng.poisson(4, N),
    })
    df.loc[rng.random(N) < .1, "spend"] = np.nan
    df.loc[N - 1, "spend"] = 1e6                               # one value a sample would miss
    return df


# ── every row counts ──────────────────────────────────────

def test_the_eda_page_counts_every_row(long_table):
    from app.engines.eda_engine import run_eda
    r = run_eda(long_table)
    assert r.n_rows == N
    for col in ("region", "spend", "visits"):
        s, u = long_table[col], r.univariate[col]
        assert (u.n, u.missing, u.unique_count) == (s.notna().sum(), s.isna().sum(), s.nunique())
    assert r.univariate["spend"].max_val == 1e6
    assert r.univariate["spend"].mean == pytest.approx(long_table.spend.mean())
    # The row number is told for what it is, not analysed as a measure.
    assert "row_no" not in r.numeric_cols and "identifier" in r.univariate["row_no"].interpretation


def test_the_bi_page_counts_every_row(long_table):
    from app.engines.bi_engine import run_bi
    r = run_bi(long_table)
    of_spend = next(c for c in r.cohorts if c.metric_col == "spend")
    said = {group["name"]: group["n"] for group in of_spend.cohorts}
    assert said == long_table.dropna(subset=["spend"]).region.value_counts().to_dict()


def test_an_upload_is_not_told_that_a_sample_will_be_used(long_table):
    from app.engines.data_loader import load_file
    from app.engines.data_validator import validate_dataframe
    from app.services.uploads import FileShim
    longer = pd.concat([long_table, long_table.assign(row_no=lambda d: d.row_no + 9 * N)])
    loaded = load_file(FileShim("long.csv", longer.to_csv(index=False).encode()))
    assert loaded.row_count == 2 * N
    assert not any("sample" in w for w in loaded.warnings + validate_dataframe(loaded.df).warnings)


# ── where a sample is used, it says so ────────────────────

def test_a_model_trained_on_part_of_the_rows_says_so():
    from app.engines.ml_engine import run_ml_pipeline
    rng = np.random.default_rng(1)
    x = rng.normal(size=700)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=700), "y": x * 3 + rng.normal(size=700)})
    note = "Trained and tested on a random 400 of the 700 rows."
    assert note in run_ml_pipeline(df, "y", max_rows=400).warnings
    assert not any("random" in w for w in run_ml_pipeline(df, "y").warnings)


def test_what_predicts_an_outcome_gives_the_rate_of_every_row():
    from app.engines.predictive import compute_drivers
    rng = np.random.default_rng(2)
    late = rng.random(3000)
    df = pd.DataFrame({"late": late, "other": rng.normal(size=3000),
                       "churned": np.where(rng.random(3000) < late * .5, "Yes", "No")})
    r = compute_drivers(df, "churned", max_rows=1000)
    assert r.base_rate == pytest.approx((df.churned == "Yes").mean() * 100)
    assert (r.n_rows, r.note) == (1000, "Worked out on a random 1,000 of the 3,000 rows.")
    assert compute_drivers(df, "churned").note == ""


def test_a_scatter_draws_from_the_whole_file_and_says_how_many(long_table):
    from app.engines.chart_engine import as_json, make_scatter
    df = long_table.assign(position=np.arange(N, dtype=float))
    fig = make_scatter(df, "position", "visits")
    drawn = np.asarray(fig.data[0].x, dtype=float)
    assert len(drawn) == 3000 and drawn.max() > .99 * N         # it drew the first 3,000 rows
    assert "a random 3,000 of 60,000 records" in as_json(fig)["layout"]["xaxis"]["title"]["text"]
    few = make_scatter(df.head(50), "position", "visits")
    assert "random" not in few.layout.xaxis.title.text


# ── every pair of columns ─────────────────────────────────

@pytest.fixture(scope="module")
def wide_table():
    """Twenty measures; the first and the last move together, no others do."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(400, 20)), columns=[f"m{i:02d}" for i in range(20)])
    df["m19"] = df.m00 + rng.normal(scale=.5, size=400)
    return df


def test_a_link_between_columns_far_apart_is_found(wide_table):
    from app.engines.eda_engine import run_eda
    from app.engines.stats_engine import analyze
    r = run_eda(wide_table)
    assert r.pairs_tested == 190
    top = r.correlations[0]
    assert {top.col_a, top.col_b} == {"m00", "m19"} and top.is_significant
    assert any("'m00' and 'm19' rise and fall together" in f for f in r.key_findings)
    # The report's table looked at the first twelve measures only.
    found = analyze(wide_table).correlations[0]
    assert {found.col_a, found.col_b} == {"m00", "m19"} and found.r == top.statistic


def test_columns_that_repeat_each_other_do_not_break_the_page(wide_table):
    from app.engines.eda_engine import MAX_VIF, run_eda
    df = wide_table[["m01", "m02", "m03"]].assign(copy=wide_table.m01,
                                                 total=wide_table.m02 + wide_table.m03)
    r = to_jsonable(run_eda(df))
    vif = {v["feature"]: v["vif"] for v in r["multicollinearity"]}
    assert set(vif.values()) == {MAX_VIF}                       # it was infinite, sent as null
    json.dumps(r, allow_nan=False)


def test_a_very_wide_file_says_which_columns_are_described_one_by_one():
    from app.engines.eda_engine import MAX_DESCRIBED, run_eda
    rng = np.random.default_rng(4)
    df = pd.DataFrame(rng.normal(size=(60, 45)), columns=[f"c{i}" for i in range(45)])
    r = run_eda(df)
    assert len(r.univariate) == MAX_DESCRIBED and r.pairs_tested == 45 * 44 / 2
    assert any("first 30 of 45 columns" in w for w in r.warnings)


# ── the shared calculations agree with the reference ones ─

def _with_gaps(seed, rows=200, cols=7):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=rows)
    df = pd.DataFrame({f"c{i}": base * rng.uniform(0, 1.5) + rng.normal(size=rows)
                       for i in range(cols)})
    df["c0"] = df.c0.round()                                    # ties
    return df.mask(rng.random(df.shape) < rng.uniform(0, .4, cols))


@pytest.mark.parametrize("seed", range(4))
def test_correlations_with_gaps_equal_scipys(seed):
    from app.engines.domains.base import correlations
    df = _with_gaps(seed)
    got = correlations(df, min_r=0.0)
    assert len(got) == 21
    for e in got:
        both = df[[e["col_a"], e["col_b"]]].dropna()
        r, p = stats.spearmanr(both.iloc[:, 0], both.iloc[:, 1])
        assert (e["r"], e["p"]) == pytest.approx((r, p), abs=1e-4)


def test_only_the_weakest_of_very_many_pairs_are_estimated(monkeypatch):
    from app.engines.domains import base
    df = _with_gaps(9)
    exact = {(e["col_a"], e["col_b"]): e["r"] for e in base.correlations(df, 0.0)}
    monkeypatch.setattr(base, "_EXACT_PAIRS", 5)
    monkeypatch.setattr(base, "_EXACT_ROWS", 0)
    got = base.correlations(df, 0.0)
    assert all(e["r"] == exact[e["col_a"], e["col_b"]] for e in got[:3])
    assert all(abs(e["r"] - exact[e["col_a"], e["col_b"]]) < .1 for e in got)


@pytest.mark.parametrize("n", [10, 11, 60, 401, 2500])
def test_the_measure_of_skew_equals_the_reference_one(n):
    from statsmodels.stats.stattools import medcouple
    from app.engines.outliers import _medcouple
    rng = np.random.default_rng(n)
    for v in (rng.lognormal(size=n), -rng.gamma(1, 2, n), rng.integers(1, 6, n).astype(float),
              np.r_[np.zeros(n // 2), rng.gamma(2, 5, n - n // 2)]):
        assert _medcouple(v) == pytest.approx(float(medcouple(v)), abs=1e-9)
