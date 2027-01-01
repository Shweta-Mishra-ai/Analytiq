"""
Missing-data and duplicate handling, judged the way a reviewer would.

The cleaner logged every action, but three things it did were not
defensible in a client report:
  - it median-filled columns up to 60% missing, then downstream statistics
    treated the fabricated values as observed;
  - it imputed missingness that carried signal, erasing the pattern;
  - it removed only byte-identical rows, so one entity recorded twice with
    differing values silently double-counted in every sum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.engines.data_cleaner import (
    _describe_key_duplicates,
    _missingness_is_informative,
    auto_clean,
)


@pytest.fixture()
def leavers_df():
    """Satisfaction is absent precisely for the people who left — the
    absence itself is the finding."""
    rng = np.random.default_rng(3)
    n = 400
    left = rng.choice([True, False], n, p=[.3, .7])
    return pd.DataFrame({
        "satisfaction": np.where(left, np.nan, rng.uniform(3, 5, n)),
        "tenure_years": np.where(left, rng.uniform(0, 2, n),
                                 rng.uniform(4, 12, n)).round(1),
        "dept": rng.choice(["A", "B", "C"], n),
    })


# ══════════════════════════════════════════════════════════
#  Missingness that carries signal
# ══════════════════════════════════════════════════════════

def test_informative_missingness_is_detected(leavers_df):
    assert _missingness_is_informative(leavers_df, "satisfaction") is True


def test_random_missingness_is_not_flagged():
    rng = np.random.default_rng(9)
    n = 400
    vals = rng.normal(50, 10, n)
    vals[rng.random(n) < 0.25] = np.nan          # missing completely at random
    df = pd.DataFrame({"metric": vals, "other": rng.normal(0, 1, n)})
    assert _missingness_is_informative(df, "metric") is False


def test_informative_column_is_not_imputed(leavers_df):
    """Median-filling here would erase the pattern and report a mean partly
    computed from invented values."""
    cleaned, report = auto_clean(leavers_df)
    assert "satisfaction" in report.informative_missingness
    assert cleaned["satisfaction"].isna().sum() > 0, \
        "informative missingness was imputed away"
    assert "satisfaction" not in report.imputed_columns


def _wide_frame(rng, n, missing_col, missing_rate):
    """A frame wide enough that rows are not accidentally identical.

    With only two columns, every row sharing a NaN is a genuine exact
    duplicate and is removed before imputation ever runs — which makes a
    narrow fixture measure deduplication rather than imputation.
    """
    vals = rng.normal(60_000, 12_000, n)
    vals[rng.random(n) < missing_rate] = np.nan
    return pd.DataFrame({
        "row_ref": range(n),
        missing_col: vals,
        "score": rng.normal(50, 9, n).round(2),
        "dept": rng.choice(["A", "B", "C"], n),
        "region": rng.choice(["N", "S", "E", "W"], n),
    })


def test_ordinary_missingness_is_still_imputed_and_recorded():
    rng = np.random.default_rng(11)
    df = _wide_frame(rng, 300, "salary", 0.25)
    cleaned, report = auto_clean(df)
    assert cleaned["salary"].isna().sum() == 0
    assert "salary" in report.imputed_columns
    assert report.imputed_columns["salary"] > 15


def test_heavy_imputation_is_surfaced_for_caveating():
    rng = np.random.default_rng(12)
    df = _wide_frame(rng, 300, "metric", 0.45)
    _cleaned, report = auto_clean(df)
    assert "metric" in report.imputed_columns
    assert "metric" in report.heavily_imputed
    action = next(a for a in report.actions
                  if a.column == "metric" and "median" in str(a.action))
    assert "synthetic" in action.action


def test_column_beyond_the_usable_threshold_is_dropped():
    rng = np.random.default_rng(13)
    n = 200
    vals = rng.normal(10, 2, n)
    vals[rng.random(n) < 0.8] = np.nan           # 80% missing
    df = pd.DataFrame({"sparse": vals, "keep": rng.normal(0, 1, n)})
    cleaned, _report = auto_clean(df)
    assert "sparse" not in cleaned.columns


# ══════════════════════════════════════════════════════════
#  Duplicates
# ══════════════════════════════════════════════════════════

def test_exact_duplicate_rows_are_removed():
    df = pd.DataFrame({"a": [1, 1, 2, 3], "b": ["x", "x", "y", "z"]})
    cleaned, report = auto_clean(df)
    assert report.duplicates_removed == 1
    assert len(cleaned) == 3


def test_repeated_identity_keys_are_reported_not_silently_kept():
    """One entity recorded twice with differing values double-counts in
    every downstream sum; exact-row dedup cannot catch it."""
    rng = np.random.default_rng(14)
    n = 200
    df = pd.DataFrame({
        "customer_id": list(range(n - 25)) + list(range(25)),
        "amount": rng.normal(100, 20, n).round(2),
        "region": rng.choice(["N", "S"], n),
    })
    key_col, note = _describe_key_duplicates(df)
    assert note, "repeated identity keys were not detected"
    assert key_col == "customer_id"
    assert "customer_id" in note
    _cleaned, report = auto_clean(df)
    assert report.key_duplicate_note


def test_unique_keys_produce_no_false_alarm():
    rng = np.random.default_rng(15)
    n = 150
    df = pd.DataFrame({
        "order_id": range(n),
        "value": rng.normal(50, 5, n),
    })
    assert _describe_key_duplicates(df) == ("", "")


def test_cleaning_never_silently_loses_rows():
    """Row count must be explainable from the report alone."""
    rng = np.random.default_rng(16)
    n = 250
    df = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.choice(["p", "q"], n)})
    df = pd.concat([df, df.head(10)], ignore_index=True)   # 10 exact dupes
    cleaned, report = auto_clean(df)
    assert len(df) - len(cleaned) == report.duplicates_removed


# ══════════════════════════════════════════════════════════
#  Cleaning an already-cleaned frame
# ══════════════════════════════════════════════════════════

def test_cleaning_twice_does_not_crash():
    """The Data Quality page runs auto-clean on the active dataset, which
    the previous run already replaced. Second click returned a 500:
    step 5d converts "Yes"/"no" to bool, pandas counts bool as numeric, and
    np.quantile on a boolean array raises "numpy boolean subtract ... is
    not supported"."""
    rng = np.random.default_rng(80)
    n = 200
    df = pd.DataFrame({
        "is_paid": rng.choice(["Yes", "no"], n),
        "amount": rng.normal(500, 90, n).round(2),
        "region": rng.choice(["N", "S", "E"], n),
        "channel": rng.choice(["web", "store"], n),
        "score": rng.uniform(0, 100, n).round(1),
    })
    once, first_report = auto_clean(df)
    assert once["is_paid"].dtype == bool, "the fixture did not exercise the bool path"
    twice, second_report = auto_clean(once)
    assert len(twice) == len(once)
    assert twice["is_paid"].dtype == bool


def test_second_clean_is_a_no_op_on_stable_columns():
    """Cleaning twice must converge — a pass that keeps finding work to do
    on its own output is changing data for no reason."""
    rng = np.random.default_rng(81)
    n = 300
    df = pd.DataFrame({
        "flag": rng.choice(["yes", "no"], n),
        "value": rng.normal(50, 8, n).round(2),
        "grp": rng.choice(["a", "b", "c"], n),
        "extra": rng.uniform(1, 9, n).round(3),
        "label": rng.choice(["p", "q"], n),
    })
    once, _ = auto_clean(df)
    twice, report2 = auto_clean(once)
    assert once.shape == twice.shape
    assert not [a for a in report2.actions if "filled" in a.action], \
        "the second pass imputed values the first pass had already resolved"


def test_boolean_column_with_gaps_is_not_median_filled():
    """A median of 0.5 is not a value a boolean column can hold."""
    rng = np.random.default_rng(82)
    n = 200
    flag = pd.Series(rng.choice([True, False], n)).astype("boolean")
    flag[:20] = pd.NA
    df = pd.DataFrame({
        "flag": flag,
        "value": rng.normal(10, 2, n).round(2),
        "grp": rng.choice(["a", "b"], n),
        "other": rng.uniform(0, 5, n).round(2),
        "label": rng.choice(["x", "y"], n),
    })
    cleaned, report = auto_clean(df)
    fills = [a for a in report.actions if a.column == "flag" and "median" in a.action]
    assert not fills, "median-filled a boolean column: {}".format(
        [a.action for a in fills])


# ── values cleaning must not invent or delete ─────────────

def _dates(n=100):
    return pd.Series(pd.date_range("2020-01-01", periods=n, freq="D"))


def test_missing_dates_are_never_filled_with_an_invented_date():
    d = _dates()
    d[:10] = pd.NaT
    out, report = auto_clean(pd.DataFrame({"hire_date": d, "x": np.arange(100.0)}))
    assert out["hire_date"].isna().sum() == 10
    assert out["hire_date"].value_counts().max() == 1    # no mode-date pile-up
    assert any("not imputed" in a.action for a in report.actions)


def test_a_sparse_date_column_stays_a_date_column():
    # 30% blank previously became the string 'Unknown', turning the column
    # into text and removing it from every time-based analysis.
    d = _dates()
    d[:30] = pd.NaT
    # x unrelated to which rows are blank, so the missingness is random and
    # the column reaches the imputation branch.
    x = np.random.default_rng(3).normal(size=100)
    out, _ = auto_clean(pd.DataFrame({"left_on": d, "x": x}))
    assert pd.api.types.is_datetime64_any_dtype(out["left_on"])
    assert "Unknown" not in out["left_on"].astype(str).tolist()


def test_a_one_value_flag_with_blanks_is_kept_and_not_filled():
    df = pd.DataFrame({"complaint": ["Yes"] * 20 + [None] * 80,
                       "x": np.arange(100.0)})
    out, _ = auto_clean(df)
    assert "complaint" in out.columns
    assert out["complaint"].isna().sum() == 80


def test_a_truly_constant_column_is_still_dropped():
    out, _ = auto_clean(pd.DataFrame({"currency": ["GBP"] * 50, "x": np.arange(50.0)}))
    assert "currency" not in out.columns


def test_non_string_column_names_survive_cleaning():
    df = pd.DataFrame({2023: np.arange(20.0), " region ": ["a", "b"] * 10})
    out, _ = auto_clean(df)
    assert 2023 in out.columns and "region" in out.columns


def test_labels_differing_only_in_case_are_merged():
    """'South' and 'south ' were two regions, and the report named the
    lower-case one the smallest region."""
    df = pd.DataFrame({"Region": ["South"] * 50 + ["south "] * 3 + ["North"] * 40 + ["NORTH"] * 2,
                       "Ref": [f"aB{i}" for i in range(95)], "v": range(95)})
    out, report = auto_clean(df)
    assert out["Region"].value_counts().to_dict() == {"South": 53, "North": 42}
    assert any("more than one case" in a.issue for a in report.actions)


def test_case_is_kept_in_identifier_like_columns():
    """Codes such as 'aB1' / 'AB1' can differ by case on purpose."""
    codes = [f"aB{i}" for i in range(60)] + [f"AB{i}" for i in range(60)]
    df = pd.DataFrame({"Code": codes, "v": range(120)})
    out, _ = auto_clean(df)
    assert out["Code"].nunique() == 120


def test_upload_warns_when_a_label_is_written_several_ways():
    from app.engines.data_validator import validate_dataframe
    df = pd.DataFrame({"Region": ["South"] * 40 + ["south "] * 3 + ["North"] * 40,
                       "v": range(83)})
    warnings = validate_dataframe(df).warnings
    assert any("'Region' has labels written in more than one way" in w for w in warnings), warnings
    clean = pd.DataFrame({"Region": ["South"] * 40 + ["North"] * 40, "v": range(80)})
    assert not any("more than one way" in w for w in validate_dataframe(clean).warnings)


@pytest.mark.parametrize("name", ["Amount", "Total", "Grand Total", "Invoice Value", "order_value", "TotalCharges",
                                  "total_bill", "Net Value", "Charges", "Bill Amount", "Payment"])
def test_an_amount_is_never_made_up_whatever_it_is_called(name):
    """Only names with a word like "amount" or "revenue" in them were left
    blank: the median in the blanks of a 'Total' added a tenth to the sales."""
    from app.engines.data_profiler import profile_dataset
    r = np.random.default_rng(1)
    df = pd.DataFrame({"Invoice No": [f"I{i}" for i in range(400)], "City": r.choice(list("AB"), 400),
                       "Delivery Days": r.integers(1, 9, 400).astype(float), name: r.gamma(3, 100, 400).round(2)})
    blank = r.choice(400, 40, False)
    df.loc[blank, name] = np.nan
    df.loc[r.choice(400, 30, False), "Delivery Days"] = np.nan
    cleaned, report = auto_clean(df.copy())
    assert cleaned[name].isna().sum() == 40 and cleaned[name].sum() == pytest.approx(df[name].sum())
    assert list(report.imputed_columns) == ["Delivery Days"]
    advice = [x for x in profile_dataset(df).recommendations if "median" in x and "filling" in x]
    assert not any("'{}'".format(name) in x for x in advice), advice
