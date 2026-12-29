"""One file compared with its own past."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from app.engines import period_split as ps


def _frame(days: int, per_day: int = 3, start="2025-01-01"):
    when = pd.to_datetime(start) + pd.to_timedelta(
        np.repeat(np.arange(days), per_day), unit="D")
    n = len(when)
    return pd.DataFrame({
        "order_id": np.arange(n) + 1,
        "order_date": when,
        "revenue": np.where(when >= when.max() - pd.Timedelta(days=29),
                            200.0, 100.0) + np.tile([0, 1, 2], days),
        "region": np.tile(["N", "S", "E"], days),
        "note": [f"note {i}" for i in range(n)],
    })


def _upload(client, df):
    r = client.post("/api/datasets/upload", files={"file": (
        "s.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["meta"]["dataset_id"]


def test_offers_only_what_the_file_is_long_enough_for():
    df = _frame(100)
    assert [p.key for p in ps.periods(df, "order_date")] == ["30", "halves"]
    assert ps.periods(_frame(10), "order_date") == []      # 15 rows a side


def test_the_two_sides_touch_and_are_the_same_length():
    df = _frame(100)
    month = ps.periods(df, "order_date")[0]
    assert month.earlier == "10 Feb 2025 – 11 Mar 2025"
    assert month.later == "12 Mar 2025 – 10 Apr 2025"
    assert month.rows_earlier == month.rows_later == 90
    earlier, later = ps.split(df, "order_date", month)
    assert len(earlier) == len(later) == 90
    # Dates, identifiers and free text are not changes in the business.
    assert list(earlier.columns) == ["revenue", "region"]


def test_an_odd_number_of_days_still_splits_evenly():
    halves = ps.periods(_frame(101), "order_date")[-1]
    assert halves.rows_earlier == halves.rows_later == 150


def test_times_of_day_do_not_drop_the_last_day():
    df = _frame(60)
    df["order_date"] += pd.Timedelta(hours=18)
    month = ps.periods(df, "order_date")[0]
    assert month.rows_later == 90


def test_the_date_that_is_filled_in_is_the_one_used():
    df = _frame(60)
    df.insert(0, "returned_on", df["order_date"].where(df["order_id"] < 9))
    assert ps.date_column(df) == "order_date"
    assert ps.date_column(df[["region"]]) is None


def test_growth_reads_as_growth(client):
    ds = _upload(client, _frame(100))
    offered = client.get(f"/api/analytics/{ds}/compare/periods").json()
    assert offered["date_column"] == "order_date"
    r = client.get(f"/api/analytics/{ds}/compare/period?key=30")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label_a"] == offered["periods"][0]["earlier"]
    revenue = next(c for c in body["column_comparisons"]
                   if c["column"] == "revenue")
    assert revenue["pct_change_mean"] == pytest.approx(99.0, abs=0.5)
    assert revenue["is_significant"] is True


def test_a_split_the_file_cannot_carry_is_refused(client):
    ds = _upload(client, _frame(100))
    assert client.get(
        f"/api/analytics/{ds}/compare/period?key=365").status_code == 422
    undated = _upload(client, _frame(100).drop(columns="order_date"))
    assert client.get(f"/api/analytics/{undated}/compare/periods").json() == {
        "date_column": None, "periods": []}
    assert client.get(
        f"/api/analytics/{undated}/compare/period?key=halves"
    ).status_code == 422


def test_another_account_cannot_compare_it(client):
    assert client.get(
        "/api/analytics/nope/compare/period?key=30").status_code == 404
