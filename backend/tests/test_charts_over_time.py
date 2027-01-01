"""
Charts over time on the dashboard and in the chat: every month in its place.

A line of months by name ran from April to August to December; a file with a
date for each month lost its latest one, and one with a date for each quarter
or year fell to nothing in between; a sheet by month without dates opened an
empty dashboard.
"""
from __future__ import annotations

import base64

import numpy as np
import pandas as pd
import pytest

from app.ai.tool_dispatcher import dispatch
from app.engines import chart_engine
from app.services.columns import period_column, time_order

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
        "November", "December"]
_r = np.random.default_rng(4)


def _xs(fig) -> list:
    """What stands along the axis of a figure as the page gets it."""
    x = fig["data"][0]["x"]
    return (np.frombuffer(base64.b64decode(x["bdata"]), dtype=x["dtype"]).tolist() if isinstance(x, dict)
            else list(x))


# ── months, quarters, years and weekdays by name ──────────

@pytest.mark.parametrize("name,values", [
    ("Month", MONTHS), ("Month", LONG), ("Month", [m.upper() for m in MONTHS]),
    ("Period", ["P01", "P02", "P03", "P10", "P11"]),
    ("Quarter", ["Q1", "Q2", "Q3", "Q4"]),
    ("Quarter", ["Q3 2023", "Q4 2023", "Q1 2024", "Q2 2024"]),
    ("Year", ["FY22-23", "FY23-24", "FY24-25"]),
    ("Year", [2019, 2020, 2021, 2022]),
    ("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]),
    ("Weekday", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])],
    ids=["Jan", "January", "JAN", "P01", "Q1", "Q3 2023", "FY22-23", "2019", "Monday", "Mon"])
def test_a_chart_runs_as_time_does(name, values):
    rows = list(_r.permutation(len(values))) * 3
    df = pd.DataFrame({name: [values[i] for i in rows], "Sales": _r.integers(1, 1000, len(rows))})
    got = chart_engine.aggregate(df, name, "Sales", "sum", 2)
    assert list(got[name]) == values                # all of them: the two highest months say nothing
    for make in (chart_engine.make_line, chart_engine.make_bar):
        assert _xs(chart_engine.as_json(make(got, name, "Sales"))) == values


def test_other_groups_still_come_highest_first():
    df = pd.DataFrame({"Store code": ["1003", "1001", "1002", "1003"], "Sales": [5, 9, 1, 6]})
    assert list(chart_engine.aggregate(df, "Store code", "Sales")["Store code"]) == ["1003", "1001", "1002"]
    assert time_order(pd.Series(["May", "Singh", "April"], name="Name")) is None
    assert time_order(pd.Series([1, 2, 3, 4, 5], name="Rating")) is None
    assert time_order(pd.Series(["Jan", "Jan"], name="Month")) is None


def test_of_many_periods_the_latest_are_shown():
    df = pd.DataFrame({"Period": [f"P{k:02d}" for k in range(1, 91)], "Sales": range(90, 0, -1)})
    got = chart_engine.aggregate(df, "Period", "Sales", "sum", 20)
    assert list(got["Period"])[0] == "P31" and list(got["Period"])[-1] == "P90"
    assert got.attrs["left_out"] == "60 latest of 90"


def test_the_chat_still_names_the_highest_month():
    df = pd.DataFrame({"Month": MONTHS * 2, "Sales": [10, 20, 90, 40, 50, 60, 70, 5, 30, 20, 10, 15] * 2})
    said = dispatch(df, "aggregate", {"group_col": "Month", "value_col": "Sales", "agg_func": "sum"}).text_output
    assert said.startswith("**Mar** has the highest total Sales (180) and **Aug** the lowest (10)")
    assert said.index("- Jan:") < said.index("- Feb:") < said.index("- Dec:")


# ── a date for each month, quarter or year ────────────────

@pytest.mark.parametrize("dates,period,last", [
    (pd.date_range("2023-01-01", periods=12, freq="MS"), "month", "December 2023"),
    (pd.date_range("2023-01-31", periods=12, freq="ME"), "month", "December 2023"),
    (pd.date_range("2023-01-01", periods=5, freq="MS"), "month", "May 2023"),
    (pd.date_range("2023-01-01", periods=2, freq="MS"), "month", "February 2023"),
    (pd.date_range("2022-01-01", periods=8, freq="QS"), "quarter", "Q4 2023"),
    (pd.date_range("2012-01-01", periods=10, freq="YS"), "year", "2021"),
    (pd.date_range("2023-01-02", periods=20, freq="7D"), "week", "the week to 21 May 2023")],
    ids=["1st", "last day", "five months", "two months", "quarters", "years", "weeks"])
def test_every_date_of_a_summary_is_a_point(dates, period, last):
    df = pd.DataFrame({"Date": dates, "Sales": range(100, 100 + len(dates))})
    got = chart_engine.aggregate(df, "Date", "Sales", "sum")
    assert got["Sales"].tolist() == df["Sales"].tolist()           # none left out, none at zero between
    assert got.attrs["period"] == period
    assert chart_engine.period_name(got["Date"].iloc[-1], period) == last


def test_three_shops_a_month_make_one_line():
    df = pd.DataFrame({"Date": np.repeat(pd.date_range("2023-01-01", periods=5, freq="MS"), 3), "Sales": 10})
    assert chart_engine.aggregate(df, "Date", "Sales")["Sales"].tolist() == [30] * 5


def test_half_a_month_of_daily_sales_is_still_left_out():
    days = pd.DataFrame({"Date": pd.date_range("2022-01-01", "2023-06-10"), "Sales": 1})
    got = chart_engine.aggregate(days, "Date", "Sales", "sum")
    assert got.attrs["left_out"] == "last partial month excluded"
    assert str(got["Date"].iloc[-1].date()) == "2023-05-01" and len(got) == 17
    # An average over half a month is an average.
    assert len(chart_engine.aggregate(days, "Date", "Sales", "mean")) == 18


def test_days_without_a_sale_stay_at_zero():
    """A shop that is shut on Sundays sold nothing then."""
    days = pd.date_range("2024-01-01", periods=42)
    days = days[days.dayofweek < 6]
    got = chart_engine.aggregate(pd.DataFrame({"Date": days, "Sales": 5}), "Date", "Sales")
    assert got.attrs["period"] == "day" and int((got["Sales"] == 0).sum()) == 5


# ── the dashboard of a small summary ──────────────────────

def _tiles(client, df):
    r = client.post("/api/datasets/upload", files={"file": ("t.csv", df.to_csv(index=False).encode())})
    ds = r.json()["meta"]["dataset_id"]
    tiles = client.get(f"/api/charts/{ds}/auto-tiles").json()["tiles"]
    figs = [client.post(f"/api/charts/{ds}/build", json=dict(t, filters=[])) for t in tiles]
    assert all(f.status_code == 200 for f in figs)
    return tiles, [f.json()["figure"] for f in figs]


@pytest.mark.parametrize("name,values", [
    ("Month", MONTHS), ("Quarter", [f"Q{1 + k % 4} {2022 + k // 4}" for k in range(8)]),
    ("Year", list(range(2012, 2022)))], ids=["months", "quarters", "years"])
def test_a_summary_without_dates_opens_with_its_lines(client, name, values):
    n = len(values)
    df = pd.DataFrame({name: values, "Sales": 1000 + 37 * np.arange(n), "Cost": 600 + 21 * np.arange(n)[::-1]})
    assert period_column(df) == name
    tiles, figs = _tiles(client, df)
    assert {(t["type"], t["title"]) for t in tiles} == {
        ("line", f"Total sales by {name.lower()}"), ("line", f"Total cost by {name.lower()}")}
    assert all(_xs(f) == values for f in figs)


def test_months_for_each_region_get_a_line_and_bars(client):
    df = pd.DataFrame([{"Month": m, "Region": a, "Sales": 1000 + 40 * i + 90 * k}
                       for i, m in enumerate(MONTHS) for k, a in enumerate("NSEW")])
    tiles, _ = _tiles(client, df)
    assert [(t["type"], t["x"]) for t in tiles] == [("bar", "Region"), ("line", "Month")]
