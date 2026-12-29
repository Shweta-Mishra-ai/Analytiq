"""A line over time is one figure for each period, not one for each row."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.ai.intent_parser import parse
from app.ai.tool_dispatcher import dispatch


@pytest.fixture()
def sales():
    days = pd.date_range("2024-01-01", "2024-12-31")
    when = days.repeat(4)
    return pd.DataFrame({
        "order_date": when,
        "region": np.tile(["N", "S", "E", "W"], len(days)),
        "revenue": np.tile([10.0, 20.0, 30.0, 40.0], len(days)),
        "rating": np.tile([1, 2, 3, 4], len(days)),
    })


@pytest.mark.parametrize("asked", [
    "Show Revenue over Order Date as a line chart",
    "revenue over time", "Revenue trend", "monthly revenue"])
def test_the_page_can_draw_its_own_suggestion(sales, asked):
    got = parse(asked, sales)
    assert got["tool"] == "plot_line"
    assert (got["params"]["x"], got["params"]["y"]) == ("order_date", "revenue")


@pytest.mark.parametrize("asked", [
    "Revenue over time by region",          # would drop the region
    "Revenue and rating over time",         # would drop one of them
    "rows with revenue over 500",
    "over time"])
def test_what_it_would_get_wrong_is_left_to_a_model(sales, asked):
    got = parse(asked, sales)
    assert got is None


def test_no_date_no_line(sales):
    assert parse("Revenue over time", sales.drop(columns="order_date")) is None


def test_rows_that_share_a_date_are_added_up(sales):
    got = parse("monthly revenue", sales)
    result = dispatch(sales, got["tool"], got["params"])
    assert result.success, result.error
    line = result.figure.data[0]
    assert len(line.x) == 12
    assert line.y[0] == 31 * 100
    assert "Total of revenue, by month" in result.text_output


def test_a_rating_is_averaged_and_never_added_up(sales):
    got = parse("rating over time", sales)
    result = dispatch(sales, got["tool"], got["params"])
    assert set(result.figure.data[0].y) == {2.5}


def test_a_part_month_is_named_and_left_out(sales):
    cut = sales[sales["order_date"] <= "2024-12-10"]
    result = dispatch(cut, "plot_line", {
        "x": "order_date", "y": "revenue", "grain": "month"})
    assert len(result.figure.data[0].x) == 11
    assert "Dec 2024" in result.text_output


def test_one_row_a_date_is_drawn_as_it_is(sales):
    one = sales.drop_duplicates("order_date")
    result = dispatch(one, "plot_line", {"x": "order_date", "y": "revenue"})
    assert len(result.figure.data[0].x) == len(one)
