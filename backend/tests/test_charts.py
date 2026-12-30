"""
Charts on the dashboard and in chat: what they draw is counted from every row,
grouped the way the figures allow, small enough to send, and the sentence
beside them comes from the data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.ai.tool_dispatcher import dispatch
from app.engines import chart_engine as ce


def _ask(df, tool, **params):
    r = dispatch(df, tool, params, "the model's line")
    assert r.success, r.error
    return r


def _refusal(df, tool, **params) -> str:
    r = dispatch(df, tool, params, "")
    assert not r.success
    return r.error


def _bars(fig):
    bar = next(t for t in fig.data if t.type == "bar")
    return list(bar.x), [float(v) for v in bar.y]


@pytest.fixture()
def orders():
    """Three years of orders, busier in the north, prices alike everywhere."""
    rng = np.random.default_rng(0)
    n = 3000
    return pd.DataFrame({
        "ordered": pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 1095, n), "D"),
        "region": rng.choice(["North", "South", "East"], n, p=[.6, .2, .2]),
        "unit_price": rng.normal(200, 20, n).round(2), "units": rng.integers(1, 9, n),
        "discount": rng.choice([0, .05, .1, .15, .3], n), "express": rng.random(n) < .3})


# ── histograms ────────────────────────────────────────────

def test_a_histogram_counts_here_and_sends_the_counts():
    v = np.random.default_rng(1).gamma(2, 50, 200_000)
    fig = ce.make_histogram(pd.DataFrame({"spend": v}), "spend", 30)
    middle, counts = _bars(fig)
    assert sum(counts) == len(v) and len(counts) <= 31
    assert len(fig.to_json()) < 20_000                          # it was 5 MB
    box = next(t for t in fig.data if t.type == "box")
    assert (box.q1[0], box.median[0], box.q3[0]) == pytest.approx(
        tuple(np.percentile(v, [25, 50, 75])))


def test_a_step_starts_where_its_label_says(orders):
    middle, counts = _bars(ce.make_histogram(orders, "discount", 6))
    assert counts == orders.discount.value_counts().reindex([0, .05, .1, .15]).tolist() + [
        0, 0, (orders.discount == .3).sum()]


def test_whole_numbers_get_a_bar_each_and_odd_columns_still_draw(orders):
    middle, counts = _bars(ce.make_histogram(orders, "units"))
    assert middle == list(range(1, 9)) and counts == orders.units.value_counts().sort_index().tolist()
    assert _bars(ce.make_histogram(pd.DataFrame({"x": [7.5] * 9}), "x")) == ([7.5], [9])
    months, counts = _bars(ce.make_histogram(orders, "ordered"))
    assert len(months) == 36 and sum(counts) == len(orders)
    names, counts = _bars(ce.make_histogram(orders.assign(name=[f"p{i % 400}" for i in range(3000)]),
                                            "name"))
    assert len(names) == 25
    with pytest.raises(ce.ChartError, match="no values"):
        ce.make_histogram(pd.DataFrame({"x": [np.nan, np.inf]}), "x")


# ── bars, lines and pies ──────────────────────────────────

def test_a_bar_for_each_month_keeps_every_month(orders):
    months, totals = _bars(_ask(orders, "plot_bar", x="ordered", y="units").figure)
    assert len(months) == 36                                    # the 11 lowest were dropped
    assert sum(totals) == orders.units.sum()


def test_a_long_list_of_groups_says_how_many_are_left_out(orders):
    df = orders.assign(shop=[f"shop {i % 60:02d}" for i in range(3000)])
    fig = _ask(df, "plot_bar", x="shop", y="units").figure
    assert len(fig.data[0].x) == 25 and "25 highest of 60" in fig.layout.xaxis.title.text


def test_prices_are_averaged_and_amounts_added_up(orders):
    r = _ask(orders, "plot_bar", x="region", y="unit_price")
    assert max(_bars(r.figure)[1]) == pytest.approx(200, abs=5)        # it showed their sum
    assert r.figure.layout.yaxis.title.text == "Average unit price"
    assert "within what chance produces" in r.text_output
    r = _ask(orders, "plot_bar", x="region", y="units")
    assert sum(_bars(r.figure)[1]) == orders.units.sum()
    assert r.text_output.startswith("**North** has the highest total units")
    r = _ask(orders, "plot_bar", x="region", y="units", agg="mean")
    assert "average units" in r.text_output
    r = _ask(orders, "plot_bar", x="region")
    assert sum(_bars(r.figure)[1]) == len(orders)


def test_a_pie_of_what_does_not_add_up_is_a_bar_chart(orders):
    r = _ask(orders, "plot_pie", names_col="region", values_col="unit_price")
    assert r.figure.data[0].type == "bar" and "this is a bar chart" in r.text_output
    r = _ask(orders, "plot_pie", names_col="region", values_col="units")
    assert r.figure.data[0].type == "pie"
    share = orders[orders.region == "North"].units.sum() / orders.units.sum() * 100
    assert r.text_output == f"**North** has the largest share of total units: {share:.0f}%."
    loss = orders.assign(units=np.where(orders.region == "East", -1, 1))
    assert "below zero" in _refusal(loss, "plot_pie", names_col="region", values_col="units")


def test_a_line_over_time_says_where_it_went(orders):
    growing = orders.assign(units=(orders.ordered.dt.year - 2021) * 10)
    r = _ask(growing, "plot_line", x="ordered", y="units", agg="mean")
    assert r.text_output == ("The average units per month **rose 200%**: 10 on average over the "
                             "first 9 months, 30 over the last 9. Its highest is 30 in January 2024.")
    # Prices drawn at random differ between the first month and the last too:
    # that is not where they "went".
    r = _ask(orders, "plot_line", x="ordered", y="unit_price", agg="mean")
    assert r.text_output.startswith("The average unit_price per month shows no clear trend: it "
                                    "ranged from **"), r.text_output
    # A line through 3,000 different prices would be a scribble.
    assert _ask(orders, "plot_line", x="unit_price", y="units").figure.data[0].mode == "markers"


def test_a_scatter_keeps_to_a_few_colours(orders):
    df = orders.assign(customer=[f"c{i}" for i in range(3000)])
    r = _ask(df, "plot_scatter", x="unit_price", y="units", color="customer")
    assert len(r.figure.data) <= 10
    assert "no reliable link" in r.text_output


def test_a_heatmap_shows_the_figures_the_other_pages_quote(orders):
    from app.engines.domains.base import correlations
    df = orders.assign(visits=orders.units * 3 + np.random.default_rng(2).normal(size=3000))
    r = _ask(df, "plot_heatmap")
    e = next(e for e in correlations(df, 0.0) if {e["col_a"], e["col_b"]} == {"units", "visits"})
    names = list(r.figure.data[0].x)
    assert r.figure.data[0].z[names.index("Units")][names.index("Visits")] == round(e["r"], 2)
    assert "units" in r.text_output and "visits" in r.text_output
    assert "No two of these measures" in _ask(orders, "plot_heatmap").text_output


# ── what a filter finds ───────────────────────────────────

@pytest.mark.parametrize("column, operator, value, expected", [
    ("ordered", ">=", "2024-01-01", lambda d: d.ordered >= "2024-01-01"),
    ("ordered", "<=", "2022-01-31", lambda d: d.ordered < "2022-02-01"),
    ("units", "==", "5.0", lambda d: d.units == 5),
    ("discount", "==", ".1", lambda d: d.discount == .1),       # "0.1" != ".1" found nothing
    ("discount", "!=", "0", lambda d: d.discount != 0),
    ("region", "==", "north", lambda d: d.region == "North"),
    ("express", "==", "true", lambda d: d.express),
])
def test_a_filter_compares_dates_numbers_and_text_as_what_they_are(orders, column, operator,
                                                                   value, expected):
    r = _ask(orders, "filter", column=column, operator=operator, value=value)
    assert len(r.dataframe) == expected(orders).sum() > 0


def test_a_day_means_all_of_it_and_a_blank_matches_nothing():
    from app.services.filters import apply_filters
    df = pd.DataFrame({"at": pd.to_datetime(["2024-03-05 09:00", "2024-03-05 23:30",
                                             "2024-03-06 00:00"]),
                       "name": ["Nandi", None, "Asha"], "n": [1.0, np.nan, 3.0]})

    def found(column, op, value):
        return apply_filters(df, [{"column": column, "op": op, "value": value}]).index.tolist()
    assert found("at", "eq", "2024-03-05") == [0, 1]
    assert found("at", "between", ["2024-03-01", "2024-03-05"]) == [0, 1]
    assert found("at", "gt", "2024-03-05 10:00") == [1, 2]
    assert found("name", "contains", "nan") == [0]              # the blank is written "nan"
    assert found("name", "eq", "nan") == found("n", "lt", 0) == []
    assert found("n", "in", ["3", 1]) == [0, 2]


def test_a_filter_that_makes_no_sense_is_answered_in_words(orders):
    assert _refusal(orders, "filter", column="units", operator=">", value="many") == (
        "units holds numbers, and 'many' is not one.")
    assert _refusal(orders, "filter", column="ordered", operator=">", value="soon") == (
        "ordered holds dates, and 'soon' is not one.")
    assert "holds text" in _refusal(orders, "filter", column="region", operator=">", value="5")
    assert "Unknown operator" in _refusal(orders, "filter", column="units", operator="~", value="5")
    assert "is not numeric" in _refusal(orders, "aggregate", group_col="region",
                                        value_col="express", agg_func="mean")
    assert "does not hold numbers" in _refusal(orders, "correlation", col_a="region", col_b="units")


# ── one figure for one pair ───────────────────────────────

def test_chat_and_dashboard_quote_the_reports_correlation():
    from app.engines.insight_engine import generate_insights
    from app.engines.stats_engine import analyze
    rng = np.random.default_rng(5)
    x = rng.lognormal(size=500)                                  # Pearson's r would differ
    df = pd.DataFrame({"visits": x, "stay": np.log(x) + rng.normal(scale=.4, size=500)})
    r = analyze(df).correlations[0].r
    assert f"r = {r:.2f}," in _ask(df, "correlation", col_a="visits", col_b="stay").text_output
    assert any(f"(r = {r:.2f})" in i["body"] for i in generate_insights(df))


def test_a_handful_of_rows_in_order_is_not_a_link():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 5, 6, 9]})
    text = _ask(df, "correlation", col_a="a", col_b="b").text_output
    assert text.startswith("There is no reliable link") and "too few" in text


def test_an_average_is_not_blamed_on_extreme_values_that_are_not_there(orders):
    text = _ask(orders, "describe_column", column="discount").text_output
    assert "extreme" not in text and "lie further from the middle" in text


# ── the dashboard's routes ────────────────────────────────

def test_true_false_columns_group_and_filter_on_the_dashboard(client, orders):
    from app.services.filters import field_catalog
    kinds = {f["name"]: f["kind"] for f in field_catalog(orders)}
    assert kinds["express"] == "categorical" and kinds["units"] == "numeric"
    buf = orders.to_csv(index=False).encode()
    ds = client.post("/api/datasets/upload", files={"file": ("o.csv", buf)}).json()["meta"]
    ds = ds["dataset_id"]
    body = {"type": "bar", "x": "express", "y": "units", "agg": "count"}
    fig = client.post(f"/api/charts/{ds}/build", json=body).json()["figure"]
    clicked = str(fig["data"][0]["x"][0])
    r = client.post(f"/api/charts/{ds}/build", json={
        **body, "filters": [{"column": "express", "op": "eq", "value": clicked}]})
    assert r.status_code == 200 and len(r.json()["figure"]["data"][0]["x"]) == 1
    r = client.post(f"/api/charts/{ds}/build", json={"type": "table", "x": "units", "y": "units"})
    assert r.status_code == 422 and "different columns" in r.json()["detail"]
