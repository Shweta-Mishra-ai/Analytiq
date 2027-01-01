"""
Amounts of different kinds in one column: income and expenses, debit and
credit, actual and budget, rupees and dollars, sales and returns, the lines of
a statement. Every engine adds up the column of amounts it finds, so such a
file had one "total amount" that was the total of nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.engines.data_loader import load_file
from app.engines.domains.cash import statement_of
from app.engines.domains.kinds import apart
from app.engines.scorecard import build_scorecard
from app.engines.story_engine import generate_story
from app.services.uploads import FileShim

DAYS = list(pd.to_datetime([f"2024-{m:02d}-05" for m in range(1, 7)]))
LEDGER = pd.DataFrame({"Date": DAYS * 2, "Type": ["Income"] * 6 + ["Expense"] * 6,
                       "Head": ["Fees"] * 6 + ["Rent", "Salary"] * 3,
                       "Amount": [1000, 1100, 1200, 1300, 1400, 1500, 700, 400, 700, 400, 700, 400]})


def _sums(df) -> dict:
    return {c: float(df[c].sum()) for c in df.select_dtypes("number").columns}


# ── told apart ────────────────────────────────────────────

def test_income_and_expenses_get_a_column_each():
    out, notes = apart(LEDGER)
    assert _sums(out) == {"Income": 7500, "Expense": 3300}
    assert notes == ["'Amount' holds what came in and what went out, told apart by 'Type': 7,500 and 3,300. "
                     "They were not added up."]
    # April to June against January to March.
    m = {x.label: x for x in build_scorecard(LEDGER).metrics}
    assert (m["Revenue"].value, m["Revenue"].prior) == (4200, 3300)
    assert (m["Profit"].value, m["Profit"].prior) == (4200 - 1500, 3300 - 1800)
    assert "10,800" not in generate_story(LEDGER).executive_summary


@pytest.mark.parametrize("came,went", [("Cr", "Dr"), ("Credit", "Debit"), ("In", "Out"), ("Received", "Paid"),
                                       ("Deposit", "Withdrawal")])
def test_what_came_in_is_not_added_to_what_went_out(came, went):
    df = pd.DataFrame({"Date": DAYS * 2, "Entry type": [came] * 6 + [went] * 6, "Party": list("ABCDEF") * 2,
                       "Amount": range(100, 1300, 100)})
    out, notes = apart(df)
    assert sorted(_sums(out).values()) == [2100, 5700] and len(notes) == 1


def test_costs_written_as_minus_amounts_are_counted_as_what_they_cost():
    df = LEDGER.assign(Amount=LEDGER["Amount"].where(LEDGER["Type"] == "Income", -LEDGER["Amount"]))
    assert _sums(apart(df)[0]) == {"Income": 7500, "Expense": 3300}
    spent = pd.DataFrame({"Date": DAYS * 2, "Category": ["Travel", "Food", "Rent"] * 4,
                          "Amount": [-k for k in range(1, 13)]})
    out, notes = apart(spent)
    assert _sums(out) == {"Expense": 78} and "minus figures only" in notes[0]


def test_a_budget_stands_beside_what_was_spent():
    df = pd.DataFrame({"Month": DAYS * 2, "Scenario": ["Actual"] * 6 + ["Budget"] * 6,
                       "Sales": [90, 95, 100, 105, 110, 115, 100, 100, 100, 110, 110, 110]})
    out, notes = apart(df)
    assert _sums(out) == {"Actual Sales": 615, "Budget Sales": 630} and len(out) == 6
    assert notes == ["'Actual' and 'Budget' are rows of 'Scenario': they were set side by side, not added up."]


def test_rupees_and_dollars_are_not_added_up():
    df = pd.DataFrame({"Client": list("ABCDEF"), "Currency": ["INR"] * 4 + ["USD"] * 2,
                       "Amount": [5000, 6000, 7000, 8000, 90, 80]})
    out, notes = apart(df)
    assert _sums(out) == {"Amount": 26_000} and "Currency" not in out
    assert notes == ["The amounts are in 2 currencies and cannot be added up: the figures are for the 4 rows "
                     "in 'INR'."]
    # A column in one money throughout can be added up as it is.
    assert apart(df.assign(**{"Amount INR": 1.0}))[1] == []


def test_what_came_back_is_taken_off_what_was_sold():
    df = pd.DataFrame({"Date": DAYS * 2, "Transaction type": ["Sale"] * 9 + ["Return"] * 3,
                       "Amount": [100] * 9 + [40, 30, 20]})
    out, notes = apart(df)
    assert _sums(out) == {"Net sales": 810}
    assert notes == ["Returns are counted against sales: of 900 sold, 90 came back, 10.0% ('Return' in "
                     "'Transaction type')."]
    # Written as minus amounts they already are, and no bank statement either:
    # "900 came in and 90 went out" was said of a shop's sales.
    minus = df.assign(Amount=df["Amount"].where(df["Transaction type"] == "Sale", -df["Amount"]))
    out, notes = apart(minus)
    assert _sums(out) == {"Amount": 810} and notes == [] and statement_of(minus) is None
    assert statement_of(minus.rename(columns={"Transaction type": "Type"}).assign(
        Description=[f"Order {k}" for k in range(12)])) is None


def test_the_lines_of_a_monthly_statement_become_columns():
    df = pd.DataFrame({"Month": DAYS * 3, "Particulars": ["Sales"] * 6 + ["Rent"] * 6 + ["Net profit"] * 6,
                       "Amount": [1000, 1100, 1200, 1300, 1400, 1500] + [300] * 6
                       + [700, 800, 900, 1000, 1100, 1200]})
    out, notes = apart(df)
    assert list(out.columns) == ["Month", "Sales", "Rent", "Net profit"] and len(out) == 6
    assert _sums(out) == {"Sales": 7500, "Rent": 1800, "Net profit": 5700}


def test_a_result_is_not_counted_beside_what_it_is_made_of():
    df = pd.DataFrame({"Particulars": ["Sales", "Rent", "Salaries", "Net profit"], "Amount": [1000, 200, 300, 500]})
    out, notes = apart(df)
    assert _sums(out) == {"Income": 1000, "Expense": 500}
    assert notes[1] == "'Net profit' in 'Particulars' is worked out from other rows and is left out of the figures."


def test_a_sale_and_the_money_for_it_are_not_counted_twice():
    df = pd.DataFrame({"Date": DAYS * 2, "Voucher type": ["Sales", "Receipt", "Purchase", "Payment"] * 3,
                       "Amount": range(1, 13)})
    assert _sums(apart(df)[0]) == {"Sales": 15, "Receipt": 18, "Purchase": 21, "Payment": 24}


# ── left alone ────────────────────────────────────────────

_r = np.random.default_rng(1)


@pytest.mark.parametrize("df", [
    pd.DataFrame({"Date": DAYS * 2, "Region": list("NSEWNS") * 2, "Amount": range(1, 13)}),
    # Bought with a credit card is no money that came in.
    pd.DataFrame({"Date": DAYS * 2, "Payment method": ["Credit", "Debit", "Cash"] * 4, "Amount": range(1, 13)}),
    pd.DataFrame({"Order": range(12), "Order type": ["Online", "Store"] * 6, "Sales": range(12)}),
    pd.DataFrame({"Department": ["Sales", "Marketing", "HR", "IT"] * 3, "Salary": _r.integers(3e4, 9e4, 12)}),
    pd.DataFrame({"Country": ["India", "USA"] * 6, "Currency": ["INR"] * 12, "Amount": range(12)}),
    pd.DataFrame({"Income": ["Low", "High"] * 20, "Age": _r.integers(20, 60, 40)})],
    ids=["regions", "ways to pay", "channels", "departments", "one currency", "income bands"])
def test_a_column_of_one_kind_stays_as_it_is(df):
    out, notes = apart(df)
    assert out is df and notes == []


# ── in the app ────────────────────────────────────────────

def _upload(client, df):
    r = client.post("/api/datasets/upload", files={"file": ("t.csv", df.to_csv(index=False).encode())})
    assert r.status_code == 200, r.text
    return r.json()["meta"]["dataset_id"]


def test_the_dashboard_shows_income_beside_expenses(client):
    ds = _upload(client, LEDGER)
    cards = {c["label"]: c for c in client.post(f"/api/charts/{ds}/kpis", json={"filters": []}).json()["kpis"]}
    assert cards["Revenue"]["value"] == 4200 and cards["Profit"]["value"] == 2700      # April to June
    tiles = client.get(f"/api/charts/{ds}/auto-tiles").json()["tiles"]
    assert tiles and all(t["apart"] for t in tiles)
    assert not any("amount" in t["title"].lower() for t in tiles)
    for t in tiles:
        r = client.post(f"/api/charts/{ds}/build", json=dict(t, filters=[]))
        assert r.status_code == 200, (t, r.text)


def test_a_filter_on_expenses_does_not_turn_them_into_sales(client):
    """Of the rows of expenses alone nothing tells that they are any."""
    ds = _upload(client, LEDGER)
    only = [{"column": "Type", "op": "eq", "value": "Expense"}]
    cards = {c["label"]: c for c in client.post(f"/api/charts/{ds}/kpis", json={"filters": only}).json()["kpis"]}
    assert cards.get("Revenue", {"value": 0})["value"] == 0
    assert cards["Profit"]["value"] == -1500                          # what April to June cost


def test_the_page_s_own_chart_is_drawn_from_the_file(client):
    """Somebody who picks 'Amount' by 'Type' gets that: two bars."""
    ds = _upload(client, LEDGER)
    fig = client.post(f"/api/charts/{ds}/build", json={"type": "bar", "x": "Type", "y": "Amount",
                                                       "agg": "sum"}).json()["figure"]
    assert sorted(fig["data"][0]["x"]) == ["Expense", "Income"]


def test_the_file_itself_is_not_changed():
    before = LEDGER.copy()
    apart(LEDGER)
    pd.testing.assert_frame_equal(LEDGER, before)
    got = load_file(FileShim("f.csv", LEDGER.to_csv(index=False).encode()))
    assert list(got.df.columns) == list(LEDGER.columns) and len(got.df) == 12
