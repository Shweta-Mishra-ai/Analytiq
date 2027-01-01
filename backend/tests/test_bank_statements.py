"""
Bank statements: what came in, what went out, what was left.

A flawless statement was "not ready to analyse, 'Deposit' is 70% missing",
auto-clean deleted its deposits as "too sparse", and its report ended with
"No finding stands out".
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
import pytest

from app.engines.chart_exporter import _bars, build_report_charts, is_additive
from app.engines.data_cleaner import auto_clean
from app.engines.data_loader import load_file
from app.engines.domains.base import correlations
from app.engines.domains.cash import CAME, LEFT, WENT, _who, payees, statement_of
from app.engines.domains.kinds import apart
from app.engines.readiness import assess_readiness
from app.engines.scorecard import build_scorecard, good_way
from app.engines.story_engine import generate_story
from app.services.blanks import either_or, missing_pct
from app.services.uploads import FileShim

N = 240
_r = np.random.default_rng(5)
DAY = pd.Series(np.sort(_r.choice(pd.date_range("2024-01-01", "2024-12-31"), N)))
OUT = _r.random(N) < 0.8
AMOUNT = np.where(OUT, _r.lognormal(6, 0.8, N), _r.lognormal(8, 0.5, N)).round(2)
TO = np.where(OUT, _r.choice(["UPI-SWIGGY-sw@icici-4123", "NEFT-RENT LANDLORD-N99", "POS 4160XX DMART"], N),
              "NEFT CR-ACME PVT LTD-N12")
BALANCE = (90_000 + np.cumsum(np.where(OUT, -AMOUNT, AMOUNT))).round(2)
IN, WENT_OUT = float(AMOUNT[~OUT].sum()), float(AMOUNT[OUT].sum())


def _read(**columns) -> pd.DataFrame:
    """The columns as the app loads them from a file."""
    df = pd.DataFrame({"Date": DAY.dt.strftime("%d/%m/%y"), "Narration": TO, **columns})
    return load_file(FileShim("statement.csv", df.to_csv(index=False).encode())).df


def _two_columns(**more) -> pd.DataFrame:
    return _read(Debit=np.where(OUT, AMOUNT, np.nan), Credit=np.where(OUT, np.nan, AMOUNT), Balance=BALANCE, **more)


WAYS = {
    "HDFC": dict(zip(("Withdrawal Amt.", "Deposit Amt.", "Closing Balance"),
                     (np.where(OUT, AMOUNT, np.nan), np.where(OUT, np.nan, AMOUNT), BALANCE))),
    "SBI": {"Debit": np.where(OUT, AMOUNT, np.nan), "Credit": np.where(OUT, np.nan, AMOUNT), "Balance": BALANCE},
    "ICICI": {"Cr/Dr": np.where(OUT, "DR", "CR"), "Transaction Amount(INR)": AMOUNT,
              "Available Balance(INR)": BALANCE},
    "plus and minus": {"Amount": np.where(OUT, -AMOUNT, AMOUNT), "Balance": BALANCE},
    "noughts": {"Debit": np.where(OUT, AMOUNT, 0), "Credit": np.where(OUT, 0, AMOUNT), "Balance": BALANCE},
    "minus debits": {"Debit": np.where(OUT, -AMOUNT, np.nan), "Credit": np.where(OUT, np.nan, AMOUNT),
                     "Balance": BALANCE},
    "a wallet": {"Type": np.where(OUT, "Paid", "Received"), "Amount": AMOUNT},
}


@pytest.mark.parametrize("bank", WAYS)
@pytest.mark.parametrize("newest_first", [False, True])
def test_what_came_in_and_what_went_out(bank, newest_first):
    df = _read(**WAYS[bank])
    st = statement_of(df[::-1].reset_index(drop=True) if newest_first else df)
    assert st is not None
    assert (float(st.came.sum()), float(st.went.sum())) == pytest.approx((IN, WENT_OUT))


@pytest.mark.parametrize("columns", [
    # A customer's account in the books of a shop: a debit is what was sold.
    {"Debit": np.where(OUT, AMOUNT, np.nan), "Credit": np.where(OUT, np.nan, AMOUNT),
     "Balance": np.cumsum(np.where(OUT, AMOUNT, -AMOUNT)).round(2)},
    # Without a balance nothing says which way they go.
    {"Debit": np.where(OUT, AMOUNT, np.nan), "Credit": np.where(OUT, np.nan, AMOUNT)},
    {"Product": np.where(OUT, "Pen", "Bag"), "Amount": np.where(_r.random(N) < 0.15, -AMOUNT, AMOUNT)},
    {"Calls received": _r.integers(0, 9, N), "Calls paid": _r.integers(0, 9, N)},
])
def test_what_is_no_statement(columns):
    assert statement_of(_read(**columns)) is None


def test_a_cards_purchases_are_no_money_in():
    df = pd.DataFrame({"Date": DAY, "Description": np.where(OUT, "Shop", "PAYMENT - THANK YOU"),
                       "Amount": np.where(OUT, AMOUNT, -AMOUNT)})
    assert statement_of(df) is None


def test_nothing_is_missing_in_a_statement():
    df = _two_columns()
    assert either_or(df) == {"Debit", "Credit"}
    assert missing_pct(df) == 0
    report = assess_readiness(df)
    assert report.ready and not report.issues
    # Gaps that do not complete each other are gaps.
    gaps = pd.DataFrame({"a": np.where(_r.random(N) < 0.5, 1.5, np.nan), "b": np.where(_r.random(N) < 0.5, 2.5, np.nan)})
    assert not either_or(gaps) and missing_pct(gaps) > 30


def test_cleaning_keeps_every_amount():
    df = _two_columns(Refund=np.where(_r.random(N) < 0.1, 50.0, np.nan))
    clean, log = auto_clean(df)
    for c in ("Debit", "Credit", "Refund"):
        assert clean[c].sum() == pytest.approx(df[c].sum()), c
        assert clean[c].isna().sum() == df[c].isna().sum(), c        # and none is invented
    assert not log.imputed_columns


def test_the_report_says_what_was_left():
    df = _two_columns()
    story = generate_story(df)
    assert "{:,.0f} came in and {:,.0f} went out".format(IN, WENT_OUT) in story.executive_summary
    assert story.headline.endswith("was left over") == (IN >= WENT_OUT)
    said = " ".join(story.key_findings)
    assert "The balance was never below {:,.0f}".format(BALANCE.min()) in said
    assert "'RENT LANDLORD'" in said and "'SWIGGY'" in said
    titles = [c.title for c in build_report_charts(df)]
    assert titles[:3] == ["Money in and money out by month", "Where the money went",
                          "Balance at the end of each day"]


def test_more_out_than_in_and_a_balance_below_zero_are_warnings():
    amount = np.where(OUT, AMOUNT * 3, AMOUNT)
    balance = (20_000 + np.cumsum(np.where(OUT, -amount, amount))).round(2)
    assert balance.min() < 0
    df = _read(Debit=np.where(OUT, amount, np.nan), Credit=np.where(OUT, np.nan, amount), Balance=balance)
    story = generate_story(df)
    titles = {i.title: i.severity for i in story.top_insights}
    assert any(t.endswith("more went out than came in") and s == "warning" for t, s in titles.items())
    assert any(t.startswith("The balance was below zero on ") and s == "high" for t, s in titles.items())
    assert story.headline.startswith("The balance was below zero")
    assert any("the gap of" in r for r in story.business_risks)


def test_the_headline_figures_and_their_colours():
    sc = build_scorecard(_two_columns())
    assert [m.label for m in sc.metrics] == [CAME, WENT, LEFT]
    came, went, left = (m.value for m in sc.metrics)
    assert left == pytest.approx(came - went) and sc.has_comparison
    # 20% more spending was printed in green, as good as 20% more revenue.
    assert [good_way(x) for x in ("Revenue", CAME, LEFT, "Spend", "Spend per record", WENT, "Amount", "Records")] \
        == [1, 1, 1, -1, -1, -1, 0, 0]


def test_debit_and_credit_are_no_relationship():
    """Each row is one of them: that they "move in opposite directions" is how
    the list is written."""
    df = pd.DataFrame({"Debit": np.where(OUT, AMOUNT, 0.0), "Credit": np.where(OUT, 0.0, AMOUNT),
                       "Fee": np.where(OUT, AMOUNT * 0.01, 0.0)})
    pairs = {frozenset((e["col_a"], e["col_b"])) for e in correlations(df, min_r=0.1)}
    assert frozenset(("Debit", "Credit")) not in pairs and frozenset(("Debit", "Fee")) in pairs


def test_who_was_paid():
    assert _who("UPI-SWIGGY-SWIGGY.STORES@ICICI-ICIC0DC0099-412345678901-ORDER") == "SWIGGY"
    assert _who("TO TRANSFER-UPI/DR/412345678901/ASHA SHARMA/YESB/asha@ybl/Rent") == "ASHA SHARMA"
    assert _who("NEFT DR-HDFC0000123-RENT LANDLORD-NETBANK") == "RENT LANDLORD"
    assert _who("Rent for April 2024") == "Rent"
    assert _who("किराया अप्रैल") == "किराया अप्रैल"
    assert _who("BY CASH") == ""
    df = _two_columns()
    table = payees(df, statement_of(df))
    assert table["paid"].sum() == pytest.approx(WENT_OUT) and set(table.index) == {"SWIGGY", "RENT LANDLORD", "DMART"}


def test_a_list_of_minus_amounts_is_what_was_spent():
    df = pd.DataFrame({"Date": DAY, "Category": _r.choice(["Travel", "Rent"], N, p=[0.2, 0.8]), "Amount": -AMOUNT})
    read, notes = apart(df)
    assert read["Expense"].sum() == pytest.approx(AMOUNT.sum())
    assert "without the minus" in notes[0]
    assert build_scorecard(df).metrics[0].label == "Spend"
    caption = next(c.caption for c in build_report_charts(df) if "largest total" in c.caption)
    assert caption.startswith("Rent has the largest total expense")


def test_bars_below_zero_are_drawn():
    """A chart of minus totals asked for a picture 60 million pixels wide."""
    from app.engines import report_theme
    from PIL import Image
    T = report_theme.get("", "general")
    for values in ([-5.0, -900_000.0], [900_000.0, -400_000.0], [0.0, 0.0], [3.0, 2.0]):
        w, h = Image.open(io.BytesIO(_bars(T, ["a", "b"], values, "Amount"))).size
        assert w < 2500 and h < 1200


def test_what_is_added_up():
    assert all(is_additive(c) for c in ("Debit", "Credit", "Withdrawal Amt.", "Deposit", CAME, WENT))
    assert not any(is_additive(c) for c in ("Credit score", "Credit limit", "Closing Balance"))


@pytest.mark.parametrize("bank", ["HDFC", "plus and minus"])
def test_a_hindi_report_is_in_hindi(client, bank):
    from app import i18n
    df = pd.DataFrame({"Date": DAY.dt.strftime("%d/%m/%y"), "Narration": TO, **WAYS[bank]})
    r = client.post("/api/datasets/upload", files={"file": ("s.csv", df.to_csv(index=False).encode(), "text/csv")})
    ds = r.json()["meta"]["dataset_id"]
    i18n.clear_misses()
    assert client.post(f"/api/reports/{ds}/pdf", json={"language": "hi"}).status_code == 200
    assert i18n.misses() == {}


def test_the_dashboard_shows_money_in_and_out(client):
    r = client.post("/api/datasets/upload", files={
        "file": ("s.csv", _two_columns().to_csv(index=False).encode(), "text/csv")})
    ds = r.json()["meta"]["dataset_id"]
    cards = client.post(f"/api/charts/{ds}/kpis", json={"filters": []}).json()["kpis"]
    assert [c["label"] for c in cards] == [CAME, WENT, LEFT]
    tiles = client.get(f"/api/charts/{ds}/auto-tiles").json()["tiles"]
    assert all(t["apart"] for t in tiles) and any("money out" in t["title"] for t in tiles)
    for t in tiles:
        body = {k: t[k] for k in ("type", "x", "y", "agg", "title", "apart") if t.get(k) is not None}
        assert client.post(f"/api/charts/{ds}/build", json={**body, "filters": []}).status_code == 200


# ── read as an accountant reads it ────────────────────────

def _passbook(n=300):
    """A year of an HDFC account, with paise."""
    r = np.random.default_rng(4)
    day = np.sort(r.choice(pd.date_range("2024-04-01", "2025-03-31").values, n))
    out = np.where(r.random(n) < .85, r.lognormal(6.6, 1, n), 0).round(2)
    came = np.where(out == 0, r.lognormal(9.6, .5, n), 0).round(2)
    who = r.choice(["UPI-SWIGGY-swiggy@icici-4412", "ATW-512967XXXXXX1234-S1ANMU12-MUMBAI", "POS 512967XXXXXX AMAZON",
                    "NWD-512967XXXXXX1234-00551-PUNE", "ACH D- LIC OF INDIA-77120"], n)
    return pd.DataFrame({"Date": pd.DatetimeIndex(day).strftime("%d/%m/%y"),
                         "Narration": np.where(out > 0, who, "NEFT CR-CITI0000-ACME PVT LTD-SALARY"),
                         "Withdrawal Amt.": np.where(out > 0, out, np.nan), "Deposit Amt.": np.where(came > 0, came, np.nan),
                         "Closing Balance": (120_000 + np.cumsum(came - out)).round(2)})


def test_what_is_left_is_what_the_printed_figures_leave():
    """679,144 less 447,074 was given as 232,071."""
    off = 0
    for seed in range(12):
        df = _passbook().sample(frac=.9, random_state=seed).sort_index()
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="%d/%m/%y")
        said = next(f for f in generate_story(df).key_findings if " was left over." in f)
        came, went, left = (int(x.replace(",", "")) for x in
                            re.match(r"([\d,]+) came in and ([\d,]+) went out .*: ([\d,]+) was left over", said).groups())
        assert came - went == left, said
        off += round(df["Deposit Amt."].sum() - df["Withdrawal Amt."].sum()) != left
        for of in ("value", "prior"):
            money_in, money_out, rest = (getattr(m, of) for m in build_scorecard(apart(df)[0]).metrics)
            assert money_in - money_out == rest and rest == int(rest)
    assert off                                         # the sums with paise say otherwise


def test_a_statement_in_lakhs_keeps_its_decimals():
    from app.engines.domains.cash import as_printed
    assert as_printed(12.5, 10.2) == (12.5, 10.2, pytest.approx(2.3))
    assert as_printed(679_144.4, 447_073.6) == (679_144, 447_074, 232_070)


@pytest.mark.parametrize("text,who", [
    ("ATW-512967XXXXXX1234-S1ANMU12-MUMBAI", "ATM"), ("NWD-512967XXXXXX1234-00551-PUNE", "ATM"),
    ("TO ATM WDL-ATM CASH 2211 DELHI", "ATM"), ("NFS/CASH WDL/02-04-24/4471", "ATM"), ("ATM-512967XX-AGRA", "ATM"),
    ("ATM WDL CHARGES", "CHARGES"), ("UPI-SWIGGY-swiggy@icici-4412", "SWIGGY"), ("UPI-ATMA RAM-atma@oksbi", "ATMA RAM"),
    ("POS 512967XXXXXX AMAZON", "AMAZON")])
def test_cash_from_a_machine_is_paid_to_nobody(text, who):
    """"'MUMBAI' took 18% of what went out" was the cash drawn there."""
    assert _who(text) == who


def test_a_balance_has_no_entry_errors():
    from app.engines.data_profiler import profile_dataset
    df = _passbook()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="%d/%m/%y")
    df["Closing Balance"] += np.where(np.arange(len(df)) > 260, 900_000, 0)      # a loan came in
    df.loc[261, "Deposit Amt."] = df.loc[261, ["Deposit Amt."]].fillna(0).iloc[0] + 900_000
    df.loc[261, "Withdrawal Amt."] = np.nan
    assert "Closing Balance" not in " ".join(profile_dataset(df).recommendations)
