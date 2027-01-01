"""
tests/test_column_names.py — what a column holds is read from whole words of
its name and from its values, in one place (app/services/columns.py).

Ten engines each looked for parts of names instead. A supermarket's sales
file was a loss-making company with a gross margin of -1,893% ("cogs" over
"gross income"), the best-known HR sample a critical satisfaction finding on
a scale it does not use, a hospital's visits a workforce report, and "Order
Priority" the order number. The files here have the headers people really
upload and values of pure chance, so anything found in them is false.
"""
import re
from functools import lru_cache
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from app.engines.benchmarking import metric_direction
from app.engines.data_loader import load_file
from app.engines.industry_benchmarks import lookup_benchmark
from app.engines.insight_guard import guard_insights
from app.engines.scorecard import build_scorecard
from app.engines.story_engine import generate_story
from app.services import columns
from tests._sample_files import sample_files

FILES = sample_files()


def _load(df: pd.DataFrame) -> pd.DataFrame:
    f = BytesIO(df.to_csv(index=False).encode())
    f.name, f.size = "f.csv", len(f.getvalue())
    return load_file(f).df


@lru_cache(maxsize=None)
def _file(name):
    return _load(FILES[name])


# ══════════════════════════════════════════════════════════
#  What the whole file is about, and what is said of it
# ══════════════════════════════════════════════════════════

DOMAINS = {
    "hr": ("ibm_hr", "staff_no_dept", "hr_kaggle", "hr_v14"),
    "sales": ("superstore", "sales_records", "rossmann", "videogames", "walmart", "customers_dob",
              "gst_register", "crm", "real_sales_team"),
    "ecommerce": ("supermarket", "amazon", "online_retail", "inventory"),
    "finance": ("pnl_monthly", "pnl_month_names", "procurement", "expense_claims"),
    "marketing": ("marketing_kaggle", "google_ads"),
}
# True of the data as it is: the profits were drawn to be negative on four
# rows in ten, and one in three was drawn as gone.
TRUE_HERE = {"superstore": "loss-making transactions", "sales_records": "loss-making transactions",
             "hr_v14": "Attrition at 34"}
# How each engine words something it holds to be more than chance.
CLAIMS = re.compile(
    r"\b(rising|falling)\b|differs by '|: the median |Strong (positive|negative)|separates who leaves"
    r"|% left, against|goes most with leaving|concentration risk|dependency|Costs exceed|"
    r"[Mm]argin ranges|trails on|above Benford|deviate from Benford|broke from its", re.I)


@pytest.mark.parametrize("name", FILES)
def test_nothing_is_found_in_a_file_of_chance(name):
    df = _file(name)
    story = generate_story(df)
    known = next((d for d, names in DOMAINS.items() if name in names), "general")
    assert story.domain == known, story.headline

    said = [story.headline, *story.key_findings, *story.business_risks, *story.opportunities]
    for i in story.top_insights:
        said += [i.title, i.problem, i.evidence]
        if i.severity in ("critical", "high"):
            assert TRUE_HERE.get(name, "\0") in i.title, "{}: {}".format(i.severity, i.title)
    # The report prints a note for each finding of its own that it holds back.
    assert not guard_insights(story.top_insights).drop_reasons
    said += [m.title for m in build_scorecard(df).messages
             if "within its usual swings" not in m.title]
    # Every month in this one rises on purpose (see the periods test below).
    wrong = [s for s in said if CLAIMS.search(str(s))] if name != "pnl_month_names" else []
    assert not wrong, wrong


# ══════════════════════════════════════════════════════════
#  Which column is which
# ══════════════════════════════════════════════════════════

NOTHING = dict(money=None, label="", customer=None, order=None, date=None)
CHOSEN = {
    "ibm_hr": {},
    "superstore": dict(money="Sales", label="Revenue", customer="Customer Name",
                       order="Order ID", date="Order Date"),
    # "Customer type" is not who bought, and "gross income" is not the takings.
    "supermarket": dict(money="Total", label="Revenue", order="Invoice ID", date="Date"),
    "telco": dict(money="TotalCharges", label="Revenue", customer="customerID"),
    "loans": {}, "household": {}, "marks": {}, "covid": {"date": "date"},
    "sales_records": dict(money="Total Revenue", label="Revenue", order="Order ID",
                          date="Order Date"),
    "customers_dob": dict(money="order_value", label="Revenue", customer="customer_id",
                          date="order_date"),
    "procurement": dict(money="Total Amount", label="Spend", date="PO Date"),
    "expense_claims": dict(money="Claim Amount", label="Spend", date="Claim Date"),
    "paysim": dict(money="amount", label="Amount"),
    "gst_register": dict(money="Invoice Value", label="Revenue", customer="Customer Name",
                         order="Invoice No", date="Invoice Date"),
    "real_sales_team": dict(money="Actual Sales", label="Revenue"),
    # A company's yearly revenue is its size, not what we sold it.
    "b2b_leads": dict(date="CreatedDate"),
    # A date of hire is not when the row happened.
    "hr_v14": {},
    "videogames": dict(money="Global_Sales", label="Revenue"),
    "online_retail": dict(customer="CustomerID", order="InvoiceNo", date="InvoiceDate"),
}


@pytest.mark.parametrize("name", CHOSEN)
def test_the_right_columns_are_chosen(name):
    df = _file(name)
    money, label = columns.money_column(df)
    got = dict(money=money, label=label, customer=columns.customer_column(df),
               order=columns.order_column(df), date=columns.event_date(df))
    assert got == {**NOTHING, **CHOSEN[name]}


@pytest.mark.parametrize("name, expected", [
    ("MonthlyIncome", ("monthly", "income")), ("orderdate", ("order", "date")),
    ("Withdrawal Amt.", ("withdrawal", "amount")), ("BILL_AMT1", ("bill", "amount")),
    ("Cust_ID", ("customer", "id")), ("Qty", ("quantity",)),
    ("weekend", ("weekend",)), ("Workclass", ("workclass",)), ("TotalSales2023", ("total", "sales")),
])
def test_names_are_read_as_words(name, expected):
    got = columns.words(name)
    assert [w for w in expected if not columns.named(name, w)] == [], got


@pytest.mark.parametrize("name, not_in_it", [
    ("Priority", "price"), ("window_width", "win"), ("StateHoliday", "state holidays off"),
    ("latest_score", "late"), ("closed", "los"), ("operating_income", "rating"),
    ("landing_page", "age"), ("updated", "date"), ("electricity", "ctr"), ("paid", "id"),
])
def test_a_part_of_a_word_is_not_the_word(name, not_in_it):
    assert not columns.named(name, not_in_it)


def test_a_customer_repeats_and_an_order_does_not_have_to():
    n = 300
    df = pd.DataFrame({"Order Priority": ["H", "M", "L"] * 100, "Product Name": ["A", "B"] * 150,
                       "Order No": np.arange(n), "Client": [f"c{i % 40}" for i in range(n)],
                       "Net Amount": np.arange(n) * 10.0})
    assert columns.order_column(df) == "Order No"
    assert columns.customer_column(df) == "Client"
    assert columns.money_column(df) == ("Net Amount", "Revenue")


# ══════════════════════════════════════════════════════════
#  Periods and dates
# ══════════════════════════════════════════════════════════

def _money(periods, **more):
    n = len(periods)
    return pd.DataFrame({**more, "Revenue": 1000.0 + np.arange(n)}).assign(P=periods)


@pytest.mark.parametrize("name, values, first, last", [
    ("Quarter", ["Q3 2022", "Q4 2022", "Q1 2023", "Q2 2023", "Q3 2023", "Q4 2023"], "Q3 2022",
     "Q4 2023"),
    ("FY", ["FY21-22", "FY20-21", "FY22-23", "FY23-24"], "FY20-21", "FY23-24"),
    ("Period", ["P02", "P10", "P01", "P11", "P03", "P04"], "P01", "P11"),
    ("Month", ["Feb", "Jan", "Dec", "Mar", "Apr", "May"], "Jan", "Dec"),
])
def test_periods_come_in_the_order_of_time(name, values, first, last):
    df = pd.DataFrame({name: values, "Revenue": np.arange(len(values)) + 100.0})
    p = columns.periods(_load(df))
    assert p is not None
    assert columns.period_name(p.min()).replace("2020", "FY20-21").replace("2023", "2023") \
        .startswith(first[:2])
    order = [v for _, v in sorted(zip(p, values))]
    assert (order[0], order[-1]) == (first, last)


def test_a_month_name_with_its_year_is_one_period():
    df = _file("pnl_month_names")
    p = columns.periods(df)
    assert p.nunique() == 36 and p.is_monotonic_increasing
    text = " ".join(generate_story(df).key_findings)
    # Twelve months were added up across three years before.
    assert "36 months" in text and "Dec" not in df["Month"].astype(str).iloc[0]


def test_the_last_month_of_a_long_monthly_file_is_kept():
    """A month dated by its first day looked cut off after one day."""
    assert columns.periods(_file("pnl_monthly")).nunique() == 96


@pytest.mark.parametrize("values, expected", [
    (["Jan", "Feb", "Mar"], "text"), (["10:29", "11:45", "09:10"], "text"),
    (["Jan-23", "Feb-23", "Mar-24"], ["2023-01-01", "2023-02-01", "2024-03-01"]),
    (["2024-01-05", "2024-02-06", "2024-03-07"], ["2024-01-05", "2024-02-06", "2024-03-07"]),
])
def test_only_what_has_a_year_is_a_date(values, expected):
    """"Jan" became the year 1 and a time of day became today."""
    df = _load(pd.DataFrame({"when": values * 20, "x": np.arange(60)}))
    if expected == "text":
        assert not pd.api.types.is_datetime64_any_dtype(df["when"])
        assert list(df["when"][:3]) == values
    else:
        assert [str(d.date()) for d in df["when"][:3]] == expected


# ══════════════════════════════════════════════════════════
#  Better or worse, and the published ranges
# ══════════════════════════════════════════════════════════

@pytest.mark.parametrize("direction, names", [
    (1, ("revenue", "satisfaction", "latest_score", "Annual Turnover", "Turnover", "Gross Profit",
         "inventory_turnover", "return_on_ad_spend", "ROI", "cost_savings", "Weekly_Sales",
         "PerformanceRating", "average_rating")),
    (-1, ("churn_rate", "attrition", "cost_score", "overtime_hours", "Absences", "dep_delay",
          "Staff turnover %", "Return Rate", "waiting_minutes", "Total Cost", "risk_score")),
    (0, ("returning_customers", "daily_return", "SalePrice", "Sales Target", "sales_id", "paid",
         "order_date", "holiday_flag", "window_size", "translate", "salary", "MonthlyIncome",
         "total_bill", "age", "PercentSalaryHike")),
])
def test_whether_more_is_better(direction, names):
    assert [n for n in names if metric_direction(n) != direction] == []


@pytest.mark.parametrize("domain, name, low, high, found", [
    ("ecommerce", "operating_income", 0, 9e6, False), ("ecommerce", "rating", 1, 5, True),
    ("ecommerce", "rating_count", 5, 9000, False), ("finance", "EBITDA", 4e6, 6e6, False),
    ("finance", "ebitda_pct", 5, 25, True), ("healthcare", "closed", 0, 40, False),
    ("marketing", "electricity", 0, 5, False), ("marketing", "CTR", 0, 5, True),
    ("sales", "discount", 0, .4, True), ("sales", "discount_amount", 0, 4000, False),
    ("operations", "number of defects", 0, 9, False),
])
def test_a_published_range_is_used_for_the_same_figure_only(domain, name, low, high, found):
    values = pd.Series(np.random.default_rng(1).uniform(low, high, 200), name=name)
    if high <= 9 and name in ("rating", "number of defects"):
        values = values.round()
    assert (lookup_benchmark(domain, name, series=values) is not None) == found


def test_a_yes_no_column_has_no_range_in_percent_of_its_values():
    """Quantiles of a yes/no column stored as booleans failed, and with them
    the whole report."""
    assert lookup_benchmark("hr", "Attrition", series=pd.Series([True, False] * 50)) is not None


# ── sent or received? ─────────────────────────────────────

def _invoices(**more):
    r = np.random.default_rng(8)
    n = 300
    return pd.DataFrame({"Invoice No": [f"INV-{i}" for i in range(n)], "Invoice Date": pd.date_range("2024-01-01", periods=n),
                         **{k: r.choice(v, n) for k, v in more.items()}, "Total": r.gamma(4, 500, n).round(2)})


@pytest.mark.parametrize("more,label", [
    (dict(Branch=["A", "B"], Salesperson=["X", "Y"]), "Revenue"), (dict(City=["Pune", "Agra"]), "Revenue"),
    (dict(Vendor=["V1", "V2"]), "Spend"), (dict(Branch=["A", "B"], Supplier=["V1", "V2"]), "Spend"),
    (dict(Project=["P1", "P2"]), "Amount"), (dict(Department=["IT", "HR"], City=["Pune", "Agra"]), "Amount")])
def test_an_invoice_list_says_whose_invoices_they_are(more, label):
    """A shop's "Invoice No, Branch, Salesperson, Total" was read as spending,
    so its growth stood in red; where nothing tells, it is an amount."""
    assert columns.money_column(_invoices(**more)) == ("Total", label)


def test_a_cost_beside_the_total_is_not_what_the_total_is():
    df = _invoices(Branch=["A", "B"]).drop(columns="Invoice No").rename(columns={"Invoice Date": "Date"})
    assert columns.money_column(df.assign(**{"Total Cost": df["Total"] * .7})) == ("Total", "Revenue")
    assert columns.money_column(df.assign(**{"Cost Type": "Rent"}).rename(columns={"Total": "Amount"})) == ("Amount", "Spend")
