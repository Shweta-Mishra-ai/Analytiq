"""
Sheets as offices make them: a title above the table, a total below each
block, a region written once beside its products, a column for each month.

Read as a plain table, a sheet with a title had no numbers at all, a CSV with
one lost its first columns without a word, and a "Total" row doubled every sum.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from app.engines.data_loader import load_file
from app.engines.sheet_layout import is_layout_note, period_in, quoted_in
from app.engines.story_engine import generate_story
from app.services.uploads import FileShim

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
REGIONS, PRODUCTS = ["North", "South", "East", "West"], ["Pens", "Books", "Bags"]
_r = np.random.default_rng(8)
HEAD = ["Region", "Product", "Sales", "Units"]
BODY = [[a, b, int(5e4 * _r.normal(1, .2)), int(900 * _r.normal(1, .2))] for a in REGIONS for b in PRODUCTS]
SALES, UNITS = sum(x[2] for x in BODY), sum(x[3] for x in BODY)
WIDE = [[a] + [int(1e5 * (1 + .03 * k) * (1 + .3 * j) * _r.normal(1, .03)) for k in range(12)]
        for j, a in enumerate(REGIONS)]


def _csv(rows) -> bytes:
    return "\n".join(",".join("" if v is None else str(v) for v in x) for x in rows).encode()


def _book(rows, merge=()) -> bytes:
    book = Workbook()
    for x in rows:
        book.active.append(list(x))
    for m in merge:
        book.active.merge_cells(m)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def _load(raw: bytes):
    got = load_file(FileShim("f.xlsx" if raw[:2] == b"PK" else "f.csv", raw))
    assert got.df is not None, got.error
    return got.df, got.warnings


def _is_the_table(df):
    assert list(df.columns) == HEAD and len(df) == 12
    assert (df["Sales"].sum(), df["Units"].sum()) == (SALES, UNITS)
    assert df.groupby("Region", sort=False).size().to_dict() == dict.fromkeys(REGIONS, 3)


# ── what stands above and below the table ─────────────────

TITLE = [["Sharma Traders Pvt. Ltd."], ["Sales by region and product"], ["1-Apr-2023 to 31-Mar-2024"], []]


@pytest.mark.parametrize("raw", [_book(TITLE + [HEAD] + BODY), _csv(TITLE + [HEAD] + BODY),
                                 _csv([x + [None] * (4 - len(x)) for x in TITLE] + [HEAD] + BODY)])
def test_a_title_above_the_table(raw):
    df, notes = _load(raw)
    _is_the_table(df)
    note = next(n for n in notes if n.startswith("The table begins in row 5"))
    assert "'Sharma Traders Pvt. Ltd.'" in note and is_layout_note(note)


def test_names_over_two_rows():
    df, _ = _load(_book([["Region", "2023", None, "2024", None], [None, "Sales", "Units", "Sales", "Units"]]
                        + [[a, 100 + k, 10 + k, 200 + k, 20 + k] for k, a in enumerate(REGIONS)]))
    assert df["Region"].nunique() == 4
    assert pd.to_numeric(df.select_dtypes("number").sum()).sum() > 0 and "Unnamed" not in " ".join(map(str, df))


@pytest.mark.parametrize("raw", [
    _csv([HEAD] + BODY + [[None] * 4, ["Source: sales ledger", None, None, None], ["Generated on 05/04/2024", None, None, None]]),
    _csv([HEAD] + [y for k, x in enumerate(BODY) for y in ([x, [None] * 4] if k % 3 == 2 else [x])]),
])
def test_empty_rows_and_remarks_are_no_records(raw):
    df, notes = _load(raw)
    _is_the_table(df)
    assert any("empty row" in n for n in notes)


# ── totals ────────────────────────────────────────────────

def _blocks(labels_once: bool) -> list:
    rows = []
    for a in REGIONS:
        block = [x for x in BODY if x[0] == a]
        rows += [[a if k == 0 or not labels_once else None, *x[1:]] for k, x in enumerate(block)]
        rows.append([f"{a} Total", None, sum(x[2] for x in block), sum(x[3] for x in block)])
    return rows + [["Grand Total", None, SALES, UNITS]]


@pytest.mark.parametrize("labels_once", [False, True])
def test_subtotals_are_not_added_up_again(labels_once):
    df, notes = _load(_book([HEAD] + _blocks(labels_once)))
    _is_the_table(df)
    note = next(n for n in notes if "add up other rows" in n)
    assert note.startswith("5 rows") and "'North Total'" in note and is_layout_note(note)


@pytest.mark.parametrize("label", ["Total", "GRAND TOTAL", "कुल", "", "Sum"])
def test_the_last_row_of_a_sheet(label):
    df, notes = _load(_csv([HEAD] + BODY + [[label, None, SALES, UNITS]]))
    _is_the_table(df)
    assert any("left out of the figures" in n for n in notes)


def test_a_row_is_a_total_only_when_it_adds_up():
    brands = [["Shell", 105_200, 190], ["BP", 88_100, 150], ["Exxon", 97_300, 210], ["Total", 91_400, 170]]
    df, notes = _load(_csv([["Brand", "Litres", "Stations"]] + brands))
    assert "Total" in set(df["Brand"]) and not [n for n in notes if "left out" in n]
    grade = [[f"S{k:02d}", g, m + k % 5] for k, (g, m) in enumerate([("Good", 75), ("Average", 55), ("Poor", 35)] * 7)]
    df, _ = _load(_csv([["Student", "Grade", "Marks"]] + grade))
    assert len(df) == 21 and set(df["Grade"]) == {"Good", "Average", "Poor"}


def test_a_total_within_each_group():
    rows = [["Sex", "State", "Persons"]]
    for k, state in enumerate(["Kerala", "Punjab", "Goa", "Assam", "Bihar"]):
        m, f = 1000 + 37 * k, 900 + 91 * k
        rows += [["Male", state, m], ["Female", state, f], ["Total", state, m + f]]
    df, notes = _load(_csv(rows))
    assert set(df["Sex"]) == {"Male", "Female"} and len(df) == 10
    assert any(n.startswith("5 rows ('Total')") for n in notes)


def test_random_figures_have_no_total():
    """A row can add up by accident. In none of these files does one."""
    found = 0
    for seed in range(40):
        r = np.random.default_rng(seed)
        n = int(r.integers(8, 60))
        df = pd.DataFrame({"Name": r.choice(list("abcdefgh"), n), "Kind": r.choice(["x", "y"], n),
                           "Amount": r.integers(1, 90_000, n), "Units": r.integers(1, 900, n)})
        got, _ = _load(df.to_csv(index=False).encode())
        found += len(got) != n
    assert found == 0


# ── labels written once ───────────────────────────────────

def test_a_label_written_once_holds_for_its_block():
    once = [[a if k % 3 == 0 else None, *rest] for k, (a, *rest) in enumerate(BODY)]
    df, notes = _load(_book([HEAD] + once, ["A{}:A{}".format(2 + 3 * k, 4 + 3 * k) for k in range(4)]))
    _is_the_table(df)
    assert "'Region' is given once for several rows; it was filled in on each of them." in notes


def test_a_name_missing_here_and_there_stays_missing():
    r = np.random.default_rng(3)
    who = [f"c{r.integers(0, 30)}" if r.random() > .4 or k == 0 else None for k in range(60)]
    df, _ = _load(pd.DataFrame({"Customer": who, "Product": r.choice(["a", "b", "c"], 60),
                                "Amount": r.integers(1, 900, 60)}).to_csv(index=False).encode())
    assert df["Customer"].isna().sum() == sum(w is None for w in who)


# ── a column for each month ───────────────────────────────

@pytest.mark.parametrize("names", [MONTHS, [f"{m}-23" for m in MONTHS], [f"2023-{k:02d}" for k in range(1, 13)],
                                   [f"{m} 2023" for m in MONTHS], [f"Sales {m} 2023" for m in MONTHS]])
def test_months_side_by_side_are_read_as_rows(names):
    df, notes = _load(_csv([["Region"] + names] + WIDE))
    assert len(df) == 48 and df.select_dtypes("number").to_numpy().sum() == sum(sum(x[1:]) for x in WIDE)
    note = next(n for n in notes if "were read as rows" in n)
    assert note.startswith("The 12 columns") and is_layout_note(note)
    assert "27%" in generate_story(df).headline or "rose" in generate_story(df).headline


def test_the_sums_beside_and_below_the_months_are_left_out():
    below = ["Total"] + [sum(x[k] for x in WIDE) for k in range(1, 13)]
    rows = [["Region"] + MONTHS + ["Total"]] + [x + [sum(x[1:])] for x in WIDE] + [below + [sum(below[1:])]]
    df, notes = _load(_book(rows))
    assert len(df) == 48 and df.select_dtypes("number").to_numpy().sum() == sum(sum(x[1:]) for x in WIDE)
    assert "'Total' is left out: it is the sum of the months." in notes


def test_a_statement_by_month_gets_a_column_for_each_line():
    sales = [int(1e5 * (1 + .02 * k)) for k in range(12)]
    cost = [int(.4 * s) for s in sales]
    lines = [["Sales"] + sales, ["Cost of goods sold"] + cost, ["Gross profit"] + [s - c for s, c in zip(sales, cost)],
             ["Rent"] + [8000] * 12, ["Net profit"] + [s - c - 8000 for s, c in zip(sales, cost)]]
    df, notes = _load(_book([["Profit and loss, 2023"], [], ["Particulars"] + MONTHS] + lines))
    assert len(df) == 12 and df["Sales"].tolist() == sales and df["Net profit"].tolist()[0] == sales[0] - cost[0] - 8000
    assert any("the table was turned" in n for n in notes)
    from app.engines.scorecard import build_scorecard
    assert {"Revenue", "Profit", "Profit margin"} <= {m.label for m in build_scorecard(df).metrics}


@pytest.mark.parametrize("names", [["Q1", "Q2", "Q3", "Q4"], ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4"]])
def test_questions_and_numbered_columns_are_no_quarters(names):
    r = np.random.default_rng(1)
    df, _ = _load(pd.DataFrame({"Respondent": range(60), "City": r.choice(["Pune", "Delhi"], 60),
                                **{c: r.integers(1, 6, 60) for c in names}}).to_csv(index=False).encode())
    assert df.shape == (60, 6)


def test_what_a_column_name_says_of_a_period():
    assert period_in("Jan-23") == ("Month", "Jan-23", "") and period_in("Sales 2021") == ("Year", "2021", "Sales")
    assert period_in("FY 2023-24")[0] == "Year" and period_in("Q1 2023")[0] == "Quarter"
    assert period_in("Maybe") is None and period_in("Units") is None and period_in("Marks") is None


# ── the reader is told ────────────────────────────────────

def _pdf(client, ds, language) -> str:
    from pypdf import PdfReader
    r = client.post(f"/api/reports/{ds}/pdf", json={"language": language})
    assert r.status_code == 200
    return " ".join(" ".join(p.extract_text() for p in PdfReader(io.BytesIO(r.content)).pages).split())


def test_the_upload_and_the_report_say_what_was_left_out(client):
    from app import i18n
    raw = _book(TITLE + [HEAD] + _blocks(True))
    meta = client.post("/api/datasets/upload", files={"file": ("s.xlsx", raw)}).json()["meta"]
    assert any("add up other rows" in w for w in meta["warnings"])
    assert quoted_in(meta["warnings"])[0] == "Sharma Traders Pvt. Ltd."
    english = _pdf(client, meta["dataset_id"], "en")
    assert "The table begins in row 5" in english and "add up other rows and are left out" in english
    i18n.clear_misses()
    hindi = _pdf(client, meta["dataset_id"], "hi")
    assert i18n.misses() == {} and "add up" not in hindi and "North Total" in hindi


def test_the_total_of_a_photographed_bill():
    from app.services.uploads import store_extracted
    table = pd.DataFrame(BODY + [["Total", None, SALES, UNITS]], columns=HEAD)
    meta, df = store_extracted("local", "bill.jpg", 1000, table, "a picture", [])
    assert df["Sales"].sum() == SALES
    assert any("adds up other rows" in w for w in meta.warnings)
