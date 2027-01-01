"""
Dates as people write them.

"01/04/24" is the 1st of April in most of the world and the 4th of January in
the United States. Left to pandas, a statement from April to March came out
with 37% of its dates swapped, without a word.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.engines.data_loader import load_file
from app.engines.date_reading import from_eight_digits, parse_dates, read_dates
from app.engines.sheet_layout import is_layout_note
from app.services.uploads import FileShim

YEAR = pd.Series(pd.date_range("2024-04-01", "2025-03-31"))


def _load(values, name="Date"):
    df = pd.DataFrame({name: values, "Amount": np.arange(len(values)) + 1.5})
    got = load_file(FileShim("f.csv", df.to_csv(index=False).encode()))
    return got.df[name], got.warnings


def _days(s) -> list:
    return list(pd.to_datetime(s).dt.strftime("%Y-%m-%d"))


@pytest.mark.parametrize("written", [
    "%d/%m/%y", "%m/%d/%y", "%d-%m-%y", "%d.%m.%y", "%y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y", "%Y/%m/%d",
    "%Y-%m-%d", "%d/%m/%y %H:%M", "%m/%d/%Y %I:%M %p", "%Y-%m-%dT%H:%M:%S", "%d %b %Y", "%d-%b-%y", "%B %d, %Y",
    "%Y%m%d", "%d%m%Y",
])
def test_every_day_of_a_year_is_read_as_it_was_written(written):
    got, notes = _load(YEAR.dt.strftime(written))
    assert _days(got) == _days(YEAR)
    assert not [n for n in notes if "month first" in n]


@pytest.mark.parametrize("dates", [
    pd.date_range("2023-01-01", periods=24, freq="MS"),                # the first of each month
    pd.date_range("2024-04-01", "2024-04-12"),                         # all of one month
    pd.DatetimeIndex([f"{y}-04-01" for y in range(2010, 2024)]),       # the same day each year
    pd.date_range("2024-01-01", "2024-12-31")[pd.date_range("2024-01-01", "2024-12-31").day <= 12],   # in order
])
@pytest.mark.parametrize("written", ["%d/%m/%y", "%m/%d/%y", "%d-%m-%Y", "%m-%d-%Y"])
def test_the_column_tells_the_day_from_the_month_without_a_day_above_12(dates, written):
    got, notes = _load(pd.Series(dates.strftime(written)))
    assert _days(got) == _days(pd.Series(dates)), (written, notes)
    assert not [n for n in notes if "month first" in n]


def test_dates_that_could_be_either_are_read_day_first_and_the_reader_is_told():
    days = pd.Series(pd.date_range("2024-01-01", "2024-12-31"))
    days = days[(days.dt.day <= 12)].sample(frac=1, random_state=3).reset_index(drop=True)
    got, notes = _load(days.dt.strftime("%d/%m/%Y"))
    assert _days(got) == _days(days)
    note = next(n for n in notes if "month first" in n)
    assert "nothing in the file says which" in note and "was read as" in note
    assert is_layout_note(note)                  # and so is the reader of the report


def test_one_day_above_12_settles_every_value():
    got, notes = _load(["03/04/2024", "05/06/2024", "07/08/2024", "01/02/2024", "25/02/2024"])
    assert _days(got) == ["2024-04-03", "2024-06-05", "2024-08-07", "2024-02-01", "2024-02-25"]
    got, _ = _load(["03/04/2024", "05/06/2024", "07/08/2024", "01/02/2024", "02/25/2024"])
    assert _days(got) == ["2024-03-04", "2024-05-06", "2024-07-08", "2024-01-02", "2024-02-25"]


def test_ways_of_writing_can_be_mixed():
    got = parse_dates(pd.Series(["2025-03-03", "13/10/2024", "3 Mar 2025", None, "04/10/2024"]))
    assert _days(got.dropna()) == ["2025-03-03", "2024-10-13", "2025-03-03", "2024-10-04"]
    assert got.isna().tolist() == [False, False, False, True, False]


def test_the_last_century():
    got = parse_dates(pd.Series(["15/08/69", "26/01/99", "31/12/00", "15/08/24"]))
    assert _days(got) == ["1969-08-15", "1999-01-26", "2000-12-31", "2024-08-15"]


def test_times_as_systems_write_them():
    web = pd.Series(["2024-04-01T09:30:00.123Z", "2024-10-01T23:59:59.000Z"])
    got, read = read_dates(web)
    assert str(got.dt.tz) == "UTC" and read == ""
    assert got[0] == pd.Timestamp("2024-04-01T09:30:00.123Z")
    india = parse_dates(pd.Series(["2024-04-01 09:30:00+05:30", "2024-10-01 10:00:00+05:30"]))
    assert india[0] == pd.Timestamp("2024-04-01 04:00", tz="UTC")
    # Before and after the clocks change: one place, the time on its wall.
    berlin = parse_dates(pd.Series(["2024-01-15T09:00:00+01:00", "2024-07-15T09:00:00+02:00"]))
    assert berlin.dt.tz is None and berlin.dt.hour.tolist() == [9, 9]


@pytest.mark.parametrize("values", [
    ["13:08", "09:15", "22:40"] * 5,                       # became today's date
    ["Jan", "Feb", "Mar"] * 5,                             # January of the year 1
    ["High", "Low", "Medium"] * 5,
    ["12/5", "8/3", "7/2"] * 5,                            # a score, a fraction
    ["1.2.3", "1.2.4", "1.10.0"] * 5,                      # a version
])
def test_what_is_no_date(values):
    got, _ = _load(values, name="Entry")
    assert not pd.api.types.is_datetime64_any_dtype(got), got.head(3).tolist()


def test_eight_digits_are_a_date_only_where_a_date_is_named():
    days = pd.Series(pd.date_range("2024-01-01", periods=90)).dt.strftime("%Y%m%d").astype(int)
    assert _days(_load(days)[0])[:2] == ["2024-01-01", "2024-01-02"]
    assert pd.api.types.is_integer_dtype(_load(days, name="Account")[0])
    assert from_eight_digits(pd.Series([20241301, 20240230, 20249999])) is None
    assert from_eight_digits(pd.Series([12345678.5, 20240101, 20240102])) is None


def test_a_statement_of_a_year_shows_its_twelve_months():
    """It showed 21, some of them still to come."""
    from app.engines.story_engine import generate_story
    r = np.random.default_rng(4)
    day = pd.Series(np.sort(r.choice(YEAR, 300)))
    df = pd.DataFrame({"Date": day.dt.strftime("%d/%m/%y"), "Region": r.choice(["North", "South"], 300),
                       "Sales": r.normal(900, 60, 300).round(2)})
    got = load_file(FileShim("f.csv", df.to_csv(index=False).encode())).df
    assert got["Date"].dt.to_period("M").nunique() == 12
    assert got["Date"].is_monotonic_increasing
    assert "2026" not in " ".join(generate_story(got).key_findings)
