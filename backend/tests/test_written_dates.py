"""Dates written as text, read the way the file writes them."""
import io

import numpy as np
import pandas as pd
import pytest

from app.engines import dates
from app.engines.data_loader import load_file
from app.engines.forecast_engine import run_forecast
from app.engines.rfm_engine import detect_rfm_columns

DAYS = pd.date_range("2022-01-01", periods=500, freq="D")

FORMS = {
    "2024-03-25": lambda t: t.strftime("%Y-%m-%d"),
    "25/03/2024": lambda t: t.strftime("%d/%m/%Y"),
    "03/25/2024": lambda t: t.strftime("%m/%d/%Y"),
    "5/3/2024": lambda t: "{}/{}/{}".format(t.day, t.month, t.year),
    "25-03-2024": lambda t: t.strftime("%d-%m-%Y"),
    "25.03.2024": lambda t: t.strftime("%d.%m.%Y"),
    "25/03/24": lambda t: t.strftime("%d/%m/%y"),
    "25-Mar-24": lambda t: t.strftime("%d-%b-%y"),
    "25 March 2024": lambda t: t.strftime("%d %B %Y"),
    "Mar 25, 2024": lambda t: t.strftime("%b %d, %Y"),
    "Monday, 25 March 2024": lambda t: t.strftime("%A, %d %B %Y"),
    "20240325": lambda t: t.strftime("%Y%m%d"),
}


class _File(io.BytesIO):
    name = "sales.csv"


def _load(df):
    data = df.to_csv(index=False).encode()
    file = _File(data)
    file.size = len(data)
    result = load_file(file)
    assert result.success, result.error
    return result


def _sales(written, name="order_date"):
    n = len(written)
    rng = np.random.default_rng(0)
    return pd.DataFrame({name: written,
                         "customer_id": rng.integers(1, 50, n),
                         "sales": np.arange(n) * 1.5 + 100})


@pytest.mark.parametrize("form", FORMS)
def test_every_way_of_writing_a_day_is_the_same_day(form):
    result = _load(_sales([FORMS[form](t) for t in DAYS]))
    assert list(result.df["order_date"]) == list(DAYS)
    assert run_forecast(result.df) is not None
    assert not [w for w in result.warnings if "Dates in" in w]


@pytest.mark.parametrize("written,when", [
    ("25/03/2024 14:05", "2024-03-25 14:05"),
    ("25/03/2024 2:05 PM", "2024-03-25 14:05"),
    ("2024-03-25T14:05:30Z", "2024-03-25 14:05:30"),
    ("2024-03-25 23:30:00+05:30", "2024-03-25 23:30"),
])
def test_the_time_of_day_is_kept_as_written(written, when):
    assert dates.read([written]).values[0] == pd.Timestamp(when)


@pytest.mark.parametrize("name", ["paid_date", "Launch", "OrderDate"])
def test_the_name_of_the_column_does_not_decide(name):
    df = _load(_sales([t.strftime("%d/%m/%Y") for t in DAYS], name)).df
    assert pd.api.types.is_datetime64_any_dtype(df[name])


def test_an_open_order_follows_the_other_dates_of_the_file():
    open_ones = ["04/05/2024", "06/07/2024", "08/09/2024", "02/03/2024"]
    frame = pd.DataFrame({"start": open_ones,
                          "end date": ["05/25/2024", "07/30/2024",
                                       "09/14/2024", "03/28/2024"],
                          "n": range(4)})
    result = _load(frame)
    assert result.df["start"][0] == pd.Timestamp("2024-04-05")
    assert not [w for w in result.warnings if "were read" in w]


def test_an_assumption_is_said():
    result = _load(pd.DataFrame({"order_date": ["04/05/2024", "06/07/2024"],
                                 "n": [1, 2]}))
    assert result.df["order_date"][0] == pd.Timestamp("2024-05-04")
    said = " ".join(result.warnings)
    assert "04/05/2024 is 4 May 2024" in said and "check it" in said


def test_the_usual_order_can_be_set(monkeypatch):
    monkeypatch.setenv("DATE_ORDER", "month")
    assert dates.read(["04/05/2024"]).values[0] == pd.Timestamp("2024-04-05")


def test_one_figure_a_month_is_monthly_either_way():
    months = pd.date_range("2023-01-01", periods=12, freq="MS")
    for form in ("%d/%m/%Y", "%m/%d/%Y"):
        assert list(dates.read(months.strftime(form)).values) == list(months)


def test_two_orders_in_one_column_are_not_guessed_at():
    result = _load(pd.DataFrame({
        "order_date": ["25/03/2024", "03/26/2024", "04/05/2024"] * 5,
        "n": range(15)}))
    assert not pd.api.types.is_datetime64_any_dtype(result.df["order_date"])
    assert "could be either" in " ".join(result.warnings)


def test_a_slip_does_not_cost_the_column_its_dates():
    written = [t.strftime("%d/%m/%Y") for t in DAYS]
    written[7] = "pending"
    result = _load(_sales(written))
    assert result.df["order_date"].notna().sum() == len(DAYS) - 1
    assert "1 entry in 'order_date'" in " ".join(result.warnings)
    assert "'pending'" in " ".join(result.warnings)


def test_dates_a_spreadsheet_turned_round_are_put_back():
    """Opened where dates are month first, 04/05 becomes April 5th and
    25/05 stays text."""
    column = pd.Series([dates.turn_round(pd.Series([t]))[0] if t.day <= 12
                        else t.strftime("%d/%m/%Y") for t in DAYS[:90]],
                       dtype=object)
    found = dates.read(column)
    assert found.turned and list(found.values) == list(DAYS[:90])


@pytest.mark.parametrize("name,values", [
    ("version", ["1.10.24", "1.11.24", "2.0.13"]),
    ("score", ["3-1-20", "2-2-19", "1-0-18"]),
    ("part", ["12-10-24", "11-09-25", "10-08-26"]),
    ("size", ["10/12", "8/10", "6/8"]),
    ("season", ["2009-10", "2010-11", "2011-12"]),
    ("phone", ["98-76-5432", "91-23-4567", "99-88-7766"]),
    ("year", [2021, 2022, 2023]),
    ("TrainingTimesLastYear", [2, 3, 1]),
    ("updates", [20, 30, 25]),
    ("region", ["May", "March", "Jan"]),
    ("customer", ["June 21", "April 12", "May 30"]),
])
def test_what_only_resembles_a_date_is_left_alone(name, values):
    df = _load(pd.DataFrame({name: values * 4, "n": range(12)})).df
    assert not pd.api.types.is_datetime64_any_dtype(df[name])


def test_a_stored_text_column_is_read_by_the_customer_analysis():
    df = _sales([t.strftime("%d/%m/%Y") for t in DAYS])
    assert detect_rfm_columns(df).date_col == "order_date"


def test_the_owner_can_say_it_is_the_other_way():
    from fastapi.testclient import TestClient
    from app.main import app
    from app.services.auth import current_owner
    app.dependency_overrides[current_owner] = lambda: "dates-owner"
    try:
        client = TestClient(app)
        csv = b"order_date,n\n04/05/2024,1\n06/07/2024,2\n08/09/2024,3\n"
        made = client.post("/api/datasets/upload",
                           files={"file": ("a.csv", csv)}).json()["meta"]
        assert made["date_order"] == {"order_date": "day"}
        url = "/api/datasets/" + made["dataset_id"]
        assert client.post(url + "/dates", json={"order": "x"}).status_code == 422
        turned = client.post(url + "/dates", json={"order": "month"}).json()
        assert turned["meta"]["date_order"] == {"order_date": "month"}
        assert not [w for w in turned["meta"]["warnings"] if "were read" in w]

        def first():
            return client.get(url + "/preview").json()["records"][0]
        assert "2024-04-05" in str(first())
        # Going back to the upload keeps the correction.
        client.post(url + "/reset")
        assert "2024-04-05" in str(first())
        assert client.get(url + "/integrity").json()["verdict"]["raw_intact"] is True
        client.post(url + "/dates", json={"order": "day"})
        client.post(url + "/reset")
        assert "2024-05-04" in str(first())
        assert client.post("/api/datasets/nope/dates",
                           json={"order": "day"}).status_code == 404
        client.delete(url)
    finally:
        app.dependency_overrides.pop(current_owner, None)
