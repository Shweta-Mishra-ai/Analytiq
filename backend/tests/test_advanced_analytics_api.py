"""API-level tests for api/advanced_analytics.py (RFM, A/B test, survival)."""
from __future__ import annotations

import io


def test_rfm_endpoints(client):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(11)
    n = 600
    df = pd.DataFrame({
        "customer_id": rng.integers(1, 90, n),
        "order_date": pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D"),
        "amount": rng.gamma(2.0, 30.0, n).round(2),
    })
    r = client.post("/api/datasets/upload",
                     files={"file": ("tx.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
    assert r.status_code == 200, r.text
    ds = r.json()["meta"]["dataset_id"]

    r = client.get(f"/api/analytics/{ds}/rfm/columns")
    assert r.status_code == 200
    assert r.json()["detected"]["customer_id"] == "customer_id"

    r = client.get(f"/api/analytics/{ds}/rfm")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_customers"] > 0
    assert len(body["segment_summary"]) > 0
    assert "customer_table" in body


def test_rfm_endpoint_422_when_data_cannot_support_it(client):
    r = client.post("/api/datasets/upload", files={
        "file": ("nope.csv", io.BytesIO(b"a,b\n1,2\n3,4\n"), "text/csv")})
    ds = r.json()["meta"]["dataset_id"]
    r = client.get(f"/api/analytics/{ds}/rfm")
    assert r.status_code == 422


def test_field_pickers_exclude_id_columns(client, uploaded_dataset_id):
    """Regression: identifier columns were offered as metrics/durations and,
    being first in most frames, became the *default* selection — the
    survival page opened on "median survival time: 108.0 (customer_id
    units)" and the what-if simulator defaulted to projecting a change in
    an ID. Neither surfaces as an error, it just renders nonsense."""
    ab = client.get(f"/api/analytics/{uploaded_dataset_id}/ab-test/fields").json()
    surv = client.get(f"/api/analytics/{uploaded_dataset_id}/survival/fields").json()
    scen = client.get(f"/api/analytics/{uploaded_dataset_id}/scenario/fields").json()

    for name, cols in [
        ("ab metric", ab["metric_columns"]),
        ("ab group", ab["group_columns"]),
        ("survival duration", surv["duration_columns"]),
        ("survival group", surv["group_columns"]),
        ("scenario numeric", scen["numeric_columns"]),
    ]:
        assert "employee_id" not in cols, f"{name} still offers the ID column"

    # and the real measures survive the filter
    assert "salary" in scen["numeric_columns"]
    assert "tenure_years" in surv["duration_columns"]


def test_survival_duration_excludes_binary_columns(client, uploaded_dataset_id):
    """A yes/no flag is an event, never a duration."""
    surv = client.get(f"/api/analytics/{uploaded_dataset_id}/survival/fields").json()
    assert "attrition" not in surv["duration_columns"]
    assert "attrition" in surv["event_columns"]


def test_industry_benchmark_range_is_an_object(client, uploaded_dataset_id):
    """The range must arrive keyed (low/high/unit/note), not as a
    positional array — see test_serialize.py for the underlying fix. The
    page names its source, or says that there is none."""
    body = client.get(
        f"/api/analytics/{uploaded_dataset_id}/industry-benchmarks").json()
    for entry in body["benchmarks"]:
        bm = entry["benchmark"]
        assert isinstance(bm, dict), f"benchmark serialised as {type(bm)}"
        assert {"low", "high", "unit", "note", "source", "published"} <= set(bm)
    assert body["benchmarks"]


def test_ab_test_endpoint_continuous(client, uploaded_dataset_id):
    r = client.get(f"/api/analytics/{uploaded_dataset_id}/ab-test/fields")
    assert r.status_code == 200
    assert "department" in r.json()["group_columns"]

    r = client.post(f"/api/analytics/{uploaded_dataset_id}/ab-test", json={
        "group_col": "department", "metric_col": "salary"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["test_type"] == "continuous"
    assert "verdict" in body and "recommendation" in body


def test_ab_test_endpoint_conversion(client, uploaded_dataset_id):
    r = client.post(f"/api/analytics/{uploaded_dataset_id}/ab-test", json={
        "group_col": "department", "metric_col": "attrition"})
    assert r.status_code == 200, r.text
    assert r.json()["test_type"] == "conversion"


def test_ab_test_endpoint_missing_column_422(client, uploaded_dataset_id):
    r = client.post(f"/api/analytics/{uploaded_dataset_id}/ab-test", json={
        "group_col": "does_not_exist", "metric_col": "salary"})
    assert r.status_code == 422


def test_survival_endpoint(client, uploaded_dataset_id):
    r = client.get(f"/api/analytics/{uploaded_dataset_id}/survival/fields")
    assert r.status_code == 200
    assert "tenure_years" in r.json()["duration_columns"]

    r = client.post(f"/api/analytics/{uploaded_dataset_id}/survival", json={
        "duration_col": "tenure_years", "event_col": "attrition", "group_col": "department"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["overall_curve"]["n_total"] > 0
    assert len(body["group_curves"]) >= 2


def test_survival_endpoint_missing_column_422(client, uploaded_dataset_id):
    r = client.post(f"/api/analytics/{uploaded_dataset_id}/survival", json={
        "duration_col": "tenure_years", "event_col": "does_not_exist"})
    assert r.status_code == 422


def test_advanced_analytics_404_for_unknown_dataset(client):
    r = client.get("/api/analytics/nonexistent-id/rfm")
    assert r.status_code == 404
    r = client.post("/api/analytics/nonexistent-id/survival", json={
        "duration_col": "a", "event_col": "b"})
    assert r.status_code == 404
    r = client.get("/api/analytics/nonexistent-id/benchmarks")
    assert r.status_code == 404
    r = client.get("/api/analytics/nonexistent-id/drivers")
    assert r.status_code == 404


# ── scenario / what-if ───────────────────────────────────────────────────

def test_scenario_endpoint(client, uploaded_dataset_id):
    r = client.post(f"/api/analytics/{uploaded_dataset_id}/scenario", json={
        "driver_col": "satisfaction", "target_col": "salary", "change_pct": 10})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "projected_target_mean" in body
    assert "reliable" in body
    assert "caveat" in body


def test_scenario_endpoint_422_for_non_numeric(client, uploaded_dataset_id):
    r = client.post(f"/api/analytics/{uploaded_dataset_id}/scenario", json={
        "driver_col": "department", "target_col": "salary"})
    assert r.status_code == 422


def test_scenario_endpoint_422_for_unknown_column(client, uploaded_dataset_id):
    r = client.post(f"/api/analytics/{uploaded_dataset_id}/scenario", json={
        "driver_col": "nope", "target_col": "salary"})
    assert r.status_code == 422


# ── benchmarks ───────────────────────────────────────────────────────────

def test_benchmarks_endpoint(client, uploaded_dataset_id):
    r = client.get(f"/api/analytics/{uploaded_dataset_id}/benchmarks")
    assert r.status_code == 200, r.text
    assert isinstance(r.json()["benchmarks"], list)


def test_industry_benchmarks_endpoint(client, uploaded_dataset_id):
    r = client.get(f"/api/analytics/{uploaded_dataset_id}/industry-benchmarks")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "domain" in body
    assert isinstance(body["benchmarks"], list)


# ── predictive drivers ───────────────────────────────────────────────────

def test_drivers_endpoint_autodetects_target(client, uploaded_dataset_id):
    r = client.get(f"/api/analytics/{uploaded_dataset_id}/drivers")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["target"] == "attrition"
    assert body["top_drivers"]


def test_drivers_endpoint_422_when_no_binary_target(client):
    df_csv = b"a,b\n1,2\n3,4\n5,6\n7,8\n9,10\n"
    r = client.post("/api/datasets/upload",
                     files={"file": ("plain.csv", io.BytesIO(df_csv), "text/csv")})
    ds = r.json()["meta"]["dataset_id"]
    r = client.get(f"/api/analytics/{ds}/drivers")
    assert r.status_code == 422


def _upload(client, df, name="d.csv"):
    r = client.post("/api/datasets/upload", files={
        "file": (name, io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["meta"]["dataset_id"]


def _orders(n=300, seed=3):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    price = rng.gamma(2.0, 40.0, n).round(2)
    # Expensive orders come back more often — a driver the model should find.
    returned = np.where(rng.random(n) < 0.08 + 0.5 * (price > 120), "Returned", "Kept")
    return pd.DataFrame({
        "order_id": np.arange(10_000, 10_000 + n),
        "price": price,
        "channel": rng.choice(["web", "store"], n),
        "status": returned,
    })


def test_an_outcome_not_named_like_churn_is_offered_and_modelled(client):
    # The page used to say there was nothing to predict, with a developer's
    # "Pass ?target=" message, for an obvious Returned / Kept column.
    ds = _upload(client, _orders())
    fields = client.get(f"/api/analytics/{ds}/drivers/fields").json()
    assert fields["candidates"][0] == "status"         # event-valued first
    assert "channel" in fields["candidates"]          # still selectable
    assert "order_id" not in fields["candidates"]
    body = client.get(f"/api/analytics/{ds}/drivers").json()
    assert body["target"] == "status"
    assert body["event_label"] == "Returned"
    assert body["top_drivers"][0][0] == "price"


def test_two_neutral_values_model_the_rarer_one_and_say_so():
    import pandas as pd
    from app.engines.predictive import _to_binary
    y, label = _to_binary(pd.Series(["Active"] * 70 + ["Lapsed"] * 30))
    assert label == "Lapsed" and int(y.sum()) == 30
    y, label = _to_binary(pd.Series(["No"] * 20 + ["Yes"] * 80))
    assert label == "Yes" and int(y.sum()) == 80        # event word wins over rarity


def test_the_no_outcome_message_is_written_for_a_user(client):
    import pandas as pd
    ds = _upload(client, pd.DataFrame({"a": range(50), "b": range(50, 100)}))
    r = client.get(f"/api/analytics/{ds}/drivers")
    assert r.status_code == 422
    assert "?target" not in r.json()["detail"]
    assert client.get(f"/api/analytics/{ds}/drivers/fields").json() == {
        "candidates": [], "default": None}


# ── dataset comparison ───────────────────────────────────────────────────

def test_compare_endpoint(client, hr_csv_bytes):
    import pandas as pd
    r = client.post("/api/datasets/upload",
                     files={"file": ("q1.csv", io.BytesIO(hr_csv_bytes), "text/csv")})
    ds_a = r.json()["meta"]["dataset_id"]

    df_b = pd.read_csv(io.BytesIO(hr_csv_bytes))
    df_b["salary"] = df_b["salary"] * 1.2
    r = client.post("/api/datasets/upload", files={
        "file": ("q2.csv", io.BytesIO(df_b.to_csv(index=False).encode()), "text/csv")})
    ds_b = r.json()["meta"]["dataset_id"]

    r = client.post(f"/api/analytics/{ds_a}/compare", json={
        "other_dataset_id": ds_b, "label_a": "Q1", "label_b": "Q2"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label_a"] == "Q1"
    assert body["column_comparisons"]


def test_compare_endpoint_404_for_unknown_other_dataset(client, uploaded_dataset_id):
    r = client.post(f"/api/analytics/{uploaded_dataset_id}/compare", json={
        "other_dataset_id": "does-not-exist"})
    assert r.status_code == 404


def test_an_unpredictable_outcome_is_not_given_drivers_or_a_risk_group(client):
    # Importances always sum to 100%, so a coin-toss outcome still produced
    # a confident ranking and a red "highest-risk profile".
    # Fixed seeds: any single noise draw can clear the floor by luck
    # (about 2% of the time), so the test does not sample afresh.
    import numpy as np
    import pandas as pd
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        n = 600
        df = pd.DataFrame({"price": rng.gamma(2, 40, n), "qty": rng.integers(1, 6, n),
                           "region": rng.choice(list("NSEW"), n),
                           "returned": rng.choice(["Yes", "No"], n, p=[0.1, 0.9])})
        body = client.get(f"/api/analytics/{_upload(client, df)}/drivers").json()
        assert body["signal"] == "none", body["auc"]
        assert "better than chance" in body["verdict"]
        assert body["high_risk_profile"] == ""


def test_a_real_driver_is_reported_with_its_strength(client):
    body = client.get(f"/api/analytics/{_upload(client, _orders(600))}/drivers").json()
    assert body["signal"] in ("useful", "weak")
    assert body["auc_p_value"] < 0.05
    assert body["high_risk_profile"]
