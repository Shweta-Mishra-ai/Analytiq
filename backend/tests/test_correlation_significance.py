"""
A correlation is reported only when it is larger than chance.

On a small file, one of the many pairs a report tests will look strong by
chance alone. Every place that names a pair as moving together decides on
the p-value adjusted for all the pairs tested (Benjamini-Hochberg), the
same way: the findings, the executive summary, the health report's table
and the main report's correlation exhibit.
"""
import io

import numpy as np
import pandas as pd
import pypdf
import pytest


def _noise(seed: int = 38) -> pd.DataFrame:
    # Seed 38: 14 rows of independent noise in which one pair reaches
    # r=0.74 with its own p=0.002, but an adjusted p of 0.07 across the
    # 28 pairs tested.
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(14, 8)), columns=[f"m{i}" for i in range(8)])


def _related(n: int = 200, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    visits = rng.normal(100, 15, n)
    return pd.DataFrame({"visits": visits,
                         "orders": visits * 0.2 + rng.normal(0, 1.5, n),
                         "basket": rng.normal(40, 6, n)})


def _text(pdf: bytes) -> str:
    raw = "\n".join((p.extract_text() or "") for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    return " ".join(raw.split())


# ── the shared helper ─────────────────────────────────────

def test_each_pair_carries_its_p_adjusted_for_every_pair_tested():
    from app.engines.domains.base import correlations
    pairs = correlations(_noise(), min_r=0.0)
    assert len(pairs) == 28
    for e in pairs:
        assert e["q"] >= e["p"]
        assert e["significant"] == (e["q"] < 0.05)
    # The case the adjustment is for: a "strong" r from noise whose own p
    # passes 0.05.
    chance = [e for e in pairs if e["strength"] == "strong" and e["p"] < 0.05]
    assert chance, "the fixture no longer holds a chance pairing"
    assert not any(e["significant"] for e in chance)


def test_the_adjustment_covers_pairs_the_r_filter_drops():
    """Adjusting only the pairs left after |r| >= min_r makes a pair look
    more significant than it is: the weak pairs tested still count."""
    from app.engines.domains.base import correlations
    every = {(e["col_a"], e["col_b"]): e["q"] for e in correlations(_noise(), min_r=0.0)}
    strong_only = correlations(_noise(), min_r=0.5)
    assert strong_only
    for e in strong_only:
        assert e["q"] == every[(e["col_a"], e["col_b"])]


def test_a_real_relationship_survives_the_adjustment():
    from app.engines.domains.base import correlations
    top = correlations(_related())[0]
    assert {top["col_a"], top["col_b"]} == {"visits", "orders"}
    assert top["significant"] and top["q"] < 0.001


# ── what the reports say ──────────────────────────────────

def test_a_chance_correlation_does_not_lead_the_executive_summary():
    from app.engines.domains.base import correlations
    from app.engines.story_engine import _first_meaningful_corr
    assert _first_meaningful_corr(correlations(_noise())) is None
    lead = _first_meaningful_corr(correlations(_related()))
    assert lead is not None and {lead["col_a"], lead["col_b"]} == {"visits", "orders"}


def test_the_general_findings_quote_the_adjusted_p():
    from app.engines.domains.general import _insights_general
    from app.engines.domains.base import col_stats, correlations
    df = _related()
    stats = {c: col_stats(df[c]) for c in df.columns}
    out = _insights_general(df, stats, correlations(df))
    line = next(f for f in out["findings"] if "'visits' and 'orders'" in f
                or "'orders' and 'visits'" in f)
    assert "adjusted p<0.001" in line


def test_the_correlation_exhibit_is_left_out_when_no_pair_beats_chance():
    from app.engines import report_theme
    from app.engines.chart_exporter import _correlations
    T = report_theme.get()
    df = _noise()
    assert _correlations(df, T, list(df.columns)) is None


def test_the_correlation_exhibit_names_only_pairs_beyond_chance():
    from app.engines import report_theme
    from app.engines.chart_exporter import _correlations
    df = _related()
    chart = _correlations(df, report_theme.get(), list(df.columns))
    assert chart is not None
    assert "Visits and orders (move together" in chart.caption
    assert "basket" not in chart.caption.lower()
    assert "larger than chance once p-values are adjusted" in chart.caption


# ── the health report's table ─────────────────────────────

def _health_pdf(df: pd.DataFrame, insights=()) -> str:
    from app.engines.health_engine import compute_health
    from app.engines.health_pdf_builder import build_health_pdf
    return _text(build_health_pdf(df, "general", compute_health(df), list(insights), "data.csv"))


def test_the_health_table_lists_no_pair_from_noise():
    text = _health_pdf(_noise())
    assert "Variance shared" not in text
    assert ("No pair of measures has a rank correlation of at least 0.2 that is "
            "larger than chance") in text


def test_the_health_table_lists_a_real_pair_with_its_adjusted_p():
    text = _health_pdf(_related())
    assert "Rank r" in text and "Adjusted p" in text
    assert "Variance shared" not in text
    assert "1 of the 3 pairs tested meets this standard." in text


def test_a_near_copy_is_named_as_one():
    df = _related()
    df["orders_copy"] = df["orders"] * 1000          # a unit conversion
    text = _health_pdf(df)
    assert "Near-identical" in text
    assert "one column restates the other" in text


# ── the health report's labels ────────────────────────────

def test_column_types_are_named_in_words():
    df = pd.DataFrame({"units": [1, 2, 3, 4, 5] * 4, "price": np.linspace(1, 9, 20),
                       "store": list("ABCDE") * 4, "member": [True, False] * 10,
                       "day": pd.date_range("2024-01-01", periods=20)})
    text = _health_pdf(df)
    for word in ("Whole number", "Number", "Text", "Yes/No", "Date"):
        assert word in text, word
    for raw in ("int64", "float64", "object", "datetim", "False", "True"):
        assert raw not in text, raw


def test_a_finding_tag_is_readable():
    from app.engines.domains.base import build_insight
    from app.engines.health_engine import _insight_to_card
    card = _insight_to_card(build_insight(
        title="Most customers have not bought in a year", problem="p", cause="c",
        evidence="e", action="a", impact="i", severity="warning",
        category="ecommerce_rfm"))
    assert card["label"] == "Customer Value (RFM)"
    assert card["tag"] == "CUSTOMER VALUE (RFM)"
    text = _health_pdf(_related(), [card])
    assert "Customer Value (RFM)" in text
    assert "Ecommerce Rfm" not in text


def test_the_domain_is_named_not_coded():
    from app.engines.health_engine import compute_health
    from app.engines.health_pdf_builder import build_health_pdf
    df = _related()
    text = _text(build_health_pdf(df, "ecommerce", compute_health(df), [], "data.csv"))
    assert "Domain: E-commerce" in text
    assert "ECOMMERCE" not in text


# ── a grade the same in both reports ──────────────────────

def test_groups_are_compared_with_the_test_the_report_names():
    """The method appendix described tests the code did not run. One rank test
    is used throughout, whatever the shape of the columns."""
    from scipy import stats
    from app.engines.bi_engine import analyze_cohort
    rng = np.random.default_rng(3)
    a, b = rng.normal(50, 2, 60), rng.normal(53, 9, 40)
    df = pd.DataFrame({"team": ["a"] * 60 + ["b"] * 40, "score": np.r_[a, b]})
    r = analyze_cohort(df, "team", "score")
    assert r.test_used == "Kruskal-Wallis"
    assert r.p_value == pytest.approx(stats.kruskal(a, b).pvalue, abs=1e-6)
    from pathlib import Path
    import app.engines.pdf_builder as pdf
    source = Path(pdf.__file__).read_text(encoding="utf-8")
    assert "Kruskal" in source and "Welch" not in source
