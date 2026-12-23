"""
tests/test_bi_rigour.py — the BI engine had missed the rigour pass.

Found by opening the Business Intelligence page: the report opened with
"Root cause — low EmployeeNumber: 368 low performers (25.0%)" and stated
that low performers had "129.6% lower Years at Company", which is not a
figure that can exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.engines.bi_engine import _is_performance_metric, run_bi


@pytest.fixture()
def workforce() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 1200
    dept = rng.choice(["Sales", "Research", "HR"], n, p=[0.45, 0.45, 0.10])
    tenure = rng.gamma(2.2, 3.0, n).round(1)
    return pd.DataFrame({
        "EmployeeNumber": range(1, n + 1),
        "Age": rng.integers(22, 60, n),
        "Department": dept,
        "MonthlyIncome": (6000 + tenure * 310
                          + rng.normal(0, 1500, n)).round(0),
        "YearsAtCompany": tenure,
        "JobSatisfaction": rng.integers(1, 5, n),
    })


class TestMetricSelection:
    def test_an_identifier_is_never_a_metric(self, workforce):
        """"Root cause — low EmployeeNumber" analyses a row number as
        underperformance."""
        report = run_bi(workforce)
        text = " ".join(report.key_insights) + report.executive_brief
        assert "EmployeeNumber" not in text, text
        assert not any(rc.target_col == "EmployeeNumber"
                       for rc in report.root_causes)

    def test_a_demographic_is_not_a_performance_metric(self):
        """Root-cause analysis asks "why is this low", which is only a
        question where low is worse."""
        assert not _is_performance_metric("Age")
        assert not _is_performance_metric("YearsAtCompany")
        assert not _is_performance_metric("EmployeeNumber")

    def test_a_real_metric_is(self):
        for col in ("MonthlyIncome", "Revenue", "conversion_rate",
                    "JobSatisfaction", "nps_score"):
            assert _is_performance_metric(col), col

    def test_root_cause_runs_on_a_metric(self, workforce):
        report = run_bi(workforce)
        for rc in report.root_causes:
            assert _is_performance_metric(rc.target_col), rc.target_col


class TestArithmetic:
    def test_a_shortfall_cannot_exceed_a_hundred_percent(self, workforce):
        """The gap was measured against the group that has less and then
        described as a reduction, so 3.44 against 7.90 read "129.6%
        lower"."""
        report = run_bi(workforce)
        for rc in report.root_causes:
            for driver in rc.drivers:
                gap = driver.get("diff_pct")
                if gap is not None and driver.get("direction") != "categorical":
                    assert gap <= 100, driver

    def test_a_negligible_driver_is_not_reported(self, workforce):
        """On 1,200 rows almost any difference clears p<0.05."""
        report = run_bi(workforce)
        for rc in report.root_causes:
            for driver in rc.drivers:
                if "effect" in driver:
                    assert driver["effect"] >= 0.2, driver


class TestWording:
    def test_no_p_value_prints_as_zero(self, workforce):
        report = run_bi(workforce)
        blob = " ".join(
            [report.executive_brief, *report.key_insights]
            + [d.get("detail", "") for rc in report.root_causes
               for d in rc.drivers])
        assert "p=0.0000" not in blob
        assert "p = 0.0000" not in blob

    def test_column_names_are_not_quoted_like_identifiers(self, workforce):
        report = run_bi(workforce)
        for insight in report.key_insights:
            assert "'" not in insight, insight

    def test_the_absence_of_a_finding_is_not_listed_as_one(self, workforce):
        """"Age is evenly distributed across Department" filled the
        insight list with things that are not news."""
        report = run_bi(workforce)
        assert not any("evenly distributed" in i for i in report.key_insights)

    def test_a_trivial_segment_spread_says_so(self, workforce):
        """A "healthiest" segment scoring 50 and a "needs most attention"
        scoring 48 is a ranking artefact, not a finding."""
        report = run_bi(workforce)
        for line in report.key_insights:
            if "health" in line.lower():
                assert "spread" in line

    def test_segments_that_are_level_are_not_something_that_stands_out(self):
        """"Three things stand out" counted a line that said none did."""
        rng = np.random.default_rng(8)
        n = 1200
        report = run_bi(pd.DataFrame({
            "region": rng.choice(["North", "South", "East", "West"], n),
            "revenue": rng.gamma(4, 200, n),
        }))
        assert report.key_insights == []
        assert "no Region does clearly better" in report.executive_brief
        assert "stand out" not in report.executive_brief

    def test_a_price_or_a_cost_is_not_something_that_underperforms(self):
        for col in ("unit_price", "Cost", "marketing_spend", "Budget",
                    "discount_pct"):
            assert not _is_performance_metric(col), col


# ══════════════════════════════════════════════════════════
#  Cohort comparison tests its own assumptions
# ══════════════════════════════════════════════════════════

def _cohorts(spreads, means=(50, 50, 50), seed=0):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "cohort": ["A"] * 40 + ["B"] * 8 + ["C"] * 40,
        "revenue": np.concatenate([
            rng.normal(means[0], spreads[0], 40),
            rng.normal(means[1], spreads[1], 8),
            rng.normal(means[2], spreads[2], 40)]),
    })


def test_a_small_volatile_cohort_does_not_manufacture_significance():
    """The bug this replaces: `ttest_ind`/`f_oneway` were called with
    their defaults, which assume every cohort has the same spread. In
    real data a small cohort is nearly always more variable than a large
    one, so the p-values were optimistic and a difference that was not
    there got reported as one."""
    from app.engines.bi_engine import analyze_cohort

    result = analyze_cohort(_cohorts([2, 18, 2]), "cohort", "revenue")
    assert result.test_used == "Welch's ANOVA"
    assert not result.is_significant, (
        "all three cohorts have the same mean — nothing to report")


def test_equal_spread_still_uses_the_classic_test():
    from app.engines.bi_engine import analyze_cohort

    result = analyze_cohort(_cohorts([2, 2, 2], seed=1), "cohort", "revenue")
    assert result.test_used == "One-Way ANOVA"


def test_a_cohort_that_really_differs_is_still_found():
    from app.engines.bi_engine import analyze_cohort

    result = analyze_cohort(_cohorts([2, 6, 2], means=(50, 72, 50), seed=2),
                            "cohort", "revenue")
    assert result.is_significant
    assert result.p_value < 0.05


def test_normality_is_judged_by_shape_not_by_an_overpowered_test():
    """Shapiro-Wilk over 5,000 rows rejects normality on essentially any
    real data, which made the parametric branch it guarded close to
    dead. The shared helper judges by skew and kurtosis instead."""
    import numpy as np
    import pandas as pd
    from app.engines.bi_engine import analyze_cohort

    rng = np.random.default_rng(3)
    big = pd.DataFrame({
        "cohort": ["A"] * 3000 + ["B"] * 3000,
        "revenue": np.concatenate([rng.normal(50, 5, 3000),
                                   rng.normal(50, 5, 3000)]),
    })
    result = analyze_cohort(big, "cohort", "revenue")
    assert result.test_used != "Kruskal-Wallis", (
        "6,000 rows of textbook-normal data must not be judged non-normal")
