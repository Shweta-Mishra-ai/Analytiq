"""
engines/report_blueprints.py — what a report should contain, and in what
order, for the domain it is about.

Every report the app produced had the same skeleton: executive summary,
data quality, a flat list of insights, statistics, charts,
recommendations. That is a generic analytics output, and a reader in a
specific function notices immediately — an HR director opens a workforce
report expecting the workforce profile first and attrition second, and a
finance director expects the P&L position before anything else. A single
ordering cannot serve both, and the one that served neither read as a
tool's default output rather than as a piece of work.

A blueprint states, per domain:

  - the section order and the names that function actually uses
    ("Workforce Profile", not "Dataset Overview");
  - which findings belong in which section, by the category the domain
    engines already tag them with;
  - the headline metrics a reader of that domain looks for first;
  - the reference frameworks the figures should be read against.

Structure only. Nothing here computes or invents a number — the domain
engines do that, and a section with nothing to say is dropped rather than
padded.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List

# This module is pure data and has no failure path of its own, but every
# module in app/ carries a logger — a blanket rule is easier to enforce,
# and to reason about, than a list of exemptions.
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Section:
    """One section of a report."""
    key: str
    title: str
    # Why this section exists, in the language of the domain. Printed
    # under the heading so a reader knows what they are looking at.
    purpose: str
    # Insight categories (as tagged by the domain engines) that belong
    # here. Empty means the section is built from something other than
    # insights (charts, tables, methodology).
    categories: tuple = ()


@dataclass(frozen=True)
class Blueprint:
    domain: str
    label: str                      # what this kind of report is called
    headline_metrics: tuple         # what the reader looks for first
    sections: tuple
    references: tuple = ()
    # Named because a reader asks "against what?" — and the honest answer
    # for most of these is a convention, not a licensed dataset.
    reference_note: str = ""

    def section(self, key: str):
        for s in self.sections:
            if s.key == key:
                return s
        return None

    def categories_for(self, key: str) -> tuple:
        s = self.section(key)
        return s.categories if s else ()


_COMMON_OPENING = (
    Section("basis", "Basis of Preparation",
            "What this report covers, what it was computed from, and the "
            "limits of what it can support."),
    Section("summary", "Executive Summary",
            "The position, the material findings, and what they call for."),
)

_COMMON_CLOSING = (
    Section("recommendations", "Recommendations",
            "What to do, in the order the evidence supports."),
    Section("method", "Basis of Preparation — Method",
            "The tests applied, why each was chosen, and what they do and "
            "do not establish."),
)


# Sections any report can need: customers, groups and trends are looked at in
# every kind of file. A card without a section of its own was printed under
# the first heading there was: the loss-making orders as "Bookings & Revenue:
# what was sold", a channel's cost per conversion as "Relationships &
# Drivers: what moves with what".
_CUSTOMERS = Section("customers", "Customer Base & Retention",
                     "Who buys, who comes back, and where the revenue "
                     "concentrates.",
                     ("ecommerce_retention", "ecommerce_rfm",
                      "ecommerce_concentration", "repeat_purchase", "customer_churn"))
_GROUPS = Section("groups", "Differences Between Groups",
                  "What differs between groups of records by more than chance.",
                  ("segmentation", "mix"))
_PLAN = Section("plan", "Plan & Result",
                "What was planned, what came of it, and who is furthest from it.",
                ("target",))
_CHANGE = Section("change", "Change over Time",
                  "How the measures moved over the period covered.",
                  ("trend",))
_CASH = Section("cash", "Cash Flow",
                "What came in, what went out, and what was left over.",
                ("cash flow",))
_DATA = Section("data", "Data Observations",
                "What to know about the data before relying on a figure.",
                ("data_quality", "quality"))
# Any file can hold a statement, a plan or customers, whatever it is about.
_SHARED = (_CASH, _PLAN, _CUSTOMERS, _GROUPS, _CHANGE, _DATA)


FINANCE = Blueprint(
    domain="finance",
    label="Financial Performance Review",
    headline_metrics=("gross margin", "cost structure", "break-even",
                      "budget variance"),
    sections=_COMMON_OPENING + (
        Section("position", "Financial Position",
                "Revenue, cost and margin for the period covered.",
                ("finance_margin", "finance_trend", "trend")),
        Section("structure", "Cost Structure & Operating Leverage",
                "How much of the cost base moves with trading, and what "
                "that implies for break-even.",
                ("finance_structure", "finance_margin_stability")),
        Section("variance", "Budget Variance",
                "Actual against plan, and where the difference sits.",
                ("finance_budget",)),
        Section("segments", "Segment Profitability",
                "Which parts of the business earn and which consume.",
                ("finance_segment_loss", "finance_concentration")),
        _GROUPS, _CUSTOMERS,
        Section("controls", "Data Integrity Observations",
                "Patterns in the ledger worth a second look before the "
                "figures are relied on.",
                ("finance_integrity", "data_quality", "quality")),
        Section("charts", "Supporting Analysis",
                "The figures above, plotted."),
    ) + _COMMON_CLOSING,
    references=(
        "IFRS / GAAP presentation conventions for revenue, cost of sales "
        "and operating expense classification.",
        "CFA Institute financial-ratio conventions — gross margin, "
        "operating expense ratio and their standard interpretation bands.",
        "Nigrini's mean absolute deviation thresholds for first-digit "
        "conformity, as used in forensic and internal-audit practice.",
    ),
    reference_note=(
        "Sector margin ranges vary too widely for an external figure to be "
        "meaningful on its own. The organisation's own prior periods are "
        "the more reliable comparison and are used wherever the data "
        "supports it."),
)


HR = Blueprint(
    domain="hr",
    label="Workforce Analytics Review",
    headline_metrics=("headcount", "attrition rate", "tenure",
                      "compensation spread"),
    sections=_COMMON_OPENING + (
        Section("profile", "Workforce Profile",
                "Headcount, structure and tenure across the population.",
                ("workforce", "demographics")),
        Section("attrition", "Attrition & Retention",
                "Who is leaving, from where, and what the data can and "
                "cannot say about why.",
                ("attrition", "retention", "hr_attrition", "department")),
        Section("engagement", "Engagement & Satisfaction",
                "What the survey and behavioural measures show.",
                ("satisfaction", "engagement", "hr_engagement", "workload")),
        Section("reward", "Compensation & Equity",
                "Pay distribution and differences between groups.",
                ("compensation", "pay", "hr_pay")),
        Section("risk", "Talent Risk",
                "Where the workforce data points to exposure.",
                ("hr_risk", "risk")),
        _PLAN, _GROUPS, _CHANGE, _DATA,
        Section("charts", "Supporting Analysis",
                "The figures above, plotted."),
    ) + _COMMON_CLOSING,
    # The bodies whose figures an HR report quotes (SHRM's 2022 turnover
    # averages, Gallup's replacement cost) are listed by the report only when
    # it quotes them, under the publication the figure is from. Three were
    # listed here on every HR report, two under the wrong publication and
    # one (Mercer) that no report quoted.
    references=(),
    reference_note=(
        "Attrition norms differ sharply by sector — retail and hospitality "
        "commonly run several times the rate of professional services — so "
        "an external range is context, never a target."),
)


SALES = Blueprint(
    domain="sales",
    label="Sales Performance Review",
    headline_metrics=("bookings", "win rate", "cycle length",
                      "quota attainment"),
    sections=_COMMON_OPENING + (
        Section("bookings", "Bookings & Revenue",
                "What was sold, and how it is distributed.",
                ("revenue", "sales_revenue", "trend")),
        Section("profitability", "Profitability",
                "What the sales earn, and which of them lose money.",
                ("profitability", "pricing")),
        Section("plan", "Targets & Pipeline",
                "What was planned, what is closed and what is still open.",
                ("target", "pipeline_attainment", "pipeline_risk")),
        Section("conversion", "Reps & Win Rates",
                "How people and segments compare, and whether the gaps are "
                "larger than chance.",
                ("sales_rep_performance", "rep_performance", "conversion")),
        Section("velocity", "Pipeline Velocity",
                "How long deals take, and what separates the ones that "
                "close from the ones that do not.",
                ("sales_cycle", "sales_cycle_outcome")),
        Section("coverage", "Territory & Segment Performance",
                "Where performance concentrates.",
                ("regional", "segment", "product", "segmentation", "mix")),
        _CUSTOMERS, _DATA,
        Section("charts", "Supporting Analysis",
                "The figures above, plotted."),
    ) + _COMMON_CLOSING,
    references=(
        "Quota-attainment and pipeline-coverage conventions as used in "
        "standard sales-operations practice.",
        "Win-rate and cycle-length ranges are highly sector-specific.",
    ),
    reference_note=(
        "The internal comparison — a rep or segment against the rest of "
        "this data — is more reliable than any published win-rate range, "
        "and is what the findings here rest on."),
)


ECOMMERCE = Blueprint(
    domain="ecommerce",
    label="Commercial & Customer Review",
    headline_metrics=("revenue", "average order value", "repeat rate",
                      "retention"),
    sections=_COMMON_OPENING + (
        Section("demand", "Demand & Revenue",
                "What sold, at what value, and how that moved.",
                ("revenue", "pricing", "aov", "trend")),
        _CUSTOMERS,
        Section("catalogue", "Product & Category Performance",
                "Which categories carry the business and which drag.",
                ("category", "category_performance", "product")),
        Section("experience", "Rating & Experience Signals",
                "What the review and rating data indicates.",
                ("rating", "review", "satisfaction")),
        _PLAN, _GROUPS, _DATA,
        Section("charts", "Supporting Analysis",
                "The figures above, plotted."),
    ) + _COMMON_CLOSING,
    # Baymard is listed by the report only when it shows Baymard's range.
    references=(
        "RFM segmentation and cohort retention as standard commercial "
        "analytics practice; the quintile cut-offs used here are computed "
        "within this dataset, not taken from an external norm.",
    ),
    reference_note=(
        "Conversion, return and rating norms differ sharply by vertical "
        "and price point, so external figures are indicative only."),
)


MARKETING = Blueprint(
    domain="marketing",
    label="Marketing Performance Review",
    headline_metrics=("spend", "cost per conversion", "return on ad spend"),
    sections=_COMMON_OPENING + (
        Section("cost", "Cost & Conversion",
                "What a conversion costs, and where it costs the most.",
                ("marketing_cpa",)),
        Section("return", "Return on Spend",
                "What each unit of spend brought in.",
                ("marketing_roas", "revenue")),
        _PLAN, _CHANGE, _GROUPS, _CUSTOMERS, _DATA,
        Section("charts", "Supporting Analysis",
                "The figures above, plotted."),
    ) + _COMMON_CLOSING,
    references=(
        "Click-through rate, cost per conversion and return on ad spend are "
        "computed from totals, never averaged over rows.",
    ),
    reference_note=(
        "Costs and returns differ sharply by sector, season and the way "
        "conversions are attributed, so the channels of this data are the "
        "comparison to rely on."),
)


GENERAL = Blueprint(
    domain="general",
    label="Data Analysis Report",
    headline_metrics=(),
    sections=_COMMON_OPENING + (
        Section("overview", "Dataset Overview",
                "What the data describes and how it is distributed."),
        Section("findings", "Findings",
                "What the analysis established, strongest first."),
        _CASH, _PLAN, _CUSTOMERS, _GROUPS, _CHANGE,
        Section("relationships", "Relationships & Drivers",
                "What moves with what, and how strongly.",
                ("correlation", "driver")),
        _DATA,
        Section("charts", "Supporting Analysis",
                "The figures above, plotted."),
    ) + _COMMON_CLOSING,
    references=(
        "All comparisons in this report are internal: each metric is "
        "measured against its own distribution within the supplied data.",
    ),
    reference_note=(
        "No external benchmark set applies to this dataset, so none is "
        "cited. An internal comparison is the stronger evidence in any "
        "case, because it holds the business constant."),
)


BLUEPRINTS: Dict[str, Blueprint] = {
    "finance": FINANCE,
    "hr": HR,
    "sales": SALES,
    "ecommerce": ECOMMERCE,
    "marketing": MARKETING,
    "general": GENERAL,
}


def blueprint_for(domain: str) -> Blueprint:
    """The blueprint for a domain, falling back to the general one."""
    return BLUEPRINTS.get(str(domain or "").strip().lower(), GENERAL)


def sections_of(blueprint: Blueprint) -> List[Section]:
    """Its own sections, and the shared ones for what none of them covers."""
    own = {c for s in blueprint.sections for c in s.categories}
    return [*blueprint.sections, *(s for s in _SHARED if not own & set(s.categories))]


_WORST_FIRST = {"critical": 0, "high": 1, "warning": 2, "medium": 2, "info": 3, "low": 3,
                "positive": 4}


def group_insights(blueprint: Blueprint, insights: List) -> List:
    """Assign each insight to its section, keeping the blueprint's order,
    the most serious first within each. Sections that only inform come after
    those with something to act on: a report whose sales lose money opened its
    findings on the median size of an order.

    Returns [(Section, [insight, ...])] for sections that have something
    to show. Anything whose category matches no section is appended to
    the first section that carries findings, rather than dropped — a
    finding the report does not print is worse than one under a slightly
    wrong heading.
    """
    by_category: Dict[str, List] = {}
    for ins in insights:
        by_category.setdefault(str(getattr(ins, "category", "")).lower(),
                               []).append(ins)

    used: set = set()
    grouped: List = []
    for section in sections_of(blueprint):
        if not section.categories:
            continue
        items: List = []
        for cat in section.categories:
            for ins in by_category.get(cat, []):
                if id(ins) not in used:
                    used.add(id(ins))
                    items.append(ins)
        if items:
            grouped.append((section, items))

    leftovers = [i for i in insights if id(i) not in used]
    if leftovers:
        if grouped:
            grouped[0][1].extend(leftovers)
        else:
            fallback = next((s for s in blueprint.sections
                             if s.categories), None)
            if fallback is None:
                fallback = Section("findings", "Findings",
                                   "What the analysis established.")
            grouped.append((fallback, leftovers))

    def rank(ins) -> int:
        return _WORST_FIRST.get(str(getattr(ins, "severity", "")).lower(), 3)

    for _section, items in grouped:
        items.sort(key=rank)
    grouped.sort(key=lambda g: rank(g[1][0]) >= _WORST_FIRST["info"])
    return grouped
