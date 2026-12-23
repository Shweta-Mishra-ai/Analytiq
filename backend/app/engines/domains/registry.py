"""
engines/domains/registry.py — the single source of truth for domains.

WHY THIS EXISTS
---------------
Domain knowledge used to live in seven independent places that had to be
edited in lockstep: detection keywords and an if/elif dispatch in
story_engine, report_blueprints, industry_benchmarks, the PDF theme map,
the narrator's prompt and label maps, and insights_builder's fallbacks.
They drifted apart, and the drift was invisible:

  * `marketing` was detectable (and scored 0.91 on marketing data) but had
    no insight engine, so a marketing dataset was labelled "marketing" in
    the report and then analysed by the general engine.
  * benchmarks existed for saas, operations and healthcare that nothing
    could ever reach, because detection had never heard of them.

Registering a domain here, with a spec that must be complete, makes that
class of bug structurally impossible — `tests/test_domain_registry.py`
fails if any registered domain is missing any facet.

ADDING A DOMAIN
---------------
See docs/ADDING_A_DOMAIN.md. Short version: write
`app/engines/domains/<name>.py` exporting an insight function (plus its
own BLUEPRINT and BENCHMARKS if it needs them), then add one DomainSpec
below. No frontend change is needed — the UI renders whatever domain
string the API returns.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Tuple

import pandas as pd

from app.engines.kpi_engine import KpiSpec as K

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
#  SPEC
# ══════════════════════════════════════════════════════════

@dataclass(frozen=True)
class DomainSpec:
    """Everything the app needs to know to treat a dataset as this domain."""

    key: str
    # Prose label, used in report sentences. Acronym domains keep their
    # capitalisation ("HR", "SaaS") — "Published hr ranges" reads as
    # machine output.
    label: str
    # Distinctive column vocabulary. A hit here is strong evidence: these
    # words should not appear in another domain's data by coincidence.
    signature: Tuple[str, ...]
    # Supporting vocabulary. Common across domains, so worth little alone.
    keywords: Tuple[str, ...]
    # (df, stats, corrs) -> raw insight dict. HR additionally takes the
    # attrition result, so the caller passes it positionally when
    # runs_attrition is set.
    insight_fn: Callable
    # Key into pdf_builder.THEMES.
    pdf_theme: str = "Corporate Light"

    # The band printed across the report cover. It used to come from the
    # theme, and themes are shared between domains, so an education
    # report was headed WORKFORCE ANALYTICS and a logistics one REVENUE
    # ANALYTICS. A client reads that line before anything else; it has
    # to name their discipline, not the discipline of whichever domain
    # happens to share the colour scheme.
    cover_label: str = ""
    # Optional dedicated exit/churn pipeline, run before insights and
    # passed into insight_fn as a 4th argument. Only HR has one today; it
    # used to run for anything detected as HR, which is how SaaS
    # subscription data ended up with an "employee attrition rate".
    attrition_fn: Optional[Callable] = None
    # Column-name fragments this domain would rather chart, most important
    # first. Chart selection consults these before falling back to
    # whichever numeric column varies most. Kept here rather than in
    # chart_engine so adding a domain stays a one-file change — the
    # dataforge original carried its own hardcoded per-domain table, which
    # is exactly the drift this registry exists to stop.
    chart_metrics: Tuple[str, ...] = ()
    # The headline numbers a reader of this kind of data looks for first.
    # Held here so a new domain brings its KPIs in the same file as its
    # insight engine, rather than in a table somewhere else that nobody
    # remembers to update.
    kpis: Tuple = ()
    # The binary outcome this domain exists to reduce (or increase), and
    # the word a reader calls it. Naming it here is what lets the shared
    # "who does this happen to" pass run for every domain from the one
    # dispatch point — see run_insights. Left empty, that pass is skipped
    # rather than guessed at: a domain with no outcome column is a real
    # case, not a misconfiguration.
    outcome_keywords: Tuple[str, ...] = ()
    outcome_noun: str = ""
    # True when MORE of the outcome is the good result (a win rate, a
    # conversion), False when less of it is (attrition, churn, returns).
    # It decides which end of every gap the report calls the problem.
    outcome_good: bool = False
    # Optional deep page for the PDF — a section only this domain can
    # write (finance's P&L and margin analysis, for instance). Signature:
    # (story, s, T, df, config, CW, profile=None). None means the report
    # simply has no such section for this domain.
    deep_page: Optional[Callable] = None
    # Optional per-domain overrides. When None the shared lookups in
    # report_blueprints / industry_benchmarks are used.
    blueprint: Optional[object] = None
    benchmarks: Optional[dict] = None

    @property
    def runs_attrition(self) -> bool:
        return self.attrition_fn is not None

    def run_attrition(self, df):
        """The domain's exit/churn analysis, or None if it has none."""
        return self.attrition_fn(df) if self.attrition_fn is not None else None

    def __post_init__(self):
        if not self.key or not self.key.strip():
            raise ValueError("DomainSpec.key must be a non-empty string")
        if not callable(self.insight_fn):
            raise TypeError(f"{self.key}: insight_fn must be callable")


# ══════════════════════════════════════════════════════════
#  COLUMN VOCABULARY
# ══════════════════════════════════════════════════════════

_CAMEL_1 = re.compile(r'(?<=[a-z0-9])(?=[A-Z])')
_CAMEL_2 = re.compile(r'(?<=[A-Z])(?=[A-Z][a-z])')


def _normalise(col: str) -> str:
    """'MonthlyCharges' -> 'monthly charges'; 'ship-service-level' -> the
    same words separated. Detection reads column *words*, so camelCase
    headers have to be split or 'MonthlyIncome' matches nothing."""
    text = _CAMEL_2.sub(' ', _CAMEL_1.sub(' ', str(col)))
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


def column_vocabulary(df: pd.DataFrame) -> Tuple[frozenset, frozenset]:
    """(tokens, squashed column names) for keyword matching."""
    tokens, squashed = set(), set()
    for col in df.columns:
        norm = _normalise(col)
        if not norm:
            continue
        squashed.add(norm.replace(' ', ''))
        tokens.update(t for t in norm.split() if t)
    return frozenset(tokens), frozenset(squashed)


def _matches(keyword: str, tokens: frozenset, squashed: frozenset) -> bool:
    """A keyword matches on a whole word, or as a substring of a column
    name when it is long enough to be unambiguous.

    The length floor is what stops the old behaviour where short keywords
    matched inside unrelated words — the previous detector joined every
    column into one string and used `kw in text`, so 'id' matched
    'ProvIDer' and 'age' matched 'average'.
    """
    kw = keyword.lower().strip()
    if not kw:
        return False
    if kw in tokens:
        return True
    return len(kw) >= 5 and any(kw in s for s in squashed)


# ══════════════════════════════════════════════════════════
#  DETECTION
# ══════════════════════════════════════════════════════════

_SIGNATURE_WEIGHT = 3.0
_KEYWORD_WEIGHT = 1.0

# A domain must clear this much weighted evidence to be claimed at all.
# Roughly two signature hits, or one signature plus two supporting hits.
MIN_SIGNAL = 6.0
# ...and beat the runner-up by this factor. Two domains that score alike
# means the vocabulary is genuinely ambiguous, and a coin-flip between
# them is worse than saying "general".
MIN_MARGIN = 1.35
# Confidence saturates rather than dividing by keyword-list length. The
# old score was hits/len(keywords), which rewarded whichever domain had
# the *fewest* keywords and let 0.07 count as a match.
_CONFIDENCE_SCALE = 12.0


def score_domains(df: pd.DataFrame) -> Dict[str, float]:
    """Weighted evidence for every registered domain. Exposed so the
    detection tests can show *why* a dataset routed where it did."""
    tokens, squashed = column_vocabulary(df)
    scores: Dict[str, float] = {}
    for key, spec in REGISTRY.items():
        if key == "general":          # the fallback never competes
            continue
        score = 0.0
        for kw in spec.signature:
            if _matches(kw, tokens, squashed):
                score += _SIGNATURE_WEIGHT
        for kw in spec.keywords:
            if _matches(kw, tokens, squashed):
                score += _KEYWORD_WEIGHT
        scores[key] = round(score, 2)
    return scores


def detect_domain(df: pd.DataFrame) -> Tuple[str, float]:
    """(domain_key, confidence 0..1).

    Returns ("general", 0.0) when the evidence is weak or ambiguous.
    That matters: a wrong domain is worse than no domain, because it
    routes the dataset to an engine that speaks the wrong language and
    prints confident numbers about the wrong thing.
    """
    if df is None or df.empty or not len(df.columns):
        return ("general", 0.0)

    scores = score_domains(df)
    if not scores:
        return ("general", 0.0)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best, best_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0

    if best_score < MIN_SIGNAL:
        return ("general", 0.0)
    if runner_up > 0 and best_score < runner_up * MIN_MARGIN:
        logger.info(
            "domain detection ambiguous: %s=%.1f vs %s=%.1f — using general",
            best, best_score, ranked[1][0], runner_up)
        return ("general", 0.0)

    confidence = best_score / (best_score + _CONFIDENCE_SCALE)
    return (best, round(confidence, 2))


# ══════════════════════════════════════════════════════════
#  ACCESSORS
# ══════════════════════════════════════════════════════════

def spec_for(domain: str) -> DomainSpec:
    """The spec for a domain, falling back to general."""
    return REGISTRY.get(str(domain or "").strip().lower(), REGISTRY["general"])


def label_for(domain: str) -> str:
    return spec_for(domain).label


def theme_for(domain: str) -> str:
    return spec_for(domain).pdf_theme


def run_insights(domain: str, df, stats, corrs, attrition=None) -> dict:
    """Dispatch to the domain's insight engine, then add the analysis
    every one of them was missing.

    Replaces the if/elif chain in story_engine, which was the reason a
    domain could be detectable without being analysable: the chain's
    `else` swallowed any unlisted domain into the general engine.

    The outcome pass runs here rather than inside each engine on purpose.
    Every domain has a binary outcome — returned, churned, attrition,
    readmission, won — and none of them computed the rate of that outcome
    across anything: they reached for a mean-of-a-numeric comparison, so
    a dataset where apparel is returned four times as often reported
    "Apparel and Electronics differ on Discount". Running it at the one
    dispatch point means a new domain declares its outcome in its spec
    and gets the analysis, instead of eight engines drifting apart on it.
    """
    spec = spec_for(domain)
    if spec.runs_attrition:
        result = spec.insight_fn(df, stats, corrs, attrition)
    else:
        result = spec.insight_fn(df, stats, corrs)
    return _add_outcome_analysis(result, spec, df)


def _add_outcome_analysis(result: dict, spec: "DomainSpec", df) -> dict:
    """Merge 'who does this happen to' into whatever the engine found."""
    if not spec.outcome_keywords or df is None or not len(df):
        return result
    try:
        from app.engines.domains._common import find_col, rate_insights

        col = find_col(df, spec.outcome_keywords)
        if col is None:
            return result
        extra = rate_insights(df, col, spec.outcome_noun or "the outcome",
                              category="{}_concentration".format(spec.key),
                              good=spec.outcome_good)
        extra = _drop_repeats(extra, result)
        if not extra.get("insights"):
            return result
        merged = dict(result)
        for field in ("insights", "findings", "risks", "opportunities",
                      "actions"):
            merged[field] = list(extra.get(field, [])) + \
                list(result.get(field, []) or [])
        return merged
    except Exception:
        # An engine that produced a real answer must not lose it because
        # the extra pass failed.
        logger.debug("outcome analysis failed for %s", spec.key, exc_info=True)
        return result


def _drop_repeats(extra: dict, existing: dict) -> dict:
    """Remove anything the domain engine already said.

    The shared pass and a domain engine can find the same thing, because
    a good engine looks where the outcome concentrates too. On HR data
    the report came back listing

        1. 'Support' Department: 28% Attrition vs 12% Best
        3. Highest attrition: Department 'Support' at 27.6% against 11.9%

    which is one fact printed twice, and printed with two different
    roundings of the same number. A reader does not conclude that two
    methods agree; they conclude nobody read the report before sending
    it.

    An insight is a repeat when an existing one already names the same
    driver column and the same group. That is deliberately narrow — a
    second finding about a *different* group in the same column is new
    information and survives.
    """
    kept, dropped = [], 0
    seen = " ".join(
        (getattr(i, "title", "") or "") + " " + (getattr(i, "problem", "") or "")
        for i in (existing.get("insights") or [])
    ).lower()

    for insight in extra.get("insights") or []:
        title = (getattr(insight, "title", "") or "")
        # "Highest attrition: Department 'Support' at ..." — the driver
        # and the group are the two identifying parts.
        match = re.search(r":\s*(.+?)\s+at\s", title)
        subject = match.group(1) if match else title
        parts = [p.strip().strip("'\"") for p in subject.split("'") if p.strip()]
        if parts and all(p.lower() in seen for p in parts):
            dropped += 1
            continue
        kept.append(insight)

    trimmed = dict(extra)
    trimmed["insights"] = kept
    if not kept:
        # The supporting prose belonged to the insights that went.
        for field in ("findings", "risks", "opportunities", "actions"):
            trimmed[field] = []
        if dropped:
            logger.info("dropped %d outcome insight(s) the engine already "
                        "made", dropped)
        return trimmed

    # The prose lists need the same treatment, and used to be waved
    # through whenever a single insight survived. On a sales file the
    # Executive Summary then carried
    #
    #   ! Win rate in sales_rep 'Rep 01' is 9.5% against 25.3% overall...
    #   ! Won in sales_rep 'Rep 01' is 9.5% against 25.3% overall...
    #
    # which is one finding, twice, under the engine's name for the
    # column and then the shared pass's. Two risks where there is one
    # is not a formatting problem: it changes what the reader counts.
    for field in ("findings", "risks", "opportunities", "actions"):
        lines = list(extra.get(field) or [])
        if not lines:
            continue
        already = [_fingerprint(x) for x in (existing.get(field) or [])]
        survivors = []
        for line in lines:
            mark = _fingerprint(line)
            if mark and mark in already:
                dropped += 1
                continue
            survivors.append(line)
            already.append(mark)
        trimmed[field] = survivors

    if dropped:
        logger.info("dropped %d outcome line(s) the engine already made",
                    dropped)
    return trimmed


def _fingerprint(line) -> tuple:
    """What makes two sentences the same finding: the group and the rate.

    Deliberately not the whole string. The two duplicates differ in
    every word before the group name, so comparing text finds nothing;
    what they share is that they are about `Rep 01` at `9.5%` against
    `25.3%`, and that is the finding.
    """
    text = str(line or "")
    groups = tuple(sorted(m.strip().lower()
                          for m in re.findall(r"'([^']+)'", text)))
    numbers = tuple(re.findall(r"\d+\.\d+%|\d+%", text)[:3])
    if not groups and not numbers:
        return ()
    return (groups, numbers)


# ══════════════════════════════════════════════════════════
#  REGISTRY
# ══════════════════════════════════════════════════════════
# Imported here, at the bottom, so the domain modules can import helpers
# from this module without a cycle.

from app.engines.domains.hr        import _insights_hr, _run_attrition   # noqa: E402
from app.engines.domains.ecommerce import _insights_ecommerce            # noqa: E402
from app.engines.domains.sales     import _insights_sales                # noqa: E402
from app.engines.domains.finance   import _insights_finance              # noqa: E402
from app.engines.domains.general   import _insights_general              # noqa: E402
from app.engines.domains.marketing import _insights_marketing            # noqa: E402
from app.engines.domains.saas      import _insights_saas                 # noqa: E402
from app.engines.domains.operations import _insights_operations          # noqa: E402
from app.engines.domains.healthcare import _insights_healthcare          # noqa: E402
from app.engines.domains.education  import _insights_education           # noqa: E402
from app.engines.domains.logistics  import _insights_logistics           # noqa: E402
from app.engines.domains.realestate import _insights_realestate          # noqa: E402
from app.engines.domains.insurance  import _insights_insurance           # noqa: E402
from app.engines.domains.energy     import _insights_energy              # noqa: E402


REGISTRY: Dict[str, DomainSpec] = {}


def register(spec: DomainSpec) -> DomainSpec:
    if spec.key in REGISTRY:
        raise ValueError(f"domain '{spec.key}' is already registered")
    REGISTRY[spec.key] = spec
    return spec


register(DomainSpec(
    key="hr",
    cover_label="WORKFORCE ANALYTICS",
    label="HR",
    signature=("attrition", "employee", "headcount", "jobrole", "joblevel",
               "jobsatisfaction", "overtime", "worklifebalance", "promotion",
               "workforce", "businesstravel", "educationfield"),
    keywords=("salary", "department", "satisfaction", "tenure", "performance",
              "hire", "job", "manager", "bonus", "income", "gender", "age",
              "training", "years"),
    insight_fn=_insights_hr,
    outcome_keywords=("attrition", "left", "exited", "terminated", "resigned", "quit"),
    outcome_noun="attrition",
    pdf_theme="HR Blue",
    attrition_fn=_run_attrition,
    chart_metrics=("attrition", "monthlyincome", "salary", "satisfaction",
                   "performance", "tenure", "years"),
    kpis=(
        K("headcount", "Headcount", "count"),
        K("attrition", "Attrition Rate", "rate",
          ("attrition", "left", "exited", "terminated", "churn"),
          unit="%", benchmark="attrition_rate", higher_is_better=False),
        K("median_pay", "Median Salary", "median",
          ("monthlyincome", "salary", "compensation", "pay", "ctc"),
          exclude=("hourlyrate", "dailyrate")),
        K("tenure", "Average Tenure", "mean",
          ("yearsatcompany", "tenure", "yearsofservice", "lengthofservice")),
        K("satisfaction", "Average Satisfaction", "mean",
          ("jobsatisfaction", "satisfaction", "engagement")),
        K("overtime", "Working Overtime", "rate", ("overtime",), unit="%",
          higher_is_better=False),
    ),
))

register(DomainSpec(
    key="ecommerce",
    cover_label="COMMERCE ANALYTICS",
    label="e-commerce",
    # The first eleven of these are Amazon seller-report words, which is
    # how this domain was originally written and why it never fired on
    # anything else: an ordinary order-level export (order id, order
    # value, order date, basket, checkout) scored 5.0 against a MIN_SIGNAL
    # of 6.0 and fell through to the general engine, so the e-commerce
    # engine never ran on e-commerce data. The second group is the
    # backbone vocabulary every order table has, whatever platform
    # produced it.
    signature=("sku", "asin", "marketplace", "fulfilment", "fulfillment",
               "cart", "productname", "discountpercentage", "ratingcount",
               "shipservicelevel", "courier", "listingprice",
               "ordervalue", "orderid", "orderdate", "basket", "checkout",
               "unitprice", "productid", "aov", "gmv", "returnrate",
               "addtocart", "storefront"),
    keywords=("price", "discount", "rating", "product", "category", "order",
              "review", "seller", "inventory", "stock", "shipping", "qty",
              "quantity", "amount"),
    insight_fn=_insights_ecommerce,
    outcome_keywords=("returned", "return", "refunded", "refund", "cancelled"),
    outcome_noun="returns",
    pdf_theme="Ecommerce Orange",
    chart_metrics=("revenue", "amount", "price", "rating", "discount",
                   "quantity", "qty"),
    kpis=(
        K("revenue", "Total Revenue", "sum",
          ("revenue", "amount", "sales", "discountedprice")),
        K("orders", "Orders", "count"),
        K("aov", "Average Order Value", "mean",
          ("amount", "revenue", "discountedprice", "ordervalue")),
        K("rating", "Average Rating", "mean", ("rating",),
          exclude=("ratingcount",)),
        K("discount", "Average Discount", "mean",
          ("discountpercentage", "discount"), unit="%",
          higher_is_better=False),
        K("skus", "Distinct Products", "nunique",
          ("sku", "productname", "product", "asin")),
    ),
))

register(DomainSpec(
    key="sales",
    cover_label="REVENUE ANALYTICS",
    label="sales",
    signature=("quota", "pipeline", "opportunity", "territory", "salesrep",
               "dealsize", "winrate", "closedate", "leadsource", "forecast",
               "stage", "accountexecutive"),
    keywords=("revenue", "sales", "target", "deal", "customer", "region",
              "conversion", "lead", "closed", "margin", "profit", "rep"),
    insight_fn=_insights_sales,
    outcome_keywords=("won", "win", "closedwon", "converted", "success"),
    outcome_noun="win rate",
    outcome_good=True,
    pdf_theme="Sales Green",
    chart_metrics=("revenue", "sales", "amount", "profit", "margin",
                   "dealsize", "quota"),
    kpis=(
        K("revenue", "Total Revenue", "sum", ("revenue", "sales", "amount")),
        K("win_rate", "Win Rate", "rate", ("won", "closed", "converted"),
          unit="%", benchmark="win_rate", higher_is_better=True),
        K("deal_size", "Average Deal Size", "mean",
          ("dealsize", "amount", "value", "revenue")),
        K("quota_attainment", "Quota Attainment", "ratio",
          ("revenue", "sales", "actual"), denominator=("quota", "target"),
          unit="%", higher_is_better=True),
        K("pipeline", "Pipeline Value", "sum", ("pipeline", "forecast")),
        K("reps", "Active Reps", "nunique", ("salesrep", "rep", "owner")),
    ),
))

register(DomainSpec(
    key="finance",
    cover_label="FINANCIAL ANALYTICS",
    label="finance",
    # The signature used to hold accounting-textbook terms only —
    # ebitda, ledger, capex, depreciation — none of which appear in a
    # finance export anybody actually opens. A management-accounts file
    # of account / cost_center / budget / actual / variance scored 5.0
    # against a threshold of 6.0, so the finance engine never ran on
    # finance data and the file fell to the general engine. What belongs
    # here is the vocabulary of the systems finance teams export FROM.
    signature=("ebitda", "grossmargin", "grossprofit", "netincome",
               "netprofit", "operatingincome", "cashflow", "liability",
               "receivable", "payable", "accountspayable",
               "accountsreceivable", "ledger", "generalledger", "glaccount",
               "chartofaccounts", "journal", "journalentry", "invoice",
               "depreciation", "amortisation", "amortization", "accrual",
               "budgetvariance", "operatingexpense", "capex", "opex",
               "costcenter", "costcentre", "profitandloss", "workingcapital",
               "fiscalperiod", "fiscalyear", "writeoff", "actualvsbudget"),
    keywords=("profit", "loss", "expense", "income", "budget", "cost",
              "margin", "asset", "tax", "revenue", "balance", "account",
              "actual", "variance", "debit", "credit", "forecast", "ytd"),
    insight_fn=_insights_finance,
    outcome_keywords=("default", "defaulted", "delinquent", "writeoff", "overdue"),
    outcome_noun="default",
    pdf_theme="Corporate Light",
    chart_metrics=("revenue", "profit", "margin", "ebitda", "expense",
                   "cost", "income"),
    kpis=(
        K("revenue", "Total Revenue", "sum",
          ("revenue", "turnover", "income", "sales"),
          exclude=("costofrevenue",)),
        K("gross_margin", "Gross Margin", "ratio",
          ("grossprofit", "grossmargin"), denominator=("revenue", "turnover"),
          unit="%", benchmark="gross_margin", higher_is_better=True),
        K("opex_ratio", "Opex as % of Revenue", "ratio",
          ("operatingexpense", "opex", "overhead"),
          denominator=("revenue", "turnover"), unit="%",
          higher_is_better=False),
        K("ebitda", "EBITDA", "sum", ("ebitda",)),
        K("cost", "Total Cost", "sum", ("cost", "cogs", "expense"),
          exclude=("costper",)),
        K("budget_var", "Average Budget Variance", "mean",
          ("budgetvariance", "variance"), unit="%"),
    ),
))


register(DomainSpec(
    key="marketing",
    cover_label="MARKETING ANALYTICS",
    label="marketing",
    signature=("impressions", "clicks", "ctr", "cpa", "cpc", "cpm", "roas",
               "campaign", "adspend", "clickthrough", "adgroup", "creative",
               "placement", "adset"),
    keywords=("spend", "channel", "conversions", "reach", "budget", "medium",
              "source", "audience", "engagement", "traffic", "roi"),
    insight_fn=_insights_marketing,
    outcome_keywords=("converted", "conversion", "clicked", "bounced", "unsubscribed"),
    outcome_noun="conversion",
    outcome_good=True,
    pdf_theme="Ecommerce Orange",
    chart_metrics=("roas", "revenue", "spend", "conversions", "cpa",
                   "clicks", "impressions", "ctr"),
    kpis=(
        K("spend", "Total Spend", "sum", ("spend", "cost", "budget"),
          exclude=("costper", "cpa", "cpc")),
        K("roas", "Return on Ad Spend", "ratio", ("revenue", "conversionvalue"),
          denominator=("spend", "cost"), higher_is_better=True),
        K("cpa", "Cost per Acquisition", "ratio", ("spend", "cost"),
          denominator=("conversions", "conversion", "leads"),
          higher_is_better=False),
        K("ctr", "Click-Through Rate", "ratio", ("clicks",),
          denominator=("impressions",), unit="%",
          benchmark="paid_search_ctr", higher_is_better=True),
        K("conversions", "Conversions", "sum",
          ("conversions", "conversion", "leads", "signups")),
        K("channels", "Active Channels", "nunique",
          ("channel", "campaign", "medium")),
    ),
))

register(DomainSpec(
    key="saas",
    cover_label="SUBSCRIPTION ANALYTICS",
    label="SaaS",
    signature=("mrr", "arr", "churn", "seats", "nps", "expansionrevenue",
               "netrevenueretention", "trialtopaid", "activeusers",
               "subscription", "renewal", "licenses"),
    keywords=("plan", "tier", "account", "revenue", "tenure", "upgrade",
              "downgrade", "contract", "trial", "usage", "customer"),
    insight_fn=_insights_saas,
    outcome_keywords=("churned", "churn", "cancelled", "canceled", "renewed"),
    outcome_noun="churn",
    pdf_theme="Corporate Light",
    chart_metrics=("mrr", "arr", "monthlycharges", "totalcharges", "churn",
                   "expansion", "seats", "activeusers", "nps"),
    kpis=(
        K("mrr", "Monthly Recurring Revenue", "sum",
          ("mrr", "monthlycharges", "monthlyrevenue")),
        K("churn", "Customer Churn", "rate",
          ("churn", "churned", "cancelled", "canceled"), unit="%",
          benchmark="logo_churn_monthly", higher_is_better=False),
        K("arpa", "Revenue per Account", "mean",
          ("mrr", "monthlycharges", "arr", "revenue")),
        K("expansion", "Expansion Revenue", "sum",
          ("expansionrevenue", "expansion", "upsell")),
        K("tenure", "Average Tenure", "mean",
          ("tenuremonths", "tenure", "subscriptionage")),
        K("accounts", "Accounts", "count"),
    ),
))

register(DomainSpec(
    key="operations",
    cover_label="OPERATIONS ANALYTICS",
    label="operations",
    signature=("cycletime", "defectrate", "throughput", "downtime", "oee",
               "scraprate", "inventoryturns", "leadtime", "firstpassyield",
               "ontimedelivery", "utilisation", "utilization", "stoppage",
               "workorder"),
    keywords=("plant", "shift", "line", "machine", "capacity", "output",
              "quality", "delivery", "inventory", "yield", "process",
              "warehouse"),
    insight_fn=_insights_operations,
    outcome_keywords=("defective", "defect", "failed", "scrapped", "reject", "late", "ontime"),
    outcome_noun="the failure",
    pdf_theme="Corporate Light",
    chart_metrics=("throughput", "cycletime", "defectrate", "utilisation",
                   "utilization", "downtime", "inventoryturns"),
    kpis=(
        K("throughput", "Total Throughput", "sum",
          ("throughput", "unitsproduced", "output", "volume")),
        K("defect_rate", "Defect Rate", "mean",
          ("defectrate", "scraprate", "rejectrate", "errorrate"), unit="%",
          benchmark="defect_rate", higher_is_better=False),
        K("otd", "On-Time Delivery", "rate",
          ("ontimedelivery", "ontime", "sla"), unit="%",
          benchmark="on_time_delivery", higher_is_better=True),
        K("cycle_time", "Average Cycle Time", "mean",
          ("cycletime", "leadtime", "processtime", "turnaround")),
        K("utilisation", "Capacity Utilisation", "mean",
          ("utilization", "utilisation", "oee"), unit="%",
          benchmark="capacity_utilisation"),
        K("downtime", "Total Downtime", "sum", ("downtime", "stoppage"),
          higher_is_better=False),
    ),
))

register(DomainSpec(
    key="healthcare",
    cover_label="CLINICAL ANALYTICS",
    label="healthcare",
    signature=("patient", "readmission", "lengthofstay", "bedoccupancy",
               "diagnosis", "mortality", "admission", "discharge", "ward",
               "triage", "icd", "clinical", "inpatient", "outpatient"),
    keywords=("department", "cost", "age", "satisfaction", "specialty",
              "treatment", "care", "hospital", "bed", "case", "clinic"),
    insight_fn=_insights_healthcare,
    outcome_keywords=("readmission", "readmitted", "mortality", "complication", "noshow"),
    outcome_noun="readmission",
    pdf_theme="HR Blue",
    chart_metrics=("costpercase", "lengthofstay", "readmission",
                   "bedoccupancy", "satisfaction"),
    kpis=(
        K("cases", "Cases", "count"),
        K("readmission", "Readmission Rate", "rate",
          ("readmission", "readmitted"), unit="%",
          benchmark="readmission_rate_30d", higher_is_better=False),
        K("los", "Average Length of Stay", "mean",
          ("lengthofstay", "los", "staydays"),
          benchmark="average_length_of_stay"),
        K("occupancy", "Bed Occupancy", "mean",
          ("bedoccupancy", "occupancy"), unit="%",
          benchmark="bed_occupancy",
          note="Above roughly 85% is associated with rising delays, so "
               "higher is not better."),
        K("cost_per_case", "Average Cost per Case", "mean",
          ("costpercase", "casecost", "treatmentcost")),
        K("departments", "Departments", "nunique",
          ("department", "specialty", "ward")),
    ),
))

def attach_deep_page(domain_key: str, page_fn: Callable) -> None:
    """Attach a PDF deep page to an already-registered domain.

    Kept separate from register() because the page lives in the pdf
    package, which imports this module — wiring it at registration time
    would be a cycle. app.engines.pdf.domain_sections calls this on import.
    """
    spec = REGISTRY.get(domain_key)
    if spec is None:
        raise KeyError(f"cannot attach a deep page to unregistered "
                       f"domain {domain_key!r}")
    REGISTRY[domain_key] = replace(spec, deep_page=page_fn)


# The fallback. Never competes in scoring; used whenever evidence is weak
# or two domains tie.

# ── Verticals added after the original eight. Each one is a real engine
# with its own questions, not a relabel: the registry's completeness test
# requires a signature, KPIs, chart priorities, benchmarks, a blueprint
# and its own prompts before a domain can be registered at all, which is
# what stops "detectable but analysed generically" from happening again.

register(DomainSpec(
    key="education",
    cover_label="EDUCATION ANALYTICS",
    label="education",
    signature=("student", "enrolment", "enrollment", "gradelevel", "gpa",
               "semester", "curriculum", "tuition", "syllabus", "cohort",
               "lecturer", "coursework", "examscore", "attendancerate"),
    keywords=("grade", "score", "attendance", "course", "module", "subject",
              "teacher", "school", "class", "exam", "pass", "term",
              "study", "campus"),
    insight_fn=_insights_education,
    outcome_keywords=("passed", "pass", "graduated", "completed", "achieved"),
    outcome_noun="pass rate",
    outcome_good=True,
    pdf_theme="HR Blue",
    chart_metrics=("grade", "score", "attendance", "pass", "gpa", "mark",
                   "studyhours"),
    kpis=(
        K("students", "Enrolments", "count"),
        K("pass_rate", "Pass Rate", "rate",
          ("passed", "pass", "graduated", "completed"), unit="%",
          benchmark="pass_rate", higher_is_better=True),
        K("grade", "Average Attainment", "mean",
          ("grade", "score", "mark", "gpa", "percentage"),
          exclude=("passscore",)),
        K("attendance", "Average Attendance", "mean",
          ("attendance", "present"), unit="%",
          benchmark="attendance_rate", higher_is_better=True),
        K("modules", "Modules", "nunique",
          ("module", "course", "subject", "class")),
    ),
))

register(DomainSpec(
    key="logistics",
    cover_label="SUPPLY CHAIN ANALYTICS",
    label="logistics",
    signature=("shipment", "consignment", "carrier", "freight", "waybill",
               "transittime", "lastmile", "linehaul", "dispatch", "tracking",
               "palletcount", "deliverydate", "loadid"),
    keywords=("delivery", "warehouse", "route", "lane", "origin",
              "destination", "weight", "distance", "transport", "hub",
              "depot", "mode", "ontime"),
    insight_fn=_insights_logistics,
    outcome_keywords=("ontime", "onschedule", "delivered", "delayed", "late"),
    outcome_noun="on-time delivery",
    outcome_good=True,
    pdf_theme="Sales Green",
    chart_metrics=("ontime", "transittime", "deliverydays", "freightcost",
                   "cost", "distance", "weight"),
    kpis=(
        K("shipments", "Shipments", "count"),
        K("on_time", "On-Time Delivery", "rate",
          ("ontime", "onschedule", "delivered"), unit="%",
          benchmark="on_time_delivery", higher_is_better=True),
        K("transit", "Average Transit", "mean",
          ("transittime", "transitdays", "deliverydays", "leadtime")),
        K("cost", "Total Freight Cost", "sum",
          ("freightcost", "shippingcost", "transportcost", "cost"),
          exclude=("costcode",)),
        K("lanes", "Lanes", "nunique",
          ("lane", "route", "carrier", "destination")),
    ),
))

register(DomainSpec(
    key="realestate",
    cover_label="PROPERTY ANALYTICS",
    label="real estate",
    signature=("property", "listing", "bedrooms", "bathrooms", "sqft",
               "squarefeet", "tenancy", "landlord", "leasehold", "freehold",
               "daysonmarket", "rentalyield", "propertytype", "floorarea"),
    keywords=("price", "rent", "area", "location", "city", "postcode",
              "valuation", "yield", "occupancy", "lease", "sold", "agent",
              "district"),
    insight_fn=_insights_realestate,
    outcome_keywords=("sold", "let", "leased", "transacted", "vacant"),
    outcome_noun="sale rate",
    outcome_good=True,
    pdf_theme="Corporate Light",
    chart_metrics=("price", "rent", "yield", "daysonmarket", "occupancy",
                   "sqft", "area"),
    kpis=(
        K("properties", "Properties", "count"),
        K("price", "Average Price", "mean",
          ("price", "saleprice", "value", "listprice"),
          exclude=("pricepersqft", "pricepersqm")),
        K("days_on_market", "Average Days on Market", "mean",
          ("daysonmarket", "dayslisted", "daystosell"),
          benchmark="days_on_market", higher_is_better=False),
        K("occupancy", "Occupancy", "mean", ("occupancy", "occupied"),
          unit="%", benchmark="occupancy_rate", higher_is_better=True),
        K("yield", "Rental Yield", "mean", ("yield", "caprate"), unit="%",
          benchmark="rental_yield", higher_is_better=True),
        K("locations", "Locations", "nunique",
          ("location", "city", "district", "area", "postcode")),
    ),
))

register(DomainSpec(
    key="insurance",
    cover_label="UNDERWRITING ANALYTICS",
    label="insurance",
    signature=("policy", "policyholder", "premium", "claimamount", "insured",
               "underwriting", "deductible", "suminsured", "lossratio",
               "reinsurance", "policynumber", "coverage", "actuarial"),
    keywords=("claim", "risk", "cover", "renewal", "lapse", "broker",
              "excess", "limit", "settlement", "incurred", "product",
              "exposure"),
    insight_fn=_insights_insurance,
    # "claim" is the stem every one of the specific spellings shares,
    # and a file that names the column `claim_filed` matched none of
    # them — so the outcome pass found nothing to analyse on it.
    outcome_keywords=("claim", "claimed", "hasclaim", "claimflag", "lapsed"),
    outcome_noun="claim rate",
    pdf_theme="Corporate Light",
    chart_metrics=("lossratio", "premium", "claimamount", "claims",
                   "suminsured", "frequency"),
    kpis=(
        K("policies", "Policies", "count"),
        K("premium", "Total Premium", "sum",
          ("premium", "grosspremium", "writtenpremium")),
        K("loss_ratio", "Loss Ratio", "ratio",
          ("claimamount", "claimvalue", "incurred", "paid"),
          denominator=("premium", "grosspremium", "writtenpremium"),
          unit="%", benchmark="loss_ratio", higher_is_better=False),
        K("claim_frequency", "Claim Frequency", "rate",
          ("claimed", "hasclaim", "claimflag"), unit="%",
          benchmark="claim_frequency", higher_is_better=False),
        K("avg_claim", "Average Claim", "mean",
          ("claimamount", "claimvalue", "settlement")),
    ),
))

register(DomainSpec(
    key="energy",
    cover_label="ENERGY ANALYTICS",
    label="energy",
    signature=("kwh", "mwh", "meterreading", "consumption", "peakdemand",
               "loadfactor", "tariff", "emissions", "co2e", "renewable",
               "gridsupply", "halfhourly", "meterid", "carbonintensity"),
    keywords=("energy", "usage", "demand", "load", "site", "meter",
              "carbon", "solar", "grid", "power", "gas", "electricity",
              "billing"),
    insight_fn=_insights_energy,
    outcome_keywords=(),
    outcome_noun="",
    pdf_theme="Corporate Light",
    chart_metrics=("consumption", "kwh", "demand", "load", "emissions",
                   "co2", "cost"),
    kpis=(
        K("readings", "Readings", "count"),
        K("consumption", "Total Consumption", "sum",
          ("consumption", "kwh", "mwh", "usage", "energyused"),
          exclude=("costperkwh",)),
        K("peak", "Peak Demand", "max",
          ("peakdemand", "maxdemand", "demand", "load", "kw")),
        K("emissions", "Total Emissions", "sum",
          ("emissions", "co2", "co2e", "carbon")),
        K("sites", "Sites", "nunique",
          ("site", "meter", "building", "facility", "location")),
    ),
))

register(DomainSpec(
    key="general",
    cover_label="BUSINESS ANALYTICS",
    label="Business Analytics",
    signature=(),
    keywords=(),
    insight_fn=_insights_general,
    pdf_theme="Corporate Light",
))
