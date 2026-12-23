"""
services/plans.py — what an account is allowed to do.

Analytiq had no notion of a plan. Accounts existed only because an
operator created them with an admin key, so there was nothing to meter:
every account could upload any number of files of any size and train any
number of models, on compute somebody else pays for. That is fine for a
tool one person runs for their own clients and impossible for a product
strangers can sign up to.

A plan is a set of ceilings, not a set of features. Nothing here hides
an engine behind a paywall — the analysis a free account gets is the
same analysis, on less data. Gating correctness would make the free tier
a demo that lies, which is the opposite of what this product sells.

The caps are deliberately generous at the top and honest at the bottom:
the free tier has to be enough to judge the product on real work, or the
trial tells the user nothing.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

from app.config import config

logger = logging.getLogger(__name__)

# The plan an account has when nothing says otherwise. Existing accounts
# were created before plans existed and must not suddenly lose access,
# so the store maps a missing plan to this and the value is chosen to be
# the unlimited one for self-hosted deployments (see `resolve`).
FALLBACK_PLAN = "free"

# What an operator running this for their own clients gets. Self-hosted
# deployments are not metered: the person paying for the container is
# the person using it, and a ceiling there protects nobody.
SELF_HOSTED_PLAN = "unlimited"


@dataclass(frozen=True)
class Plan:
    """One tier, and every ceiling that applies to it.

    A ceiling of None means "no limit". Zero means "not allowed", which
    is different, and the distinction matters: a free account has
    `scheduled_reports = 0` because scheduling is a delivery promise the
    free tier does not make, while `datasets = None` on unlimited means
    genuinely uncapped.
    """
    key: str
    label: str
    price_inr_month: int

    # Storage-shaped ceilings, checked when data arrives.
    datasets: Optional[int] = None
    rows_per_dataset: Optional[int] = None
    max_upload_mb: Optional[int] = None

    # Work-shaped ceilings, counted over a calendar month.
    reports_per_month: Optional[int] = None
    models_per_month: Optional[int] = None
    # Questions, photos and scanned pages an AI model is asked to read.
    # The one kind of use whoever runs this pays for by the piece, to
    # somebody else, so no account may have it without a bound.
    ai_requests_per_month: Optional[int] = None

    # Delivery-shaped ceilings: how many there may be at one time.
    scheduled_reports: Optional[int] = None
    share_links: Optional[int] = None

    # Whether the deliverable carries Analytiq's own name. The one thing
    # a freelancer actually pays to remove.
    branding: bool = True

    # Whether data stays for as long as the plan is in force. Without, it
    # is deleted DATA_TTL_DAYS after it arrived.
    keeps_data: bool = True

    notes: str = ""

    def limit(self, name: str) -> Optional[int]:
        return getattr(self, name, None)

    def allows(self, name: str) -> bool:
        """False only for a ceiling of exactly zero."""
        return self.limit(name) != 0


PLANS: Dict[str, Plan] = {
    "free": Plan(
        key="free", label="Free", price_inr_month=0,
        datasets=3, rows_per_dataset=25_000, max_upload_mb=10,
        reports_per_month=5, models_per_month=10, ai_requests_per_month=50,
        scheduled_reports=0, share_links=2,
        branding=True, keeps_data=False,
        notes="Enough to judge the product on real work. Reports carry "
              "the Analytiq mark.",
    ),
    "solo": Plan(
        key="solo", label="Solo", price_inr_month=2400,
        datasets=100, rows_per_dataset=2_000_000, max_upload_mb=200,
        reports_per_month=200, models_per_month=300,
        ai_requests_per_month=2000,
        scheduled_reports=10, share_links=200,
        branding=False,
        notes="One analyst, as many clients as you like. Your name on the "
              "report, not ours.",
    ),
    "practice": Plan(
        key="practice", label="Practice", price_inr_month=8000,
        datasets=1000, rows_per_dataset=10_000_000, max_upload_mb=500,
        reports_per_month=2000, models_per_month=3000,
        ai_requests_per_month=10_000,
        scheduled_reports=100, share_links=2000,
        branding=False,
        notes="A practice with many clients at once: ten times the "
              "datasets, reports and scheduled reports.",
    ),
    "unlimited": Plan(
        key="unlimited", label="Unlimited", price_inr_month=0,
        datasets=None, rows_per_dataset=None, max_upload_mb=None,
        reports_per_month=None, models_per_month=None,
        ai_requests_per_month=None,
        scheduled_reports=None, share_links=None,
        branding=False,
        notes="Self-hosted, or an account an operator runs directly. Not "
              "metered — the person paying for the container is the "
              "person using it.",
    ),
}

# The order a pricing page lists them in.
PUBLIC_PLANS: Tuple[str, ...] = ("free", "solo", "practice")


def rank(key: str) -> int:
    """How much a plan includes, relative to the others. -1 if unknown.

    The order PLANS lists them in, not their price: unlimited costs
    nothing and includes everything.
    """
    keys = list(PLANS)
    key = str(key or "").strip().lower()
    return keys.index(key) if key in keys else -1


def best(keys) -> str:
    """The most generous of several plans, or "" if none is a real one."""
    known = [k for k in keys if rank(k) >= 0]
    return max(known, key=rank) if known else ""


def _smaller(sold: Optional[int], possible: int) -> Optional[int]:
    return None if sold is None else min(sold, possible)


def as_served(plan: Plan) -> Plan:
    """The plan as this server can honour it.

    PLANS says what a tier is worth on a machine big enough for it. One
    that stops at a million rows cannot sell ten million, and it did: the
    customer paid, and was refused by a limit nobody had shown them.
    Whatever is shown, sold or enforced is therefore the smaller of the
    two. "No limit" stays that way: it is what an operator has on their
    own machine, and they know its size.
    """
    return replace(
        plan,
        rows_per_dataset=_smaller(plan.rows_per_dataset, config.max_rows),
        max_upload_mb=_smaller(plan.max_upload_mb, config.max_file_mb))


def days_kept(plan: Plan) -> int:
    """How long data is kept on this plan, in days. 0 is until somebody
    deletes it."""
    return 0 if plan.keeps_data else max(int(config.data_ttl_days), 0)


def get(key: str) -> Plan:
    """The named plan, falling back rather than raising.

    A plan key that no longer exists — a tier retired between a
    subscription starting and this deploy — must not lock the account
    out of its own data.
    """
    resolved = str(key or "").strip().lower()
    if resolved and resolved not in PLANS:
        logger.warning("unknown plan %r — falling back to %s",
                       key, FALLBACK_PLAN)
    # No plan at all is an account an operator created before plans
    # existed. Ordinary, and asked about on every request it makes — not
    # a warning.
    return as_served(PLANS.get(resolved) or PLANS[FALLBACK_PLAN])


def resolve(plan_key: str, *, metered: bool) -> Plan:
    """The plan actually in force for an account.

    `metered` is the deployment's own answer to "is this a product
    strangers pay for, or a tool I run for myself". Where it is False —
    a self-hosted instance with signup switched off — every account is
    unlimited whatever its stored plan says, because metering an
    operator's own container serves no one.
    """
    if not metered:
        return PLANS[SELF_HOSTED_PLAN]
    return get(plan_key)


# Every ceiling a plan has. The price list, the account page and the
# checks all go by this one list, so none of them can leave one out.
CEILINGS: Tuple[str, ...] = (
    "datasets", "rows_per_dataset", "max_upload_mb", "reports_per_month",
    "models_per_month", "ai_requests_per_month", "scheduled_reports",
    "share_links")


def public_catalogue() -> list:
    """The tiers a pricing page shows, cheapest first."""
    return [{"key": plan.key,
             "label": plan.label,
             "price_inr_month": plan.price_inr_month,
             **{name: plan.limit(name) for name in CEILINGS},
             "branding": plan.branding,
             "data_days": days_kept(plan),
             "notes": plan.notes}
            for plan in map(get, PUBLIC_PLANS)]
