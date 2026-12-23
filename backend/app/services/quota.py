"""
services/quota.py — the one place a ceiling is checked.

plans.py says what a tier allows, usage.py counts what an account has
done, and the dataset store knows what it holds. This joins the three
and answers one question: may this account do this, now.

It is a separate module so that answer has exactly one implementation.
Scattering `if plan.datasets and len(datasets) >= plan.datasets` through
the routes is how two endpoints end up disagreeing about whether the
third dataset is the last allowed one or the first refused one.

Every refusal names the ceiling, the current usage and the plan, because
"quota exceeded" tells a paying customer nothing about what to do next.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, NoReturn, Optional

from app.config import config
from app.services import plans
from app.services.usage import usage_store

logger = logging.getLogger(__name__)

# What a photo or a video costs in AI requests. A question is one call to
# a model and so is a photo. A video is read as up to eight stills; it
# has one flat price, because nobody can tell from a clip how many of
# them it will come to.
AI_PER_PHOTO = 1
AI_PER_VIDEO = 5

# How each thing that is counted is written in a sentence.
_CALLED = {"ai_requests": "AI requests",
           "scheduled_reports": "scheduled reports",
           "share_links": "working share links"}


class QuotaExceeded(Exception):
    """A ceiling was reached. Carries what a client needs to act.

    Whichever route raises one, main.py answers it with a 402: the
    caller can do something about this, and the something is a payment.
    A 429 would tell them to wait, which changes nothing about a monthly
    cap.
    """

    def __init__(self, message: str, *, limit_name: str, limit: int,
                 used: int, plan: str):
        super().__init__(message)
        self.limit_name = limit_name
        self.limit = limit
        self.used = used
        self.plan = plan

    def as_detail(self) -> dict:
        return {
            "error": str(self),
            "limit": self.limit_name,
            "allowed": self.limit,
            "used": self.used,
            "plan": self.plan,
            "upgrade": "/api/billing/plans",
        }


@dataclass(frozen=True)
class Allowance:
    """What an account may still do, for the UI to show before it acts."""
    plan: str
    label: str
    branding: bool
    limits: dict
    used: dict
    remaining: dict


def mark_for(owner: str) -> str:
    """The line a report made on this account's plan carries at its foot,
    or "": the thing a paid plan removes."""
    from app.engines.imprint import MARK
    return MARK if plan_for(owner).branding else ""


def plan_for(owner: str) -> plans.Plan:
    """The plan in force for this account."""
    from app.services.user_store import user_store

    metered = config.is_metered
    if not metered:
        return plans.resolve("", metered=False)
    user = user_store.get(owner)
    return plans.resolve(user.plan if user else plans.FALLBACK_PLAN,
                         metered=True)


def accepts(owner: str) -> dict:
    """The largest things this account can send, whichever of its plan
    and this server sets the limit, and what a model reading one costs.

    For the page that takes files. It told everybody "up to 200 MB".
    """
    plan = plan_for(owner)
    mb = plan.max_upload_mb or config.max_file_mb
    return {"file_mb": min(mb, config.max_file_mb),
            "media_mb": min(mb, config.max_media_mb),
            "rows": min(plan.rows_per_dataset or config.max_rows,
                        config.max_rows),
            # What the server would take from anybody. Where that is no
            # more, a larger plan is not the answer.
            "server_file_mb": config.max_file_mb,
            "server_media_mb": config.max_media_mb,
            "ai_per_photo": AI_PER_PHOTO,
            "ai_per_video": AI_PER_VIDEO}


def _dataset_count(owner: str) -> int:
    from app.services.dataset_store import store
    try:
        return len(store.list_meta(owner))
    except Exception:
        # Counting must never be the reason an upload fails. A miscount
        # low is a free extra dataset; a raised exception here is an
        # account that cannot use the product at all.
        logger.warning("could not count datasets for %r", owner,
                       exc_info=True)
        return 0


def _refuse(plan: plans.Plan, limit_name: str, used: float,
            message: str) -> NoReturn:
    raise QuotaExceeded(message, limit_name=limit_name,
                        limit=int(plan.limit(limit_name) or 0),
                        used=int(used), plan=plan.key)


def check_file(owner: str, size_mb: float) -> None:
    """Raise QuotaExceeded if this file is larger than the plan accepts."""
    plan = plan_for(owner)
    cap = plan.max_upload_mb
    if cap is not None and size_mb > cap:
        size = "{:.1f}".format(size_mb)
        _refuse(plan, "max_upload_mb", size_mb,
                "That file is {} MB and the {} plan accepts up to {} MB."
                .format("just over {}".format(cap) if float(size) <= cap
                        else size, plan.label, cap))


def check_new_dataset(owner: str, *, rows: int = 0) -> None:
    """Raise QuotaExceeded if one more dataset would cross a ceiling."""
    plan = plan_for(owner)

    cap = plan.datasets
    if cap is not None:
        held = _dataset_count(owner)
        if held >= cap:
            _refuse(plan, "datasets", held,
                    "The {} plan holds {} datasets and you have {}. Delete "
                    "one, or move to a plan with more room.".format(
                        plan.label, cap, held))

    cap = plan.rows_per_dataset
    if cap is not None and rows > cap:
        _refuse(plan, "rows_per_dataset", rows,
                "That file has {:,} rows and the {} plan analyses up to {:,} "
                "in one dataset.".format(rows, plan.label, cap))


def no_room(plan: plans.Plan, what: str, held: int) -> str:
    """Why this plan has no room for one more, or "" if it has.

    For things there may be only so many of at one time, `held` being
    how many there are.
    """
    cap = plan.limit(what)
    if cap is None or held < cap:
        return ""
    if cap == 0:
        return "The {} plan does not include {}.".format(
            plan.label, _CALLED[what])
    return ("The {} plan allows {:,} {} at a time and you have {:,}. Remove "
            "one, or move to a plan with more room.".format(
                plan.label, cap, _CALLED[what], held))


def check_room(owner: str, what: str, held: int) -> None:
    """Raise QuotaExceeded if the plan has no room for one more."""
    plan = plan_for(owner)
    message = no_room(plan, what, held)
    if message:
        _refuse(plan, what, held, message)


# ── counting work by the month ───────────────────────────
#
# Room is set aside when work starts and counted when it is done, so work
# that fails is never charged for and work started together cannot slip
# past the last one allowed.

def hold(owner: str, event: str, n: int = 1, doing: str = "") -> None:
    """Set room aside for `n` of `event`, or raise QuotaExceeded.

    Everything held has to be settled, whatever becomes of the work.
    `doing` says what it is for, where the person asking could not guess
    that it takes more than one.
    """
    plan = plan_for(owner)
    name = "{}_per_month".format(event)
    cap = plan.limit(name)
    if usage_store.hold(owner, event, n, cap):
        return

    used = usage_store.used(owner, event)
    if not (doing and n > 1):
        _refuse(plan, name, used, _used_up(plan, owner, event))
    left = max(0, cap - used - usage_store.held(owner, event))
    _refuse(plan, name, used,
            "{} takes {:,} {}, and you have {:,} of {:,} left this month. {}"
            .format(doing, n, _CALLED.get(event, event), left, cap, _RENEWS))


_RENEWS = "The count starts again at the beginning of next month."


def _used_up(plan: plans.Plan, owner: str, event: str) -> str:
    used = usage_store.used(owner, event)
    cap = plan.limit("{}_per_month".format(event))
    under_way = usage_store.held(owner, event)
    return "The {} plan includes {:,} {} a month and you have used {:,}{}. {}" \
        .format(plan.label, cap, _CALLED.get(event, event), used,
                ", with {:,} more being made now".format(under_way)
                if under_way and used < cap else "", _RENEWS)


def used_up(owner: str, event: str) -> str:
    """Why this account can have no more of `event` this month, or "" if
    it can."""
    plan = plan_for(owner)
    cap = plan.limit("{}_per_month".format(event))
    if cap is None or usage_store.used(owner, event) < cap:
        return ""
    return _used_up(plan, owner, event)


def settle(owner: str, event: str, n: int = 1, *, done: bool) -> None:
    """Close a hold: count the work if it was done, forget it if not."""
    usage_store.settle(owner, event, n, done=done)


class Tab:
    """What one piece of work will be charged if it comes off."""

    def __init__(self, owner: str, event: str):
        self.owner, self.event = owner, event
        self.n = 0
        self.spent = False

    def take(self, n: int = 1, doing: str = "") -> None:
        hold(self.owner, self.event, n, doing)
        self.n += n

    def give_back(self, n: Optional[int] = None) -> None:
        """Take `n` off again, or everything: it was not needed."""
        n = self.n if n is None else min(n, self.n)
        if n:
            settle(self.owner, self.event, n, done=False)
            self.n -= n


class Free(Tab):
    """A tab nobody pays, for work done outside any account's request.

    It still remembers whether a model answered (`spent`).
    """

    def __init__(self):
        super().__init__("", "")

    def take(self, n: int = 1, doing: str = "") -> None:
        pass

    def give_back(self, n: Optional[int] = None) -> None:
        pass


@contextmanager
def tab(owner: str, event: str, n: int = 0) -> Iterator[Tab]:
    """Charge for a piece of work if it ends well, and not otherwise.

    Setting `spent` charges for what was taken however it ends. A photo
    with no table in it is an error to whoever sent it, and was read by a
    model all the same.
    """
    bill = Tab(owner, event)
    if n:
        bill.take(n)
    done = False
    try:
        yield bill
        done = True
    finally:
        if bill.n:
            settle(owner, event, bill.n, done=done or bill.spent)


def _things_held(owner: str) -> dict:
    """How many there are of each thing a plan allows only so many of."""
    from app.services import schedules, sharing
    return {"datasets": _dataset_count(owner),
            "scheduled_reports": len(schedules.store.list(owner)),
            "share_links": sharing.live_count(owner)}


def allowance(owner: str) -> Allowance:
    """Everything the UI needs to show what is left."""
    plan = plan_for(owner)
    used = {**usage_store.snapshot(owner), **_things_held(owner)}

    limits = {name: plan.limit(name) for name in plans.CEILINGS}
    remaining = {
        name: None if cap is None else max(
            0, cap - int(used.get(name.removesuffix("_per_month"), 0)))
        for name, cap in limits.items()}

    return Allowance(plan=plan.key, label=plan.label, branding=plan.branding,
                     limits=limits, used=used, remaining=remaining)
