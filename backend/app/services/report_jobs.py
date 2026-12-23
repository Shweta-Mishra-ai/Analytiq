"""
services/report_jobs.py — what each kind of background job actually does.

Kept apart from jobs.py deliberately. The runner knows how to record a
run, retry nothing, and store a result; it does not know what a report
is. That direction — report code depends on the runner, never the
reverse — is what would let the executor be swapped for a real broker
without touching anything that builds a document.

Each handler takes a Job and returns the finished report, made by the same
function the page's own button calls: a scheduled report and a downloaded
one must be the same document, and two code paths that are meant to agree
eventually stop agreeing.

Nothing here catches its own exceptions: a handler that fails should
fail, and the runner turns that into a job with a status of "failed" and
the reason on it. A handler that swallowed its own errors would produce
an empty PDF and call it success, which is the failure mode this whole
layer exists to avoid.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _dataset(job) -> None:
    """Says it better than the endpoint's 404 does."""
    from app.services.dataset_store import store

    if store.get_df(job.owner, job.dataset_id) is None:
        raise LookupError(
            "That dataset is no longer available, so the report could not "
            "be built. It may have been deleted since this was scheduled.")


def _asked(kind: str, params: dict):
    """The request a person's click would have made."""
    from app.api.reports import HealthPdfRequest, PdfRequest

    model = {"report": PdfRequest, "health-report": HealthPdfRequest}[kind]
    return model(**{k: v for k, v in params.items()
                    if k in model.model_fields})


def _takes(kind: str):
    """What can be asked of a report of this kind: whatever the page's own
    button can ask of it, checked the same way."""
    def settings(params: dict) -> dict:
        from pydantic import ValidationError
        try:
            return _asked(kind, params).model_dump(exclude_unset=True)
        except ValidationError as e:
            raise ValueError("; ".join("{}: {}".format(
                " ".join(str(x) for x in said["loc"]).replace("_", " "),
                said["msg"]) for said in e.errors())) from None
    return settings


def build_report(job):
    """The full analysis report, as a document or as slides."""
    from app.api.reports import build_analysis

    _dataset(job)
    return build_analysis(job.owner, job.dataset_id,
                          _asked("report", job.params))


def build_health_report(job):
    """The client-facing data health and business insights report."""
    from app.api.reports import build_health

    _dataset(job)
    return build_health(job.owner, job.dataset_id,
                        _asked("health-report", job.params),
                        job_id=job.job_id)


def register_all() -> None:
    from app.services.jobs import register

    register("report", build_report, _takes("report"))
    register("health-report", build_health_report, _takes("health-report"))


register_all()
