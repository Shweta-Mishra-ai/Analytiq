"""
api/reports.py — report generation & data export (mirrors page 8, Reports).
Reproduces the full senior-analyst PDF pipeline:
profile → domain → story → insights → stats → BI → charts+narratives → PDF.
"""
from __future__ import annotations

import io
import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from app.config import config
from app.engines.data_cleaner import table_name_from_filename
from app.services import filenames, quota, retention
from app.services.artifacts import MEDIA_TYPES, Built, store as artifacts
from app.services.auth import current_owner
from app.services.dataset_store import store
from app.services.spreadsheet_safety import (safe_columns, safe_for_export,
                                             without_time_zones)
from app.services.metrics import metrics
from app.services.serialize import to_jsonable

logger = logging.getLogger(__name__)
from app.services.load_control import admit, limited

router = APIRouter(prefix="/api/reports", tags=["reports"])


# A name as it goes on a cover. Longer than this is not a name, and it is
# printed on every page.
Name = Annotated[str, Field(max_length=120)]


class PdfRequest(BaseModel):
    title: Name = "Data Analysis Report"
    subtitle: Annotated[str, Field(max_length=200)] = ""
    # Who it is for. Left empty, nothing is said: it used to be "Client",
    # so every report whose form was left alone was prepared for Client.
    client_name: Name = ""
    # Whose report it is: the name on the cover and at the head of every
    # page. Ours is never put there for them.
    agency_name: Name = ""
    confidential: bool = False
    theme_name: Name = ""           # empty → auto by domain
    include_stats: bool = True
    include_bi: bool = True
    include_ml: bool = False
    # 0 means "not supplied". It used to default to 8.0, and every report
    # then stated a cost "at the 8K unit cost entered at report setup" —
    # naming a figure the client had never entered and could not have
    # recognised.
    avg_salary_k: float = Field(0.0, ge=0)
    max_charts: int = Field(5, ge=0, le=20)
    # Who prepared the report — the freelancer, consultancy or in-house
    # analyst delivering it. It appears in the basis of preparation and
    # under the methodology, because a review deliverable is signed by a
    # person or a firm. Nothing about the tooling is named anywhere.
    prepared_by: Name = ""
    # "pdf" (default) or "pptx". The deck is the same analysis rendered for
    # a room rather than for a desk — in consulting it is usually the
    # thing that actually gets presented.
    format: Literal["pdf", "pptx"] = "pdf"
    # Periods to project. Capped in the engine; a longer horizon widens
    # the interval rather than adding confidence.
    forecast_horizon: int = Field(3, ge=1, le=24)


def _df_or_404(owner: str, ds_id: str):
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    return df


def _filename_of(owner: str, ds_id: str) -> str:
    """The name of the file as it was uploaded."""
    meta = store.get_meta(owner, ds_id)
    return getattr(meta, "filename", "") or "dataset.csv"


@router.get("/{ds_id}/csv", dependencies=[Depends(limited("export"))])
def export_csv(ds_id: str, owner: str = Depends(current_owner)):
    df = _df_or_404(owner, ds_id)
    # Every export here is aimed at Excel — this one even carries a BOM
    # so Excel picks the right encoding — and Excel decides a cell is a
    # formula from its first character. A value that arrived in an
    # uploaded file as "=cmd|'/c calc'!A1" came out of this endpoint
    # unchanged and became executable when the recipient opened it.
    df, neutralised = safe_for_export(df)
    store.record_event(owner, ds_id, "export",
                       {"format": "csv", "rows": len(df),
                        "formula_cells_neutralised": neutralised})
    csv_text = df.to_csv(index=False)
    buf = io.BytesIO(csv_text.encode("utf-8-sig"))
    return StreamingResponse(buf, media_type="text/csv", headers={
        "Content-Disposition": filenames.disposition(filenames.named(
            filenames.without_extension(_filename_of(owner, ds_id)),
            "cleaned", ext="csv", dated=False))})


@router.get("/{ds_id}/excel", dependencies=[Depends(limited("export"))])
def export_excel(ds_id: str, owner: str = Depends(current_owner)):
    df = _df_or_404(owner, ds_id)
    df, neutralised = safe_for_export(df)
    store.record_event(owner, ds_id, "export",
                       {"format": "xlsx", "rows": len(df),
                        "formula_cells_neutralised": neutralised})
    buf = io.BytesIO()
    import pandas as pd
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        # strings_to_formulas=False stops xlsxwriter turning a leading
        # "=" into a real formula object on the way in, which would put
        # one back after we removed it.
        writer.book.strings_to_formulas = False
        writer.book.strings_to_urls = False
        df = without_time_zones(df)
        df.columns = safe_columns(df.columns)
        df.to_excel(writer, sheet_name="Data", index=False)
        num = df.select_dtypes(include="number")
        if not num.empty:
            num.describe().T.to_excel(writer, sheet_name="Summary")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": filenames.disposition(filenames.named(
            filenames.without_extension(_filename_of(owner, ds_id)),
            "cleaned", ext="xlsx", dated=False))})


def _count_skipped(skipped: list) -> None:
    """A section that dropped out is an engine that failed. Counting them
    by name turns "the report looks thin" into "forecast has failed 40
    times since the last restart"."""
    for section in skipped:
        metrics.record_failure(f"engine.{section}", "section omitted")


@router.post("/{ds_id}/pdf",
             dependencies=[Depends(admit("report", "reports"), scope="function")])
def generate_pdf(ds_id: str, req: PdfRequest, owner: str = Depends(current_owner)):
    # "Reports are slow" is unanswerable without a number, and the answer
    # is rarely build_pdf itself — it is usually one engine upstream of it.
    # The whole request is timed, and every section that drops out is
    # counted, so /api/metrics can say which one.
    with metrics.timed(f"report.{req.format}"):
        built = build_analysis(owner, ds_id, req)
    return _hand_over(owner, ds_id, "report", built)


def _hand_over(owner: str, ds_id: str, kind: str, built: Built) -> Response:
    """The finished report, to the browser that asked — and into the
    account's list of reports, like one built in the background. What was
    downloaded used to exist nowhere else: a lost file meant another
    report off the month's allowance, and it could not be sent on."""
    try:
        artifacts.put(owner=owner, dataset_id=ds_id, kind=kind,
                      fmt=built.fmt, data=built.data,
                      filename=built.filename, title=built.title,
                      meta=built.meta)
    except Exception:
        logger.error("a report was made but could not be kept",
                     exc_info=True)
    headers = {"Content-Disposition": filenames.disposition(built.filename)}
    skipped = (built.meta or {}).get("skipped")
    if skipped:
        # A report that quietly drops a section is indistinguishable from
        # one that never had it. Named, so the page can say so.
        headers["X-Skipped-Sections"] = ",".join(skipped)
    return Response(built.data, media_type=MEDIA_TYPES[built.fmt],
                    headers=headers)


def _failed(what: str) -> HTTPException:
    """What went wrong is in the log, under this request's id. Its text is
    a library's, about a line of ours."""
    return HTTPException(500, "The {} could not be built, and has not been "
                              "counted. Try again; if it happens again, the "
                              "data itself is the likely reason.".format(what))


def build_analysis(owner: str, ds_id: str, req: PdfRequest) -> Built:
    """The analysis report, as a document or as slides. The one place it
    is made: a downloaded report and a scheduled one are the same."""
    df = _df_or_404(owner, ds_id)
    # Recorded before the build, with the digest of the data as it stands,
    # so a PDF circulating later can be tied to the exact state it came
    # from rather than merely to a date.
    store.record_event(owner, ds_id, "report",
                       {"format": req.format, "rows": len(df)})

    from app.engines.data_profiler import profile_dataset
    from app.ai.report_narrator import polish_executive_summary
    from app.engines.story_engine import detect_domain, generate_story
    from app.engines.pdf_builder import build_pdf
    from app.engines.chart_exporter import generate_all_charts

    # Sections that failed to build. A report that quietly drops a section
    # looks the same as one that never had it, so the names come back on a
    # response header instead of vanishing into a debug log.
    skipped: list = []

    # 1. profile
    try:
        profile = profile_dataset(df)
    except Exception:
        logger.warning("profiling failed — quality figures omitted",
                       exc_info=True)
        profile = None
        skipped.append("profile")

    # 2. domain
    try:
        domain_name, _ = detect_domain(df)
    except Exception:
        domain_name = "general"

    # 3. story
    story_obj = None
    exec_summary, findings, risks, opportunities, actions = (
        "The analysis is set out in the sections that follow.",
        [], [], [], [])
    try:
        story_obj = generate_story(df)
        # The engine computes the summary and owns every figure in it.
        # A model, if one is assigned to the task, rewrites the wording
        # and nothing else — and the paragraph reverts to this text if
        # the rewrite touches a number. Off unless someone opts in.
        exec_summary = polish_executive_summary(
            story_obj.executive_summary, df)
        findings = story_obj.key_findings
        risks = story_obj.business_risks
        opportunities = story_obj.opportunities
        actions = story_obj.recommended_actions
    except Exception as e:
        logger.warning("story engine failed — narrative sections fall back "
                       "to defaults: %s", e, exc_info=True)
        skipped.append("story")

    # 4. structured insights
    top_insights = []
    try:
        from app.engines.insights_builder import build_top_insights
        top_insights = build_top_insights(
            df=df, domain=domain_name, story_obj=story_obj,
        )
    except Exception as e:
        logger.warning("insight builder failed — findings section will be "
                       "thin: %s", e, exc_info=True)
        skipped.append("insights")

    # 5. stats
    stats_report = None
    if req.include_stats:
        stats_report = store.cache_get(owner, ds_id, "stats")
        if stats_report is None:
            try:
                from app.engines.stats_engine import analyze
                stats_report = analyze(df)
                store.cache_set(owner, ds_id, "stats", stats_report)
            except Exception:
                logger.warning("statistics failed — section omitted",
                               exc_info=True)
                skipped.append("stats")

    # 6. BI
    bi_report = None
    if req.include_bi:
        bi_report = store.cache_get(owner, ds_id, "bi")
        if bi_report is None:
            try:
                from app.engines.bi_engine import run_bi
                bi_report = run_bi(df)
                store.cache_set(owner, ds_id, "bi", bi_report)
            except Exception:
                logger.warning("business intelligence failed — section "
                               "omitted", exc_info=True)
                skipped.append("bi")

    # 7. ML (only if previously trained)
    ml_report = store.cache_get(owner, ds_id, "ml_last") if req.include_ml else None

    # 8. predictive drivers + risk concentration
    #
    # predictive.py has been in the codebase throughout, but build_pdf had
    # no parameter to receive its output, so this ran (when anything called
    # it at all) and was discarded. The report now carries it.
    # Governance travels with the analysis rather than being asked for
    # afterwards: what the data is, where it came from, and who it could
    # still identify once the names are gone.
    governance = None
    try:
        from app.engines.governance import build_governance
        meta = store.get_meta(owner, ds_id)
        governance = build_governance(
            df, meta=meta,
            cleaning_summary=store.cache_get(owner, ds_id, "clean_report"),
            **retention.described(owner, meta))
    except Exception:
        logger.warning("governance record failed — section omitted",
                       exc_info=True)
        skipped.append("governance")

    predictive = top_cluster = None
    driver_chart = risk_heatmap = None
    try:
        from app.engines.predictive import (
            find_binary_target, compute_drivers, find_top_cluster,
            pick_heatmap_dims,
        )
        target = find_binary_target(df)
        if target:
            predictive = compute_drivers(df, target)
            top_cluster = find_top_cluster(df, target)
            if predictive is not None and predictive.top_drivers:
                try:
                    from app.engines.chart_exporter import (
                        make_driver_importance_chart, make_risk_heatmap)
                    driver_chart = make_driver_importance_chart(
                        predictive.top_drivers, theme_name=req.theme_name,
                        target_label=str(target).replace("_", " "))
                    dims = pick_heatmap_dims(df, target)
                    if dims:
                        risk_heatmap = make_risk_heatmap(
                            df, target, dims[0], dims[1],
                            theme_name=req.theme_name,
                            event_label=str(target).replace("_", " "))
                except Exception:
                    logger.warning("predictive charts failed — the section "
                                   "falls back to its table form",
                                   exc_info=True)
        else:
            logger.info("no binary target column — predictive section skipped")
    except Exception:
        logger.warning("predictive analysis failed — section skipped",
                       exc_info=True)
        skipped.append("predictive")

    # 9. outlook
    forecast = None
    try:
        from app.engines.forecast_engine import run_forecast
        forecast = run_forecast(df, horizon=int(req.forecast_horizon))
    except Exception:
        logger.warning("forecast failed — section omitted", exc_info=True)
        skipped.append("forecast")

    # 10. charts + AI narratives
    chart_data = []
    theme_name = req.theme_name
    try:
        charts = generate_all_charts(df, theme_name, max_charts=req.max_charts)
        for title, img_bytes, spec in charts:
            if not img_bytes:
                continue
            try:
                from app.ai.report_narrator import generate_chart_narrative
                narrative = generate_chart_narrative(
                    df, title, config.groq_api_key, domain_name, spec=spec)
            except Exception:
                narrative = "Chart generated from dataset analysis."
            chart_data.append((title, img_bytes, narrative, spec))
    except Exception as e:
        logger.warning("chart export failed — report has no figures: %s", e,
                       exc_info=True)
        skipped.append("charts")

    # 9. the document
    pdf_config = {
        "title": req.title,
        "subtitle": req.subtitle,
        "client_name": req.client_name,
        "agency_name": req.agency_name,
        "confidential": req.confidential,
        "theme_name": theme_name,
        "logo_path": None,
        # What a paid plan removes. It is a line of its own, on every
        # page, and not a default for anything they can fill in: it used
        # to stand in the subtitle, where typing one made it go away.
        "mark": quota.mark_for(owner),
        # Names the table the Data Preparation SQL is written against, so a
        # reader recognises their own warehouse object rather than a
        # placeholder.
        "prepared_by": req.prepared_by.strip(),
        "source_table": table_name_from_filename(
            getattr(store.get_meta(owner, ds_id), "filename", "")),
    }
    try:
        if req.format == "pptx":
            from app.engines.deck_builder import build_deck
            from app.engines.kpi_engine import compute_kpis
            data = build_deck(
                df=df, config=pdf_config, domain=domain_name,
                kpis=[c.as_dict() for c in compute_kpis(df, domain_name)],
                executive_summary=exec_summary, findings=findings,
                top_insights=top_insights, recommendations=actions,
                chart_data=chart_data, predictive=predictive,
                forecast=forecast)
        else:
            data = build_pdf(
                df=df, config=pdf_config, profile=profile,
                cleaning_summary=store.cache_get(owner, ds_id,
                                                 "clean_report"),
                stats_report=stats_report, bi_report=bi_report,
                ml_report=ml_report, chart_data=chart_data,
                executive_summary=exec_summary, findings=findings,
                risks=risks, opportunities=opportunities,
                recommendations=actions, top_insights=top_insights,
                attrition=getattr(story_obj, "attrition", None),
                domain=domain_name,
                predictive=predictive, top_cluster=top_cluster,
                driver_chart=driver_chart, risk_heatmap=risk_heatmap,
                avg_salary_k=float(req.avg_salary_k), forecast=forecast,
                governance=governance,
                # Recomputed at build time, not read from a cache: a
                # report that asserts its own data was intact hours ago
                # asserts nothing.
                integrity=store.integrity(owner, ds_id),
            )
    except Exception:
        logger.exception("%s build failed", req.format)
        raise _failed("report") from None

    if skipped:
        logger.warning("report built with sections omitted: %s",
                       ", ".join(skipped))
        _count_skipped(skipped)
    title = " ".join(req.title.split()) or "Data Analysis Report"
    return Built(data, filenames.named(req.client_name, title,
                                       ext=req.format),
                 req.format, title,
                 _about(owner, ds_id, req.client_name, skipped))


def _about(owner: str, ds_id: str, client: str = "",
           skipped: list = ()) -> dict:
    """What the list of reports says besides the title. The file's name is
    kept here because the report outlives the dataset."""
    said = {"dataset": _filename_of(owner, ds_id),
            "client": " ".join(client.split()), "skipped": list(skipped)}
    return {k: v for k, v in said.items() if v}


class HealthPdfRequest(BaseModel):
    # Whose report it is, on the cover and at the head of every page.
    agency_name: Name = ""
    client_name: Name = ""


@router.get("/{ds_id}/health")
def health_summary(ds_id: str, owner: str = Depends(current_owner)):
    """Health score, grade and the niche insight cards as JSON — the same
    content the Health Report PDF renders, for previewing before download."""
    df = _df_or_404(owner, ds_id)
    cached = store.cache_get(owner, ds_id, "health_summary")
    if cached is not None:
        return cached

    from app.engines.health_engine import build_report_payload, compute_health
    from app.engines.story_engine import detect_domain

    health = compute_health(df)
    try:
        domain_name, _ = detect_domain(df)
    except Exception:
        logger.warning("detect_domain failed for health summary", exc_info=True)
        domain_name = "general"
    try:
        payload = build_report_payload(df, domain_name)
    except Exception:
        logger.exception("health report payload failed")
        payload = {"executive_summary": "", "insights": [], "key_findings": [],
                   "risks": [], "opportunities": [], "actions": []}
    summary = {"domain": domain_name, "health": to_jsonable(health),
               **{k: to_jsonable(v) for k, v in payload.items()}}
    store.cache_set(owner, ds_id, "health_summary", summary)
    return summary


@router.post("/{ds_id}/health-pdf",
             dependencies=[Depends(admit("report", "reports"), scope="function")])
def generate_health_pdf(ds_id: str, req: HealthPdfRequest,
                         owner: str = Depends(current_owner)):
    """Client-facing Data Health & Business Insights report (PDF)."""
    with metrics.timed("report.health"):
        built = build_health(owner, ds_id, req)
    return _hand_over(owner, ds_id, "health-report", built)


def build_health(owner: str, ds_id: str, req: HealthPdfRequest,
                 job_id: str = "") -> Built:
    """The health report. The one place it is made, as above."""
    df = _df_or_404(owner, ds_id)
    # Recorded before it is built, with the digest of the data as it
    # stands. A scheduled one says which run it was: it is the report
    # most likely to be read months later.
    store.record_event(owner, ds_id, "report", {
        "format": "health-pdf", "rows": len(df),
        **({"job_id": job_id} if job_id else {})})

    from app.engines.health_engine import build_report_payload, compute_health
    from app.engines.health_pdf_builder import REPORT_TITLE, build_health_pdf
    from app.engines.story_engine import detect_domain

    try:
        domain_name, _ = detect_domain(df)
    except Exception:
        logger.warning("detect_domain failed for health PDF", exc_info=True)
        domain_name = "general"

    try:
        health = compute_health(df)
        payload = build_report_payload(df, domain_name)
        data = build_health_pdf(
            df, domain_name, health, payload["insights"],
            _filename_of(owner, ds_id),
            agency_name=req.agency_name, client_name=req.client_name,
            mark=quota.mark_for(owner),
            executive_summary=payload["executive_summary"],
            key_findings=payload["key_findings"],
            risks=payload["risks"],
            opportunities=payload["opportunities"],
            actions=payload["actions"])
    except Exception:
        logger.exception("health report build failed")
        raise _failed("report") from None

    return Built(data, filenames.named(
        req.client_name or filenames.without_extension(
            _filename_of(owner, ds_id)), "Data Health", ext="pdf"),
        "pdf", REPORT_TITLE, _about(owner, ds_id, req.client_name))
