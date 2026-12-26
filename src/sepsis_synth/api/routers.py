"""HTTP routes under ``/api/v1``. Handlers are thin: validate, call a service, return.

Handlers are plain ``def`` functions so FastAPI runs CPU-bound work in its thread pool and
the event loop stays responsive.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Response, status
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse

from sepsis_synth.api import schemas as S  # noqa: N812 - short alias for many models
from sepsis_synth.api.deps import (
    CohortId,
    JobId,
    ModelId,
    Paging,
    PatientId,
    ReportId,
    SessionId,
    State,
    page,
)
from sepsis_synth.api.errors import NotFoundError, UnprocessableError
from sepsis_synth.api.services import dashboard as dashboard_svc
from sepsis_synth.api.services import observations as obs_svc
from sepsis_synth.api.services.physionet import PhysioNetSummary, read_summary
from sepsis_synth.api.services.prediction import DISCLAIMER

router = APIRouter(prefix="/api/v1")
AlertId = Annotated[int, PathParam(ge=1, le=2**63 - 1)]
ERRORS = {
    400: {"description": "Bad request"},
    404: {"description": "Not found"},
    409: {"description": "Conflict"},
    413: {"description": "Limit exceeded"},
    422: {"description": "Validation error"},
    429: {"description": "Capacity exceeded"},
    503: {"description": "Model, data or artifact unavailable"},
}


def _job_response(job, path: str) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        headers={"Location": f"/api/v1/jobs/{job.job_id}"},
        content={
            "job_id": job.job_id,
            "status": job.status,
            "status_url": f"/api/v1/jobs/{job.job_id}",
            "reason": f"{path} for model-agnostic explainers (KNN, SVM) runs as a "
            "background job; poll status_url",
        },
    )


@router.get("/research/physionet", response_model=PhysioNetSummary, tags=["research"])
def physionet_research(state: State) -> PhysioNetSummary:
    """Aggregate research report. Interactive models and patient data remain synthetic."""
    return read_summary(state.settings.physionet_report_dir)


# --- system ---------------------------------------------------------------------------
@router.get("/health", response_model=S.Health, tags=["system"])
def health(state: State):
    """Liveness: the process is running (does not check artifacts)."""
    return {
        "status": "ok",
        "version": state.version,
        "disclaimer": "Educational synthetic-data prototype; not clinically validated.",
    }


@router.get(
    "/ready", response_model=S.Readiness, tags=["system"], responses={503: {"model": S.Readiness}}
)
def ready(state: State):
    """Readiness: storage and at least one verified model available (503 otherwise)."""
    r = state.readiness()
    if r["status"] == "not_ready":
        return JSONResponse(status_code=503, content=r)
    return r


@router.get("/preferences", tags=["system"])
def get_preferences(state: State) -> dict[str, Any]:
    return state.storage.get_preferences()


@router.put("/preferences", tags=["system"], responses=ERRORS)
def put_preferences(body: S.Preferences, state: State) -> dict[str, Any]:
    """Set preferences; ``null`` clears a key. Referenced IDs must exist."""
    values = body.model_dump(exclude_unset=True)
    if values.get("selected_model_id"):
        state.registry.get(values["selected_model_id"])
    if values.get("default_cohort_id"):
        state.cohorts.get(values["default_cohort_id"])
    return state.storage.set_preferences(values)


@router.post("/admin/refresh", tags=["system"], responses=ERRORS)
def refresh(body: S.RefreshRequest, state: State) -> dict[str, Any]:
    """Re-scan the trusted model, text-model and report directories. Requires a JSON
    body (``{}``), so a cross-site page cannot trigger it with a simple request."""
    state.refresh()
    return state.readiness()


# --- models ---------------------------------------------------------------------------
@router.get("/models", tags=["models"])
def list_models(state: State) -> dict[str, Any]:
    items = [e.summary() for e in state.registry.entries()]
    return {
        "items": items,
        "total": len(items),
        "default_model_id": state.registry.default_model_id(),
        "selected_model_id": state.storage.get_preferences().get("selected_model_id"),
    }


@router.get("/models/{model_id}", tags=["models"], responses=ERRORS)
def get_model(
    model_id: ModelId,
    state: State,
    deep_provenance: Annotated[
        bool,
        Query(
            description="Regenerate the training cohort and re-check the split and "
            "every background value (slower)."
        ),
    ] = False,
) -> dict[str, Any]:
    entry = state.registry.get(model_id)
    detail = entry.detail()
    if deep_provenance and entry.provenance.status == "verified":
        detail["provenance"] = entry.deep_provenance()
    return detail


# --- prediction -----------------------------------------------------------------------
@router.post("/predict", response_model=S.PredictionResponse, tags=["prediction"], responses=ERRORS)
def predict(body: S.PredictRequest, state: State):
    """Risk for one observation **without history** (flagged ``single_observation``)."""
    return state.prediction.predict_single(body)


@router.post(
    "/predict/history", response_model=S.PredictionResponse, tags=["prediction"], responses=ERRORS
)
def predict_history(body: S.HistoryPredictRequest, state: State):
    """Causal risk at each timestamp of one patient's history."""
    return state.prediction.predict_history(body)


@router.post("/predict/batch", tags=["prediction"], responses=ERRORS)
def predict_batch(body: S.BatchPredictRequest, state: State) -> dict[str, Any]:
    """Several patients' histories (bounded by max_batch_patients / max_batch_rows)."""
    return state.prediction.predict_batch(body)


# --- cohorts and patients ----------------------------------------------------------------
@router.post(
    "/cohorts/generate",
    status_code=201,
    response_model=S.Cohort,
    tags=["patients"],
    responses=ERRORS,
)
def generate_cohort(body: S.CohortGenerateRequest, state: State):
    """Generate and register a synthetic cohort (stored as its configuration)."""
    return state.cohorts.create(body)


@router.get("/cohorts", tags=["patients"])
def list_cohorts(state: State, p: Paging) -> dict[str, Any]:
    items, total = state.cohorts.list(p.limit, p.offset)
    return page(items, total, p)


@router.get("/cohorts/{cohort_id}", response_model=S.Cohort, tags=["patients"], responses=ERRORS)
def get_cohort(cohort_id: CohortId, state: State):
    return state.cohorts.get(cohort_id)


def _cohort_or_default(state, cohort_id: str | None) -> str:
    cid = cohort_id or state.storage.get_preferences().get("default_cohort_id")
    if cid is None:
        rows, _ = state.storage.list_cohorts(1, 0)
        if not rows:
            raise NotFoundError(
                "no cohort exists; POST /api/v1/cohorts/generate", code="cohort_not_found"
            )
        cid = rows[0]["cohort_id"]
    return cid


CohortQuery = Annotated[
    str | None,
    Query(pattern=S.COHORT_ID_PATTERN, description="Default: preferred or first cohort."),
]


@router.get("/patients", tags=["patients"], responses=ERRORS)
def list_patients(
    state: State,
    p: Paging,
    cohort_id: CohortQuery = None,
    q: Annotated[
        str | None,
        Query(pattern=r"^[A-Za-z0-9-]{1,16}$", description="Patient-ID substring (search)."),
    ] = None,
    min_age: Annotated[int | None, Query(ge=0, le=120)] = None,
    max_age: Annotated[int | None, Query(ge=0, le=120)] = None,
) -> dict[str, Any]:
    if min_age is not None and max_age is not None and min_age > max_age:
        raise UnprocessableError("min_age must not exceed max_age", code="invalid_input")
    cid = _cohort_or_default(state, cohort_id)
    items, total = state.cohorts.patients(cid, p.limit, p.offset, q, min_age, max_age)
    return page(items, total, p, cohort_id=cid)


@router.get("/patients/{patient_id}", tags=["patients"], responses=ERRORS)
def get_patient(
    patient_id: PatientId, state: State, cohort_id: CohortQuery = None
) -> dict[str, Any]:
    """Patient summary. Outcomes are in ``retrospective`` (never model inputs)."""
    return state.cohorts.patient(_cohort_or_default(state, cohort_id), patient_id)


@router.get("/patients/{patient_id}/observations", tags=["patients"], responses=ERRORS)
def patient_observations(
    patient_id: PatientId,
    state: State,
    p: Paging,
    cohort_id: CohortQuery = None,
    include_labels: Annotated[
        bool, Query(description="Also return retrospective labels in a separate object.")
    ] = False,
) -> dict[str, Any]:
    cid = _cohort_or_default(state, cohort_id)
    items, total, labels = state.cohorts.observations(
        cid, patient_id, p.limit, p.offset, include_labels=include_labels
    )
    return page(items, total, p, cohort_id=cid, patient_id=patient_id, retrospective=labels)


@router.get("/patients/{patient_id}/anomalies", tags=["unsupervised"], responses=ERRORS)
def patient_anomalies(
    patient_id: PatientId, state: State, cohort_id: CohortQuery = None
) -> dict[str, Any]:
    """IQR anomaly status per observation, with retrospective injected-artifact flags."""
    cid = _cohort_or_default(state, cohort_id)
    ds = state.cohorts.dataset(cid)
    obs = ds.observations[ds.observations["patient_id"] == patient_id]
    if obs.empty:
        raise NotFoundError(f"patient {patient_id!r} not found in cohort", code="patient_not_found")
    cols = [c for c in obs.columns if c != "risk_label"]
    art = ds.artifacts[ds.artifacts["patient_id"] == patient_id]
    return {"cohort_id": cid, **state.anomaly.score(obs[cols], artifacts=art)}


# --- simulation -----------------------------------------------------------------------
@router.post(
    "/simulations",
    status_code=201,
    response_model=S.SimulationState,
    tags=["simulation"],
    responses=ERRORS,
)
def create_simulation(body: S.SimulationCreate, state: State):
    return state.simulation.create(body)


@router.get("/simulations", tags=["simulation"])
def list_simulations(state: State, p: Paging) -> dict[str, Any]:
    items, total = state.simulation.list(p.limit, p.offset)
    return page(items, total, p)


@router.get(
    "/simulations/{session_id}",
    response_model=S.SimulationState,
    tags=["simulation"],
    responses=ERRORS,
)
def simulation_state(session_id: SessionId, state: State):
    return state.simulation.state(session_id)


@router.post(
    "/simulations/{session_id}/sync",
    response_model=S.SimulationState,
    tags=["simulation"],
    responses=ERRORS,
)
def sync_simulation(session_id: SessionId, state: State):
    """Apply elapsed wall-clock steps of a running session; a no-op otherwise.

    GET requests never advance the replay clock or record alerts; polling clients call
    this while a session is running.
    """
    return state.simulation.sync(session_id)


@router.post(
    "/simulations/{session_id}/step",
    response_model=S.SimulationState,
    tags=["simulation"],
    responses=ERRORS,
)
def step_simulation(session_id: SessionId, body: S.SimulationStep, state: State):
    """Reveal ``steps`` x ``step_hours`` more simulated hours (bounded per request)."""
    return state.simulation.step(session_id, body.steps)


@router.post(
    "/simulations/{session_id}/{action}",
    response_model=S.SimulationState,
    tags=["simulation"],
    responses=ERRORS,
)
def control_simulation(
    session_id: SessionId, action: Literal["start", "pause", "resume", "reset"], state: State
):
    """start/resume run the lazy clock; pause stops it; reset rewinds and clears alerts."""
    return state.simulation.control(session_id, action)


@router.put(
    "/simulations/{session_id}/speed",
    response_model=S.SimulationState,
    tags=["simulation"],
    responses=ERRORS,
)
def simulation_speed(session_id: SessionId, body: S.SimulationSpeed, state: State):
    return state.simulation.set_speed(session_id, body.speed)


@router.delete("/simulations/{session_id}", status_code=204, tags=["simulation"], responses=ERRORS)
def delete_simulation(session_id: SessionId, state: State):
    state.simulation.delete(session_id)
    return Response(status_code=204)


@router.get(
    "/simulations/{session_id}/patients/{patient_id}/observations",
    tags=["simulation"],
    responses=ERRORS,
)
def simulation_observations(
    session_id: SessionId, patient_id: PatientId, state: State, p: Paging
) -> dict[str, Any]:
    """Observations revealed so far (never beyond current_time)."""
    items, total, now = state.simulation.patient_observations(
        session_id, patient_id, p.limit, p.offset
    )
    return page(items, total, p, current_time=now)


@router.get(
    "/simulations/{session_id}/patients/{patient_id}/risk", tags=["simulation"], responses=ERRORS
)
def simulation_risk(session_id: SessionId, patient_id: PatientId, state: State) -> dict[str, Any]:
    return state.simulation.patient_risk(session_id, patient_id)


@router.post(
    "/simulations/{session_id}/patients/{patient_id}/explain", tags=["explain"], responses=ERRORS
)
def simulation_explain(
    session_id: SessionId, patient_id: PatientId, state: State
) -> dict[str, Any]:
    """Explain the current prediction using only revealed observations."""
    s, obs = state.simulation.revealed_history(session_id, patient_id)
    entry, art = state.registry.artifact(s["model_id"])
    cohort = state.cohorts.get(s["cohort_id"])
    return state.explain.explain_history(
        entry, art, obs, patient_id, source_generator=cohort["generator"]
    )


# --- alerts ---------------------------------------------------------------------------
@router.get("/alerts", tags=["alerts"])
def list_alerts(
    state: State,
    p: Paging,
    session_id: Annotated[str | None, Query(pattern=S.SESSION_ID_PATTERN)] = None,
    patient_id: Annotated[str | None, Query(pattern=r"^SYN-\d{5}$")] = None,
    risk_category: Annotated[str | None, Query(pattern=r"^[a-z_]{1,32}$")] = None,
    acknowledged: bool | None = None,
) -> dict[str, Any]:
    items, total = state.storage.list_alerts(
        session_id=session_id,
        patient_id=patient_id,
        risk_category=risk_category,
        acknowledged=acknowledged,
        limit=p.limit,
        offset=p.offset,
    )
    return page([S.Alert(**a).model_dump() for a in items], total, p)


@router.get("/alerts/{alert_id}", response_model=S.Alert, tags=["alerts"], responses=ERRORS)
def get_alert(alert_id: AlertId, state: State):
    a = state.storage.get_alert(alert_id)
    if a is None:
        raise NotFoundError(f"alert {alert_id} not found", code="alert_not_found")
    return a


@router.post(
    "/alerts/{alert_id}/acknowledge", response_model=S.Alert, tags=["alerts"], responses=ERRORS
)
def acknowledge_alert(alert_id: AlertId, body: S.AcknowledgeRequest, state: State):
    """Idempotent: the first acknowledgement time and note are kept."""
    a = state.storage.acknowledge_alert(alert_id, body.note)
    if a is None:
        raise NotFoundError(f"alert {alert_id} not found", code="alert_not_found")
    return a


# --- explanations ------------------------------------------------------------------------
@router.post("/explain/prediction", tags=["explain"], responses=ERRORS)
def explain_prediction(body: S.ExplainPredictionRequest, state: State) -> dict[str, Any]:
    """Schema-6.0 local explanation of one prediction from a patient history."""
    return state.explain.prediction(body)


@router.post(
    "/explain/trajectory", tags=["explain"], responses={**ERRORS, 202: {"model": S.JobAccepted}}
)
def explain_trajectory(body: S.ExplainTrajectoryRequest, state: State):
    kind, value = state.explain.trajectory(body)
    return _job_response(value, "trajectory explanation") if kind == "job" else value


@router.get(
    "/explain/global/{model_id}",
    tags=["explain"],
    responses={**ERRORS, 202: {"model": S.JobAccepted}},
)
def explain_global(model_id: ModelId, state: State):
    """Mean |SHAP| on held-out rows (cached per artifact hash and configuration)."""
    kind, value = state.explain.global_(model_id)
    return _job_response(value, "global explanation") if kind == "job" else value


@router.post("/explain/text", tags=["explain"], responses=ERRORS)
def explain_text(body: S.TextRequest, state: State) -> dict[str, Any]:
    return state.nlp.explain(body)


# --- jobs -----------------------------------------------------------------------------
@router.get("/jobs", tags=["jobs"])
def list_jobs(state: State) -> dict[str, Any]:
    ttl = state.settings.job_ttl_seconds
    items = [j.view(ttl, include_result=False) for j in state.jobs.list()]
    return {
        "items": items,
        "total": len(items),
        "note": "Jobs are in memory only and are lost on restart.",
    }


@router.get("/jobs/{job_id}", response_model=S.Job, tags=["jobs"], responses=ERRORS)
def get_job(job_id: JobId, state: State):
    return state.jobs.get(job_id).view(state.settings.job_ttl_seconds)


@router.delete("/jobs/{job_id}", response_model=S.Job, tags=["jobs"], responses=ERRORS)
def cancel_job(job_id: JobId, state: State):
    return state.jobs.cancel(job_id).view(state.settings.job_ttl_seconds)


# --- NLP ------------------------------------------------------------------------------
@router.get("/nlp/models", tags=["nlp"])
def nlp_models(state: State) -> dict[str, Any]:
    items = state.nlp.models()
    return {"items": items, "total": len(items)}


@router.post("/nlp/classify", tags=["nlp"], responses=ERRORS)
def nlp_classify(body: S.TextRequest, state: State) -> dict[str, Any]:
    return state.nlp.classify(body)


@router.post("/nlp/concepts", tags=["nlp"], responses=ERRORS)
def nlp_concepts(body: S.TextRequest, state: State) -> dict[str, Any]:
    return state.nlp.concepts(body)


@router.post("/nlp/explain", tags=["nlp"], responses=ERRORS)
def nlp_explain(body: S.TextRequest, state: State) -> dict[str, Any]:
    return state.nlp.explain(body)


# --- unsupervised -----------------------------------------------------------------------
UNSUP_SECTIONS = Literal[
    "clustering", "cluster_profiles", "k_selection", "pca", "anomaly", "summary"
]


@router.get(
    "/unsupervised/{section}", tags=["unsupervised"], response_model=S.Envelope, responses=ERRORS
)
def unsupervised_section(
    section: UNSUP_SECTIONS,
    state: State,
    report_id: Annotated[str | None, Query(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")] = None,
):
    """Saved Phase 4 results (latest unsupervised report unless report_id is given).
    Agglomerative clustering and DBSCAN have no prediction for unseen data."""
    rid = report_id or state.reports.latest("unsupervised")
    if rid is None:
        from sepsis_synth.api.services.analytics import envelope

        return envelope(None, section, False, None, "no unsupervised report is available")
    return state.reports.section(rid, section)


@router.get("/anomaly/detector", tags=["unsupervised"])
def anomaly_detector(state: State) -> dict[str, Any]:
    return state.anomaly.info()


@router.post("/anomaly/score", tags=["unsupervised"], responses=ERRORS)
def anomaly_score(body: S.AnomalyRequest, state: State) -> dict[str, Any]:
    """Per-observation status: invalid_observation / statistical_anomaly / within_fences."""
    if len(body.observations) > state.settings.max_history_rows:
        from sepsis_synth.api.errors import LimitExceededError

        raise LimitExceededError(
            f"at most {state.settings.max_history_rows} observations per history"
        )
    df = obs_svc.frame(body.patient_id, body.observations)
    return state.anomaly.score(df)


# --- analytics ------------------------------------------------------------------------
@router.get("/analytics/reports", tags=["analytics"])
def analytics_reports(state: State) -> dict[str, Any]:
    items = state.reports.list()
    return {
        "items": items,
        "total": len(items),
        "supported_schema_versions": ["3.0", "4.0", "5.0", "6.0"],
    }


@router.get(
    "/analytics/reports/{report_id}/{section}",
    response_model=S.Envelope,
    tags=["analytics"],
    responses=ERRORS,
)
def analytics_section(report_id: ReportId, section: str, state: State):
    return state.reports.section(report_id, section)


@router.get(
    "/analytics/models/{model_id}/curves",
    response_model=S.Envelope,
    tags=["analytics"],
    responses=ERRORS,
)
def analytics_curves(model_id: ModelId, state: State):
    """ROC, PR and calibration on the model's held-out test split (needs provenance)."""
    return state.curves.curves(model_id)


@router.get("/dashboard/summary", tags=["dashboard"], responses=ERRORS)
def dashboard(
    state: State,
    session_id: Annotated[str | None, Query(pattern=S.SESSION_ID_PATTERN)] = None,
    model_id: Annotated[str | None, Query(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")] = None,
) -> dict[str, Any]:
    return dashboard_svc.summary(state, session_id, model_id)


@router.get("/disclaimer", tags=["system"])
def disclaimer() -> dict[str, str]:
    return {"disclaimer": DISCLAIMER}


_PUBLIC_LIMITS = (
    "max_request_bytes",
    "max_history_rows",
    "max_batch_patients",
    "max_batch_rows",
    "max_page_size",
    "max_cohort_patients",
    "max_cohort_hours",
    "max_sessions",
    "max_session_patients",
    "max_steps_per_request",
    "max_text_chars",
    "job_queue_size",
    "job_timeout_seconds",
)


@router.get("/limits", tags=["system"])
def limits(state: State) -> dict[str, Any]:
    """Request limits currently enforced by this server, so clients can bound their forms
    instead of hard-coding values. Numbers only (no paths or environment)."""
    from sepsis_synth.config import DEFAULT_VALID_RANGES

    s = state.settings
    return {
        "limits": {name: getattr(s, name) for name in _PUBLIC_LIMITS},
        # Inclusive [min, max] the observation validator accepts for each signal.
        "valid_ranges": {k: [float(lo), float(hi)] for k, (lo, hi) in DEFAULT_VALID_RANGES.items()},
    }
