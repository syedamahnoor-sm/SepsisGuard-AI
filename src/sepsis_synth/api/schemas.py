"""Pydantic request and response models (OpenAPI source of truth).

Requests are strict: unknown fields are rejected, numbers must be finite, and every
vital-sign key must be present on each observation (``null`` explicitly marks a missing
measurement - nothing is silently defaulted). Hard caps here bound parsing; the tighter
configurable limits in :class:`~sepsis_synth.api.config.Settings` are enforced by the
services (HTTP 413).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictStr, field_validator

from sepsis_synth.config import PATIENT_ID_PATTERN

HARD_MAX_ROWS = 20_000
HARD_MAX_PATIENTS = 500
HARD_MAX_TEXT = 20_000
MODEL_ID_FIELD = Field(
    None,
    pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$",
    description="Registry model ID; omitted = preferred/default model.",
)
COHORT_ID_PATTERN = r"^coh-[0-9a-f]{12}$"
SESSION_ID_PATTERN = r"^sim-[0-9a-f]{16}$"
JOB_ID_PATTERN = r"^job-[0-9a-f]{16}$"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def _to_naive_utc(v: datetime) -> datetime:
    """Timezone-aware values are converted to UTC and made naive (the data's convention)."""
    return v.astimezone(UTC).replace(tzinfo=None) if v.tzinfo is not None else v


NaiveUTC = Annotated[datetime, AfterValidator(_to_naive_utc)]


# --- shared ----------------------------------------------------------------------------
class Observation(Strict):
    """One timestamped observation. All signal keys are required; use ``null`` for a
    measurement that was not taken. Timezone-aware timestamps are converted to UTC."""

    timestamp: NaiveUTC
    age: float = Field(..., description="Years (validated range 0-120).")
    heart_rate: float | None
    oxygen_saturation: float | None
    temperature: float | None
    systolic_bp: float | None
    diastolic_bp: float | None
    respiratory_rate: float | None
    wbc_count: float | None
    lactate: float | None
    mean_arterial_pressure: float | None


class PatientHistory(Strict):
    patient_id: StrictStr = Field(
        ..., pattern=PATIENT_ID_PATTERN, description="Synthetic identifier SYN-NNNNN."
    )
    observations: list[Observation] = Field(..., min_length=1, max_length=HARD_MAX_ROWS)


class Page(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[Any]


class Issue(BaseModel):
    severity: Literal["error", "warning"]
    check: str
    message: str
    column: str | None = None
    count: int | None = None


# --- health ----------------------------------------------------------------------------
class Health(BaseModel):
    status: Literal["ok"]
    version: str
    disclaimer: str


class Readiness(BaseModel):
    status: Literal["ready", "degraded", "not_ready"]
    components: dict[str, Any]


# --- predictions -----------------------------------------------------------------------
class PredictRequest(Strict):
    model_id: str | None = MODEL_ID_FIELD
    patient_id: StrictStr | None = Field(None, pattern=PATIENT_ID_PATTERN)
    observation: Observation


class HistoryPredictRequest(PatientHistory):
    model_id: str | None = MODEL_ID_FIELD
    output: Literal["all", "last"] = Field(
        "all", description="'all' = one causal prediction per timestamp; 'last' = latest only."
    )


class BatchPredictRequest(Strict):
    model_id: str | None = MODEL_ID_FIELD
    patients: list[PatientHistory] = Field(..., min_length=1, max_length=HARD_MAX_PATIENTS)
    output: Literal["all", "last"] = "last"


class PredictionPoint(BaseModel):
    timestamp: datetime
    probability: float = Field(..., description="Calibrated model probability (0-1).")
    risk_category: str
    above_threshold: bool


class ModelRef(BaseModel):
    model_id: str
    algorithm: str
    version: str
    artifact_sha256: str
    threshold: float
    calibration: dict[str, Any] | None
    risk_bands: list[dict[str, Any]] | None
    provenance_status: str


class PatientPrediction(BaseModel):
    patient_id: str | None
    history: dict[str, Any]
    predictions: list[PredictionPoint]
    validation_warnings: list[Issue]
    warnings: list[str]


class PredictionResponse(BaseModel):
    model: ModelRef
    result: PatientPrediction
    disclaimer: str


class BatchPredictionResponse(BaseModel):
    model: ModelRef
    results: list[PatientPrediction]
    n_patients: int
    n_rows: int
    disclaimer: str


# --- cohorts / patients ----------------------------------------------------------------
class CohortGenerateRequest(Strict):
    name: StrictStr = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9 _.-]+$")
    n_patients: int = Field(..., ge=1, le=HARD_MAX_PATIENTS)
    hours: int = Field(48, ge=6, le=240)
    seed: int = Field(..., ge=0, le=2**31 - 1)
    deterioration_fraction: float = Field(0.3, ge=0, le=1)
    missing_rate: float = Field(0.05, ge=0, le=0.5)
    abnormal_rate: float = Field(0.01, ge=0, le=0.1)
    pre_onset_signal: float = Field(0.15, ge=0, le=1)


class Cohort(BaseModel):
    cohort_id: str
    name: str
    generator: dict[str, Any]
    fingerprint: str
    n_patients: int
    n_observations: int
    created_at: str
    training_overlap: list[str] = Field(
        default_factory=list,
        description="Model IDs whose training data came from this exact cohort definition.",
    )


class PatientSummary(BaseModel):
    patient_id: str
    age: int
    n_observations: int
    first_timestamp: datetime
    last_timestamp: datetime


# --- simulation ------------------------------------------------------------------------
class SimulationCreate(Strict):
    cohort_id: StrictStr = Field(..., pattern=COHORT_ID_PATTERN)
    model_id: str | None = MODEL_ID_FIELD
    patient_ids: list[StrictStr] | None = Field(None, min_length=1, max_length=100)
    n_patients: int | None = Field(None, ge=1, le=100)
    step_hours: int = Field(1, ge=1, le=6, description="Simulated hours revealed per step.")
    speed: float = Field(
        1.0, gt=0, le=60, description="Simulated hours per wall-clock second while running."
    )
    cooldown_hours: float = Field(6.0, ge=0, le=48)
    threshold: float | None = Field(
        None, ge=0, le=1, description="Alert threshold; default = model threshold."
    )

    @field_validator("patient_ids")
    @classmethod
    def _ids(cls, v):
        if v is None:
            return v
        import re

        bad = [p for p in v if not re.fullmatch(PATIENT_ID_PATTERN, p)]
        if bad:
            raise ValueError("patient_ids must match SYN-NNNNN")
        if len(set(v)) != len(v):
            raise ValueError("patient_ids must be unique")
        return v


class SimulationStep(Strict):
    steps: int = Field(1, ge=1, le=1000)


class SimulationSpeed(Strict):
    speed: float = Field(..., gt=0, le=60)


class SimulationState(BaseModel):
    session_id: str
    cohort_id: str
    model: dict[str, Any]
    status: Literal["paused", "running", "completed"]
    start_time: datetime
    end_time: datetime
    current_time: datetime | None = Field(
        ..., description="Latest revealed simulated time (null before the first step)."
    )
    step_hours: int
    speed: float
    alert_policy: dict[str, Any]
    patients: list[dict[str, Any]]
    alerts: dict[str, Any]
    progress: float
    clock: dict[str, Any] = Field(
        default_factory=dict,
        description="Read-only: pending_steps of elapsed wall-clock time not yet applied; "
        "sync_required is true when POST /simulations/{id}/sync would advance the replay.",
    )
    notes: list[str]
    disclaimer: str


# --- alerts ----------------------------------------------------------------------------
class Alert(BaseModel):
    alert_id: int
    session_id: str
    patient_id: str
    model_id: str
    model_version: str
    observation_time: str
    probability: float
    threshold: float
    risk_category: str
    created_at: str
    acknowledged_at: str | None
    acknowledged_note: str | None
    kind: Literal["model_risk_alert"] = "model_risk_alert"
    note: str = (
        "Model risk alert from synthetic data; not a diagnosis and not a treatment recommendation."
    )


class AcknowledgeRequest(Strict):
    note: StrictStr | None = Field(None, max_length=500)


# --- explanations / NLP -----------------------------------------------------------------
class ExplainPredictionRequest(PatientHistory):
    model_id: str | None = MODEL_ID_FIELD
    timestamp: NaiveUTC | None = Field(
        None, description="Explain the prediction at this time (default: last observation)."
    )
    top_k: int = Field(8, ge=1, le=30)


class ExplainTrajectoryRequest(PatientHistory):
    model_id: str | None = MODEL_ID_FIELD
    until: NaiveUTC | None = None
    cooldown_hours: float = Field(6.0, ge=0, le=48)
    n_features: int = Field(10, ge=1, le=30)


class TextRequest(Strict):
    text: StrictStr = Field(..., max_length=HARD_MAX_TEXT)
    model_id: str | None = MODEL_ID_FIELD
    top_k: int = Field(8, ge=1, le=30)


class JobAccepted(BaseModel):
    job_id: str
    status: str
    status_url: str
    reason: str


class Job(BaseModel):
    job_id: str
    kind: str
    status: Literal["pending", "running", "completed", "failed", "cancelled"]
    progress: float | None
    created_at: str
    started_at: str | None
    finished_at: str | None
    expires_at: str | None
    error: str | None
    result: Any | None = None
    still_executing: bool = Field(
        False,
        description="True when the job was marked failed/cancelled but its computation has "
        "not returned yet; it still occupies a job slot until it does.",
    )


class RefreshRequest(Strict):
    """Empty JSON object; requiring a JSON body forces a CORS preflight cross-site."""


class Preferences(Strict):
    selected_model_id: str | None = MODEL_ID_FIELD
    default_cohort_id: StrictStr | None = Field(None, pattern=COHORT_ID_PATTERN)
    page_size: int | None = Field(None, ge=1, le=200)


class AnomalyRequest(PatientHistory):
    pass


class Envelope(BaseModel):
    """Analytics envelope: ``available`` false means the data does not exist (never
    zero-filled); ``reason`` says why."""

    report_id: str | None
    report_type: str | None
    schema_version: str | None
    created_at: str | None
    section: str
    available: bool
    reason: str | None = None
    data: Any | None = None
    notes: list[str] = Field(default_factory=list)
    disclaimer: str
