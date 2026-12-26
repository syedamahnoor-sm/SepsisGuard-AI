"""Configuration objects and column definitions.

All distributions, ranges and thresholds in this package are illustrative choices made
for an educational software project. They are NOT clinically validated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

# --- Column names -----------------------------------------------------------------------

PATIENT_ID = "patient_id"
AGE = "age"
TIMESTAMP = "timestamp"
HEART_RATE = "heart_rate"
SPO2 = "oxygen_saturation"
TEMPERATURE = "temperature"
SBP = "systolic_bp"
DBP = "diastolic_bp"
MAP = "mean_arterial_pressure"
RESP_RATE = "respiratory_rate"
WBC = "wbc_count"
LACTATE = "lactate"
LABEL = "risk_label"

#: Directly "measured" signals that receive noise, abnormal readings and missingness.
MEASURED_COLUMNS: tuple[str, ...] = (
    HEART_RATE,
    SPO2,
    TEMPERATURE,
    SBP,
    DBP,
    RESP_RATE,
    WBC,
    LACTATE,
)

#: Laboratory values (typically measured far less often than vital signs).
LAB_COLUMNS: tuple[str, ...] = (WBC, LACTATE)

#: Bedside vital signs that are directly measured.
VITAL_SIGN_COLUMNS: tuple[str, ...] = tuple(c for c in MEASURED_COLUMNS if c not in LAB_COLUMNS)

#: Time-varying numeric signals (measured plus derived MAP).
VITAL_COLUMNS: tuple[str, ...] = (*MEASURED_COLUMNS, MAP)

#: Columns that may be used as model inputs. Labels, IDs and timestamps are excluded.
FEATURE_COLUMNS: tuple[str, ...] = (AGE, *VITAL_COLUMNS)

#: Identifier / bookkeeping columns that must never be used as features.
KEY_COLUMNS: tuple[str, ...] = (PATIENT_ID, TIMESTAMP)

REQUIRED_COLUMNS: tuple[str, ...] = (PATIENT_ID, AGE, TIMESTAMP, *VITAL_COLUMNS, LABEL)

VALID_LABELS: frozenset[int] = frozenset({0, 1})

PATIENT_ID_PREFIX = "SYN-"
PATIENT_ID_PATTERN = r"^SYN-\d{5}$"

#: Named pre-onset signal strengths used in experiments (fraction of the full
#: deterioration effect present at onset). Illustrative values, not clinical estimates.
SIGNAL_STRENGTHS: dict[str, float] = {"absent": 0.0, "weak": 0.15, "strong": 0.4}

#: Broad "physically plausible" bounds used for clipping generated data and for validation.
#: Values outside these ranges are treated as data errors. Illustrative only.
DEFAULT_VALID_RANGES: dict[str, tuple[float, float]] = {
    AGE: (0, 120),
    HEART_RATE: (20, 250),
    SPO2: (50, 100),
    TEMPERATURE: (30.0, 43.0),
    SBP: (50, 250),
    DBP: (20, 150),
    MAP: (30, 200),
    RESP_RATE: (4, 60),
    WBC: (0.1, 100.0),
    LACTATE: (0.1, 20.0),
}


@dataclass(frozen=True)
class GeneratorConfig:
    """Parameters controlling synthetic data generation.

    Attributes:
        n_patients: Number of fictional patients to generate (>= 1).
        hours: Number of hourly observations per patient (>= 1).
        seed: Random seed; identical configs produce identical data.
        missing_rate: Probability that any measured value is set to missing (0..1).
        abnormal_rate: Probability that any measured value is replaced by an isolated
            abnormal reading (artifact / transient spike), independent of deterioration (0..1).
        deterioration_fraction: Fraction of patients who follow a simulated deterioration
            trajectory (0..1).
        prediction_horizon_hours: Labels turn positive this many hours before the simulated
            deterioration onset, mimicking an "early warning" target.
        ramp_hours: Hours over which deterioration effects ramp to full strength.
        start_time: Timestamp of the first observation for every patient.
        age_range: Inclusive (min, max) age in years.
        vital_interval_hours: Vital signs are recorded every N hours (1 = hourly). Rows
            without a scheduled vital measurement carry missing vital values.
        lab_interval_hours: Laboratory values (WBC, lactate) are scheduled every N hours,
            starting at a random per-patient offset. 1 = hourly (Phase 1 behaviour).
        lab_extra_draw_prob: Probability of an additional unscheduled lab draw in any
            other hour (0..1).
        min_hours: If set, each patient's observation length is drawn uniformly from
            ``[min_hours, hours]``; otherwise every patient has ``hours`` rows.

        pre_onset_signal: Fraction (0..1) of the full deterioration effect already present
            at onset, reached by a linear ramp over the ``pre_onset_hours`` before onset.
            0 (default) means no pre-onset change: signals only move after onset.
        pre_onset_hours: Length of the pre-onset ramp (>= 1).
        effect_variability: Log-normal SD of a per-patient multiplier (mean 1) on all
            deterioration effects. > 0 gives some deteriorating patients mild, overlapping
            trajectories. 0 = identical effect size for everyone.
        baseline_sd_scale: Multiplier on between-patient baseline spread (> 0). > 1 widens
            baseline distributions, increasing overlap between groups.
        confounder_fraction: Fraction (0..1) of non-deteriorating patients who have one
            transient, *non-sepsis-like* episode (hypovolaemia-like, inflammatory-only or
            respiratory-only) that changes vitals/labs but keeps label 0.
        state_dependent_lab_prob: Extra per-hour lab draw probability multiplied by the
            patient's latent illness severity (0..1), i.e. sicker patients get more labs.
            Only applies when lab scheduling is active (``lab_interval_hours > 1`` or
            ``lab_extra_draw_prob > 0``).
        min_onset_hour: If set, onset is never earlier than this hour after admission.
            Patients whose stay is too short to contain such an onset do not deteriorate.

    With the defaults of the scheduling fields (Phase 2) and the Phase 3 fields above,
    generated data is identical to Phase 1 for the same seed: their randomness comes from
    separate seeded streams.
    """

    n_patients: int = 100
    hours: int = 48
    seed: int = 42
    missing_rate: float = 0.05
    abnormal_rate: float = 0.01
    deterioration_fraction: float = 0.3
    prediction_horizon_hours: int = 6
    ramp_hours: int = 12
    start_time: str = "2025-01-01 00:00:00"
    age_range: tuple[int, int] = field(default=(18, 90))
    vital_interval_hours: int = 1
    lab_interval_hours: int = 1
    lab_extra_draw_prob: float = 0.0
    min_hours: int | None = None
    pre_onset_signal: float = 0.0
    pre_onset_hours: int = 12
    effect_variability: float = 0.0
    baseline_sd_scale: float = 1.0
    confounder_fraction: float = 0.0
    state_dependent_lab_prob: float = 0.0
    min_onset_hour: int | None = None

    def __post_init__(self) -> None:
        for name in ("pre_onset_signal", "confounder_fraction", "state_dependent_lab_prob"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if not isinstance(self.pre_onset_hours, int) or self.pre_onset_hours < 1:
            raise ValueError("pre_onset_hours must be an integer >= 1")
        if self.effect_variability < 0:
            raise ValueError("effect_variability must be >= 0")
        if self.baseline_sd_scale <= 0:
            raise ValueError("baseline_sd_scale must be > 0")
        if self.min_onset_hour is not None and (
            not isinstance(self.min_onset_hour, int) or self.min_onset_hour < 0
        ):
            raise ValueError("min_onset_hour must be a non-negative integer")
        for name in ("vital_interval_hours", "lab_interval_hours"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        if not 0.0 <= self.lab_extra_draw_prob <= 1.0:
            raise ValueError("lab_extra_draw_prob must be between 0 and 1")
        if self.min_hours is not None and (
            not isinstance(self.min_hours, int) or not 1 <= self.min_hours <= self.hours
        ):
            raise ValueError("min_hours must be an integer with 1 <= min_hours <= hours")
        if not isinstance(self.n_patients, int) or self.n_patients < 1:
            raise ValueError("n_patients must be an integer >= 1")
        if self.n_patients > 99_999:
            raise ValueError("n_patients must be <= 99999 (5-digit synthetic IDs)")
        if not isinstance(self.hours, int) or self.hours < 1:
            raise ValueError("hours must be an integer >= 1")
        for name in ("missing_rate", "abnormal_rate", "deterioration_fraction"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if self.prediction_horizon_hours < 0:
            raise ValueError("prediction_horizon_hours must be >= 0")
        if self.ramp_hours < 1:
            raise ValueError("ramp_hours must be >= 1")
        lo, hi = self.age_range
        if not (0 <= lo <= hi <= 120):
            raise ValueError("age_range must satisfy 0 <= min <= max <= 120")
        try:
            pd.Timestamp(self.start_time)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"start_time is not a valid timestamp: {self.start_time!r}") from exc
