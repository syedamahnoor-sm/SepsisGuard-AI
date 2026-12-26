"""Synthetic patient time-series generation.

The generative model is deliberately simple and *illustrative*:

1. Each fictional patient gets an age and patient-specific baselines for every signal.
2. Hour-to-hour variation follows an AR(1) process around the baseline, plus a mild
   24-hour (circadian-like) cycle for heart rate and temperature.
3. A configurable fraction of patients "deteriorate": from a random onset hour, signals
   drift towards a pattern loosely resembling sepsis (higher heart rate, respiratory rate,
   temperature, WBC and lactate; lower blood pressure and oxygen saturation).
4. Isolated abnormal readings (artifacts) and missing values are injected at random.
5. The risk label is 1 from ``prediction_horizon_hours`` before onset for deteriorating
   patients, otherwise 0.

None of these distributions, effect sizes or labels are clinically validated. They exist
only to produce data with a plausible shape for software and ML-pipeline development.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sepsis_synth.config import (
    AGE,
    DBP,
    DEFAULT_VALID_RANGES,
    HEART_RATE,
    LAB_COLUMNS,
    LABEL,
    LACTATE,
    MAP,
    MEASURED_COLUMNS,
    PATIENT_ID,
    PATIENT_ID_PREFIX,
    REQUIRED_COLUMNS,
    RESP_RATE,
    SBP,
    SPO2,
    TEMPERATURE,
    TIMESTAMP,
    VITAL_SIGN_COLUMNS,
    WBC,
    GeneratorConfig,
)

# (baseline mean, between-patient SD, AR(1) innovation SD, deterioration shift, decimals)
_SIGNAL_PARAMS: dict[str, tuple[float, float, float, float, int]] = {
    HEART_RATE: (78.0, 8.0, 3.0, 35.0, 0),
    SPO2: (97.5, 1.0, 0.5, -6.0, 0),
    TEMPERATURE: (36.8, 0.25, 0.12, 1.8, 1),
    SBP: (122.0, 12.0, 4.0, -32.0, 0),
    DBP: (76.0, 7.0, 3.0, -18.0, 0),
    RESP_RATE: (16.0, 2.0, 1.0, 10.0, 0),
    WBC: (7.5, 1.8, 0.4, 8.0, 1),
    LACTATE: (1.1, 0.3, 0.1, 3.0, 1),
}

# Ranges from which isolated abnormal readings are drawn: (low band, high band).
_ABNORMAL_BANDS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    HEART_RATE: ((35, 45), (140, 180)),
    SPO2: ((80, 88), (99, 100)),
    TEMPERATURE: ((34.5, 35.5), (39.0, 40.5)),
    SBP: ((70, 85), (170, 200)),
    DBP: ((35, 45), (100, 120)),
    RESP_RATE: ((6, 9), (28, 36)),
    WBC: ((1.5, 3.5), (15.0, 25.0)),
    LACTATE: ((0.3, 0.5), (4.0, 7.0)),
}

_AR_PHI = 0.8
_MIN_PULSE_PRESSURE = 10.0


@dataclass(frozen=True)
class SyntheticDataset:
    """Generated observations plus per-patient ground-truth metadata.

    ``patients`` contains the latent simulation parameters (e.g. deterioration onset) and is
    intended for testing and analysis only; it must not be used as model input.
    """

    observations: pd.DataFrame
    patients: pd.DataFrame
    config: GeneratorConfig
    #: Injected isolated abnormal readings (Phase 4 ground truth for anomaly detection):
    #: one row per (patient_id, timestamp, signal) cell that received an artifact and is
    #: still observed in ``observations``. Hidden metadata - never a model input.
    artifacts: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=[PATIENT_ID, TIMESTAMP, "signal", "value"])
    )


def make_patient_ids(n_patients: int) -> list[str]:
    """Return sequential synthetic IDs such as ``SYN-00001``."""
    return [f"{PATIENT_ID_PREFIX}{i:05d}" for i in range(1, n_patients + 1)]


def compute_map(sbp: np.ndarray, dbp: np.ndarray) -> np.ndarray:
    """Mean arterial pressure approximation: (SBP + 2 * DBP) / 3."""
    return (np.asarray(sbp, dtype=float) + 2.0 * np.asarray(dbp, dtype=float)) / 3.0


def generate_dataset(config: GeneratorConfig | None = None) -> SyntheticDataset:
    """Generate a synthetic dataset according to ``config``.

    Returns:
        A :class:`SyntheticDataset` with a long-format ``observations`` frame (one row per
        patient-hour) and a ``patients`` metadata frame.
    """
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    # Separate, seeded stream for scheduling features (variable lengths, measurement
    # schedules). Keeping it apart leaves the main stream - and therefore Phase 1 output
    # for default settings - unchanged.
    aux_rng = np.random.default_rng([cfg.seed, 2])
    # Third independent stream for Phase 3 realism options, for the same reason.
    p3_rng = np.random.default_rng([cfg.seed, 3])
    n, t = cfg.n_patients, cfg.hours
    hours = np.arange(t)

    ids = make_patient_ids(n)
    ages = rng.integers(cfg.age_range[0], cfg.age_range[1] + 1, size=n)

    if cfg.min_hours is None:
        lengths = np.full(n, t, dtype="int64")
    else:
        lengths = aux_rng.integers(cfg.min_hours, t + 1, size=n)

    # Deterioration assignment and onset hour, drawn from the middle half of the window.
    deteriorates = rng.random(n) < cfg.deterioration_fraction
    onset = _draw_onset(rng, np.full(n, t)).astype(float)
    if cfg.min_hours is not None:
        onset = _draw_onset(aux_rng, lengths).astype(float)
    if cfg.min_onset_hour is not None:
        onset, feasible = _draw_onset_with_floor(p3_rng, lengths, cfg.min_onset_hour)
        deteriorates = deteriorates & feasible
    onset[~deteriorates] = np.nan

    # Ramp from 0 (before onset) to 1 (ramp_hours after onset).
    with np.errstate(invalid="ignore"):
        ramp = np.clip((hours[None, :] - onset[:, None]) / cfg.ramp_hours, 0.0, 1.0)
        if cfg.pre_onset_signal > 0:
            # Gradual pre-onset change: 0 -> pre_onset_signal over pre_onset_hours, then
            # pre_onset_signal -> 1 over ramp_hours after onset (continuous at onset).
            s = cfg.pre_onset_signal
            pre = s * np.clip(
                (hours[None, :] - (onset[:, None] - cfg.pre_onset_hours)) / cfg.pre_onset_hours,
                0.0,
                1.0,
            )
            ramp = np.where(hours[None, :] < onset[:, None], pre, s + (1.0 - s) * ramp)
    ramp = np.nan_to_num(ramp, nan=0.0)

    # Per-patient effect size (overlap between mild deteriorators and stable patients).
    if cfg.effect_variability > 0:
        sigma = cfg.effect_variability
        multiplier = np.exp(p3_rng.normal(-(sigma**2) / 2.0, sigma, size=n))
        ramp = ramp * multiplier[:, None]

    # Non-sepsis-like transient episodes in stable patients (label stays 0).
    confounder_effects, confounder_profile, confounder_type, confounder_start = (
        _confounder_episodes(p3_rng, cfg.confounder_fraction, deteriorates, lengths, t)
    )

    # Mild age effects (illustrative): older patients slightly higher SBP, lower SpO2.
    age_c = (ages - 50) / 10.0
    age_effect = {SBP: 2.0 * age_c, SPO2: -0.2 * age_c, HEART_RATE: -0.5 * age_c}

    circadian = np.sin(2 * np.pi * (hours - 4) / 24.0)
    circadian_amp = {HEART_RATE: 3.0, TEMPERATURE: 0.2}

    signals: dict[str, np.ndarray] = {}
    for col, (mean, between_sd, innov_sd, shift, _dec) in _SIGNAL_PARAMS.items():
        between_sd = between_sd * cfg.baseline_sd_scale
        baseline = mean + rng.normal(0.0, between_sd, size=n) + age_effect.get(col, 0.0)
        noise = np.empty((n, t))
        stationary_sd = innov_sd / np.sqrt(1 - _AR_PHI**2)
        noise[:, 0] = rng.normal(0.0, stationary_sd, size=n)
        innovations = rng.normal(0.0, innov_sd, size=(n, t))
        for h in range(1, t):
            noise[:, h] = _AR_PHI * noise[:, h - 1] + innovations[:, h]
        values = baseline[:, None] + noise + shift * ramp
        values = values + circadian_amp.get(col, 0.0) * circadian[None, :]
        if col in confounder_effects:
            values = values + confounder_effects[col][:, None] * confounder_profile
        signals[col] = values

    # Isolated abnormal readings, independent of deterioration. The masks are only
    # recorded (no extra random draws), so output is unchanged.
    artifact_masks: dict[str, np.ndarray] = {}
    if cfg.abnormal_rate > 0:
        for col in MEASURED_COLUMNS:
            mask = rng.random((n, t)) < cfg.abnormal_rate
            if not mask.any():
                continue
            (lo_band, hi_band) = _ABNORMAL_BANDS[col]
            use_high = rng.random(mask.sum()) < 0.5
            lows = rng.uniform(*lo_band, size=mask.sum())
            highs = rng.uniform(*hi_band, size=mask.sum())
            signals[col][mask] = np.where(use_high, highs, lows)
            artifact_masks[col] = mask

    # Clip to valid ranges and round to realistic precision.
    for col, (*_, decimals) in _SIGNAL_PARAMS.items():
        lo, hi = DEFAULT_VALID_RANGES[col]
        signals[col] = np.round(np.clip(signals[col], lo, hi), decimals)

    # Keep diastolic below systolic.
    signals[DBP] = np.minimum(signals[DBP], signals[SBP] - _MIN_PULSE_PRESSURE)
    signals[DBP] = np.clip(signals[DBP], *DEFAULT_VALID_RANGES[DBP])

    # Missingness (MCAR) on measured signals.
    if cfg.missing_rate > 0:
        for col in MEASURED_COLUMNS:
            mask = rng.random((n, t)) < cfg.missing_rate
            signals[col][mask] = np.nan

    # Measurement schedules: values are only recorded at scheduled hours.
    if cfg.vital_interval_hours > 1:
        unscheduled = (hours % cfg.vital_interval_hours) != 0
        for col in VITAL_SIGN_COLUMNS:
            signals[col][:, unscheduled] = np.nan
    if cfg.lab_interval_hours > 1 or cfg.lab_extra_draw_prob > 0:
        lab_measured = lab_schedule(aux_rng, n, t, cfg.lab_interval_hours, cfg.lab_extra_draw_prob)
        if cfg.state_dependent_lab_prob > 0:
            # Sicker patients get more lab draws (informative missingness). Severity is the
            # latent illness intensity, standing in for what clinicians see at the bedside.
            severity = np.clip(np.maximum(ramp, confounder_profile), 0.0, 1.0)
            lab_measured |= p3_rng.random((n, t)) < cfg.state_dependent_lab_prob * severity
        for col in LAB_COLUMNS:
            signals[col][~lab_measured] = np.nan

    # Artifacts still observed after missingness and measurement schedules.
    in_stay = hours[None, :] < lengths[:, None]
    artifact_rows = []
    timestamps_all = pd.Timestamp(cfg.start_time) + pd.to_timedelta(hours, unit="h")
    for col, mask in artifact_masks.items():
        pi, hi = np.nonzero(mask & ~np.isnan(signals[col]) & in_stay)
        artifact_rows.append(
            pd.DataFrame(
                {
                    PATIENT_ID: np.array(ids, dtype=object)[pi],
                    TIMESTAMP: timestamps_all[hi],
                    "signal": col,
                    "value": signals[col][pi, hi],
                }
            )
        )
    artifacts = (
        pd.concat(artifact_rows, ignore_index=True)
        .sort_values([PATIENT_ID, TIMESTAMP, "signal"])
        .reset_index(drop=True)
        if artifact_rows
        else pd.DataFrame(columns=[PATIENT_ID, TIMESTAMP, "signal", "value"])
    )

    # Derived MAP: missing whenever SBP or DBP is missing.
    signals[MAP] = np.round(compute_map(signals[SBP], signals[DBP]), 0)

    # Labels from the latent trajectory (not from the noisy observed values).
    with np.errstate(invalid="ignore"):
        labels = hours[None, :] >= (onset[:, None] - cfg.prediction_horizon_hours)
    labels = labels & deteriorates[:, None]

    timestamps = pd.Timestamp(cfg.start_time) + pd.to_timedelta(hours, unit="h")
    frame = pd.DataFrame(
        {
            PATIENT_ID: np.repeat(np.array(ids, dtype=object), t),
            AGE: np.repeat(ages, t).astype("int64"),
            TIMESTAMP: np.tile(timestamps.to_numpy(), n),
            **{col: signals[col].reshape(-1) for col in signals},
            LABEL: labels.reshape(-1).astype("int64"),
        }
    )
    frame = frame[list(REQUIRED_COLUMNS)]
    if cfg.min_hours is not None:
        keep = (hours[None, :] < lengths[:, None]).reshape(-1)
        frame = frame[keep].reset_index(drop=True)

    patients = pd.DataFrame(
        {
            PATIENT_ID: ids,
            AGE: ages.astype("int64"),
            "deteriorates": deteriorates,
            "onset_hour": onset,
            "n_hours": lengths.astype("int64"),
            "confounder_type": confounder_type,
            "confounder_start_hour": confounder_start,
        }
    )
    return SyntheticDataset(observations=frame, patients=patients, config=cfg, artifacts=artifacts)


# Non-sepsis-like episode patterns (shift at full intensity). Illustrative only:
#   hypovolaemia-like: tachycardia + hypotension + mild lactate rise, no fever / WBC change
#   inflammatory-only: fever + tachycardia + WBC rise, blood pressure preserved
#   respiratory-only:  desaturation + tachypnoea + mild tachycardia
CONFOUNDER_PATTERNS: dict[str, dict[str, float]] = {
    "hypovolaemia": {HEART_RATE: 25.0, SBP: -25.0, DBP: -12.0, RESP_RATE: 3.0, LACTATE: 1.0},
    "inflammatory": {TEMPERATURE: 1.4, HEART_RATE: 15.0, WBC: 5.0, RESP_RATE: 3.0},
    "respiratory": {SPO2: -6.0, RESP_RATE: 8.0, HEART_RATE: 12.0},
}


def _confounder_episodes(
    rng: np.random.Generator,
    fraction: float,
    deteriorates: np.ndarray,
    lengths: np.ndarray,
    t: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Assign one transient episode to a fraction of non-deteriorating patients.

    Returns per-signal shift arrays, an ``(n, t)`` intensity profile in [0, 1] (rise over
    3 h, plateau, resolve over 3 h; total 6-14 h), and per-patient type/start metadata.
    """
    n = len(deteriorates)
    profile = np.zeros((n, t))
    types = np.array([None] * n, dtype=object)
    starts = np.full(n, np.nan)
    effects: dict[str, np.ndarray] = {}
    if fraction <= 0:
        return effects, profile, types, starts

    eligible = ~deteriorates
    chosen = eligible & (rng.random(n) < fraction)
    names = list(CONFOUNDER_PATTERNS)
    kind = rng.integers(0, len(names), size=n)
    plateau = rng.integers(0, 9, size=n)  # 0-8 h plateau
    start = np.floor(rng.random(n) * np.maximum(lengths - 2, 1)).astype(int)
    hours = np.arange(t)[None, :]
    rise, fall = 3.0, 3.0
    rel = hours - start[:, None]
    up = np.clip(rel / rise, 0.0, 1.0)
    down = np.clip((start[:, None] + rise + plateau[:, None] + fall - hours) / fall, 0.0, 1.0)
    profile = np.where(chosen[:, None], np.minimum(up, down) * (rel >= 0), 0.0)

    for i, name in enumerate(names):
        members = chosen & (kind == i)
        types[members] = name
        for col, shift in CONFOUNDER_PATTERNS[name].items():
            effects.setdefault(col, np.zeros(n))
            effects[col][members] = shift
    starts[chosen] = start[chosen]
    return effects, profile, types, starts


def _draw_onset_with_floor(
    rng: np.random.Generator, lengths: np.ndarray, min_onset: int
) -> tuple[np.ndarray, np.ndarray]:
    """Onset in ``[max(floor(0.25 L), min_onset), max(lo + 1, ceil(0.75 L)))``, capped at L.

    Returns the onset hours (float, NaN where infeasible) and a feasibility mask: a patient
    whose stay ``L`` is not longer than ``min_onset`` cannot have an in-stay onset.
    """
    lengths = np.asarray(lengths)
    lo = np.maximum(np.floor(lengths * 0.25).astype("int64"), min_onset)
    hi = np.minimum(np.maximum(lo + 1, np.ceil(lengths * 0.75).astype("int64")), lengths)
    feasible = lo < lengths
    hi = np.where(feasible, np.maximum(hi, lo + 1), lo + 1)
    onset = rng.integers(lo, hi).astype(float)
    onset[~feasible] = np.nan
    return onset, feasible


def _draw_onset(rng: np.random.Generator, lengths: np.ndarray) -> np.ndarray:
    """Draw an onset hour per patient from the middle half of each patient's window."""
    lengths = np.asarray(lengths)
    lo = np.floor(lengths * 0.25).astype("int64")
    hi = np.maximum(lo + 1, np.ceil(lengths * 0.75).astype("int64"))
    if np.all(lo == lo[0]) and np.all(hi == hi[0]):
        return rng.integers(int(lo[0]), int(hi[0]), size=len(lengths))
    return rng.integers(lo, hi)


def lab_schedule(
    rng: np.random.Generator,
    n_patients: int,
    hours: int,
    interval_hours: int,
    extra_draw_prob: float = 0.0,
) -> np.ndarray:
    """Boolean ``(n_patients, hours)`` mask of hours at which labs are drawn.

    Labs are scheduled every ``interval_hours`` starting at a random per-patient offset in
    ``[0, interval_hours)``, plus independent unscheduled draws with ``extra_draw_prob``.
    """
    offsets = rng.integers(0, interval_hours, size=n_patients)
    grid = np.arange(hours)[None, :]
    scheduled = ((grid - offsets[:, None]) % interval_hours) == 0
    extra = rng.random((n_patients, hours)) < extra_draw_prob
    return scheduled | extra


def generate_patient_data(config: GeneratorConfig | None = None, **overrides) -> pd.DataFrame:
    """Convenience wrapper returning only the observations frame.

    Keyword overrides are applied on top of ``config`` (or the default config), e.g.
    ``generate_patient_data(n_patients=10, seed=1)``.
    """
    if overrides:
        base = config or GeneratorConfig()
        params = {**base.__dict__, **overrides}
        config = GeneratorConfig(**params)
    return generate_dataset(config).observations
