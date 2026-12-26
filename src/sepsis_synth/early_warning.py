"""Patient-level early-warning evaluation with alert thresholds and cooldowns.

The hidden onset time is used **only here, for evaluation**. It is never a model input.

Definitions (``M`` = largest early window, default 12 h; times are per patient):

* **Alert**: a row whose probability is ``>= threshold``, issued only if at least
  ``cooldown_hours`` have passed since that patient's previous *issued* alert.
  Rows above threshold during a cooldown are suppressed.
* **Event patient**: ``deteriorates`` is true and the onset falls inside the observed
  stay (admission <= onset <= last observation). Every other patient is a non-event
  patient.
* **Admission** is the patient's first timestamp in the prediction frame. Onset time is
  ``admission + onset_hour`` hours. The frame must therefore start at each patient's
  admission, as generated data does. If the leading rows are dropped, onset shifts later
  and every timing metric is wrong.
* **Pre-onset (early) alert**: an alert in ``[onset - M, onset)``.
* **Post-onset detection**: an alert at or after onset.
* **Detected (patient level)**: the event patient has at least one alert in
  ``[onset - M, end of stay]``.
* **Pre-onset detected**: at least one alert in ``[onset - M, onset)``.
* **Detected within W h**: at least one alert in ``[onset - W, onset)`` for each W in
  ``windows``.
* **Lead time**: ``onset - first pre-onset alert``, in hours. Defined only for pre-onset
  detected patients.
* **Detection delay**: ``first alert at/after onset - onset``, in hours, for patients
  detected only after onset.
* **Missed event**: an event patient with no alert in ``[onset - M, end of stay]``.
* **False alert**: any alert in a non-event patient, or an alert in an event patient
  more than ``M`` hours before onset (too early to be attributable).
* **False alerts per patient-day**: false alerts divided by false-alert exposure. Exposure
  is the full observed duration (last - first + 1 h) for non-event patients, plus
  ``max(0, (onset - M) - admission)`` for event patients. Undefined (None) when exposure
  is 0. Because cooldown is applied before scoring, a too-early (false) alert can
  suppress alerts that would have fallen inside the early window. The event may then
  count as missed. This is intentional: the cooldown models what a clinician would
  actually see.
* **Short lookback**: event patients whose ``onset - admission < W``. Their W-hour early
  window is truncated by admission, and they are counted per window.

Rates are None when their denominator is zero (for example, no event patients).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sepsis_synth.config import PATIENT_ID, TIMESTAMP

PROBABILITY = "probability"
ALERT = "alert"
_HOUR = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class AlertPolicy:
    """Alerting rule: probability threshold plus per-patient cooldown (hours)."""

    threshold: float
    cooldown_hours: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if self.cooldown_hours < 0:
            raise ValueError("cooldown_hours must be >= 0")


def generate_alerts(predictions: pd.DataFrame, policy: AlertPolicy) -> pd.DataFrame:
    """Add a boolean ``alert`` column according to ``policy``.

    ``predictions`` needs ``patient_id``, ``timestamp`` and ``probability``. The result is
    sorted by ``(patient_id, timestamp)``.
    """
    missing = [c for c in (PATIENT_ID, TIMESTAMP, PROBABILITY) if c not in predictions]
    if missing:
        raise KeyError(f"predictions missing columns: {missing}")
    df = predictions.sort_values([PATIENT_ID, TIMESTAMP], kind="stable").reset_index(drop=True)
    above = df[PROBABILITY].to_numpy() >= policy.threshold
    times = df[TIMESTAMP].to_numpy()
    pids = df[PATIENT_ID].to_numpy()
    cooldown = np.timedelta64(round(policy.cooldown_hours * 3600), "s")
    alerts = np.zeros(len(df), dtype=bool)
    last_pid = None
    last_alert = None
    for i in range(len(df)):
        if pids[i] != last_pid:
            last_pid, last_alert = pids[i], None
        if above[i] and (last_alert is None or times[i] - last_alert >= cooldown):
            alerts[i] = True
            last_alert = times[i]
    df[ALERT] = alerts
    return df


def evaluate_early_warning(
    alerts: pd.DataFrame,
    patients: pd.DataFrame,
    *,
    windows: Sequence[int] = (3, 6, 12),
) -> dict[str, Any]:
    """Compute patient-level early-warning metrics (see the module docstring).

    Args:
        alerts: Output of :func:`generate_alerts`.
        patients: One row per patient with ``patient_id``, ``deteriorates`` and
            ``onset_hour`` (NaN for no event). Only patients in ``alerts`` are evaluated.
        windows: Early-warning windows in hours. The largest one defines ``M``.
    """
    if not windows or any(w <= 0 for w in windows):
        raise ValueError("windows must be positive")
    need = [c for c in (PATIENT_ID, "deteriorates", "onset_hour") if c not in patients]
    if need:
        raise KeyError(f"patients frame missing columns: {need}")
    if ALERT not in alerts:
        raise KeyError("alerts frame has no 'alert' column; call generate_alerts first")
    windows = sorted(int(w) for w in windows)
    max_window = pd.Timedelta(hours=max(windows))

    meta = patients.set_index(PATIENT_ID)
    unknown = set(alerts[PATIENT_ID].unique()) - set(meta.index)
    if unknown:
        raise KeyError(f"{len(unknown)} patient(s) in predictions lack metadata")

    n_event = n_nonevent = 0
    detected = pre_detected = missed = 0
    within = dict.fromkeys(windows, 0)
    short_lookback = dict.fromkeys(windows, 0)
    lead_times: list[float] = []
    delays: list[float] = []
    false_alerts = 0
    nonevent_with_false_alert = 0
    exposure_hours = 0.0
    total_hours = 0.0
    n_alerts = int(alerts[ALERT].sum())

    for pid, grp in alerts.groupby(PATIENT_ID, sort=True):
        times = grp[TIMESTAMP]
        admission, last = times.min(), times.max()
        stay_hours = (last - admission) / _HOUR + 1.0
        total_hours += stay_hours
        alert_times = times[grp[ALERT].to_numpy()]
        row = meta.loc[pid]
        onset_hour = row["onset_hour"]
        has_onset = bool(row["deteriorates"]) and pd.notna(onset_hour)
        onset = admission + pd.Timedelta(hours=float(onset_hour)) if has_onset else None
        is_event = has_onset and admission <= onset <= last

        if not is_event:
            n_nonevent += 1
            false_alerts += len(alert_times)
            nonevent_with_false_alert += int(len(alert_times) > 0)
            exposure_hours += stay_hours
            continue

        n_event += 1
        start = onset - max_window
        early = alert_times[(alert_times >= start) & (alert_times < onset)]
        post = alert_times[alert_times >= onset]
        too_early = alert_times[alert_times < start]
        false_alerts += len(too_early)
        exposure_hours += max(0.0, (start - admission) / _HOUR)
        for w in windows:
            if (onset - admission) < pd.Timedelta(hours=w):
                short_lookback[w] += 1
            if (early >= onset - pd.Timedelta(hours=w)).any():
                within[w] += 1
        if len(early):
            pre_detected += 1
            detected += 1
            lead_times.append(float((onset - early.min()) / _HOUR))
        elif len(post):
            detected += 1
            delays.append(float((post.min() - onset) / _HOUR))
        else:
            missed += 1

    def rate(num: int, den: int) -> float | None:
        return float(num / den) if den else None

    def summary(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
        arr = np.asarray(values)
        return {
            "n": len(arr),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    exposure_days = exposure_hours / 24.0
    return {
        "n_patients": n_event + n_nonevent,
        "n_event_patients": n_event,
        "n_non_event_patients": n_nonevent,
        "n_alerts": n_alerts,
        "max_early_window_hours": max(windows),
        "patient_detection_rate": rate(detected, n_event),
        "pre_onset_detection_rate": rate(pre_detected, n_event),
        "post_onset_only_detection_rate": rate(detected - pre_detected, n_event),
        "detection_within_window": {f"{w}h": rate(within[w], n_event) for w in windows},
        "event_patients_with_short_lookback": {f"{w}h": short_lookback[w] for w in windows},
        "missed_events": missed,
        "missed_event_rate": rate(missed, n_event),
        "lead_time_hours": summary(lead_times),
        "lead_time_values_hours": sorted(lead_times),
        "post_onset_detection_delay_hours": summary(delays),
        "false_alerts": false_alerts,
        "false_alert_exposure_patient_days": exposure_days,
        "false_alerts_per_patient_day": (false_alerts / exposure_days) if exposure_days else None,
        "non_event_patients_with_false_alert_rate": rate(nonevent_with_false_alert, n_nonevent),
        "alerts_per_patient_day": (n_alerts / (total_hours / 24.0)) if total_hours else None,
    }


def early_warning_report(
    predictions: pd.DataFrame,
    patients: pd.DataFrame,
    policy: AlertPolicy,
    windows: Sequence[int] = (3, 6, 12),
) -> dict[str, Any]:
    """Generate alerts and evaluate them; includes the policy in the result."""
    alerts = generate_alerts(predictions, policy)
    out = evaluate_early_warning(alerts, patients, windows=windows)
    out["policy"] = {"threshold": policy.threshold, "cooldown_hours": policy.cooldown_hours}
    return out
