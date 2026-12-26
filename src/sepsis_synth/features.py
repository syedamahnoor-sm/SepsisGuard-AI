"""Causal temporal feature engineering.

Every feature for a row at time ``t`` is computed **only from that patient's
observations at or before ``t``**. No future readings, no labels and no latent simulation
parameters (such as deterioration onset) are used. Rolling windows are time-based and
right-closed, i.e. a ``w``-hour window at ``t`` covers ``(t - w h, t]``.

Feature families (per signal ``<col>``):

* ``<col>_last``: most recent observed value (forward fill within patient)
* ``<col>_delta``: current observation minus the previous observed value
* ``<col>_{mean,min,max,std}_<w>h``: rolling statistics over observed values
* ``<col>_trend_<w>h``: least-squares slope (units per hour) over the trend window
* ``<col>_hours_since``: hours since the last observed value (see ``never_observed_fill``)
* ``<col>_missing``: 1 if the current value is missing
* ``<col>_count``: cumulative number of observed values so far

Plus static/time features ``age`` and ``hours_since_admission``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sepsis_synth.config import AGE, LABEL, PATIENT_ID, TIMESTAMP, VITAL_COLUMNS

ROLLING_STATS: tuple[str, ...] = ("mean", "min", "max", "std")
NON_FEATURE_COLUMNS: frozenset[str] = frozenset({PATIENT_ID, TIMESTAMP, LABEL})
HOURS_SINCE_ADMISSION = "hours_since_admission"


@dataclass(frozen=True)
class FeatureConfig:
    """Options for :func:`build_features`.

    Attributes:
        columns: Time-varying signals to derive features from.
        windows: Rolling window lengths in hours.
        rolling_stats: Subset of ``("mean", "min", "max", "std")``.
        trend_window: Window (hours) for the least-squares trend slope (>= 2).
        include_*: Toggle feature families.
    """

    columns: tuple[str, ...] = VITAL_COLUMNS
    windows: tuple[int, ...] = (3, 6, 12)
    rolling_stats: tuple[str, ...] = ROLLING_STATS
    trend_window: int = 6
    include_last_value: bool = True
    include_delta: bool = True
    include_trend: bool = True
    include_time_since: bool = True
    include_missing_indicators: bool = True
    include_counts: bool = True
    include_static: bool = True

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValueError("at least one column is required")
        forbidden = NON_FEATURE_COLUMNS.intersection(self.columns)
        if forbidden:
            raise ValueError(f"columns {sorted(forbidden)} cannot be used as feature sources")
        if any(not isinstance(w, int) or w < 1 for w in self.windows):
            raise ValueError("windows must be positive integers (hours)")
        if len(set(self.windows)) != len(self.windows):
            raise ValueError("windows must be unique")
        unknown = set(self.rolling_stats) - set(ROLLING_STATS)
        if unknown:
            raise ValueError(f"unknown rolling stats: {sorted(unknown)}")
        if not isinstance(self.trend_window, int) or self.trend_window < 2:
            raise ValueError("trend_window must be an integer >= 2")

    def to_dict(self) -> dict:
        return {
            "columns": list(self.columns),
            "windows": list(self.windows),
            "rolling_stats": list(self.rolling_stats),
            "trend_window": self.trend_window,
            "include_last_value": self.include_last_value,
            "include_delta": self.include_delta,
            "include_trend": self.include_trend,
            "include_time_since": self.include_time_since,
            "include_missing_indicators": self.include_missing_indicators,
            "include_counts": self.include_counts,
            "include_static": self.include_static,
        }


def get_feature_columns(features: pd.DataFrame) -> list[str]:
    """All columns of a feature frame except patient ID, timestamp and label."""
    return [c for c in features.columns if c not in NON_FEATURE_COLUMNS]


def build_features(df: pd.DataFrame, config: FeatureConfig | None = None) -> pd.DataFrame:
    """Build causal temporal features from a long-format observation frame.

    Args:
        df: Observations with ``patient_id``, ``timestamp`` and the configured signal
            columns (plus ``age`` if static features are enabled). ``risk_label`` is
            carried through unchanged if present but is never used to compute features.
        config: Feature options; defaults to :class:`FeatureConfig`.

    Returns:
        A frame sorted by ``(patient_id, timestamp)`` containing ``patient_id``,
        ``timestamp``, the feature columns and (if present) ``risk_label``.
    """
    cfg = config or FeatureConfig()
    cols = list(cfg.columns)
    required = [PATIENT_ID, TIMESTAMP, *cols] + ([AGE] if cfg.include_static else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"frame is missing columns: {missing}")
    if not pd.api.types.is_datetime64_any_dtype(df[TIMESTAMP]):
        raise TypeError("timestamp column must be datetime64")
    if df[TIMESTAMP].isna().any() or df[PATIENT_ID].isna().any():
        raise ValueError("patient_id and timestamp must not contain missing values")
    if df.duplicated([PATIENT_ID, TIMESTAMP]).any():
        raise ValueError("duplicate (patient_id, timestamp) rows; deduplicate first")

    data = df.sort_values([PATIENT_ID, TIMESTAMP], kind="stable").reset_index(drop=True)
    pid = data[PATIENT_ID]
    values = data[cols].astype(float)
    group = values.groupby(pid, sort=False)
    elapsed = (
        data[TIMESTAMP] - data.groupby(PATIENT_ID, sort=False)[TIMESTAMP].transform("min")
    ) / (pd.Timedelta(hours=1))
    elapsed = elapsed.astype(float)

    out: dict[str, pd.Series | np.ndarray] = {
        PATIENT_ID: data[PATIENT_ID],
        TIMESTAMP: data[TIMESTAMP],
    }
    if cfg.include_static:
        out[AGE] = data[AGE].astype(float)
        out[HOURS_SINCE_ADMISSION] = elapsed

    observed = values.notna()
    last = group.ffill()

    if cfg.include_last_value:
        for c in cols:
            out[f"{c}_last"] = last[c]

    if cfg.include_delta:
        previous = last.groupby(pid, sort=False).shift(1)
        delta = values - previous
        for c in cols:
            out[f"{c}_delta"] = delta[c]

    if cfg.include_time_since:
        obs_time = pd.DataFrame({c: elapsed.where(observed[c]) for c in cols})
        last_obs_time = obs_time.groupby(pid, sort=False).ffill()
        since = (-last_obs_time).add(elapsed, axis=0)
        # Never observed so far: use (hours since admission + 1), i.e. "longer than the stay".
        for c in cols:
            out[f"{c}_hours_since"] = since[c].fillna(elapsed + 1.0)

    if cfg.include_missing_indicators:
        for c in cols:
            out[f"{c}_missing"] = (~observed[c]).astype("int8")

    if cfg.include_counts:
        counts = observed.astype("int64").groupby(pid, sort=False).cumsum()
        for c in cols:
            out[f"{c}_count"] = counts[c]

    if cfg.rolling_stats:
        indexed = values.set_index(data[TIMESTAMP])
        for w in cfg.windows:
            roll = indexed.groupby(pid.to_numpy(), sort=False).rolling(f"{w}h", min_periods=1)
            for stat in cfg.rolling_stats:
                result = getattr(roll, stat)()
                if len(result) != len(data):  # pragma: no cover - defensive
                    raise RuntimeError("rolling result misaligned")
                for c in cols:
                    out[f"{c}_{stat}_{w}h"] = result[c].to_numpy()

    if cfg.include_trend:
        slopes = _rolling_slope(values, elapsed, pid, data[TIMESTAMP], cfg.trend_window)
        for c in cols:
            out[f"{c}_trend_{cfg.trend_window}h"] = slopes[c]

    if LABEL in data.columns:
        out[LABEL] = data[LABEL]
    return pd.DataFrame(out)


def _rolling_slope(
    values: pd.DataFrame,
    elapsed: pd.Series,
    pid: pd.Series,
    timestamps: pd.Series,
    window: int,
) -> pd.DataFrame:
    """Least-squares slope of each column vs time over a trailing time window.

    Uses rolling sums of observed points only. NaN when fewer than two observations
    (or all observations at the same time) fall in the window.
    """
    cols = list(values.columns)
    mask = values.notna().astype(float)
    x0 = values.fillna(0.0)
    t = elapsed.to_numpy()[:, None]
    parts = {
        "n": mask,
        "st": mask * t,
        "sx": x0,
        "stx": x0 * t,
        "stt": mask * t * t,
    }
    stacked = pd.concat(parts, axis=1)
    stacked.columns = [f"{k}|{c}" for k, c in stacked.columns]
    stacked.index = timestamps.to_numpy()
    sums = (
        stacked.groupby(pid.to_numpy(), sort=False)
        .rolling(f"{window}h", min_periods=1)
        .sum()
        .to_numpy()
    )
    sums = pd.DataFrame(sums, columns=stacked.columns)
    result = {}
    for c in cols:
        n, st, sx = sums[f"n|{c}"], sums[f"st|{c}"], sums[f"sx|{c}"]
        stx, stt = sums[f"stx|{c}"], sums[f"stt|{c}"]
        denom = n * stt - st**2
        valid = (n >= 2) & (denom > 1e-9)
        slope = (n * stx - st * sx) / denom.where(valid)
        result[c] = slope.where(valid).to_numpy()
    return pd.DataFrame(result, columns=cols)


def feature_frame_for_columns(
    features: pd.DataFrame, columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Return only feature columns (optionally a subset), never keys or labels."""
    cols = get_feature_columns(features) if columns is None else list(columns)
    bad = NON_FEATURE_COLUMNS.intersection(cols)
    if bad:
        raise ValueError(f"columns {sorted(bad)} must not be used as features")
    return features[cols]
