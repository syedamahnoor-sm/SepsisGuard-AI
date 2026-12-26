"""Phase 3 generator options: pre-onset signal, overlap, confounders, state-dependent labs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import (
    GeneratorConfig,
    generate_dataset,
    generate_patient_data,
    validate_dataframe,
)
from sepsis_synth.config import SIGNAL_STRENGTHS

# Noise-free of artifacts/missingness so differences come only from the option under test.
BASE = dict(n_patients=120, hours=36, seed=8, missing_rate=0.0, abnormal_rate=0.0)


def _with_hours(ds):
    obs = ds.observations.merge(ds.patients.drop(columns="age"), on="patient_id")
    obs["hour"] = (obs["timestamp"] - obs["timestamp"].min()) / pd.Timedelta(hours=1)
    return obs


def test_phase3_defaults_match_implicit():
    a = generate_patient_data(GeneratorConfig(**BASE))
    b = generate_patient_data(
        GeneratorConfig(
            **BASE,
            pre_onset_signal=0.0,
            effect_variability=0.0,
            baseline_sd_scale=1.0,
            confounder_fraction=0.0,
            state_dependent_lab_prob=0.0,
            min_onset_hour=None,
        )
    )
    pd.testing.assert_frame_equal(a, b)


def test_signal_strength_presets():
    assert SIGNAL_STRENGTHS == {"absent": 0.0, "weak": 0.15, "strong": 0.4}


class TestPreOnsetSignal:
    def test_only_pre_onset_window_changes(self):
        absent = _with_hours(generate_dataset(GeneratorConfig(**BASE)))
        strong = _with_hours(
            generate_dataset(GeneratorConfig(**BASE, pre_onset_signal=0.4, pre_onset_hours=8))
        )
        assert (absent["risk_label"] == strong["risk_label"]).all()  # labels unchanged
        assert (absent["onset_hour"].fillna(-1) == strong["onset_hour"].fillna(-1)).all()

        stable = ~absent["deteriorates"]
        pd.testing.assert_series_equal(
            absent.loc[stable, "heart_rate"], strong.loc[stable, "heart_rate"]
        )
        early = absent["deteriorates"] & (absent["hour"] < absent["onset_hour"] - 8)
        pd.testing.assert_series_equal(
            absent.loc[early, "heart_rate"], strong.loc[early, "heart_rate"]
        )
        window = (
            absent["deteriorates"]
            & (absent["hour"] >= absent["onset_hour"] - 4)
            & (absent["hour"] < absent["onset_hour"])
        )
        diff = strong.loc[window, "heart_rate"] - absent.loc[window, "heart_rate"]
        # HR shift 35 bpm x signal 0.4 x ramp (>= 0.5 in the last 4 of 8 h) ~ >= 7 bpm.
        assert diff.min() >= 5
        assert diff.mean() > 8

    def test_effect_continuous_at_onset(self):
        obs = _with_hours(
            generate_dataset(GeneratorConfig(**BASE, pre_onset_signal=0.4, pre_onset_hours=6))
        )
        absent = _with_hours(generate_dataset(GeneratorConfig(**BASE)))
        at_onset = obs["deteriorates"] & (obs["hour"] == obs["onset_hour"])
        diff = obs.loc[at_onset, "heart_rate"] - absent.loc[at_onset, "heart_rate"]
        assert diff.round().between(13, 15).all()  # 35 x 0.4 = 14 bpm (+-rounding)

    def test_stronger_signal_larger_pre_onset_shift(self):
        shifts = []
        absent = _with_hours(generate_dataset(GeneratorConfig(**BASE)))
        window = (
            absent["deteriorates"]
            & (absent["hour"] >= absent["onset_hour"] - 3)
            & (absent["hour"] < absent["onset_hour"])
        )
        for s in (0.15, 0.4):
            obs = _with_hours(generate_dataset(GeneratorConfig(**BASE, pre_onset_signal=s)))
            shifts.append((obs.loc[window, "lactate"] - absent.loc[window, "lactate"]).mean())
        assert 0 < shifts[0] < shifts[1]


class TestOverlap:
    def test_effect_variability_varies_effects_but_not_stable_patients(self):
        a = _with_hours(generate_dataset(GeneratorConfig(**BASE)))
        b = _with_hours(generate_dataset(GeneratorConfig(**BASE, effect_variability=0.6)))
        stable = ~a["deteriorates"]
        pd.testing.assert_series_equal(a.loc[stable, "lactate"], b.loc[stable, "lactate"])
        late = a["deteriorates"] & (a["hour"] >= a["onset_hour"] + 12)
        ratio = (
            (b.loc[late, "heart_rate"] - a.loc[late, "heart_rate"])
            .groupby(a.loc[late, "patient_id"])
            .mean()
        )
        assert ratio.std() > 3  # per-patient effect sizes differ

    def test_baseline_sd_scale_widens_spread(self):
        narrow = generate_patient_data(GeneratorConfig(**BASE, baseline_sd_scale=0.5))
        wide = generate_patient_data(GeneratorConfig(**BASE, baseline_sd_scale=2.0))
        n_sd = narrow.groupby("patient_id")["systolic_bp"].mean().std()
        w_sd = wide.groupby("patient_id")["systolic_bp"].mean().std()
        assert w_sd > 2.5 * n_sd


class TestConfounders:
    def test_only_stable_patients_and_label_zero(self):
        ds = generate_dataset(GeneratorConfig(**BASE, confounder_fraction=0.8))
        p = ds.patients
        with_episode = p["confounder_type"].notna()
        assert with_episode.sum() > 30
        assert not (with_episode & p["deteriorates"]).any()
        assert set(p.loc[with_episode, "confounder_type"]) <= {
            "hypovolaemia",
            "inflammatory",
            "respiratory",
        }
        ids = set(p.loc[with_episode, "patient_id"])
        obs = ds.observations
        assert obs.loc[obs["patient_id"].isin(ids), "risk_label"].eq(0).all()

    def test_values_change_only_during_episode(self):
        base = _with_hours(generate_dataset(GeneratorConfig(**BASE)))
        conf = _with_hours(generate_dataset(GeneratorConfig(**BASE, confounder_fraction=1.0)))
        p = conf.drop_duplicates("patient_id").set_index("patient_id")
        hypo = p.index[p["confounder_type"] == "hypovolaemia"]
        rows = conf["patient_id"].isin(hypo)
        rel = conf.loc[rows, "hour"] - conf.loc[rows, "confounder_start_hour"]
        before = rows.copy()
        before[rows] = rel < 0
        pd.testing.assert_series_equal(
            base.loc[before, "systolic_bp"], conf.loc[before, "systolic_bp"]
        )
        peak = rows.copy()
        peak[rows] = (rel >= 3) & (rel < 4)
        assert (conf.loc[peak, "systolic_bp"] - base.loc[peak, "systolic_bp"]).mean() < -20
        # Hypovolaemia-like episodes do not change temperature.
        pd.testing.assert_series_equal(base.loc[rows, "temperature"], conf.loc[rows, "temperature"])


class TestStateDependentLabs:
    def test_sicker_patients_get_more_labs(self):
        cfg = GeneratorConfig(
            **BASE, lab_interval_hours=8, state_dependent_lab_prob=0.6, pre_onset_signal=0.2
        )
        obs = _with_hours(generate_dataset(cfg))
        late_sick = obs["deteriorates"] & (obs["hour"] >= obs["onset_hour"] + 4)
        stable = ~obs["deteriorates"]
        assert (
            obs.loc[late_sick, "lactate"].notna().mean()
            > 2 * obs.loc[stable, "lactate"].notna().mean()
        )

    def test_no_effect_without_lab_scheduling(self):
        a = generate_patient_data(GeneratorConfig(**BASE))
        b = generate_patient_data(GeneratorConfig(**BASE, state_dependent_lab_prob=0.9))
        pd.testing.assert_frame_equal(a, b)


class TestMinOnsetHour:
    def test_onset_respects_floor_and_short_stays_do_not_deteriorate(self):
        cfg = GeneratorConfig(
            **{**BASE, "hours": 40}, min_hours=6, min_onset_hour=12, deterioration_fraction=1.0
        )
        p = generate_dataset(cfg).patients
        assert (p.loc[p["deteriorates"], "onset_hour"] >= 12).all()
        assert (p.loc[p["deteriorates"], "onset_hour"] < p.loc[p["deteriorates"], "n_hours"]).all()
        short = p["n_hours"] <= 12
        assert short.any()
        assert not p.loc[short, "deteriorates"].any()
        assert p.loc[short, "onset_hour"].isna().all()

    def test_every_event_has_negative_period_of_floor_minus_horizon(self):
        cfg = GeneratorConfig(
            **BASE, min_onset_hour=12, prediction_horizon_hours=6, deterioration_fraction=0.5
        )
        obs = _with_hours(generate_dataset(cfg))
        first_positive = obs[obs["risk_label"] == 1].groupby("patient_id")["hour"].min()
        assert (first_positive >= 6).all()

    def test_reproducible_and_valid(self):
        cfg = GeneratorConfig(
            **BASE,
            min_hours=20,
            min_onset_hour=10,
            pre_onset_signal=0.15,
            effect_variability=0.3,
            confounder_fraction=0.3,
            lab_interval_hours=6,
            state_dependent_lab_prob=0.3,
            baseline_sd_scale=1.3,
        )
        a, b = generate_patient_data(cfg), generate_patient_data(cfg)
        pd.testing.assert_frame_equal(a, b)
        assert validate_dataframe(a).is_valid
        assert not a.equals(generate_patient_data(cfg, seed=99))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pre_onset_signal": 1.5},
        {"pre_onset_signal": -0.1},
        {"pre_onset_hours": 0},
        {"effect_variability": -1},
        {"baseline_sd_scale": 0},
        {"confounder_fraction": 2},
        {"state_dependent_lab_prob": -0.5},
        {"min_onset_hour": -1},
        {"min_onset_hour": 1.5},
    ],
)
def test_invalid_phase3_config(kwargs):
    with pytest.raises(ValueError):
        GeneratorConfig(**kwargs)


def test_values_remain_in_valid_ranges_with_all_options():
    df = generate_patient_data(
        GeneratorConfig(
            n_patients=150,
            hours=48,
            seed=3,
            pre_onset_signal=0.4,
            effect_variability=1.0,
            baseline_sd_scale=2.0,
            confounder_fraction=1.0,
        )
    )
    assert validate_dataframe(df).is_valid
    both = df[["systolic_bp", "diastolic_bp"]].dropna()
    assert (both["diastolic_bp"] < both["systolic_bp"]).all()
    assert np.isfinite(df["heart_rate"].dropna()).all()
