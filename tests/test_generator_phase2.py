"""Phase 2 generator features: measurement schedules, variable lengths, MAP consistency."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import (
    GeneratorConfig,
    MissingValueImputer,
    compute_map,
    generate_dataset,
    generate_patient_data,
    validate_dataframe,
)
from sepsis_synth.config import LAB_COLUMNS, VITAL_SIGN_COLUMNS
from sepsis_synth.generator import lab_schedule

BASE = dict(n_patients=30, hours=36, seed=17, missing_rate=0.0, abnormal_rate=0.0)


def _hour(df: pd.DataFrame) -> pd.Series:
    return (df["timestamp"] - df["timestamp"].min()) // pd.Timedelta(hours=1)


class TestBackwardCompatibility:
    def test_explicit_defaults_match_implicit(self):
        a = generate_patient_data(GeneratorConfig(**BASE))
        b = generate_patient_data(
            GeneratorConfig(
                **BASE,
                vital_interval_hours=1,
                lab_interval_hours=1,
                lab_extra_draw_prob=0.0,
                min_hours=None,
            )
        )
        pd.testing.assert_frame_equal(a, b)

    def test_lab_schedule_only_masks_labs(self):
        """Scheduling uses a separate random stream: other values are unchanged."""
        dense = generate_patient_data(GeneratorConfig(**{**BASE, "missing_rate": 0.1}))
        sparse = generate_patient_data(
            GeneratorConfig(**{**BASE, "missing_rate": 0.1}, lab_interval_hours=6)
        )
        others = [c for c in dense.columns if c not in LAB_COLUMNS]
        pd.testing.assert_frame_equal(dense[others], sparse[others])
        for col in LAB_COLUMNS:
            measured = sparse[col].notna()
            pd.testing.assert_series_equal(dense.loc[measured, col], sparse.loc[measured, col])


class TestLabSchedule:
    def test_interval_and_offset(self):
        rng = np.random.default_rng(0)
        mask = lab_schedule(rng, n_patients=50, hours=48, interval_hours=8)
        for row in mask:
            hours = np.flatnonzero(row)
            assert hours[0] < 8
            assert (np.diff(hours) == 8).all()
        assert mask.sum(axis=1).min() == 6

    def test_extra_draws(self):
        rng = np.random.default_rng(0)
        mask = lab_schedule(rng, n_patients=200, hours=48, interval_hours=12, extra_draw_prob=0.1)
        # 4 scheduled draws per patient + ~10% of the remaining 44 hours
        assert mask.sum(axis=1).mean() == pytest.approx(4 + 0.1 * 44, abs=0.6)

    def test_sparse_labs_in_generated_data(self):
        df = generate_patient_data(GeneratorConfig(**BASE, lab_interval_hours=6))
        for col in LAB_COLUMNS:
            assert df[col].notna().mean() == pytest.approx(1 / 6, abs=0.01)
        # Vital signs remain hourly.
        for col in VITAL_SIGN_COLUMNS:
            assert df[col].notna().all()
        # WBC and lactate are drawn together, every 6 h per patient.
        assert (df["wbc_count"].notna() == df["lactate"].notna()).all()
        drawn = df[df["wbc_count"].notna()]
        gaps = drawn.groupby("patient_id")["timestamp"].diff().dropna()
        assert (gaps == pd.Timedelta(hours=6)).all()

    def test_sparse_data_still_validates(self):
        df = generate_patient_data(
            GeneratorConfig(**BASE, lab_interval_hours=12, vital_interval_hours=2)
        )
        report = validate_dataframe(df)
        assert report.is_valid, report.summary()
        assert any(w.column == "lactate" for w in report.warnings)


class TestVitalInterval:
    def test_vitals_every_n_hours(self):
        df = generate_patient_data(GeneratorConfig(**BASE, vital_interval_hours=4))
        on_schedule = _hour(df) % 4 == 0
        for col in VITAL_SIGN_COLUMNS:
            assert df.loc[on_schedule, col].notna().all()
            assert df.loc[~on_schedule, col].isna().all()
        assert df.loc[~on_schedule, "mean_arterial_pressure"].isna().all()
        # Labs keep their own (hourly) schedule.
        assert df["lactate"].notna().all()

    def test_rows_remain_hourly(self):
        df = generate_patient_data(GeneratorConfig(**BASE, vital_interval_hours=3))
        assert len(df) == BASE["n_patients"] * BASE["hours"]


class TestVariableLengths:
    def test_lengths_within_bounds(self):
        ds = generate_dataset(GeneratorConfig(**BASE, min_hours=12))
        sizes = ds.observations.groupby("patient_id").size()
        assert sizes.between(12, 36).all()
        assert len(set(sizes)) > 1
        pd.testing.assert_series_equal(
            sizes.sort_index(),
            ds.patients.set_index("patient_id")["n_hours"].rename(None).sort_index(),
            check_names=False,
        )

    def test_onset_inside_each_patient_window(self):
        ds = generate_dataset(GeneratorConfig(**BASE, min_hours=8, deterioration_fraction=1.0))
        p = ds.patients
        assert (p["onset_hour"] < p["n_hours"]).all()
        assert (p["onset_hour"] >= np.floor(p["n_hours"] * 0.25)).all()

    def test_variable_lengths_reproducible_and_valid(self):
        cfg = GeneratorConfig(**{**BASE, "missing_rate": 0.1}, min_hours=6, lab_interval_hours=4)
        a, b = generate_patient_data(cfg), generate_patient_data(cfg)
        pd.testing.assert_frame_equal(a, b)
        assert validate_dataframe(a).is_valid
        c = generate_patient_data(cfg, seed=cfg.seed + 1)
        assert not a.equals(c)

    def test_min_hours_equal_hours(self):
        df = generate_patient_data(GeneratorConfig(**BASE, min_hours=BASE["hours"]))
        assert (df.groupby("patient_id").size() == BASE["hours"]).all()

    def test_lab_extra_draw_prob_one_means_dense_labs(self):
        df = generate_patient_data(
            GeneratorConfig(**BASE, lab_interval_hours=24, lab_extra_draw_prob=1.0)
        )
        assert df["lactate"].notna().all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vital_interval_hours": 0},
        {"lab_interval_hours": -2},
        {"lab_interval_hours": 1.5},
        {"lab_extra_draw_prob": 1.1},
        {"min_hours": 0},
        {"min_hours": 49},
    ],
)
def test_invalid_phase2_config(kwargs):
    with pytest.raises(ValueError):
        GeneratorConfig(hours=48, **kwargs)


class TestMapConsistency:
    def test_imputed_map_equals_formula_on_imputed_bp(self):
        df = generate_patient_data(
            GeneratorConfig(n_patients=40, hours=24, seed=5, missing_rate=0.25)
        )
        was_missing = df["mean_arterial_pressure"].isna().to_numpy()
        out = MissingValueImputer().fit(df).transform(df)
        # Row order is unchanged because generated data is already sorted.
        expected = compute_map(out["systolic_bp"], out["diastolic_bp"])
        np.testing.assert_allclose(
            out["mean_arterial_pressure"][was_missing], expected[was_missing]
        )
        # Observed MAP values are untouched.
        np.testing.assert_array_equal(
            out["mean_arterial_pressure"][~was_missing],
            df["mean_arterial_pressure"][~was_missing],
        )

    def test_recompute_can_be_disabled(self):
        df = generate_patient_data(
            GeneratorConfig(n_patients=40, hours=24, seed=5, missing_rate=0.25)
        )
        was_missing = df["mean_arterial_pressure"].isna().to_numpy()
        out = MissingValueImputer(recompute_map=False).fit(df).transform(df)
        expected = compute_map(out["systolic_bp"], out["diastolic_bp"])
        diff = np.abs(out["mean_arterial_pressure"].to_numpy() - expected)[was_missing]
        assert diff.max() > 1.0  # the Phase 1 inconsistency this option fixes

    def test_map_consistency_with_sparse_vitals(self):
        df = generate_patient_data(
            GeneratorConfig(n_patients=20, hours=24, seed=6, vital_interval_hours=3)
        )
        out = MissingValueImputer().fit(df).transform(df)
        expected = compute_map(out["systolic_bp"], out["diastolic_bp"])
        was_missing = df["mean_arterial_pressure"].isna().to_numpy()
        np.testing.assert_allclose(
            out["mean_arterial_pressure"][was_missing], expected[was_missing]
        )

    def test_no_recompute_without_bp_columns(self):
        df = generate_patient_data(GeneratorConfig(n_patients=5, hours=6, missing_rate=0.3))
        out = MissingValueImputer(["heart_rate", "mean_arterial_pressure"]).fit_transform(df)
        assert not out["mean_arterial_pressure"].isna().any()
