from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import (
    DEFAULT_VALID_RANGES,
    REQUIRED_COLUMNS,
    GeneratorConfig,
    compute_map,
    generate_dataset,
    generate_patient_data,
    validate_dataframe,
)
from sepsis_synth.config import MEASURED_COLUMNS, PATIENT_ID_PATTERN


class TestStructure:
    def test_shape_and_columns(self, dataset, small_config):
        df = dataset.observations
        assert list(df.columns) == list(REQUIRED_COLUMNS)
        assert len(df) == small_config.n_patients * small_config.hours
        assert df["patient_id"].nunique() == small_config.n_patients
        assert (df.groupby("patient_id").size() == small_config.hours).all()

    def test_dtypes(self, dataset):
        df = dataset.observations
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
        assert pd.api.types.is_integer_dtype(df["age"])
        assert pd.api.types.is_integer_dtype(df["risk_label"])
        for col in MEASURED_COLUMNS:
            assert pd.api.types.is_float_dtype(df[col])

    def test_patient_ids_are_synthetic_format(self, dataset):
        assert dataset.observations["patient_id"].str.fullmatch(PATIENT_ID_PATTERN).all()
        assert dataset.observations["patient_id"].iloc[0] == "SYN-00001"

    def test_hourly_timestamps(self, dataset, small_config):
        df = dataset.observations
        diffs = df.groupby("patient_id")["timestamp"].diff().dropna()
        assert (diffs == pd.Timedelta(hours=1)).all()
        assert df["timestamp"].min() == pd.Timestamp(small_config.start_time)

    def test_age_constant_within_patient_and_in_range(self, dataset, small_config):
        df = dataset.observations
        assert df.drop_duplicates(["patient_id", "age"])["patient_id"].is_unique
        lo, hi = small_config.age_range
        assert df["age"].between(lo, hi).all()

    def test_generated_data_passes_validation(self, dataset):
        report = validate_dataframe(dataset.observations)
        assert report.is_valid, report.summary()

    def test_values_within_valid_ranges(self):
        df = generate_patient_data(n_patients=50, hours=48, abnormal_rate=0.2, seed=5)
        for col, (lo, hi) in DEFAULT_VALID_RANGES.items():
            values = df[col].dropna()
            assert values.between(lo, hi).all(), col

    def test_diastolic_below_systolic(self):
        df = generate_patient_data(n_patients=50, hours=48, abnormal_rate=0.3, seed=9)
        both = df[["systolic_bp", "diastolic_bp"]].dropna()
        assert (both["diastolic_bp"] < both["systolic_bp"]).all()


class TestMap:
    def test_formula(self):
        assert compute_map(np.array([120.0]), np.array([80.0]))[0] == pytest.approx(93.333, 1e-3)

    def test_map_consistent_with_bp(self, clean_df):
        expected = np.round(compute_map(clean_df["systolic_bp"], clean_df["diastolic_bp"]))
        np.testing.assert_allclose(clean_df["mean_arterial_pressure"], expected)

    def test_map_missing_when_bp_missing(self, dataset):
        df = dataset.observations
        bp_missing = df["systolic_bp"].isna() | df["diastolic_bp"].isna()
        assert (df.loc[bp_missing, "mean_arterial_pressure"].isna()).all()
        assert df.loc[~bp_missing, "mean_arterial_pressure"].notna().all()


class TestReproducibility:
    def test_same_seed_identical(self, small_config):
        a = generate_patient_data(small_config)
        b = generate_patient_data(small_config)
        pd.testing.assert_frame_equal(a, b)

    def test_different_seed_differs(self, small_config):
        a = generate_patient_data(small_config)
        b = generate_patient_data(small_config, seed=small_config.seed + 1)
        assert not a.equals(b)

    def test_overrides(self):
        df = generate_patient_data(n_patients=3, hours=5)
        assert len(df) == 15


class TestMissingValues:
    def test_no_missing_when_rate_zero(self, clean_df):
        assert not clean_df.isna().any().any()

    def test_rate_approximately_respected(self):
        df = generate_patient_data(n_patients=200, hours=50, missing_rate=0.2, seed=3)
        for col in MEASURED_COLUMNS:
            assert df[col].isna().mean() == pytest.approx(0.2, abs=0.02), col

    def test_key_columns_never_missing(self):
        df = generate_patient_data(n_patients=20, hours=10, missing_rate=0.9, seed=3)
        for col in ("patient_id", "age", "timestamp", "risk_label"):
            assert df[col].notna().all()

    def test_rate_one_makes_all_measurements_missing(self):
        df = generate_patient_data(n_patients=5, hours=5, missing_rate=1.0)
        assert df[list(MEASURED_COLUMNS)].isna().all().all()
        assert df["mean_arterial_pressure"].isna().all()


class TestAbnormalReadings:
    def test_abnormal_rate_increases_extremes(self):
        base = dict(n_patients=100, hours=48, seed=11, missing_rate=0.0, deterioration_fraction=0.0)
        calm = generate_patient_data(abnormal_rate=0.0, **base)
        noisy = generate_patient_data(abnormal_rate=0.1, **base)

        def extreme(df):
            return ((df["heart_rate"] >= 140) | (df["heart_rate"] <= 45)).mean()

        assert extreme(calm) < 0.005
        assert extreme(noisy) > 0.05


class TestLabels:
    def test_labels_binary(self, dataset):
        assert set(dataset.observations["risk_label"].unique()) <= {0, 1}

    def test_no_positive_labels_without_deterioration(self):
        df = generate_patient_data(n_patients=30, hours=24, deterioration_fraction=0.0)
        assert df["risk_label"].sum() == 0

    def test_labels_follow_onset_and_horizon(self):
        cfg = GeneratorConfig(
            n_patients=40, hours=48, seed=2, deterioration_fraction=0.5, prediction_horizon_hours=6
        )
        ds = generate_dataset(cfg)
        obs = ds.observations.copy()
        obs["hour"] = (obs["timestamp"] - obs["timestamp"].min()) // pd.Timedelta(hours=1)
        merged = obs.merge(ds.patients, on="patient_id")
        expected = merged["deteriorates"] & (merged["hour"] >= merged["onset_hour"] - 6)
        assert (merged["risk_label"] == expected.astype(int)).all()
        assert ds.patients["deteriorates"].any()

    def test_labels_monotone_within_patient(self, dataset):
        # Once positive, a patient stays positive (illustrative label design).
        diffs = dataset.observations.groupby("patient_id")["risk_label"].diff().dropna()
        assert (diffs >= 0).all()

    def test_deteriorating_patients_show_signal_shift(self):
        cfg = GeneratorConfig(
            n_patients=300,
            hours=48,
            seed=4,
            missing_rate=0.0,
            abnormal_rate=0.0,
            deterioration_fraction=0.5,
        )
        df = generate_patient_data(cfg)
        late = df[df["timestamp"] >= df["timestamp"].max() - pd.Timedelta(hours=4)]
        means = late.groupby("risk_label")[["heart_rate", "lactate", "systolic_bp"]].mean()
        assert means.loc[1, "heart_rate"] > means.loc[0, "heart_rate"] + 15
        assert means.loc[1, "lactate"] > means.loc[0, "lactate"] + 1
        assert means.loc[1, "systolic_bp"] < means.loc[0, "systolic_bp"] - 10


class TestEdgeCases:
    def test_single_patient_single_hour(self):
        df = generate_patient_data(n_patients=1, hours=1)
        assert len(df) == 1
        assert validate_dataframe(df).is_valid

    def test_all_patients_deteriorate(self):
        ds = generate_dataset(GeneratorConfig(n_patients=10, hours=24, deterioration_fraction=1.0))
        assert ds.patients["deteriorates"].all()
        assert ds.patients["onset_hour"].notna().all()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_patients": 0},
            {"n_patients": 100_000},
            {"hours": 0},
            {"missing_rate": -0.1},
            {"missing_rate": 1.5},
            {"abnormal_rate": 2.0},
            {"deterioration_fraction": -1},
            {"prediction_horizon_hours": -1},
            {"ramp_hours": 0},
            {"age_range": (50, 20)},
            {"start_time": "not a date"},
        ],
    )
    def test_invalid_config_raises(self, kwargs):
        with pytest.raises(ValueError):
            GeneratorConfig(**kwargs)
