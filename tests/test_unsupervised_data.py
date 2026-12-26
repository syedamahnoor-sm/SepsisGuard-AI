"""Phase 4 data preparation: label exclusion, temporal leakage, training-only fitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import GeneratorConfig, generate_dataset, generate_patient_data
from sepsis_synth.unsupervised_data import (
    FORBIDDEN_INPUTS,
    UnsupervisedData,
    UnsupervisedDataConfig,
    UnsupervisedPreprocessor,
    artifact_row_flags,
    observation_matrix,
    patient_matrix,
)

CFG = GeneratorConfig(
    n_patients=40,
    hours=30,
    min_hours=20,
    seed=4,
    lab_interval_hours=6,
    pre_onset_signal=0.3,
    min_onset_hour=10,
    confounder_fraction=0.3,
)


@pytest.fixture(scope="module")
def ds():
    return generate_dataset(CFG)


class TestGeneratorArtifacts:
    def test_default_output_unchanged_and_artifacts_recorded(self, ds):
        pd.testing.assert_frame_equal(ds.observations, generate_patient_data(CFG))
        assert len(ds.artifacts) > 0
        assert set(ds.artifacts.columns) == {"patient_id", "timestamp", "signal", "value"}

    def test_artifact_values_match_observed_cells(self, ds):
        merged = ds.observations.merge(ds.artifacts, on=["patient_id", "timestamp"])
        assert len(merged) == len(ds.artifacts)  # every artifact is an observed row
        observed = merged.apply(lambda r: r[r["signal"]], axis=1)
        np.testing.assert_allclose(observed.to_numpy(float), merged["value"].to_numpy(float))
        assert observed.notna().all()

    def test_no_artifacts_without_abnormal_rate(self):
        ds = generate_dataset(GeneratorConfig(n_patients=10, hours=8, abnormal_rate=0.0))
        assert ds.artifacts.empty

    def test_artifact_flags_helper(self, ds):
        flags = artifact_row_flags(ds.observations, ds.artifacts)
        keys = set(map(tuple, ds.artifacts[["patient_id", "timestamp"]].to_numpy()))
        assert flags.sum() == len(keys)
        assert not artifact_row_flags(ds.observations, None).any()


class TestPatientMatrix:
    def test_shape_and_no_forbidden_inputs(self, ds):
        d = patient_matrix(ds.observations, patients=ds.patients)
        assert len(d.X) == CFG.n_patients
        assert not FORBIDDEN_INPUTS.intersection(d.X.columns)
        assert {"patient_id", "outcome", "deteriorates"} <= set(d.meta.columns)
        assert all("__" in c for c in d.X.columns)

    def test_labels_do_not_change_inputs(self, ds):
        a = patient_matrix(ds.observations)
        flipped = ds.observations.assign(risk_label=1 - ds.observations["risk_label"])
        b = patient_matrix(flipped)
        pd.testing.assert_frame_equal(a.X, b.X)
        assert not a.meta["outcome"].equals(b.meta["outcome"])

    def test_admission_window_ignores_later_observations(self, ds):
        """Temporal leakage: values after the window must not affect the matrix."""
        cfg = UnsupervisedDataConfig(window_hours=8)
        obs = ds.observations.copy()
        hours = (
            obs["timestamp"] - obs.groupby("patient_id")["timestamp"].transform("min")
        ) / pd.Timedelta(hours=1)
        later = hours >= 8
        obs.loc[later, ["heart_rate", "lactate", "systolic_bp"]] = [200.0, 15.0, 60.0]
        pd.testing.assert_frame_equal(
            patient_matrix(ds.observations, cfg).X, patient_matrix(obs, cfg).X
        )
        assert (patient_matrix(ds.observations, cfg).meta["n_window_rows"] == 8).all()

    def test_aggregates_correct_for_one_patient(self, ds):
        cfg = UnsupervisedDataConfig(window_hours=6, signals=("heart_rate", "lactate"))
        d = patient_matrix(ds.observations, cfg)
        p = ds.observations[ds.observations["patient_id"] == "SYN-00001"].sort_values("timestamp")
        w = p.head(6)
        row = d.X.iloc[0]
        assert row["heart_rate__mean"] == pytest.approx(w["heart_rate"].mean())
        assert row["heart_rate__max"] == pytest.approx(w["heart_rate"].max())
        assert row["lactate__missing_frac"] == pytest.approx(w["lactate"].isna().mean())
        assert row["lactate__last"] == pytest.approx(w["lactate"].dropna().iloc[-1])

    def test_feature_selection_and_sampling(self, ds):
        d = patient_matrix(
            ds.observations, UnsupervisedDataConfig(include=("heart_rate__*",), exclude=("*__std",))
        )
        assert set(d.X.columns) == {
            "heart_rate__mean",
            "heart_rate__min",
            "heart_rate__max",
            "heart_rate__last",
            "heart_rate__missing_frac",
        }
        a = patient_matrix(ds.observations, UnsupervisedDataConfig(max_rows=15, seed=3))
        b = patient_matrix(ds.observations, UnsupervisedDataConfig(max_rows=15, seed=3))
        c = patient_matrix(ds.observations, UnsupervisedDataConfig(max_rows=15, seed=4))
        assert len(a.X) == 15 and a.meta["patient_id"].equals(b.meta["patient_id"])
        assert not a.meta["patient_id"].equals(c.meta["patient_id"])
        with pytest.raises(ValueError, match="no columns"):
            patient_matrix(ds.observations, UnsupervisedDataConfig(include=("nothing*",)))


class TestObservationMatrix:
    def test_causal_rows(self, ds):
        """Truncating the future leaves every earlier row's features unchanged."""
        cut = ds.observations["timestamp"].min() + pd.Timedelta(hours=12)
        full = observation_matrix(ds.observations)
        part = observation_matrix(ds.observations[ds.observations["timestamp"] <= cut])
        keep = (full.meta["timestamp"] <= cut).to_numpy()
        pd.testing.assert_frame_equal(full.X[keep].reset_index(drop=True), part.X)

    def test_current_values_and_metadata(self, ds):
        d = observation_matrix(ds.observations, artifacts=ds.artifacts)
        obs = ds.observations.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)
        np.testing.assert_array_equal(d.X["heart_rate"].to_numpy(), obs["heart_rate"].to_numpy())
        assert d.meta["is_artifact"].sum() > 0
        assert not FORBIDDEN_INPUTS.intersection(d.X.columns)
        assert "heart_rate_mean_6h" in d.X and "heart_rate_delta" in d.X

    def test_forbidden_columns_rejected(self, ds):
        d = observation_matrix(ds.observations)
        with pytest.raises(ValueError, match="forbidden"):
            UnsupervisedData(d.X.assign(risk_label=0), d.meta, d.config)
        with pytest.raises(ValueError):
            UnsupervisedData(d.X, d.meta.iloc[:5], d.config)


class TestPreprocessor:
    def test_fit_on_training_rows_only(self, ds):
        d = patient_matrix(ds.observations)
        train, test = d.X.iloc[:25], d.X.iloc[25:]
        pre = UnsupervisedPreprocessor().fit(train)
        np.testing.assert_allclose(pre.scaler.mean_, train.fillna(train.median()).mean().to_numpy())
        before = pre.scaler.mean_.copy()
        pre.transform(test * 100)  # transforming test data never refits
        np.testing.assert_array_equal(pre.scaler.mean_, before)
        z = pre.transform(train)
        np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-9)

    def test_all_missing_and_errors(self):
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [np.nan] * 3})
        z = UnsupervisedPreprocessor().fit_transform(X)
        assert np.isfinite(z).all() and z.shape == (3, 2)
        with pytest.raises(RuntimeError):
            UnsupervisedPreprocessor().transform(X)
        with pytest.raises(KeyError):
            UnsupervisedPreprocessor().fit(X).transform(X[["a"]])
        with pytest.raises(ValueError):
            UnsupervisedPreprocessor().fit(X.iloc[:0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"level": "ward"},
        {"signals": ()},
        {"signals": ("risk_label",)},
        {"window_hours": 0},
        {"aggregates": ("median",)},
        {"max_rows": 1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        UnsupervisedDataConfig(**kwargs)


def test_missing_columns_and_empty(ds):
    with pytest.raises(KeyError):
        patient_matrix(ds.observations.drop(columns="heart_rate"))
    with pytest.raises(ValueError):
        observation_matrix(ds.observations.iloc[:0])
