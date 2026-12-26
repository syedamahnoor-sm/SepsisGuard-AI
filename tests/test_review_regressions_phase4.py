"""Regression tests for defects confirmed in the Phase 4 independent review."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import GeneratorConfig, generate_dataset, generate_patient_data
from sepsis_synth.anomaly import evaluate_anomalies, fit_detector
from sepsis_synth.cli import main
from sepsis_synth.clustering import stability
from sepsis_synth.unsupervised_data import observation_matrix, patient_matrix
from sepsis_synth.unsupervised_experiment import QUICK, cluster_profiles, run_unsupervised


def test_no_artifact_ground_truth_means_not_evaluated():
    # Previously: is_artifact was all False -> precision 0.0 / f1 0.0 were reported.
    ds = generate_dataset(GeneratorConfig(n_patients=20, hours=12, seed=1))
    om = observation_matrix(ds.observations)
    assert "is_artifact" not in om.meta
    det = fit_detector("iqr", om.X)
    s = det.score(om.X)
    assert evaluate_anomalies(s, s > det.threshold, om.meta)["vs_artifacts"] is None
    with_truth = observation_matrix(ds.observations, artifacts=ds.artifacts)
    ev = evaluate_anomalies(s, s > det.threshold, with_truth.meta)["vs_artifacts"]
    assert ev["n_artifact_rows"] == len(ds.artifacts[["patient_id", "timestamp"]].drop_duplicates())


def test_cli_without_artifacts_says_not_evaluated(tmp_path, capsys):
    assert (
        main(["generate", "-o", str(tmp_path / "o.csv"), "--n-patients", "30", "--hours", "12"])
        == 0
    )
    assert (
        main(
            [
                "detect-anomalies",
                "--input",
                str(tmp_path / "o.csv"),
                "--methods",
                "iqr",
                "-o",
                str(tmp_path / "a"),
            ]
        )
        == 0
    )
    assert "accuracy not evaluated" in capsys.readouterr().out
    res = json.loads((tmp_path / "a" / "anomalies.json").read_text())
    assert res["results"]["iqr"]["evaluation"]["vs_artifacts"] is None


def test_stability_with_k_larger_than_subsample():
    # Previously: ValueError "n_clusters=9 exceeds the number of rows (8)".
    X = np.random.default_rng(0).normal(size=(10, 2))
    s = stability("kmeans", X, {"n_clusters": 9})
    assert s["pairwise_ari_mean"] is None and "exceeds the subsample" in s["note"]


def test_tiny_cohort_with_wide_k_range_completes():
    cfg = replace(
        QUICK,
        generator=replace(QUICK.generator, n_patients=16, hours=30, min_hours=20),
        k_values=tuple(range(2, 11)),
        stability_seeds=(0, 1),
        pca_components=3,
        algorithms=("kmeans", "gmm"),
    )
    rep = run_unsupervised(cfg, make_plots=False)
    assert rep["k_selection"]["silhouette_k"] <= rep["data"]["n_patients_train"] - 1


def test_overall_missing_fraction_is_raw_signal_missingness():
    ds = generate_dataset(GeneratorConfig(n_patients=20, hours=24, seed=2, lab_interval_hours=6))
    d = patient_matrix(ds.observations)
    labels = np.zeros(len(d.X), dtype=int)
    prof = cluster_profiles(d, np.zeros((len(d.X), len(d.feature_names))), labels)[0]
    miss = [c for c in d.X.columns if c.endswith("__missing_frac")]
    assert prof["overall_missing_fraction"] == pytest.approx(d.X[miss].to_numpy().mean(), abs=1e-4)


def test_dendrogram_respects_linkage(tmp_path):
    from sepsis_synth.unsupervised_plots import plot_dendrogram

    X = np.random.default_rng(0).normal(size=(30, 3))
    assert plot_dendrogram(X, tmp_path / "d.png", 3, method="average").exists()


# Hashes of default-generator output recorded before Phase 3/4 (with this project's pinned
# pandas version). The artifact recording must not change generated observations.
PINNED = [
    (GeneratorConfig(), "bbfab4c44203866e"),
    (GeneratorConfig(n_patients=20, hours=24, seed=123, missing_rate=0.1), "a5ecd8659579fe42"),
    (
        GeneratorConfig(n_patients=7, hours=5, seed=9, abnormal_rate=0.3, missing_rate=0.0),
        "3cc27d493be6336a",
    ),
]


@pytest.mark.parametrize(("cfg", "expected"), PINNED)
def test_generated_observations_match_pinned_hash(cfg, expected):
    df = generate_patient_data(cfg)
    digest = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    assert digest.hexdigest()[:16] == expected
