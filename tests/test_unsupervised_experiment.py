"""End-to-end Phase 4 experiment and CLI tests on small cohorts."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import generate_dataset
from sepsis_synth.cli import main
from sepsis_synth.unsupervised_experiment import (
    PRESETS,
    QUICK,
    UnsupervisedConfig,
    anomaly_table,
    comparison_table,
    run_unsupervised,
    with_seed,
)

TINY = replace(
    QUICK,
    name="tiny",
    generator=replace(QUICK.generator, n_patients=60, hours=30, min_hours=20),
    k_values=(2, 3, 4),
    stability_seeds=(0, 1),
    pca_components=4,
)
VOLATILE = {"created_at", "runtime_seconds", "artifacts"}


def _stable(report):
    r = json.loads(json.dumps(report, default=str))
    for k in VOLATILE:
        r.pop(k, None)
    r["k_selection"].pop("seconds")
    for m in r["clustering"].values():
        for k in ("fit_seconds", "predict_seconds"):
            m.pop(k, None)
        m["stability"].pop("seconds")
    for a in r["anomaly_detection"].values():
        a.pop("fit_seconds")
        a.pop("score_ms_per_1000_rows")
    r["data"].pop("patient_matrix_seconds")
    return _round_floats(r)


def _round_floats(obj, digits: int = 9):
    """Round to 9 significant digits: KMeans inertia can differ in the last bit between
    identical runs (OpenMP summation order), while labels and selections are identical."""
    if isinstance(obj, float):
        return float(f"{obj:.{digits}g}")
    if isinstance(obj, dict):
        return {k: _round_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v, digits) for v in obj]
    return obj


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("unsup")
    return run_unsupervised(TINY, out), out


def test_report_structure(run):
    report, out = run
    assert report["schema_version"] == "4.0"
    assert "not established disease" in report["disclaimer"]
    assert set(report["clustering"]) == {"kmeans", "agglomerative", "dbscan", "gmm"}
    assert set(report["anomaly_detection"]) == {"isolation_forest", "lof", "iqr"}
    for name, m in report["clustering"].items():
        assert m["supports_prediction_on_unseen"] == (name in ("kmeans", "gmm"))
        assert (m["test"] is not None) == m["supports_prediction_on_unseen"]
        assert {
            "silhouette",
            "davies_bouldin",
            "calinski_harabasz",
            "cluster_sizes",
            "noise_fraction",
        } <= set(m["train"])
        assert m["profiles"] and all(p["cluster"].startswith(("C", "noise")) for p in m["profiles"])
        assert "retrospective_event_prevalence" in m["profiles"][0]
    k = report["k_selection"]["silhouette_k"]
    assert report["clustering"]["kmeans"]["train"]["n_clusters"] == k
    assert report["pca"]["n_components"] == 4
    for f in (
        "clustering_comparison.csv",
        "anomaly_comparison.csv",
        "cluster_profiles.csv",
        "pca_explained_variance.csv",
        "pca_loadings.csv",
        "patient_clusters.csv",
        "report.json",
    ):
        assert (out / f).exists(), f
    assert len(report["artifacts"]["plots"]) == 9
    assert all((out / "figures" / p.split("/")[-1]).exists() for p in report["artifacts"]["plots"])


def test_leakage_checks(run):
    report, _ = run
    lc = report["leakage_checks"]
    assert lc["patient_overlap_train_test"] == 0
    assert lc["forbidden_columns_in_inputs"] == []
    assert lc["labels_used_for_fitting_or_selection"] is False
    assert lc["split_stratified_by_label"] is False
    assert lc["max_rows_aggregated_per_patient"] <= TINY.patient_data.window_hours


def test_labels_do_not_influence_any_fitted_result(run):
    """Scramble labels and hidden metadata: clusters, K, PCA and thresholds are identical."""
    report, _ = run
    ds = generate_dataset(TINY.generator)
    rng = np.random.default_rng(0)
    obs = ds.observations.assign(risk_label=rng.integers(0, 2, len(ds.observations)))
    pts = ds.patients.assign(deteriorates=~ds.patients["deteriorates"])
    other = run_unsupervised(TINY, observations=obs, patients=pts, artifacts=ds.artifacts)
    assert other["k_selection"]["silhouette_k"] == report["k_selection"]["silhouette_k"]
    assert other["pca"]["explained_variance_ratio"] == report["pca"]["explained_variance_ratio"]
    for name in TINY.algorithms:
        assert other["clustering"][name]["train"] == report["clustering"][name]["train"]
    for m in TINY.anomaly_methods:
        assert (
            other["anomaly_detection"][m]["threshold"]
            == report["anomaly_detection"][m]["threshold"]
        )
    assert (
        other["clustering"]["kmeans"]["retrospective"]
        != report["clustering"]["kmeans"]["retrospective"]
    )


def test_reproducible(run):
    report, _ = run
    assert _stable(run_unsupervised(TINY, make_plots=False)) == _stable(report)


def test_tables(run):
    report, _ = run
    t = comparison_table(report)
    assert list(t.index) == list(TINY.algorithms)
    assert {"silhouette", "stability_ari", "retro_ari_outcome", "predicts_unseen"} <= set(t)
    a = anomaly_table(report)
    assert {"artifact_precision", "artifact_recall", "artifact_auroc"} <= set(a)


def test_invalid_rows_excluded_and_counted():
    ds = generate_dataset(TINY.generator)
    obs = ds.observations.copy()
    obs.loc[[0, 5], "heart_rate"] = 900.0
    rep = run_unsupervised(TINY, observations=obs, patients=ds.patients, artifacts=ds.artifacts)
    assert rep["data"]["n_invalid_rows_excluded"] == 2
    assert any("invalid" in w for w in rep["warnings"])


def test_without_artifacts_or_patients():
    ds = generate_dataset(TINY.generator)
    rep = run_unsupervised(replace(TINY, algorithms=("kmeans",)), observations=ds.observations)
    assert any("artifact" in w for w in rep["warnings"])
    assert rep["anomaly_detection"]["iqr"]["test"]["vs_artifacts"] is None
    assert rep["data"]["n_artifact_rows_test"] is None


def test_config_validation_and_presets():
    assert set(PRESETS) == {"quick", "extended"}
    assert with_seed(QUICK, 7).generator.seed == 7
    for kwargs in (
        {"test_size": 0},
        {"algorithms": ("spectral",)},
        {"anomaly_methods": ()},
        {"pca_components": 1},
        {"k_values": (1, 2)},
    ):
        with pytest.raises(ValueError):
            UnsupervisedConfig(**kwargs)
    assert QUICK.to_dict()["anomaly"]["contamination"] == 0.02


# --- CLI ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def csvs(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli4")
    assert (
        main(
            [
                "generate",
                "-o",
                str(d / "obs.csv"),
                "--patients-output",
                str(d / "patients.csv"),
                "--artifacts-output",
                str(d / "artifacts.csv"),
                "--n-patients",
                "50",
                "--hours",
                "24",
                "--seed",
                "3",
                "--lab-interval",
                "6",
            ]
        )
        == 0
    )
    return d


def test_cli_generate_artifacts(csvs):
    art = pd.read_csv(csvs / "artifacts.csv")
    assert len(art) > 0 and {"patient_id", "timestamp", "signal", "value"} <= set(art)


def test_cli_cluster(csvs, tmp_path):
    assert (
        main(
            [
                "cluster",
                "--input",
                str(csvs / "obs.csv"),
                "--patients",
                str(csvs / "patients.csv"),
                "-o",
                str(tmp_path),
                "--k",
                "3",
            ]
        )
        == 0
    )
    res = json.loads((tmp_path / "clustering.json").read_text())
    assert res["results"]["kmeans"]["metrics"]["n_clusters"] == 3
    assert "retrospective_vs_simulated_outcome" in res["results"]["kmeans"]
    clusters = pd.read_csv(tmp_path / "clusters.csv")
    assert len(clusters) == 50 and {"kmeans", "dbscan"} <= set(clusters)


def test_cli_cluster_observation_level(csvs, tmp_path):
    assert (
        main(
            [
                "cluster",
                "--input",
                str(csvs / "obs.csv"),
                "--level",
                "observation",
                "--algorithms",
                "kmeans",
                "--k",
                "2",
                "--max-rows",
                "300",
                "--pca-components",
                "0",
                "-o",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert len(pd.read_csv(tmp_path / "clusters.csv")) == 300


def test_cli_reduce(csvs, tmp_path):
    assert (
        main(
            ["reduce", "--input", str(csvs / "obs.csv"), "--n-components", "3", "-o", str(tmp_path)]
        )
        == 0
    )
    pca = json.loads((tmp_path / "pca.json").read_text())
    assert pca["n_components"] == 3 and len(pca["cumulative_explained_variance"]) == 3
    assert (tmp_path / "explained_variance.png").exists()
    assert {"PC1", "PC3", "patient_id"} <= set(pd.read_csv(tmp_path / "components.csv"))


def test_cli_detect_anomalies(csvs, tmp_path):
    assert (
        main(
            [
                "detect-anomalies",
                "--input",
                str(csvs / "obs.csv"),
                "--artifacts",
                str(csvs / "artifacts.csv"),
                "--methods",
                "iqr",
                "lof",
                "-o",
                str(tmp_path),
            ]
        )
        == 0
    )
    res = json.loads((tmp_path / "anomalies.json").read_text())
    assert res["results"]["iqr"]["evaluated_on"] == "held-out patients"
    assert res["results"]["iqr"]["evaluation"]["vs_artifacts"]["n_artifact_rows"] > 0
    scores = pd.read_csv(tmp_path / "anomaly_scores.csv")
    assert {"iqr_score", "iqr_flag", "lof_score", "split"} <= set(scores)


def test_cli_unsupervised(tmp_path, capsys):
    assert (
        main(
            [
                "unsupervised",
                "-o",
                str(tmp_path),
                "--n-patients",
                "50",
                "--algorithms",
                "kmeans",
                "gmm",
                "--no-plots",
            ]
        )
        == 0
    )
    rep = json.loads((tmp_path / "report.json").read_text())
    assert set(rep["clustering"]) == {"kmeans", "gmm"}
    assert "not sepsis predictions" in capsys.readouterr().out


def test_cli_invalid(csvs, tmp_path):
    with pytest.raises(SystemExit):
        main(["cluster", "--input", "x.csv", "-o", str(tmp_path), "--algorithms", "spectral"])
    assert main(["cluster", "--input", str(tmp_path / "missing.csv"), "-o", str(tmp_path)]) == 2
    assert (
        main(["cluster", "--input", str(csvs / "obs.csv"), "-o", str(tmp_path), "--k", "500"]) == 2
    )
    assert (
        main(
            [
                "reduce",
                "--input",
                str(csvs / "obs.csv"),
                "-o",
                str(tmp_path),
                "--include",
                "nothing*",
            ]
        )
        == 2
    )


# --- Phase 8.8: persisted PCA coordinates and anomaly score distributions ---------------
def test_pca_scores_are_the_fitted_projection_with_the_experiments_own_labels(run):
    report, _ = run
    sc = report["pca"]["scores"]
    rows = sc["patients"]
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    assert len(train) == report["data"]["n_patients_train"]
    assert len(test) == report["data"]["n_patients_test"]
    assert not {r["patient_id"] for r in train} & {r["patient_id"] for r in test}
    # PCA is fitted on (centred) training patients: their scores have mean ~0; held-out
    # patients are only projected, so nothing forces theirs to.
    assert abs(np.mean([r["pc1"] for r in train])) < 1e-3
    assert abs(np.mean([r["pc2"] for r in train])) < 1e-3
    for name, m in report["clustering"].items():
        sizes: dict[str, int] = {}
        for r in train:
            sizes[str(r["clusters"][name])] = sizes.get(str(r["clusters"][name]), 0) + 1
        noise = sizes.pop("-1", 0)
        assert sizes == {str(k): v for k, v in m["train"]["cluster_sizes"].items()}
        assert noise == m["train"]["noise_points"]
        if m["test"] is None:  # no rule for unseen patients: never invented
            assert all(r["clusters"][name] is None for r in test)
        else:
            assert all(r["clusters"][name] is not None for r in test)


def test_pca_scores_do_not_depend_on_labels(run):
    report, _ = run
    ds = generate_dataset(TINY.generator)
    rng = np.random.default_rng(1)
    obs = ds.observations.assign(risk_label=rng.integers(0, 2, len(ds.observations)))
    other = run_unsupervised(TINY, observations=obs, patients=ds.patients, artifacts=ds.artifacts)
    assert other["pca"]["scores"] == report["pca"]["scores"]


def test_anomaly_score_distribution_accounts_for_every_test_row(run):
    report, _ = run
    for m, a in report["anomaly_detection"].items():
        h = a["score_distribution"]
        assert h["available"] and h["split"] == "test"
        assert len(h["bin_edges"]) == len(next(iter(h["groups"].values()))["counts"]) + 1
        total = sum(sum(g["counts"]) + g["overflow"] for g in h["groups"].values())
        assert total + h["n_non_finite"] == a["test"]["n_rows"], m
        assert h["threshold"] == a["threshold"]
        if "injected_artifact" in h["groups"]:
            assert (
                h["groups"]["injected_artifact"]["n"]
                == a["test"]["vs_artifacts"]["n_artifact_rows"]
            )
