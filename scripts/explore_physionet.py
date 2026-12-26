"""Exploratory clustering and unlabeled anomaly scoring on PhysioNet."""

import argparse
import json
import warnings
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from sepsis_synth.anomaly import ANOMALY_METHODS, AnomalyConfig, fit_detector
from sepsis_synth.clustering import CLUSTERING_ALGORITHMS, cluster_metrics, fit_clustering
from sepsisguard.data.physionet import FEATURE_COLUMNS, iter_patients
from sepsisguard.evaluation.splits import patient_level_split
from sepsisguard.features.physionet import make_physionet_preprocessor

SIGNALS = FEATURE_COLUMNS[:7]
WINDOW = 12


def samples(dataset):
    outcomes = {p.patient_id: int(p.septic) for p in iter_patients(dataset)}
    split = patient_level_split(outcomes)
    rng = np.random.default_rng(42)
    train_ids = set(rng.choice(sorted(split.train), 1800, replace=False))
    validation_ids = set(rng.choice(sorted(split.validation), 600, replace=False))
    profiles, train_rows, validation_rows = [], [], []
    for patient in iter_patients(dataset):
        if patient.patient_id in train_ids:
            rows = np.asarray(patient.features)[:, : len(SIGNALS)]
            train_rows.extend(rows[rng.choice(len(rows), min(4, len(rows)), replace=False)])
            window = rows[np.asarray(patient.features)[:, -1] <= WINDOW]
            if len(window) == WINDOW:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Mean of empty slice")
                    means = np.nanmean(window, axis=0)
                profiles.append(np.r_[means, np.isnan(window).mean(axis=0)])
        elif patient.patient_id in validation_ids:
            rows = np.asarray(patient.features)[:, : len(SIGNALS)]
            validation_rows.extend(rows[rng.choice(len(rows), min(4, len(rows)), replace=False)])
    return (
        np.asarray(profiles),
        pd.DataFrame(train_rows, columns=SIGNALS),
        pd.DataFrame(validation_rows, columns=SIGNALS),
    )


def explore(dataset, output):
    started = perf_counter()
    profiles, train, validation = samples(dataset)
    matrix = make_physionet_preprocessor(scale=True).fit_transform(profiles)
    pca = PCA().fit(matrix)
    projection = pca.transform(matrix)[:, :2]
    report = {
        "source": "PhysioNet/CinC 2019",
        "patient_window_hours": WINDOW,
        "training_patient_profiles": len(profiles),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "clusters": {},
        "anomaly_training_hours": len(train),
        "anomaly_validation_hours": len(validation),
        "anomaly_label_status": "No verified anomaly labels",
        "anomalies": {},
    }

    figure, axes = plt.subplots(
        2, 2, figsize=(10, 8), layout="constrained", sharex=True, sharey=True
    )
    for name, axis in zip(CLUSTERING_ALGORITHMS, axes.flat, strict=True):
        fitted = fit_clustering(name, matrix)
        metrics = cluster_metrics(matrix, fitted.labels)
        cluster_profiles = {}
        for label in range(metrics["n_clusters"]):
            group = profiles[fitted.labels == label]
            if len(group) < 10:
                continue
            cluster_profiles[str(label)] = {
                f"{signal}_median_of_patient_means": (
                    float(np.nanmedian(values)) if np.isfinite(values).any() else None
                )
                for signal, values in zip(SIGNALS, group[:, : len(SIGNALS)].T, strict=True)
            }
        report["clusters"][name] = {
            **metrics,
            "params": fitted.params,
            "notes": fitted.notes,
            "profiles": cluster_profiles,
        }
        axis.hexbin(
            *projection.T,
            C=fitted.labels,
            reduce_C_function=dominant_label,
            mincnt=5,
            gridsize=22,
            cmap="tab10",
            vmin=-1,
            vmax=4,
        )
        axis.set(title=name, xlabel="Principal component 1", ylabel="Principal component 2")
    figure.suptitle("PhysioNet admission profiles — dominant cluster in each PCA bin")
    figure.savefig(output / "physionet_clusters.png", dpi=140)
    plt.close(figure)

    config = AnomalyConfig(iqr_signals=SIGNALS, n_estimators=100)
    for method in ANOMALY_METHODS:
        detector = fit_detector(method, train, config)
        scores = detector.score(validation)
        report["anomalies"][method] = {
            "threshold": detector.threshold,
            "validation_flag_fraction": float(detector.flag(validation).mean()),
            "validation_median_score": float(np.median(scores)),
        }
    report["elapsed_seconds"] = round(perf_counter() - started, 2)
    return report


def dominant_label(labels):
    return np.bincount(np.asarray(labels, dtype=int) + 1).argmax() - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    output = Path("reports")
    with threadpool_limits(limits=3):
        report = explore(args.dataset, output)
    path = output / "physionet_exploratory.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
