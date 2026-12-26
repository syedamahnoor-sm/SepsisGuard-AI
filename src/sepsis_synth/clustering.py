"""Clustering algorithms, internal validity metrics, K selection and stability.

Algorithms and what they can do with unseen rows:

========================  ==========================================================
``kmeans``                predicts: nearest learned centroid
``gmm``                   predicts: most probable learned mixture component
``agglomerative``         **no prediction**: the hierarchy is defined only for the
                          rows it was built on
``dbscan``                **no prediction**: core-sample density is defined only for
                          the fitted rows; we do not invent a nearest-core rule
========================  ==========================================================

:func:`predict_clusters` raises :class:`PredictionNotSupportedError` for the latter two.

Labels (simulated outcomes) are never used here to choose hyperparameters. Agreement
with labels is computed separately by :func:`retrospective_agreement` and reported as
a retrospective description only.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

CLUSTERING_ALGORITHMS = ("kmeans", "agglomerative", "dbscan", "gmm")
DISPLAY_NAMES = {
    "kmeans": "K-Means",
    "agglomerative": "Agglomerative (Ward)",
    "dbscan": "DBSCAN",
    "gmm": "Gaussian mixture",
}
SUPPORTS_PREDICT = {"kmeans": True, "gmm": True, "agglomerative": False, "dbscan": False}
NOISE = -1
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "kmeans": {"n_clusters": 4, "n_init": 10},
    "agglomerative": {"n_clusters": 4, "linkage": "ward"},
    "dbscan": {"eps": "auto", "min_samples": 5, "eps_quantile": 0.9},
    "gmm": {"n_components": 4, "covariance_type": "diag", "n_init": 3},
}
#: Silhouette on more rows than this is computed on a seeded sample (O(n^2) memory).
SILHOUETTE_SAMPLE = 5000


class PredictionNotSupportedError(NotImplementedError):
    """The clustering algorithm cannot assign unseen rows."""


@dataclass
class ClusteringResult:
    algorithm: str
    labels: np.ndarray
    model: Any
    params: dict[str, Any]
    fit_seconds: float
    notes: list[str] = field(default_factory=list)

    @property
    def supports_predict(self) -> bool:
        return SUPPORTS_PREDICT[self.algorithm]

    @property
    def n_clusters(self) -> int:
        return len(set(self.labels.tolist()) - {NOISE})

    @property
    def noise_fraction(self) -> float:
        return float(np.mean(self.labels == NOISE)) if len(self.labels) else 0.0


def resolve_params(name: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if name not in CLUSTERING_ALGORITHMS:
        raise ValueError(f"unknown clustering algorithm {name!r}; choose {CLUSTERING_ALGORITHMS}")
    merged = {**DEFAULT_PARAMS[name], **(params or {})}
    unknown = set(merged) - set(DEFAULT_PARAMS[name])
    if unknown:
        raise ValueError(f"unknown parameters for {name}: {sorted(unknown)}")
    k_key = {"kmeans": "n_clusters", "agglomerative": "n_clusters", "gmm": "n_components"}.get(name)
    if k_key is not None and (not isinstance(merged[k_key], int) or merged[k_key] < 1):
        raise ValueError(f"{k_key} must be a positive integer")
    if name == "dbscan":
        if merged["eps"] != "auto" and (
            not isinstance(merged["eps"], int | float) or merged["eps"] <= 0
        ):
            raise ValueError("eps must be > 0 or 'auto'")
        if not isinstance(merged["min_samples"], int) or merged["min_samples"] < 1:
            raise ValueError("min_samples must be a positive integer")
        if not 0 < merged["eps_quantile"] < 1:
            raise ValueError("eps_quantile must be in (0, 1)")
    if name == "agglomerative" and merged["linkage"] not in (
        "ward",
        "complete",
        "average",
        "single",
    ):
        raise ValueError("linkage must be ward, complete, average or single")
    if name == "gmm" and merged["covariance_type"] not in ("full", "tied", "diag", "spherical"):
        raise ValueError("covariance_type must be full, tied, diag or spherical")
    return merged


def auto_eps(X: np.ndarray, min_samples: int, quantile: float = 0.9) -> float:
    """Label-free DBSCAN radius: a quantile of each row's distance to its
    ``min_samples``-th nearest neighbour (the "k-distance" heuristic)."""
    k = min(min_samples, len(X) - 1)
    if k < 1:
        raise ValueError("need at least 2 rows to estimate eps")
    dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    eps = float(np.quantile(dist[:, k], quantile))
    return eps if eps > 0 else 1e-6


def fit_clustering(
    name: str, X: np.ndarray, params: Mapping[str, Any] | None = None, seed: int = 42
) -> ClusteringResult:
    """Fit one algorithm on ``X`` (already imputed/scaled). Labels never enter here."""
    p = resolve_params(name, params)
    X = _check_matrix(X)
    n = len(X)
    notes: list[str] = []
    k_key = {"kmeans": "n_clusters", "agglomerative": "n_clusters", "gmm": "n_components"}.get(name)
    if k_key is not None and p[k_key] > n:
        raise ValueError(f"{k_key}={p[k_key]} exceeds the number of rows ({n})")
    t0 = time.perf_counter()
    if name == "kmeans":
        model = KMeans(n_clusters=p["n_clusters"], n_init=p["n_init"], random_state=seed).fit(X)
        labels = model.labels_
    elif name == "agglomerative":
        model = AgglomerativeClustering(n_clusters=p["n_clusters"], linkage=p["linkage"])
        labels = model.fit_predict(X)
    elif name == "dbscan":
        eps = auto_eps(X, p["min_samples"], p["eps_quantile"]) if p["eps"] == "auto" else p["eps"]
        p = {**p, "eps_used": float(eps)}
        model = DBSCAN(eps=eps, min_samples=p["min_samples"]).fit(X)
        labels = model.labels_
    else:
        model = GaussianMixture(
            n_components=p["n_components"],
            covariance_type=p["covariance_type"],
            n_init=p["n_init"],
            random_state=seed,
            reg_covar=1e-4,
        ).fit(X)
        labels = model.predict(X)
        if not model.converged_:
            notes.append("Gaussian mixture did not converge")
    seconds = time.perf_counter() - t0
    result = ClusteringResult(name, np.asarray(labels, dtype=int), model, dict(p), seconds, notes)
    if result.n_clusters < 2:
        notes.append(f"{name} produced {result.n_clusters} cluster(s); internal metrics undefined")
    if result.noise_fraction > 0.5:
        notes.append(f"{name} labelled {result.noise_fraction:.0%} of rows as noise")
    return result


def predict_clusters(result: ClusteringResult, X_new: np.ndarray) -> np.ndarray:
    """Assign unseen rows. Only K-Means and Gaussian mixtures support this."""
    if not result.supports_predict:
        raise PredictionNotSupportedError(
            f"{result.algorithm} cannot assign unseen observations; refit on the combined data "
            "or use kmeans/gmm"
        )
    return np.asarray(result.model.predict(_check_matrix(X_new)), dtype=int)


def _check_matrix(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError("clustering needs a 2-D matrix with at least 2 rows")
    if not np.isfinite(X).all():
        raise ValueError("input contains NaN or infinite values; impute first")
    return X


def cluster_metrics(X: np.ndarray, labels: np.ndarray, seed: int = 42) -> dict[str, Any]:
    """Internal validity metrics, computed on non-noise rows.

    Silhouette (higher better, -1..1), Davies-Bouldin (lower better, >= 0) and
    Calinski-Harabasz (higher better) are ``None`` when undefined: fewer than 2 clusters
    among non-noise rows, or every non-noise row in its own cluster.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    if len(labels) != len(X):
        raise ValueError("labels and X differ in length")
    sizes = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True), strict=True)}
    mask = labels != NOISE
    core_labels = labels[mask]
    k = len(np.unique(core_labels))
    out: dict[str, Any] = {
        "n_rows": len(labels),
        "n_clusters": int(k),
        "cluster_sizes": {str(c): s for c, s in sizes.items() if c != NOISE},
        "noise_points": int((~mask).sum()),
        "noise_fraction": float((~mask).mean()) if len(labels) else 0.0,
        "silhouette": None,
        "davies_bouldin": None,
        "calinski_harabasz": None,
        "largest_cluster_fraction": (
            max((s for c, s in sizes.items() if c != NOISE), default=0) / len(labels)
        )
        if len(labels)
        else None,
    }
    if 2 <= k < mask.sum():
        Xc = X[mask]
        sample = min(SILHOUETTE_SAMPLE, len(Xc))
        out["silhouette"] = float(
            silhouette_score(
                Xc, core_labels, sample_size=sample if sample < len(Xc) else None, random_state=seed
            )
        )
        out["davies_bouldin"] = float(davies_bouldin_score(Xc, core_labels))
        out["calinski_harabasz"] = float(calinski_harabasz_score(Xc, core_labels))
    return out


def retrospective_agreement(labels: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    """ARI and NMI against a retained reference (e.g. simulated outcome).

    Retrospective only: never used for fitting or selection. Noise (-1) counts as its own
    group. ``None`` when the reference has fewer than 2 classes.
    """
    labels, reference = np.asarray(labels), np.asarray(reference)
    if len(labels) != len(reference):
        raise ValueError("labels and reference differ in length")
    if len(np.unique(reference)) < 2:
        return {"adjusted_rand_index": None, "normalized_mutual_info": None}
    return {
        "adjusted_rand_index": float(adjusted_rand_score(reference, labels)),
        "normalized_mutual_info": float(normalized_mutual_info_score(reference, labels)),
    }


def elbow_point(ks: Sequence[int], inertias: Sequence[float]) -> int:
    """K at the maximum distance from the straight line joining the first and last
    (k, inertia) points, after normalising both axes to [0, 1]."""
    ks_a, inert = np.asarray(ks, dtype=float), np.asarray(inertias, dtype=float)
    if len(ks_a) < 3:
        return int(ks_a[0])
    x = (ks_a - ks_a[0]) / (ks_a[-1] - ks_a[0])
    span = inert[0] - inert[-1]
    y = (inert - inert[-1]) / span if span > 0 else np.zeros_like(inert)
    # Line from (0, 1) to (1, 0): distance ∝ |x + y - 1|; below-line points are the elbow.
    dist = (1.0 - x - y) / np.sqrt(2.0)
    return int(ks_a[int(np.argmax(dist))])


def select_k(
    X: np.ndarray, k_values: Sequence[int] = range(2, 9), seed: int = 42, n_init: int = 10
) -> dict[str, Any]:
    """K-Means elbow (inertia) and silhouette curves. The recommended K is the silhouette
    maximum; the elbow K is reported alongside it. No labels are involved."""
    X = _check_matrix(X)
    ks = sorted({int(k) for k in k_values if 2 <= int(k) < len(X)})
    if not ks:
        raise ValueError("no valid K values (need 2 <= K < number of rows)")
    rows = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
        m = cluster_metrics(X, model.labels_, seed)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": m["silhouette"],
                "davies_bouldin": m["davies_bouldin"],
                "calinski_harabasz": m["calinski_harabasz"],
            }
        )
    sil = [(r["silhouette"] if r["silhouette"] is not None else -np.inf) for r in rows]
    return {
        "k_values": ks,
        "curve": rows,
        "elbow_k": elbow_point(ks, [r["inertia"] for r in rows]),
        "silhouette_k": int(ks[int(np.argmax(sil))]),
        "rule": "K with the highest mean silhouette on training rows; elbow K reported "
        "for comparison. Labels are not used.",
    }


def stability(
    name: str,
    X: np.ndarray,
    params: Mapping[str, Any] | None = None,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    subsample: float = 0.8,
) -> dict[str, Any]:
    """Cluster stability: refit on a seeded ``subsample`` of rows per seed (the
    algorithm's own seed varies too), then ARI between every pair of runs on the rows
    both runs contain. 1.0 = identical partitions."""
    X = _check_matrix(X)
    if len(seeds) < 2:
        raise ValueError("stability needs at least 2 seeds")
    if not 0 < subsample <= 1:
        raise ValueError("subsample must be in (0, 1]")
    runs = []
    n_clusters = []
    m = max(2, round(subsample * len(X)))
    k_key = {"kmeans": "n_clusters", "agglomerative": "n_clusters", "gmm": "n_components"}.get(name)
    k = resolve_params(name, params).get(k_key) if k_key else None
    if k is not None and k > m:
        return {
            "seeds": list(seeds),
            "subsample": subsample,
            "n_clusters_per_run": [],
            "pairwise_ari_mean": None,
            "pairwise_ari_min": None,
            "n_pairs": 0,
            "note": f"undefined: {k_key}={k} exceeds the subsample size ({m} rows)",
        }
    for s in seeds:
        idx = np.sort(np.random.default_rng(s).choice(len(X), m, replace=False))
        labels = np.full(len(X), np.iinfo(np.int64).min)
        fitted = fit_clustering(name, X[idx], params, seed=s)
        labels[idx] = fitted.labels
        n_clusters.append(fitted.n_clusters)
        runs.append(labels)
    aris = []
    for a, b in itertools.combinations(runs, 2):
        both = (a != np.iinfo(np.int64).min) & (b != np.iinfo(np.int64).min)
        aris.append(float(adjusted_rand_score(a[both], b[both])))
    degenerate = min(n_clusters) < 2
    return {
        "seeds": list(seeds),
        "subsample": subsample,
        "n_clusters_per_run": n_clusters,
        # ARI between (near-)single-cluster partitions says nothing about structure.
        "pairwise_ari_mean": None if degenerate else float(np.mean(aris)),
        "pairwise_ari_min": None if degenerate else float(np.min(aris)),
        "n_pairs": len(aris),
        "note": "undefined: at least one run found fewer than 2 clusters" if degenerate else None,
    }


def dbscan_eps_sweep(
    X: np.ndarray,
    min_samples: int = 5,
    quantiles: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
) -> list[dict[str, Any]]:
    """How DBSCAN's result changes with the k-distance quantile used for eps (label-free)."""
    X = _check_matrix(X)
    rows = []
    for q in quantiles:
        res = fit_clustering("dbscan", X, {"min_samples": min_samples, "eps_quantile": q})
        m = cluster_metrics(X, res.labels)
        rows.append(
            {
                "eps_quantile": q,
                "eps": res.params["eps_used"],
                "n_clusters": m["n_clusters"],
                "noise_fraction": m["noise_fraction"],
                "silhouette": m["silhouette"],
            }
        )
    return rows
