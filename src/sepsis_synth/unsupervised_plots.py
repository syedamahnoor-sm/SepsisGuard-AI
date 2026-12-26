"""Static Matplotlib figures for the unsupervised report (PNG, Agg backend).

Cluster colours use the same validated categorical palette as Phase 3, in fixed slot
order (cluster 0 -> slot 1, ...). DBSCAN noise is always neutral grey. Clusters beyond
the seventh share a darker grey and are labelled "other". The profile heatmap uses
a diverging blue <-> red scale with a neutral grey midpoint (0 = cohort average).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from sepsis_synth.anomaly import DISPLAY_NAMES as ANOMALY_NAMES
from sepsis_synth.clustering import DISPLAY_NAMES as CLUSTER_NAMES
from sepsis_synth.clustering import NOISE
from sepsis_synth.plots import (
    GRID,
    REFERENCE,
    SERIES_COLORS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _finish,
    _style,
)

OTHER = "#5c5c5c"
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#257de0", "#efefef", "#ec4647"])
METHOD_COLORS = {
    "isolation_forest": SERIES_COLORS[0],
    "lof": SERIES_COLORS[1],
    "iqr": SERIES_COLORS[2],
}


def cluster_color(label: int) -> str:
    if label == NOISE:
        return REFERENCE
    return SERIES_COLORS[label] if 0 <= label < len(SERIES_COLORS) else OTHER


def cluster_name(label: int) -> str:
    return "Noise" if label == NOISE else f"C{label}"


def plot_elbow_silhouette(selection: Mapping, path: Path) -> Path:
    """Two panels with their own axes: inertia (elbow) and mean silhouette vs K."""
    curve = selection["curve"]
    ks = [r["k"] for r in curve]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot(
        ks,
        [r["inertia"] for r in curve],
        color=SERIES_COLORS[0],
        linewidth=2,
        marker="o",
        markersize=6,
    )
    a.axvline(selection["elbow_k"], color=REFERENCE, linestyle="--", linewidth=1)
    a.annotate(
        f"elbow K={selection['elbow_k']}",
        (selection["elbow_k"], max(r["inertia"] for r in curve)),
        xytext=(5, -5),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=8,
        va="top",
    )
    _style(
        a,
        "K-Means elbow (training patients)",
        "Number of clusters K",
        "Inertia (within-cluster SS)",
    )
    sil = [r["silhouette"] if r["silhouette"] is not None else np.nan for r in curve]
    b.plot(ks, sil, color=SERIES_COLORS[0], linewidth=2, marker="o", markersize=6)
    b.axvline(selection["silhouette_k"], color=REFERENCE, linestyle="--", linewidth=1)
    b.annotate(
        f"selected K={selection['silhouette_k']}",
        (selection["silhouette_k"], np.nanmax(sil)),
        xytext=(5, -5),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=8,
        va="top",
    )
    _style(b, "Mean silhouette by K", "Number of clusters K", "Mean silhouette (higher = better)")
    for ax in (a, b):
        ax.set_xticks(ks)
    return _finish(fig, path)


def plot_silhouette_samples(X: np.ndarray, labels: np.ndarray, path: Path, title: str) -> Path:
    """Classic silhouette diagram: per-row silhouette, sorted within each cluster."""
    from sklearn.metrics import silhouette_samples

    mask = labels != NOISE
    X, labels = X[mask], labels[mask]
    values = silhouette_samples(X, labels)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    y = 0
    for c in sorted(np.unique(labels)):
        v = np.sort(values[labels == c])
        ax.fill_betweenx(np.arange(y, y + len(v)), 0, v, color=cluster_color(int(c)), linewidth=0)
        ax.text(
            -0.02,
            y + len(v) / 2,
            cluster_name(int(c)),
            ha="right",
            va="center",
            color=TEXT_PRIMARY,
            fontsize=8,
        )
        y += len(v) + 4
    mean = float(values.mean())
    ax.axvline(mean, color=REFERENCE, linestyle="--", linewidth=1)
    ax.annotate(
        f"mean {mean:.3f}",
        (mean, y),
        xytext=(4, -4),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=8,
        va="top",
    )
    ax.set_yticks([])
    _style(ax, title, "Silhouette coefficient", "Rows, grouped by cluster")
    ax.set_xlim(min(-0.2, values.min() - 0.05), max(0.6, values.max() + 0.05))
    return _finish(fig, path)


def plot_pca_clusters(
    P: np.ndarray, assignments: Mapping[str, np.ndarray], explained: Sequence[float], path: Path
) -> Path:
    """Small multiples: PC1 vs PC2 coloured by each algorithm's clusters."""
    n = len(assignments)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.8), sharex=True, sharey=True, squeeze=False)
    for ax, (name, labels) in zip(axes[0], assignments.items(), strict=True):
        for c in sorted(np.unique(labels)):
            m = labels == c
            ax.scatter(
                P[m, 0],
                P[m, 1],
                s=16,
                color=cluster_color(int(c)),
                edgecolor="white",
                linewidth=0.5,
                label=cluster_name(int(c)),
            )
        _style(
            ax,
            CLUSTER_NAMES.get(name, name),
            f"PC1 ({explained[0]:.0%})",
            f"PC2 ({explained[1]:.0%})" if ax is axes[0][0] else "",
        )
        ax.legend(frameon=False, fontsize=7, labelcolor=TEXT_PRIMARY, loc="best", markerscale=0.8)
    fig.suptitle("Clusters in PCA space (training patients)", x=0.01, ha="left", color=TEXT_PRIMARY)
    return _finish(fig, path)


def plot_explained_variance(ratios: Sequence[float], path: Path) -> Path:
    """Per-component explained variance (bars) and cumulative (line), one 0-1 axis."""
    ratios = np.asarray(ratios)
    idx = np.arange(1, len(ratios) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.bar(idx, ratios, color=SERIES_COLORS[0], width=0.6, label="Per component")
    ax.plot(
        idx,
        np.cumsum(ratios),
        color=SERIES_COLORS[1],
        linewidth=2,
        marker="o",
        markersize=6,
        label="Cumulative",
    )
    for i, c in zip(idx, np.cumsum(ratios), strict=True):
        if i in (1, len(ratios)):
            ax.annotate(
                f"{c:.0%}",
                (i, c),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                color=TEXT_PRIMARY,
                fontsize=8,
            )
    ax.set_ylim(0, 1.05)
    ax.set_xticks(idx, [f"PC{i}" for i in idx], fontsize=8)
    _style(
        ax,
        "PCA explained variance (fitted on training patients)",
        "Component",
        "Fraction of variance",
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY, loc="center right")
    return _finish(fig, path)


def plot_dendrogram(
    X: np.ndarray, path: Path, k: int, truncate: int = 30, method: str = "ward"
) -> Path:
    from scipy.cluster.hierarchy import dendrogram, linkage

    Z = linkage(X, method=method)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2 if k >= 2 else None
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=truncate,
        ax=ax,
        color_threshold=0,
        above_threshold_color=SERIES_COLORS[0],
        show_leaf_counts=True,
        leaf_font_size=7,
    )
    if cut is not None:
        ax.axhline(cut, color=REFERENCE, linestyle="--", linewidth=1)
        ax.annotate(
            f"cut for K={k}",
            (ax.get_xlim()[1], cut),
            xytext=(-4, 4),
            textcoords="offset points",
            ha="right",
            color=TEXT_SECONDARY,
            fontsize=8,
        )
    _style(
        ax,
        f"{method.capitalize()}-linkage hierarchical clustering (training patients, last merges)",
        "Patients (leaf counts in parentheses)",
        "Merge distance",
    )
    ax.grid(False, axis="x")
    return _finish(fig, path)


def plot_cluster_sizes(
    sizes: Mapping[str, Mapping[str, int]], noise: Mapping[str, int], path: Path
) -> Path:
    """Small multiples: one bar chart of cluster sizes per algorithm (noise in grey)."""
    n = len(sizes)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.6), sharey=True, squeeze=False)
    for ax, (name, s) in zip(axes[0], sizes.items(), strict=True):
        labels = [int(c) for c in s]
        counts = list(s.values())
        names = [cluster_name(c) for c in labels]
        colors = [cluster_color(c) for c in labels]
        if noise.get(name):
            names.append("Noise")
            counts.append(noise[name])
            colors.append(REFERENCE)
        bars = ax.bar(names, counts, color=colors, width=0.65)
        for b_, c in zip(bars, counts, strict=True):
            ax.annotate(
                str(c),
                (b_.get_x() + b_.get_width() / 2, c),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=TEXT_PRIMARY,
            )
        _style(ax, CLUSTER_NAMES.get(name, name), "", "Patients" if ax is axes[0][0] else "")
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Cluster sizes (training patients)", x=0.01, ha="left", color=TEXT_PRIMARY)
    return _finish(fig, path)


def plot_profile_heatmap(z: pd.DataFrame, path: Path, title: str) -> Path:
    """Clusters (rows) x features (columns): standardised difference from the cohort mean."""
    lim = max(1.0, float(np.nanmax(np.abs(z.to_numpy()))))
    fig, ax = plt.subplots(figsize=(2.0 + 0.8 * z.shape[1], 2.2 + 0.55 * z.shape[0]))
    im = ax.imshow(z.to_numpy(), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(
        range(z.shape[1]), z.columns, rotation=40, ha="right", fontsize=8, color=TEXT_SECONDARY
    )
    ax.set_yticks(range(z.shape[0]), z.index, fontsize=8, color=TEXT_SECONDARY)
    values = z.to_numpy()
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            v = values[i, j]
            if np.isfinite(v):
                ax.text(
                    j,
                    i,
                    f"{v:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(v) > 0.6 * lim else TEXT_PRIMARY,
                )
    ax.set_title(
        f"{title}\nBlue = below the training-cohort mean, red = above (in SD units)",
        color=TEXT_PRIMARY,
        fontsize=11,
        loc="left",
    )
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("SD vs cohort mean", color=TEXT_SECONDARY, fontsize=8)
    cbar.outline.set_visible(False)
    return _finish(fig, path)


def plot_anomaly_scores(
    scores: Mapping[str, np.ndarray],
    thresholds: Mapping[str, float],
    truth: np.ndarray,
    path: Path,
) -> Path:
    """Per method: score distribution of injected-artifact rows vs other rows."""
    n = len(scores)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8), squeeze=False)
    for ax, (name, s) in zip(axes[0], scores.items(), strict=True):
        hi = np.quantile(s, 0.999) if np.ptp(s) else np.max(s) + 1
        bins = np.linspace(np.min(s), hi, 40)
        s = np.clip(s, None, hi)  # extreme scores go in the last bin instead of disappearing
        ax.hist(s[~truth], bins=bins, color=REFERENCE, density=True, label="Other rows")
        ax.hist(
            s[truth],
            bins=bins,
            color=METHOD_COLORS.get(name, SERIES_COLORS[0]),
            density=True,
            alpha=0.85,
            label="Injected artifact rows",
        )
        ax.axvline(thresholds[name], color=TEXT_PRIMARY, linestyle="--", linewidth=1)
        ax.text(
            thresholds[name],
            0.5 * ax.get_ylim()[1],
            " threshold",
            rotation=90,
            va="center",
            ha="right",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
        _style(
            ax,
            ANOMALY_NAMES.get(name, name),
            "Anomaly score (higher = more unusual)",
            "Density" if ax is axes[0][0] else "",
        )
        ax.legend(frameon=False, fontsize=7, labelcolor=TEXT_PRIMARY, loc="upper right")
    fig.suptitle(
        "Anomaly score distributions (test patients)", x=0.01, ha="left", color=TEXT_PRIMARY
    )
    return _finish(fig, path)


def plot_anomaly_timelines(
    timelines: Mapping[str, pd.DataFrame], methods: Sequence[str], path: Path
) -> Path:
    """One strip chart per patient: hours flagged by each method, injected artifacts, and
    the simulated label period (shaded). Each frame needs ``hour``, ``is_artifact``,
    ``risk_label`` and one boolean column per method."""
    n = len(timelines)
    fig, axes = plt.subplots(n, 1, figsize=(9, 1.0 + 1.25 * n), sharex=True, squeeze=False)
    rows = ["Injected artifact", *[ANOMALY_NAMES[m] for m in methods]]
    for ax, (pid, df) in zip(axes[:, 0], timelines.items(), strict=True):
        lab = df.loc[df["risk_label"] == 1, "hour"]
        if len(lab):
            ax.axvspan(
                lab.min() - 0.5,
                lab.max() + 0.5,
                color="#fbe3e3",
                linewidth=0,
                label="Simulated label = 1",
            )
        ax.scatter(
            df.loc[df["is_artifact"], "hour"],
            np.zeros(int(df["is_artifact"].sum())),
            marker="o",
            s=60,
            facecolor="none",
            edgecolor=TEXT_PRIMARY,
            linewidth=1.5,
        )
        for i, m in enumerate(methods, start=1):
            h = df.loc[df[m], "hour"]
            ax.scatter(
                h, np.full(len(h), i), marker="|", s=120, color=METHOD_COLORS[m], linewidth=2.5
            )
        ax.set_yticks(range(len(rows)), rows, fontsize=8)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.invert_yaxis()
        _style(ax, f"{pid}", "", "")
        ax.title.set_fontsize(9)
        if len(lab):
            ax.legend(frameon=False, fontsize=7, labelcolor=TEXT_PRIMARY, loc="lower right")
    axes[-1, 0].set_xlabel("Hours since admission", color=TEXT_SECONDARY)
    fig.suptitle(
        "Flagged observations along patient timelines (test patients)",
        x=0.01,
        ha="left",
        color=TEXT_PRIMARY,
    )
    axes[0, 0].grid(color=GRID, linewidth=0.8)
    return _finish(fig, path)
