"""Static Matplotlib figures for experiment reports (PNG, non-interactive backend).

Colour follows the model, not its rank: each algorithm has a fixed categorical slot, so
it gets the same colour in every chart and every run. Charts with two or more series
always have a legend. Text uses neutral inks, never series colours.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from sepsis_synth.algorithms import ALGORITHMS, DISPLAY_NAMES

# Validated categorical palette (light surface), fixed order, one slot per algorithm.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
MODEL_COLORS = dict(zip(ALGORITHMS, SERIES_COLORS, strict=True))
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"
SEQUENTIAL_BLUES = ("#eef5fd", "#257de0", "#0b3a73")
SYNTHETIC_NOTE = "Synthetic data only - not evidence of clinical performance"

Curves = Mapping[str, tuple[np.ndarray, np.ndarray]]


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=12, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _finish(fig, path: Path) -> Path:
    fig.text(0.01, 0.01, SYNTHETIC_NOTE, color=TEXT_SECONDARY, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def _label(name: str, value: float | None, metric: str) -> str:
    base = DISPLAY_NAMES.get(name, name)
    return f"{base} ({metric} {value:.3f})" if value is not None else base


def plot_roc_curves(curves: Curves, path: Path, title: str = "ROC curves (validation)") -> Path:
    from sklearn.metrics import roc_auc_score

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color=REFERENCE, linewidth=1, label="Chance")
    for name, (y, p) in curves.items():
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax.plot(
            fpr, tpr, color=MODEL_COLORS.get(name), linewidth=2, label=_label(name, auc, "AUROC")
        )
    _style(ax, title, "False positive rate (1 - specificity)", "True positive rate (recall)")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY, loc="lower right")
    return _finish(fig, path)


def plot_pr_curves(
    curves: Curves, path: Path, title: str = "Precision-recall curves (validation)"
) -> Path:
    from sklearn.metrics import average_precision_score

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    prevalence = None
    for name, (y, p) in curves.items():
        if y.sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        prevalence = float(np.mean(y))
        ax.plot(
            recall,
            precision,
            color=MODEL_COLORS.get(name),
            linewidth=2,
            label=_label(name, ap, "AUPRC"),
        )
    if prevalence is not None:
        ax.axhline(
            prevalence,
            linestyle="--",
            color=REFERENCE,
            linewidth=1,
            label=f"Prevalence ({prevalence:.2f})",
        )
    _style(ax, title, "Recall", "Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY, loc="lower left")
    return _finish(fig, path)


def _reliability(y: np.ndarray, p: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    edges = np.arange(n_bins + 1) / n_bins
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    xs, ys = [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            xs.append(p[m].mean())
            ys.append(y[m].mean())
    return np.array(xs), np.array(ys)


def plot_calibration_curves(
    curves: Curves,
    path: Path,
    title: str,
    n_bins: int = 10,
    styles: Mapping[str, str] | None = None,
    colors: Mapping[str, str] | None = None,
) -> Path:
    """Reliability curves. ``curves`` keys are series labels (model names or variants)."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot(
        [0, 1], [0, 1], linestyle="--", color=REFERENCE, linewidth=1, label="Perfect calibration"
    )
    for key, (y, p) in curves.items():
        xs, ys = _reliability(np.asarray(y), np.asarray(p), n_bins)
        color = (colors or {}).get(key, MODEL_COLORS.get(key, SERIES_COLORS[0]))
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=4,
            linewidth=2,
            color=color,
            linestyle=(styles or {}).get(key, "-"),
            label=DISPLAY_NAMES.get(key, key),
        )
    _style(ax, title, "Mean predicted probability", "Observed event rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY, loc="upper left")
    return _finish(fig, path)


def plot_confusion_matrix(cm: Mapping[str, int], path: Path, title: str) -> Path:
    from matplotlib.colors import LinearSegmentedColormap

    grid = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    cmap = LinearSegmentedColormap.from_list("seq", SEQUENTIAL_BLUES)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(grid, cmap=cmap)
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    threshold = grid.max() / 2 if grid.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{labels[i][j]}\n{grid[i, j]:,}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if grid[i, j] > threshold else TEXT_PRIMARY,
            )
    ax.set_xticks([0, 1], ["Predicted 0", "Predicted 1"])
    ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return _finish(fig, path)


def plot_model_comparison(
    table: Mapping[str, Mapping[str, float | None]],
    metrics: Sequence[str],
    path: Path,
    title: str = "Model comparison (validation)",
) -> Path:
    """Small multiples: one horizontal bar panel per metric, models in fixed order."""
    names = [n for n in ALGORITHMS if n in table]
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(3.0 * len(metrics), 0.45 * len(names) + 1.6), sharey=True
    )
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics, strict=True):
        values = [table[n].get(metric) or 0.0 for n in names]
        y = np.arange(len(names))
        ax.barh(
            y,
            values,
            color=[MODEL_COLORS[n] for n in names],
            height=0.7,
            edgecolor="white",
            linewidth=2,
        )
        for yi, v in zip(y, values, strict=True):
            ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=7, color=TEXT_PRIMARY)
        _style(ax, metric, "", "")
        ax.set_xlim(0, 1.15)
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
    axes[0].set_yticks(np.arange(len(names)), [DISPLAY_NAMES[n] for n in names])
    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=12, x=0.01, ha="left")
    return _finish(fig, path)


def plot_lead_times(lead_times: Sequence[float], path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    if len(lead_times):
        bins = np.arange(0, max(lead_times) + 2) - 0.5
        ax.hist(lead_times, bins=bins, color=SERIES_COLORS[0], edgecolor="white", linewidth=2)
    _style(ax, title, "Hours between first early alert and simulated onset", "Patients")
    return _finish(fig, path)
