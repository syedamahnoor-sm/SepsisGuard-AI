"""Matplotlib figures for the Phase 5 NLP experiment (static PNGs, Agg backend)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from sepsis_synth.nlp_models import NLP_DISPLAY, REPR_DISPLAY
from sepsis_synth.plots import (
    SEQUENTIAL_BLUES,
    SERIES_COLORS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _finish,
    _style,
)

CATEGORY_DISPLAY = {
    "routine": "Routine",
    "infection_concern": "Infection concern",
    "non_infectious_concern": "Non-infectious concern",
}
REPR_COLORS = dict(zip(REPR_DISPLAY, SERIES_COLORS, strict=False))
_BLUES = LinearSegmentedColormap.from_list("blues", SEQUENTIAL_BLUES)


def plot_text_confusion(
    matrix: Sequence[Sequence[int]], labels: Sequence[str], path: Path, title: str
) -> Path:
    """Row-normalised confusion matrix with counts (rows = true category)."""
    m = np.asarray(matrix, dtype=float)
    rows = m.sum(axis=1, keepdims=True)
    frac = np.divide(m, rows, out=np.zeros_like(m), where=rows > 0)
    names = [CATEGORY_DISPLAY.get(lab, lab) for lab in labels]
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.imshow(frac, cmap=_BLUES, vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(
                j,
                i,
                f"{int(m[i, j])}\n{frac[i, j]:.0%}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if frac[i, j] > 0.55 else TEXT_PRIMARY,
            )
    ax.set_xticks(range(len(names)), names, rotation=15)
    ax.set_yticks(range(len(names)), names)
    _style(ax, title, "Predicted category", "True category")
    ax.grid(False)
    return _finish(fig, path)


def plot_nlp_model_comparison(
    table: pd.DataFrame, path: Path, metric: str = "val_macro_f1", title: str | None = None
) -> Path:
    """Dot plot: one row per classifier, one marker per representation.

    Dots (not bars) because the x-axis is zoomed to the observed range.
    """
    algos = list(dict.fromkeys(table["algorithm"]))
    reps = list(dict.fromkeys(table["representation"]))
    fig, ax = plt.subplots(figsize=(8, 1.4 + 0.7 * len(algos)))
    off = 0.36 / max(1, len(reps) - 1)
    for k, rep in enumerate(reps):
        sub = table[table["representation"] == rep].set_index("algorithm").reindex(algos)
        y = np.arange(len(algos)) + (k - (len(reps) - 1) / 2) * off
        ax.scatter(
            sub[metric],
            y,
            s=60,
            color=REPR_COLORS.get(rep, SERIES_COLORS[k]),
            label=REPR_DISPLAY.get(rep, rep),
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
        )
    lo, hi = float(np.nanmin(table[metric])), float(np.nanmax(table[metric]))
    pad = max(0.01, 0.08 * (hi - lo))
    ax.set_xlim(max(0.0, lo - pad), min(1.0, hi + pad))
    ax.set_yticks(range(len(algos)), [NLP_DISPLAY.get(a, a) for a in algos])
    ax.set_ylim(len(algos) - 0.5, -0.5)
    _style(ax, title or "Validation macro-F1 (held-out template families)", "Macro-F1", "")
    _legend_above(ax, len(reps))
    return _finish(fig, path)


def _legend_above(ax, ncol: int) -> None:
    """Legend in one row between the title and the plot (never over the data)."""
    ax.set_title(ax.get_title(loc="left"), loc="left", color=TEXT_PRIMARY, fontsize=12, pad=26)
    ax.legend(
        frameon=False,
        fontsize=8,
        ncol=ncol,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        borderaxespad=0.2,
        handletextpad=0.3,
    )


def _config_label(key: str) -> str:
    algo, rep = key.split("|")
    return f"{NLP_DISPLAY.get(algo, algo)} · {REPR_DISPLAY.get(rep, rep)}"


def plot_template_gap(report: Mapping[str, Any], path: Path) -> Path:
    """Familiar-template (random split) vs held-out-template macro-F1, per configuration."""
    rows = [
        (k, m["cv_random_macro_f1"], m["cv_family_grouped_macro_f1"])
        for k, m in report["models"].items()
    ]
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.32 * len(rows)))
    y = np.arange(len(rows))
    for i, (_, fam, grp) in enumerate(rows):
        ax.plot([grp, fam], [i, i], color="#cccccc", linewidth=2, zorder=1)
    ax.scatter(
        [r[2] for r in rows],
        y,
        color=SERIES_COLORS[0],
        s=40,
        zorder=2,
        label="Families held out (grouped CV)",
        edgecolors="white",
        linewidths=1.5,
    )
    ax.scatter(
        [r[1] for r in rows],
        y,
        color=SERIES_COLORS[1],
        s=40,
        zorder=2,
        label="Families shared (random CV)",
        edgecolors="white",
        linewidths=1.5,
    )
    labels = [f"{NLP_DISPLAY[k.split('|')[0]]} · {REPR_DISPLAY[k.split('|')[1]]}" for k, *_ in rows]
    ax.set_yticks(y, labels, fontsize=8)
    _style(ax, "Template generalisation gap (training-set CV)", "Macro-F1", "")
    _legend_above(ax, 2)
    return _finish(fig, path)


def plot_class_distribution(counts: Mapping[str, Mapping[str, int]], path: Path) -> Path:
    """Notes per category in each split."""
    splits = list(counts)
    cats = list(CATEGORY_DISPLAY)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.8 / len(splits)
    for k, s in enumerate(splits):
        vals = [counts[s].get(c, 0) for c in cats]
        x = np.arange(len(cats)) + (k - (len(splits) - 1) / 2) * w
        bars = ax.bar(
            x,
            vals,
            width=w * 0.9,
            color=SERIES_COLORS[k],
            label=s.title(),
            edgecolor="white",
            linewidth=1,
        )
        ax.bar_label(bars, fontsize=7, color=TEXT_SECONDARY, padding=2)
    ax.set_xticks(range(len(cats)), [CATEGORY_DISPLAY[c] for c in cats])
    _style(ax, "Class distribution by split", "", "Notes")
    ax.legend(frameon=False, fontsize=8)
    return _finish(fig, path)


def plot_word_frequency(
    top_by_class: Mapping[str, Sequence[tuple[str, int]]], path: Path, n: int = 12
) -> Path:
    """Most frequent preprocessed tokens per category (small multiples, one hue)."""
    cats = list(top_by_class)
    fig, axes = plt.subplots(1, len(cats), figsize=(4.0 * len(cats), 4.2))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, cats, strict=True):
        items = list(top_by_class[c])[:n][::-1]
        ax.barh([t for t, _ in items], [v for _, v in items], color=SERIES_COLORS[0], height=0.7)
        _style(ax, CATEGORY_DISPLAY.get(c, c), "Count", "")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Most frequent tokens after preprocessing", color=TEXT_PRIMARY, x=0.01, ha="left")
    return _finish(fig, path)


def plot_influential_features(
    features: Mapping[str, Sequence[tuple[str, float]]], path: Path, title: str, n: int = 10
) -> Path:
    cats = list(features)
    fig, axes = plt.subplots(1, len(cats), figsize=(4.2 * len(cats), 4.2))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, cats, strict=True):
        items = list(features[c])[:n][::-1]
        ax.barh([t for t, _ in items], [v for _, v in items], color=SERIES_COLORS[2], height=0.7)
        _style(ax, CATEGORY_DISPLAY.get(c, c), "Weight", "")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(title, color=TEXT_PRIMARY, x=0.01, ha="left")
    return _finish(fig, path)


def plot_multimodal(
    results: Mapping[str, Mapping[str, Any]], path: Path, metric: str = "auprc"
) -> Path:
    names = list(results)
    vals = [results[n]["test"][metric] for n in names]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bars = ax.barh(names, vals, color=SERIES_COLORS[0], height=0.6)
    ax.bar_label(bars, [f"{v:.3f}" for v in vals], fontsize=8, color=TEXT_SECONDARY, padding=3)
    prev = results[names[0]]["test"].get("prevalence")
    if prev is not None and metric == "auprc":
        ax.axvline(prev, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        ax.text(
            prev + 0.01,
            len(names) - 0.55,
            f"prevalence {prev:.2f}",
            color=TEXT_SECONDARY,
            fontsize=7,
            va="bottom",
        )
    elif metric == "auroc":
        ax.axvline(0.5, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        ax.text(
            0.51, len(names) - 0.55, "chance 0.5", color=TEXT_SECONDARY, fontsize=7, va="bottom"
        )
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    _style(
        ax, f"Multimodal comparison: test {metric.upper()} (same patient split)", metric.upper(), ""
    )
    return _finish(fig, path)


def make_nlp_plots(report: Mapping[str, Any], notes: pd.DataFrame, out: Path) -> list[Path]:
    from sepsis_synth.nlp_experiment import comparison_table

    out = Path(out)
    paths = []
    table = comparison_table(report).reset_index()
    paths.append(plot_nlp_model_comparison(table, out / "nlp_model_comparison.png"))
    paths.append(plot_template_gap(report, out / "nlp_template_gap.png"))
    cm = report["test"]["confusion_matrix"]
    paths.append(
        plot_text_confusion(
            cm["matrix"],
            cm["labels"],
            out / "nlp_confusion_test.png",
            f"Test confusion matrix: {_config_label(report['test']['configuration'])}",
        )
    )
    fam = report["template_generalisation"]["familiar_templates_report"]["confusion_matrix"]
    paths.append(
        plot_text_confusion(
            fam["matrix"],
            fam["labels"],
            out / "nlp_confusion_familiar_templates.png",
            "Confusion matrix: familiar templates (probe notes)",
        )
    )
    paths.append(
        plot_class_distribution(report["data"]["class_counts"], out / "nlp_class_distribution.png")
    )
    paths.append(
        plot_word_frequency(
            report["exploratory"]["top_unigrams_by_class"], out / "nlp_word_frequency.png"
        )
    )
    if report.get("influential_features"):
        paths.append(
            plot_influential_features(
                report["influential_features"],
                out / "nlp_influential_features.png",
                f"Most indicative n-grams: {_config_label(report['test']['configuration'])}",
            )
        )
    return paths


__all__ = ["CATEGORY_DISPLAY", "TEXT_SECONDARY", "make_nlp_plots"]
