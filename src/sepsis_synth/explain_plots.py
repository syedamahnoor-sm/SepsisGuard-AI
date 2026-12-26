"""Static figures for Phase 6 explanations (presentation only; inputs are report dicts).

Colour: contributions use the project's diverging pair (blue = lowers the model output,
red = raises it) and are always labelled, so direction is never conveyed by colour alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from sepsis_synth.explain_global import GROUP_DISPLAY
from sepsis_synth.plots import (
    REFERENCE,
    SERIES_COLORS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _finish,
    _style,
)

DECREASE = "#257de0"
INCREASE = "#ec4647"
NEUTRAL = "#efefef"
DIVERGING = LinearSegmentedColormap.from_list("div", [DECREASE, NEUTRAL, INCREASE])
SPACE_LABEL = {
    "log_odds": "log-odds",
    "probability": "probability",
    "decision_score": "SVM decision score",
}


TRAJECTORY_LABELS = {
    "stable": "stable, no alert",
    "detected_deterioration": "alert at or before simulated onset",
    "false_positive": "alert, no simulated deterioration",
    "missed_deterioration": "no alert at or before simulated onset",
}


def _short(name: str, n: int = 34) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


def plot_importance_bars(
    values: pd.Series,
    path: Path,
    title: str,
    xlabel: str,
    err: pd.Series | None = None,
    top: int = 15,
) -> Path:
    """Horizontal bars, largest first; optional ±1 SD error bars."""
    v = values.sort_values(ascending=False).iloc[:top][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.9 + 0.32 * len(v)))
    xerr = None if err is None else err.reindex(v.index).to_numpy()
    ax.barh(
        [_short(i) for i in v.index],
        v.to_numpy(),
        color=SERIES_COLORS[0],
        height=0.7,
        xerr=xerr,
        error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 2},
    )
    ax.axvline(0, color=REFERENCE, linewidth=0.8)
    ax.tick_params(axis="y", labelsize=8)
    _style(ax, title, xlabel, "")
    return _finish(fig, path)


def plot_beeswarm(
    values: np.ndarray,
    data: pd.DataFrame,
    path: Path,
    title: str,
    space: str,
    top: int = 15,
    seed: int = 0,
) -> Path:
    """One row per feature: each dot is a row's contribution, coloured by the feature's
    value rank (low blue, high red). Missing values are hollow black rings, so they are not
    confused with mid-range values (the neutral colour of the scale)."""
    names = list(data.columns)
    order = np.argsort(-np.abs(values).mean(axis=0))[:top]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(8, 1.0 + 0.36 * len(order)))
    for row, j in enumerate(order[::-1]):
        x = values[:, j]
        col = data.iloc[:, j]
        rank = col.rank(pct=True).to_numpy()
        y = row + rng.uniform(-0.3, 0.3, len(x))
        miss = col.isna().to_numpy()
        ax.scatter(
            x[miss], y[miss], s=12, facecolors="none", edgecolors=TEXT_PRIMARY, linewidths=0.7
        )
        sc = ax.scatter(
            x[~miss],
            y[~miss],
            s=9,
            c=rank[~miss],
            cmap=DIVERGING,
            vmin=0,
            vmax=1,
            alpha=0.85,
            linewidths=0,
        )
    ax.set_yticks(range(len(order)), [_short(names[j]) for j in order[::-1]], fontsize=8)
    ax.axvline(0, color=REFERENCE, linewidth=0.8)
    _style(ax, title, f"Contribution ({SPACE_LABEL[space]})", "")
    cb = fig.colorbar(sc, ax=ax, pad=0.01, fraction=0.03)
    cb.set_ticks([0, 1], labels=["low", "high"])
    cb.set_label("feature value (hollow ring = missing)", color=TEXT_SECONDARY, fontsize=8)
    cb.outline.set_visible(False)
    return _finish(fig, path)


def plot_waterfall(resp: Mapping[str, Any], path: Path, k: int = 10) -> Path:
    """Cumulative contributions from the base value to the model output (one row)."""
    ex = resp["explanation"]
    items = list(resp["top_contributions"])[:k]
    shown = sum(c["contribution"] for c in items)
    rest = ex["contributions_sum"] - shown
    labels = [
        f"{_short(c['feature'], 30)} = {'missing' if c['is_missing'] else f'{c["value"]:.3g}'}"
        for c in items
    ]
    deltas = [c["contribution"] for c in items]
    if abs(rest) > 1e-12:
        labels.append("all other features")
        deltas.append(rest)
    start = ex["base_value"]
    fig, ax = plt.subplots(figsize=(8, 1.4 + 0.38 * len(deltas)))
    cum = start
    for i, d in enumerate(deltas):
        y = len(deltas) - 1 - i
        ax.barh(y, d, left=cum, color=INCREASE if d > 0 else DECREASE, height=0.65)
        ax.text(max(cum, cum + d), y, f" {d:+.3f}", va="center", fontsize=7, color=TEXT_SECONDARY)
        cum += d
    ax.axvline(start, color=REFERENCE, linestyle="--", linewidth=1)
    ax.axvline(ex["model_output"], color=TEXT_PRIMARY, linewidth=1)
    ax.set_yticks(range(len(deltas)), labels[::-1], fontsize=8)
    space = SPACE_LABEL[ex["explained_output"]]
    pid = resp.get("patient_id") or "row"
    ts = (resp.get("timestamp") or "")[:16].replace("T", " ")
    _style(ax, f"Why this prediction? {pid} {ts}", f"Model output ({space}, uncalibrated)", "")
    _subtitle(
        ax,
        f"base {start:.2f} (dashed) to output {ex['model_output']:.2f} (solid); "
        f"calibrated risk {resp['prediction']['calibrated_probability']:.2f}. "
        "Red raises, blue lowers the output.",
    )
    ax.set_ylim(-0.6, len(deltas) - 0.4)
    return _finish(fig, path)


def _subtitle(ax, text: str) -> None:
    """Context lines between the title and the plot (never over the data)."""
    lines = text.count("\n") + 1
    ax.set_title(
        ax.get_title(loc="left"), loc="left", color=TEXT_PRIMARY, fontsize=12, pad=8 + 12 * lines
    )
    ax.text(0, 1.012, text, transform=ax.transAxes, fontsize=7.5, color=TEXT_SECONDARY, va="bottom")


def _legend_above(ax, ncol: int, rows: int = 1) -> None:
    """Legend between the title and the plot (never over the data)."""
    ax.set_title(
        ax.get_title(loc="left"), loc="left", color=TEXT_PRIMARY, fontsize=12, pad=12 + 14 * rows
    )
    ax.legend(
        frameon=False,
        fontsize=8,
        ncol=ncol,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        borderaxespad=0.2,
        handletextpad=0.3,
        columnspacing=1.0,
    )


def plot_dependence(
    feature_values: pd.Series,
    contributions: np.ndarray,
    path: Path,
    space: str,
    title: str | None = None,
) -> Path:
    miss = feature_values.isna().to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(
        feature_values[~miss],
        contributions[~miss],
        s=10,
        color=SERIES_COLORS[0],
        alpha=0.6,
        linewidths=0,
    )
    ax.axhline(0, color=REFERENCE, linewidth=0.8)
    if miss.any():
        ax.text(
            0.01,
            0.97,
            f"{int(miss.sum())} rows with missing value not shown",
            transform=ax.transAxes,
            fontsize=7,
            color=TEXT_SECONDARY,
            va="top",
        )
    _style(
        ax,
        title or f"Dependence: {feature_values.name}",
        str(feature_values.name),
        f"Contribution ({SPACE_LABEL[space]})",
    )
    return _finish(fig, path)


def plot_trajectory(traj: Mapping[str, Any], path: Path, title: str) -> Path:
    pts = traj["points"]
    t = pd.to_datetime([p["timestamp"] for p in pts])
    h = np.array([p["hours_since_admission"] for p in pts])
    p = np.array([p_["probability"] for p_ in pts])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(h, p, color=SERIES_COLORS[0], linewidth=2, label="calibrated risk")
    ax.axhline(traj["threshold"], color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.text(
        h[0],
        traj["threshold"],
        f" alert threshold {traj['threshold']:.2f}",
        fontsize=7,
        color=TEXT_SECONDARY,
        va="bottom",
    )
    alerts = np.array([q["alert_event"] for q in pts])
    if alerts.any():
        ax.scatter(
            h[alerts],
            p[alerts],
            s=60,
            marker="v",
            color=SERIES_COLORS[1],
            zorder=3,
            edgecolors="white",
            linewidths=1,
            label="alert",
        )
    retro = traj.get("retrospective") or {}
    if retro.get("onset_time"):
        oh = h[0] + (pd.Timestamp(retro["onset_time"]) - t[0]) / pd.Timedelta(hours=1)
        ax.axvline(oh, color=SERIES_COLORS[6], linewidth=1.2)
        ax.text(
            oh,
            0.97,
            " simulated onset (shown retrospectively)",
            fontsize=7,
            color=SERIES_COLORS[6],
            va="top",
            transform=ax.get_xaxis_transform(),
        )
    ax.set_ylim(0, 1)
    _style(ax, title, "Hours since admission", "Calibrated risk")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.0), ncol=2)
    return _finish(fig, path)


def plot_contribution_heatmap(
    traj: Mapping[str, Any], path: Path, title: str, groups: bool = False
) -> Path:
    if groups:
        mat = np.asarray(traj["group_matrix"]["values"])
        labels = [GROUP_DISPLAY.get(g, g) for g in traj["group_matrix"]["groups"]]
    else:
        mat = np.asarray(traj["contribution_matrix"]["values"])
        labels = [_short(f) for f in traj["contribution_matrix"]["features"]]
    h = [p["hours_since_admission"] for p in traj["points"]]
    lim = float(np.nanmax(np.abs(mat))) or 1.0
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.34 * len(labels)))
    im = ax.imshow(
        mat,
        aspect="auto",
        cmap=DIVERGING,
        norm=TwoSlopeNorm(0, -lim, lim),
        extent=(h[0] - 0.5, h[-1] + 0.5, len(labels) - 0.5, -0.5),
    )
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for q in traj["points"]:
        if q["alert_event"]:
            ax.axvline(q["hours_since_admission"], color=TEXT_PRIMARY, linewidth=0.8, linestyle=":")
    _style(ax, title, "Hours since admission (dotted = alert)", "")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label(
        f"contribution ({SPACE_LABEL[traj['explained_output']]})", color=TEXT_SECONDARY, fontsize=8
    )
    cb.outline.set_visible(False)
    return _finish(fig, path)


def plot_group_importance(
    shap_groups: Mapping[str, Mapping[str, float]], group_pi: pd.DataFrame, path: Path
) -> Path:
    """Left: mean |group contribution| per model (dots). Right: group permutation importance
    with ±1 SD for the primary model."""
    models = list(shap_groups)
    groups = list(group_pi.index)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.9 + 0.45 * len(groups)), sharey=True)
    for k, m in enumerate(models):
        vals = shap_groups[m]
        tot = sum(vals.values()) or 1.0
        a1.scatter(
            [vals.get(g, 0) / tot for g in groups],
            range(len(groups)),
            s=40,
            color=SERIES_COLORS[k],
            label=m.replace("_", " "),
            edgecolors="white",
            linewidths=1.2,
            zorder=3,
        )
    a1.set_yticks(range(len(groups)), [GROUP_DISPLAY.get(g, g) for g in groups], fontsize=8)
    a1.invert_yaxis()
    _style(a1, "Share of mean |group contribution| (SHAP)", "Share of total", "")
    _legend_above(a1, ncol=4, rows=2)
    a2.barh(
        range(len(groups)),
        group_pi["mean"],
        xerr=group_pi["std"],
        color=SERIES_COLORS[0],
        height=0.6,
        error_kw={"ecolor": TEXT_SECONDARY, "capsize": 2},
    )
    a2.axvline(0, color=REFERENCE, linewidth=0.8)
    _style(a2, "Group permutation importance (validation)", "AUPRC drop (±1 SD)", "")
    a2.set_title(a2.get_title(loc="left"), loc="left", color=TEXT_PRIMARY, fontsize=12, pad=40)
    return _finish(fig, path)


def plot_ablation(
    summary: Mapping[str, Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    labels = {
        "all": "All features",
        "no_hours_since_admission": "Without hours since admission",
        "no_count_features": "Without measurement counts",
        "no_timing_no_counts": "Without both",
    }
    sets = list(summary)
    fig, ax = plt.subplots(figsize=(8, 3.3))
    sel = [r for r in rows if r["selected"]]
    for i, fs in enumerate(sets):
        pts = [r["test_auprc"] for r in sel if r["feature_set"] == fs]
        ax.scatter(
            pts,
            [i] * len(pts),
            s=22,
            color=REFERENCE,
            zorder=2,
            label="per seed" if i == 0 else None,
        )
        s = summary[fs]
        ax.errorbar(
            s["test_auprc_mean"],
            i,
            xerr=s["test_auprc_sd"] or 0,
            fmt="o",
            color=SERIES_COLORS[0],
            ms=8,
            capsize=3,
            zorder=3,
            label="mean ± SD" if i == 0 else None,
        )
    ax.set_yticks(range(len(sets)), [labels.get(s, s) for s in sets], fontsize=8)
    ax.invert_yaxis()
    _style(ax, "Feature ablation: test AUPRC of the validation-selected model", "Test AUPRC", "")
    _legend_above(ax, ncol=2)
    return _finish(fig, path)


def plot_text_importance(
    per_class: Mapping[str, Sequence[tuple[str, float]]], path: Path, title: str, n: int = 10
) -> Path:
    cats = list(per_class)
    fig, axes = plt.subplots(1, len(cats), figsize=(4.2 * len(cats), 4.0))
    for ax, c in zip(np.atleast_1d(axes), cats, strict=True):
        items = list(per_class[c])[:n][::-1]
        ax.barh([t for t, _ in items], [v for _, v in items], color=SERIES_COLORS[2], height=0.7)
        _style(ax, c.replace("_", " ").capitalize(), "Weight", "")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(title, color=TEXT_PRIMARY, x=0.01, ha="left")
    return _finish(fig, path)


def plot_note_contributions(resp: Mapping[str, Any], path: Path) -> Path:
    terms = list(resp["influential_terms"])[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 1.6 + 0.36 * max(1, len(terms))))
    vals = [t["contribution_to_margin"] for t in terms]
    ax.barh(
        [t["term"] for t in terms],
        vals,
        color=[INCREASE if v > 0 else DECREASE for v in vals],
        height=0.65,
    )
    ax.axvline(0, color=REFERENCE, linewidth=0.8)
    pred, run = resp["predicted_category"], resp["runner_up_category"]
    _style(
        ax,
        f"Note → {pred} (vs {run}), margin {resp['margin']:.2f}",
        f"Contribution to the {pred} minus {run} margin",
        "",
    )
    txt = resp["text"] if len(resp["text"]) <= 90 else resp["text"][:89] + "…"
    _subtitle(ax, f"“{txt}”\nRed supports {pred}, blue supports {run}.")
    return _finish(fig, path)


def plot_block_contributions(blocks: Mapping[str, float], path: Path) -> Path:
    names = {"num": "Structured features", "txt": "Note text (TF-IDF)", "has_note": "Note present"}
    keys = list(blocks)
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.barh(
        [names.get(k, k) for k in keys][::-1],
        [blocks[k] for k in keys][::-1],
        color=SERIES_COLORS[0],
        height=0.6,
    )
    _style(
        ax,
        "Multimodal model: mean |block contribution| (test rows)",
        "Mean |contribution| (log-odds)",
        "",
    )
    return _finish(fig, path)


def make_explain_plots(
    report: Mapping[str, Any],
    models: Mapping[str, Any],
    shap_by_model: Mapping[str, Any],
    out: Path,
    cfg,
) -> list[Path]:
    """Every Phase 6 figure from computed results (no recomputation of explanations)."""
    out = Path(out)
    paths: list[Path] = []
    prim = cfg.primary
    e = shap_by_model[prim]
    space = e.output_space
    paths.append(
        plot_importance_bars(
            e.mean_abs(),
            out / "shap_summary_bar.png",
            f"Mean |SHAP| ({prim.replace('_', ' ')}, test rows)",
            f"Mean |contribution| ({SPACE_LABEL[space]})",
        )
    )
    paths.append(
        plot_beeswarm(
            e.values,
            e.raw_input,
            out / "shap_beeswarm.png",
            f"SHAP beeswarm ({prim.replace('_', ' ')})",
            space,
        )
    )
    m = models[prim]
    if "_pi" in m:
        pi = m["_pi"]
        paths.append(
            plot_importance_bars(
                pi["mean"],
                out / "permutation_importance.png",
                f"Permutation importance ({prim.replace('_', ' ')}, validation, "
                f"{m['permutation']['repeats']} repeats)",
                "AUPRC drop (±1 SD)",
                err=pi["std"],
            )
        )
        paths.append(
            plot_group_importance(
                report["feature_groups"]["by_model"],
                m["_gpi"],
                out / "feature_group_importance.png",
            )
        )
    for a, mm in models.items():
        b = mm.get("builtin") or {}
        if b.get("available") and a in ("logistic_regression", "random_forest", "xgboost"):
            tab = pd.DataFrame(b["table"]).set_index("feature")
            col = {
                "logistic_regression": "coefficient_per_sd",
                "random_forest": "impurity_importance",
                "xgboost": "gain",
            }[a]
            v = tab[col].abs() if a == "logistic_regression" else tab[col]
            paths.append(
                plot_importance_bars(
                    v,
                    out / f"builtin_importance_{a}.png",
                    f"Built-in importance: {a.replace('_', ' ')} ({b['kind']})",
                    "|coefficient| per SD" if a == "logistic_regression" else col,
                )
            )
    top = e.mean_abs().index[0]
    j = e.feature_names.index(top)
    paths.append(
        plot_dependence(
            e.raw_input[top],
            e.values[:, j],
            out / "shap_dependence.png",
            space,
            f"Dependence: {top} ({prim.replace('_', ' ')})",
        )
    )
    for k, resp in report["individual_examples"].items():
        paths.append(plot_waterfall(resp, out / f"waterfall_{k}.png"))
    for k, tr in report["trajectories"].items():
        label = TRAJECTORY_LABELS.get(k, k.replace("_", " "))
        paths.append(
            plot_trajectory(
                tr, out / f"trajectory_{k}.png", f"Risk trajectory: {label} ({tr['patient_id']})"
            )
        )
        paths.append(
            plot_contribution_heatmap(
                tr,
                out / f"trajectory_heatmap_{k}.png",
                f"Feature contributions over time: {label} ({tr['patient_id']})",
            )
        )
        paths.append(
            plot_contribution_heatmap(
                tr,
                out / f"trajectory_groups_{k}.png",
                f"Feature-group contributions over time: {label}",
                groups=True,
            )
        )
    if report.get("ablation"):
        paths.append(
            plot_ablation(
                report["ablation"]["summary"],
                report["ablation"]["rows"],
                out / "feature_ablation.png",
            )
        )
    nlp = report.get("nlp")
    if nlp:
        g = nlp["global"]["logistic_regression|tfidf_bigram"]["per_class"]
        paths.append(
            plot_text_importance(
                g,
                out / "nlp_importance.png",
                "Most indicative n-grams (logistic regression, TF-IDF 1-2-gram)",
            )
        )
        for k, n in nlp["note_explanations"].items():
            paths.append(plot_note_contributions(n, out / f"nlp_note_{k}.png"))
    mm = report.get("multimodal")
    if mm:
        paths.append(
            plot_block_contributions(
                mm["mean_abs_block_contribution"], out / "multimodal_blocks.png"
            )
        )
    return paths
