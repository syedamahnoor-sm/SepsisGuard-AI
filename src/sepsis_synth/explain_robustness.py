"""Robustness checks for explanations. Disagreement is reported, not smoothed over.

* repeatability: the same explainer on the same rows twice; the permutation explainer
  with two different seeds;
* background sensitivity: several independent random training backgrounds (they may
  overlap each other and the reference sample); rank agreement of global importance and
  the size of local changes;
* seed stability: the same data, models trained with different random seeds;
* correlated features: within-group correlation, and single-feature versus group
  permutation importance;
* missing observations and unusual-but-valid values: edit a patient's raw observations,
  rebuild causal features, and compare explanations;
* model disagreement: rows where two models give similar risk but rely on different
  features;
* computational cost: taken from the timed global SHAP runs (seconds per row).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sepsis_synth.config import HEART_RATE, LACTATE, PATIENT_ID, TEMPERATURE, TIMESTAMP
from sepsis_synth.explain_global import feature_groups
from sepsis_synth.explain_local import PredictionExplainer
from sepsis_synth.explain_shap import EXPLAINERS, algorithm_of, explain, sample_background
from sepsis_synth.persistence import ModelArtifact


def _topk(s: pd.Series, k: int) -> set[str]:
    return set(s.abs().sort_values(ascending=False).index[:k])


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def repeatability(
    artifact: ModelArtifact,
    X: pd.DataFrame,
    background: pd.DataFrame | None,
    seeds: tuple[int, int] = (1, 2),
    max_evals: int | None = None,
) -> dict:
    pipe, cols = artifact.pipeline, artifact.feature_columns
    bg = background[cols] if background is not None else None
    a = explain(pipe, X[cols], bg, seed=seeds[0], max_evals=max_evals)
    b = explain(pipe, X[cols], bg, seed=seeds[0], max_evals=max_evals)
    c = explain(pipe, X[cols], bg, seed=seeds[1], max_evals=max_evals)
    scale = float(np.mean(np.abs(a.values))) or 1.0
    return {
        "method": a.method,
        "same_seed_max_abs_diff": float(np.max(np.abs(a.values - b.values))),
        "different_seed_max_abs_diff": float(np.max(np.abs(a.values - c.values))),
        "different_seed_relative_mean_abs_diff": float(
            np.mean(np.abs(a.values - c.values)) / scale
        ),
    }


def background_sensitivity(
    artifact: ModelArtifact,
    X: pd.DataFrame,
    train: pd.DataFrame,
    *,
    sizes: Sequence[int] = (25, 100, 400),
    n_draws: int = 3,
    seed: int = 42,
    k: int = 10,
) -> dict[str, Any]:
    """Compare explanations under different training backgrounds against a large one."""
    cols = artifact.feature_columns
    if EXPLAINERS[algorithm_of(artifact.pipeline)] == "tree_path_dependent":
        return {
            "applicable": False,
            "reason": "path-dependent tree SHAP uses training node counts, not a sample",
        }
    ref = explain(
        artifact.pipeline, X[cols], sample_background(train, 1000, seed + 999, columns=cols)
    )
    ref_imp = ref.mean_abs()
    scale = float(np.mean(np.abs(ref.values))) or 1.0
    rows = []
    for n in sizes:
        for d in range(n_draws):
            e = explain(
                artifact.pipeline,
                X[cols],
                sample_background(train, n, seed + 100 * n + d, columns=cols),
            )
            imp = e.mean_abs().reindex(ref_imp.index)
            rows.append(
                {
                    "background_size": n,
                    "draw": d,
                    "spearman_global_vs_ref": float(spearmanr(imp, ref_imp).statistic),
                    "top10_jaccard_vs_ref": _jaccard(_topk(imp, k), _topk(ref_imp, k)),
                    "mean_abs_local_change_relative": float(
                        np.mean(np.abs(e.values - ref.values)) / scale
                    ),
                    "base_value": float(e.base_values[0]),
                }
            )
    df = pd.DataFrame(rows)
    summary = (
        df.groupby("background_size")
        .agg(
            spearman_mean=("spearman_global_vs_ref", "mean"),
            jaccard_mean=("top10_jaccard_vs_ref", "mean"),
            local_change_mean=("mean_abs_local_change_relative", "mean"),
            base_value_sd=("base_value", "std"),
        )
        .reset_index()
    )
    return {
        "applicable": True,
        "reference_background": ref.background_size,
        "sampling": "independent random draws from the training split (not disjoint)",
        "draws": rows,
        "summary": summary.to_dict(orient="records"),
    }


def seed_stability(
    fit,
    names: Sequence[str],
    seeds: Sequence[int],
    X: pd.DataFrame,
    background: pd.DataFrame,
    k: int = 10,
) -> dict[str, Any]:
    """Global mean |SHAP| ranking for models retrained with different random seeds.

    ``fit(name, seed)`` must return a fitted :class:`ModelArtifact` on the same data.
    """
    out = {}
    for name in names:
        imps = []
        for s in seeds:
            art = fit(name, s)
            bg = (
                background[art.feature_columns]
                if EXPLAINERS[name] != "tree_path_dependent"
                else None
            )
            imps.append(explain(art.pipeline, X[art.feature_columns], bg).mean_abs())
        pairs = [(i, j) for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
        rho = [
            float(spearmanr(imps[i], imps[j].reindex(imps[i].index)).statistic) for i, j in pairs
        ]
        jac = [_jaccard(_topk(imps[i], k), _topk(imps[j], k)) for i, j in pairs]
        out[name] = {
            "seeds": list(seeds),
            "spearman_mean": float(np.mean(rho)),
            "spearman_min": float(np.min(rho)),
            "top10_jaccard_mean": float(np.mean(jac)),
            "top5_per_seed": [list(i.index[:5]) for i in imps],
        }
    return out


def correlation_effects(
    X: pd.DataFrame, single_pi: pd.DataFrame, group_pi: pd.DataFrame, top: int = 8
) -> dict[str, Any]:
    groups = feature_groups(list(X.columns))
    out = {}
    for g, cols in groups.items():
        if len(cols) < 2:
            continue
        corr = X[cols].corr().abs().to_numpy()
        off = corr[~np.eye(len(cols), dtype=bool)]
        out[g] = {
            "n_features": len(cols),
            "median_abs_correlation": float(np.nanmedian(off)),
            "max_abs_correlation": float(np.nanmax(off)),
            "sum_single_feature_pi": float(single_pi.loc[cols, "mean"].sum()),
            "group_pi": float(group_pi.loc[g, "mean"]) if g in group_pi.index else None,
        }
    lead = list(single_pi.index[:top])
    return {"by_group": out, "top_feature_correlations": X[lead].corr().round(3).to_dict()}


def _edit_and_explain(
    explainer: PredictionExplainer, observations: pd.DataFrame, pid: str, ts, edit
) -> tuple[dict, dict]:
    """Explain the last row before and after editing the raw observations.

    Returns (response, full contribution vector) for each, so signal-level sums use
    every feature derived from a signal, not only the top-k listed in the response.
    """
    obs = observations[observations[PATIENT_ID] == pid]
    obs = obs[obs[TIMESTAMP] <= ts].copy()
    out = []
    for o in (obs, edit(obs)):
        row = explainer._patient_features(o, pid, None).iloc[[-1]]
        resp = explainer.explain_features(row)[0]
        out.append((resp, explainer.shap(row).frame().iloc[0]))
    return out[0], out[1]


def _signal_sum(contrib: pd.Series, signal: str) -> float:
    """Total contribution of every feature derived from ``signal``."""
    return float(contrib[[c for c in contrib.index if c.startswith(f"{signal}_")]].sum())


def _compare(before, after, focus: Sequence[str]) -> dict[str, Any]:
    (rb, cb), (ra, ca) = before, after
    return {
        "probability_before": rb["prediction"]["calibrated_probability"],
        "probability_after": ra["prediction"]["calibrated_probability"],
        "top_before": [c["feature"] for c in rb["top_contributions"][:5]],
        "top_after": [c["feature"] for c in ra["top_contributions"][:5]],
        "signal_contribution_before": {f: _signal_sum(cb, f) for f in focus},
        "signal_contribution_after": {f: _signal_sum(ca, f) for f in focus},
        "missing_features_before": len(rb["missing_features"]),
        "missing_features_after": len(ra["missing_features"]),
        "additivity_error_after": ra["explanation"]["additivity_error"],
        "explained_output": ra["explanation"]["explained_output"],
    }


def missing_and_unusual(
    explainer: PredictionExplainer, observations: pd.DataFrame, pid: str, ts
) -> dict[str, Any]:
    """Mask lactate for 12 h before ``ts``; separately set the last heart rate and
    temperature to unusual but valid values (170 bpm, 41.5 C)."""
    ts = pd.Timestamp(ts)

    def mask_lactate(o):
        o = o.copy()
        o.loc[o[TIMESTAMP] > ts - pd.Timedelta(hours=12), LACTATE] = np.nan
        return o

    def extreme(o):
        o = o.copy()
        o.loc[o.index[-1], [HEART_RATE, TEMPERATURE]] = [170.0, 41.5]
        return o

    b1, a1 = _edit_and_explain(explainer, observations, pid, ts, mask_lactate)
    b2, a2 = _edit_and_explain(explainer, observations, pid, ts, extreme)
    return {
        "patient_id": pid,
        "timestamp": ts.isoformat(),
        "missing_lactate_12h": _compare(b1, a1, ["lactate"]),
        "unusual_valid_values": _compare(b2, a2, ["heart_rate", "temperature"]),
    }


def model_disagreement(
    art_a: ModelArtifact,
    art_b: ModelArtifact,
    X: pd.DataFrame,
    bg_a,
    bg_b,
    *,
    tol: float = 0.03,
    k: int = 5,
) -> dict[str, Any]:
    """Rows where both calibrated risks are within ``tol``; compare top-k features.

    ``bg_a``/``bg_b`` are training feature frames (extra columns are ignored) or None for
    path-dependent tree models.
    """

    def run(art, bg):
        cols = art.feature_columns
        return explain(art.pipeline, X[cols], None if bg is None else bg[cols])

    ea, eb = run(art_a, bg_a), run(art_b, bg_b)
    pa = art_a.predict_proba(X)
    pb = art_b.predict_proba(X)
    close = np.flatnonzero(np.abs(pa - pb) <= tol)
    fa, fb = ea.frame().reset_index(drop=True), eb.frame().reset_index(drop=True)
    rows = []
    for i in close:
        ta, tb = _topk(fa.iloc[i], k), _topk(fb.iloc[i], k)
        rho = spearmanr(fa.iloc[i], fb.iloc[i].reindex(fa.columns)).statistic
        rows.append(
            {
                "row": int(i),
                "p_a": float(pa[i]),
                "p_b": float(pb[i]),
                "top_jaccard": _jaccard(ta, tb),
                "spearman": float(rho),
                "top_a": sorted(ta, key=lambda f: -abs(fa.iloc[i][f])),
                "top_b": sorted(tb, key=lambda f: -abs(fb.iloc[i][f])),
            }
        )
    df = pd.DataFrame(rows)
    example = None
    if len(df):
        r = df.sort_values(["top_jaccard", "p_a"], ascending=[True, False]).iloc[0]
        example = {k2: (v.item() if hasattr(v, "item") else v) for k2, v in r.items()}
    return {
        "models": [art_a.name, art_b.name],
        "same_output_space": ea.output_space == eb.output_space,
        "n_rows": len(X),
        "n_similar_risk": len(close),
        "tolerance": tol,
        "top5_jaccard_mean": float(df["top_jaccard"].mean()) if len(df) else None,
        "share_no_shared_top5": float((df["top_jaccard"] == 0).mean()) if len(df) else None,
        "spearman_mean": float(df["spearman"].mean()) if len(df) else None,
        "example": example,
    }
