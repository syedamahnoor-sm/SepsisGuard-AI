"""Controlled feature ablation for the timing shortcuts noted in earlier phases.

Earlier phases noted that ``hours_since_admission`` and the cumulative measurement
counts (``<signal>_count``) carry a time prior: with ``min_onset_hour = 12`` no row is
positive early in a stay, and counts grow with time. This experiment measures how much
synthetic performance depends on them.

Protocol per seed (one cohort, **one** patient split shared by every feature set):

* feature sets: all features; without ``hours_since_admission``; without the nine
  ``_count`` features; without both;
* for each set, fit each algorithm (project default hyperparameters) on training rows,
  select the algorithm with the best **validation** AUPRC, and report the selected
  model's test AUPRC/AUROC (every algorithm's test score is also kept for transparency,
  but only the validation score selects);
* repeat over seeds, each with its own cohort and split, and report mean and SD.

The default pipeline is **not** changed by this experiment.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from sepsis_synth.algorithms import make_estimator
from sepsis_synth.config import GeneratorConfig
from sepsis_synth.experiment import PHASE3_GENERATOR
from sepsis_synth.explain_global import TIMING_SHORTCUT, count_shortcut_columns
from sepsis_synth.explain_models import ExplainData, prepare_data

FEATURE_SETS = ("all", "no_hours_since_admission", "no_count_features", "no_timing_no_counts")
ABLATION_ALGORITHMS = ("logistic_regression", "hist_gradient_boosting", "xgboost")


def feature_set_columns(columns: Sequence[str]) -> dict[str, list[str]]:
    cols = list(columns)
    counts = set(count_shortcut_columns(cols))
    timing = set(TIMING_SHORTCUT)
    return {
        "all": cols,
        "no_hours_since_admission": [c for c in cols if c not in timing],
        "no_count_features": [c for c in cols if c not in counts],
        "no_timing_no_counts": [c for c in cols if c not in timing | counts],
    }


def ablation_on_data(
    data: ExplainData, algorithms: Sequence[str] = ABLATION_ALGORITHMS, seed: int = 42
) -> list[dict[str, Any]]:
    rows = []
    for fs, cols in feature_set_columns(data.columns).items():
        x_tr, y_tr = data.xy("train", cols)
        x_va, y_va = data.xy("validation", cols)
        x_te, y_te = data.xy("test", cols)
        for algo in algorithms:
            t0 = time.perf_counter()
            pipe = make_estimator(algo, seed=seed).fit(x_tr, y_tr)
            p_va = pipe.predict_proba(x_va)[:, 1]
            p_te = pipe.predict_proba(x_te)[:, 1]
            rows.append(
                {
                    "feature_set": fs,
                    "n_features": len(cols),
                    "algorithm": algo,
                    "val_auprc": float(average_precision_score(y_va, p_va)),
                    "test_auprc": float(average_precision_score(y_te, p_te)),
                    "test_auroc": float(roc_auc_score(y_te, p_te)),
                    "test_prevalence": float(np.mean(y_te)),
                    "seconds": time.perf_counter() - t0,
                }
            )
    df = pd.DataFrame(rows)
    best = df.loc[df.groupby("feature_set")["val_auprc"].idxmax()]
    sel = set(zip(best["feature_set"], best["algorithm"], strict=True))
    for r in rows:
        r["selected"] = (r["feature_set"], r["algorithm"]) in sel
    return rows


def run_ablation(
    seeds: Sequence[int] = (42, 11, 22),
    generator: GeneratorConfig = PHASE3_GENERATOR,
    algorithms: Sequence[str] = ABLATION_ALGORITHMS,
    *,
    first_data: ExplainData | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    all_rows = []
    for i, s in enumerate(seeds):
        data = (
            first_data
            if (i == 0 and first_data is not None)
            else prepare_data(replace(generator, seed=s), seed=s)
        )
        for r in ablation_on_data(data, algorithms, seed=s):
            all_rows.append({"seed": s, **r})
    df = pd.DataFrame(all_rows)
    sel = df[df["selected"]]
    summary = {}
    for fs in FEATURE_SETS:
        s = sel[sel["feature_set"] == fs]
        summary[fs] = {
            "test_auprc_mean": float(s["test_auprc"].mean()),
            "test_auprc_sd": float(s["test_auprc"].std(ddof=1)) if len(s) > 1 else None,
            "test_auroc_mean": float(s["test_auroc"].mean()),
            "selected_algorithms": s["algorithm"].tolist(),
            "n_features": int(s["n_features"].iloc[0]),
        }
    base = sel[sel["feature_set"] == "all"].set_index("seed")["test_auprc"]
    for fs in FEATURE_SETS:
        d = sel[sel["feature_set"] == fs].set_index("seed")["test_auprc"] - base
        summary[fs]["delta_vs_all_mean"] = float(d.mean())
        summary[fs]["delta_vs_all_by_seed"] = {int(k): float(v) for k, v in d.items()}
    per_algo = (
        df.groupby(["feature_set", "algorithm"])[["val_auprc", "test_auprc", "test_auroc"]]
        .mean()
        .reset_index()
        .to_dict(orient="records")
    )
    return {
        "protocol": "same patient split for every feature set within a seed; algorithm "
        "selected on validation AUPRC; test reported for the selected model",
        "seeds": list(seeds),
        "algorithms": list(algorithms),
        "rows": all_rows,
        "summary": summary,
        "per_algorithm_mean": per_algo,
        "runtime_seconds": time.perf_counter() - t0,
    }
