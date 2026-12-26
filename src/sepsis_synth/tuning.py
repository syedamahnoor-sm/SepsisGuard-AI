"""Patient-grouped hyperparameter search.

The search only ever sees the **training** split, passed in by the caller. It uses
``StratifiedGroupKFold``, so no patient appears in both the fitting and scoring parts of
a fold, and preprocessing (inside the pipeline) is refit per fold. Validation and test
data play no part in it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from sepsis_synth.algorithms import make_estimator, search_space


@dataclass(frozen=True)
class SearchConfig:
    """Search budget.

    Attributes:
        budget: ``"quick"`` (small grids, GridSearchCV) or ``"extended"`` (wider
            distributions, RandomizedSearchCV).
        cv_folds: Number of patient-grouped folds (>= 2).
        n_iter: Candidates per algorithm for the extended (random) search.
        scoring: sklearn scorer used to rank candidates (default: average precision,
            i.e. AUPRC).
        n_jobs: Parallel fits within the search (1 = sequential; models may still use
            several threads internally).
    """

    budget: str = "quick"
    cv_folds: int = 3
    n_iter: int = 20
    scoring: str = "average_precision"
    n_jobs: int = 1

    def __post_init__(self) -> None:
        if self.budget not in ("quick", "extended"):
            raise ValueError("budget must be 'quick' or 'extended'")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be >= 2")
        if self.n_iter < 1:
            raise ValueError("n_iter must be >= 1")


@dataclass
class TuningResult:
    name: str
    best_estimator: Pipeline
    best_params: dict[str, Any]
    best_cv_score: float
    cv_score_std: float
    candidates: list[dict[str, Any]]
    search_seconds: float
    refit_seconds: float
    n_candidates: int
    n_fits: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_params": {k: _plain(v) for k, v in self.best_params.items()},
            "best_cv_score": self.best_cv_score,
            "cv_score_std": self.cv_score_std,
            "n_candidates": self.n_candidates,
            "n_fits": self.n_fits,
            "search_seconds": self.search_seconds,
            "refit_seconds": self.refit_seconds,
            "candidates": self.candidates,
        }


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def grouped_cv(n_splits: int, seed: int) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def tune_algorithm(
    name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    config: SearchConfig | None = None,
    *,
    seed: int = 42,
    n_jobs_model: int | None = None,
    space: dict[str, Any] | None = None,
) -> TuningResult:
    """Tune ``name`` on training data with patient-grouped CV and refit the best model.

    Args:
        X, y, groups: Training features, labels and patient IDs (training split only).
        config: Search budget; defaults to :class:`SearchConfig`.
        space: Optional override of the grid/distributions (e.g. for tests).
    """
    cfg = config or SearchConfig()
    groups = np.asarray(groups)
    if len(np.unique(groups)) < cfg.cv_folds:
        raise ValueError(f"need at least {cfg.cv_folds} training patients for grouped CV")
    if len(np.unique(y)) < 2:
        raise ValueError("training labels must contain both classes")

    estimator = make_estimator(name, seed=seed, n_jobs=n_jobs_model)
    params = space if space is not None else search_space(name, cfg.budget)
    cv = grouped_cv(cfg.cv_folds, seed)
    common = dict(scoring=cfg.scoring, cv=cv, refit=True, n_jobs=cfg.n_jobs, error_score="raise")
    if cfg.budget == "quick" or (
        space is not None and all(isinstance(v, list) for v in params.values())
    ):
        search = GridSearchCV(estimator, params, **common)
    else:
        search = RandomizedSearchCV(
            estimator, params, n_iter=cfg.n_iter, random_state=seed, **common
        )

    start = time.perf_counter()
    search.fit(X, y, groups=groups)
    elapsed = time.perf_counter() - start

    res = search.cv_results_
    order = np.argsort(res["rank_test_score"], kind="stable")
    candidates = [
        {
            "params": {k: _plain(v) for k, v in res["params"][i].items()},
            "mean_cv_score": float(res["mean_test_score"][i]),
            "std_cv_score": float(res["std_test_score"][i]),
            "rank": int(res["rank_test_score"][i]),
            "mean_fit_seconds": float(res["mean_fit_time"][i]),
        }
        for i in order
    ]
    best = int(search.best_index_)
    return TuningResult(
        name=name,
        best_estimator=search.best_estimator_,
        best_params=dict(search.best_params_),
        best_cv_score=float(search.best_score_),
        cv_score_std=float(res["std_test_score"][best]),
        candidates=candidates,
        search_seconds=float(elapsed),
        refit_seconds=float(getattr(search, "refit_time_", float("nan"))),
        n_candidates=len(candidates),
        n_fits=len(candidates) * cfg.cv_folds,
    )
