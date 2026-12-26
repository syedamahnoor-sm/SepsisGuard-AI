"""Registry of seven supervised algorithms with per-algorithm preprocessing.

Every estimator is an sklearn ``Pipeline`` whose final step is named ``clf``, so
hyperparameter names look like ``clf__max_depth``. Preprocessing lives inside the
pipeline, which means that cross-validation and hyperparameter search refit it inside
every fold (fold-specific preprocessing).

Preprocessing choices:

* Scale-sensitive models (logistic regression, KNN, SVM): median imputation and then
  standardisation.
* Tree models (decision tree, random forest, histogram gradient boosting, XGBoost): no
  scaling and no imputation, because they all handle missing values natively.

Class imbalance (validation and test data are never resampled):

* ``class_weight="balanced"``: logistic regression, decision tree, SVM, HGB.
* ``class_weight="balanced_subsample"``: random forest.
* Balanced per-sample weights computed from each training fold: XGBoost.
* KNN has no class weighting. Imbalance is handled by choosing the decision threshold
  on validation data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

ALGORITHMS: tuple[str, ...] = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "knn",
    "svm",
    "hist_gradient_boosting",
    "xgboost",
)

DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "knn": "K-nearest neighbours",
    "svm": "SVM (RBF)",
    "hist_gradient_boosting": "Hist gradient boosting",
    "xgboost": "XGBoost",
}

IMBALANCE_HANDLING: dict[str, str] = {
    "logistic_regression": "class_weight='balanced'",
    "decision_tree": "class_weight='balanced'",
    "random_forest": "class_weight='balanced_subsample'",
    "knn": "none in the estimator; operating threshold chosen on validation data",
    "svm": "class_weight='balanced'",
    "hist_gradient_boosting": "class_weight='balanced'",
    "xgboost": "balanced sample weights computed per training fold",
}

SCALED_ALGORITHMS = frozenset({"logistic_regression", "knn", "svm"})

# scikit-learn 1.10 renamed LogisticRegression's C (inverse strength) to alpha (= 1/C).
_LR_USES_ALPHA = "alpha" in LogisticRegression().get_params()


def _lr_strength(c_values: list[float]) -> dict[str, list[float]]:
    """Grid over regularisation expressed as C, mapped to this sklearn's parameter."""
    if _LR_USES_ALPHA:
        return {"clf__alpha": [1.0 / c for c in c_values]}
    return {"clf__C": list(c_values)}


class BalancedSampleWeightClassifier(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` with ``compute_sample_weight("balanced", y)`` of the data it sees.

    Because the weights come from the ``y`` passed to :meth:`fit`, they are recomputed
    for every CV training fold. No validation or test labels are used.
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X, y):
        y = np.asarray(y)
        weights = compute_sample_weight("balanced", y)
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=weights)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


class DecisionScoreClassifier(ClassifierMixin, BaseEstimator):
    """Wrap a margin classifier such as SVC. ``predict_proba`` = sigmoid(decision function).

    The output is a monotone, **uncalibrated** score in (0, 1). It works for ranking
    metrics (AUROC, AUPRC), and the separate grouped calibration step maps it to
    probabilities. This avoids ``SVC(probability=True)``, whose internal Platt scaling uses
    row-level (not patient-grouped) folds and is about five times slower.
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def decision_function(self, X):
        return self.estimator_.decision_function(X)

    def predict_proba(self, X):
        score = expit(self.decision_function(X))
        return np.column_stack([1.0 - score, score])

    def predict(self, X):
        return self.estimator_.predict(X)


def _scaled(clf: Any) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("clf", clf),
        ]
    )


def make_estimator(name: str, seed: int = 42, n_jobs: int | None = None) -> Pipeline:
    """Unfitted pipeline for ``name`` with lightweight, laptop-friendly defaults."""
    if name == "logistic_regression":
        return _scaled(LogisticRegression(max_iter=5000, class_weight="balanced"))
    if name == "decision_tree":
        clf = DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=seed
        )
        return Pipeline([("clf", clf)])
    if name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=10,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=seed,
        )
        return Pipeline([("clf", clf)])
    if name == "knn":
        return _scaled(KNeighborsClassifier(n_neighbors=31, weights="distance"))
    if name == "svm":
        svc = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", cache_size=500)
        return _scaled(DecisionScoreClassifier(svc))
    if name == "hist_gradient_boosting":
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=False,
            class_weight="balanced",
            random_state=seed,
        )
        return Pipeline([("clf", clf)])
    if name == "xgboost":
        from xgboost import XGBClassifier

        xgb = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=n_jobs,
            random_state=seed,
        )
        return Pipeline([("clf", BalancedSampleWeightClassifier(xgb))])
    raise ValueError(f"unknown algorithm {name!r}; choose from {ALGORITHMS}")


#: Small grids (at most 4 candidates each) for the quick configuration.
QUICK_GRIDS: dict[str, dict[str, list]] = {
    "logistic_regression": _lr_strength([0.05, 1.0]),
    "decision_tree": {"clf__max_depth": [4, 8], "clf__min_samples_leaf": [20, 60]},
    "random_forest": {"clf__max_depth": [8, None], "clf__min_samples_leaf": [5, 20]},
    "knn": {"clf__n_neighbors": [15, 51], "clf__weights": ["uniform", "distance"]},
    "svm": {"clf__estimator__C": [0.3, 1.0, 3.0]},
    "hist_gradient_boosting": {
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_leaf_nodes": [15, 31],
    },
    "xgboost": {
        "clf__estimator__max_depth": [3, 5],
        "clf__estimator__learning_rate": [0.05, 0.1],
    },
}


def _lr_distribution() -> dict[str, Any]:
    if _LR_USES_ALPHA:
        return {"clf__alpha": loguniform(1e-2, 1e2)}
    return {"clf__C": loguniform(1e-2, 1e2)}


#: Wider distributions for the extended configuration (RandomizedSearchCV).
EXTENDED_DISTRIBUTIONS: dict[str, dict[str, Any]] = {
    "logistic_regression": _lr_distribution(),
    "decision_tree": {
        "clf__max_depth": randint(3, 16),
        "clf__min_samples_leaf": randint(5, 120),
        "clf__criterion": ["gini", "entropy"],
    },
    "random_forest": {
        "clf__n_estimators": randint(150, 500),
        "clf__max_depth": [6, 10, 16, None],
        "clf__min_samples_leaf": randint(2, 40),
        "clf__max_features": ["sqrt", 0.3, 0.5],
    },
    "knn": {
        "clf__n_neighbors": randint(5, 101),
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2],
    },
    "svm": {
        "clf__estimator__C": loguniform(1e-1, 3e1),
        "clf__estimator__gamma": ["scale", 1e-3, 3e-3, 1e-2],
    },
    "hist_gradient_boosting": {
        "clf__learning_rate": loguniform(1e-2, 2e-1),
        "clf__max_leaf_nodes": randint(7, 63),
        "clf__min_samples_leaf": randint(10, 100),
        "clf__l2_regularization": loguniform(1e-2, 1e1),
        "clf__max_iter": randint(100, 400),
    },
    "xgboost": {
        "clf__estimator__n_estimators": randint(150, 600),
        "clf__estimator__max_depth": randint(2, 8),
        "clf__estimator__learning_rate": loguniform(1e-2, 2e-1),
        "clf__estimator__subsample": uniform(0.6, 0.4),
        "clf__estimator__colsample_bytree": uniform(0.4, 0.6),
        "clf__estimator__min_child_weight": loguniform(1e-1, 2e1),
    },
}


def search_space(name: str, budget: str) -> dict[str, Any]:
    """Grid (``budget="quick"``) or distributions (``budget="extended"``) for ``name``."""
    if name not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {name!r}; choose from {ALGORITHMS}")
    if budget == "quick":
        return QUICK_GRIDS[name]
    if budget == "extended":
        return EXTENDED_DISTRIBUTIONS[name]
    raise ValueError("budget must be 'quick' or 'extended'")
