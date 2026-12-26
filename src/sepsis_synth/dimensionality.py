"""Principal component analysis with explained variance and feature contributions.

PCA is fitted on training rows only; unseen patients are *transformed* with the fitted
model (:meth:`PCAResult.transform`), never refitted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


@dataclass
class PCAResult:
    model: PCA
    feature_names: list[str]

    @property
    def n_components(self) -> int:
        return int(self.model.n_components_)

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        return self.model.explained_variance_ratio_

    @property
    def cumulative_variance(self) -> np.ndarray:
        return np.cumsum(self.model.explained_variance_ratio_)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"expected {len(self.feature_names)} features, got shape {X.shape}")
        return self.model.transform(X)

    def loadings(self) -> pd.DataFrame:
        """Component loadings (features x components)."""
        return pd.DataFrame(
            self.model.components_.T,
            index=self.feature_names,
            columns=[f"PC{i + 1}" for i in range(self.n_components)],
        )

    def contributions(self, component: int, top: int = 8) -> list[dict]:
        """Features with the largest absolute loading on a component (1-based).

        ``share`` is the squared loading, i.e. the fraction of the unit-length component
        vector attributable to that feature.
        """
        if not 1 <= component <= self.n_components:
            raise ValueError(f"component must be in 1..{self.n_components}")
        col = self.loadings()[f"PC{component}"]
        order = col.abs().sort_values(ascending=False).index[:top]
        return [
            {"feature": f, "loading": float(col[f]), "share": float(col[f] ** 2)} for f in order
        ]

    def summary(self, top: int = 8) -> dict:
        return {
            "n_components": self.n_components,
            "n_features": len(self.feature_names),
            "explained_variance_ratio": [float(v) for v in self.explained_variance_ratio],
            "cumulative_explained_variance": [float(v) for v in self.cumulative_variance],
            "top_contributions": {
                f"PC{i}": self.contributions(i, top)
                for i in range(1, min(self.n_components, 3) + 1)
            },
        }


def fit_pca(
    X: np.ndarray, feature_names: Sequence[str], n_components: int | float = 10, seed: int = 42
) -> PCAResult:
    """Fit PCA on (standardised) training rows.

    ``n_components`` may be an int (capped at ``min(n_rows, n_features)``) or a float in
    (0, 1), meaning "enough components for this fraction of variance".
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("PCA needs a 2-D matrix with at least 2 rows")
    if X.shape[1] != len(feature_names):
        raise ValueError("feature_names does not match the number of columns")
    if not np.isfinite(X).all():
        raise ValueError("PCA input contains NaN or infinite values; impute first")
    if isinstance(n_components, float):
        if not 0 < n_components < 1:
            raise ValueError("a float n_components must be in (0, 1)")
        k: int | float = n_components
    else:
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        k = min(int(n_components), X.shape[0], X.shape[1])
    model = PCA(n_components=k, svd_solver="full", random_state=seed).fit(X)
    return PCAResult(model, list(feature_names))
