"""Phase 4 clustering, PCA and clustering metrics."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from sepsis_synth.clustering import (
    CLUSTERING_ALGORITHMS,
    SUPPORTS_PREDICT,
    PredictionNotSupportedError,
    auto_eps,
    cluster_metrics,
    dbscan_eps_sweep,
    elbow_point,
    fit_clustering,
    predict_clusters,
    resolve_params,
    retrospective_agreement,
    select_k,
    stability,
)
from sepsis_synth.dimensionality import fit_pca


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(n_samples=300, centers=3, cluster_std=0.6, random_state=0, n_features=4)
    return X, y


PARAMS = {
    "kmeans": {"n_clusters": 3},
    "agglomerative": {"n_clusters": 3},
    "gmm": {"n_components": 3},
    "dbscan": {"min_samples": 5},
}


@pytest.mark.parametrize("name", CLUSTERING_ALGORITHMS)
def test_recovers_well_separated_clusters(blobs, name):
    X, y = blobs
    res = fit_clustering(name, X, PARAMS[name], seed=1)
    core = res.labels != -1
    assert res.n_clusters == 3
    assert adjusted_rand_score(y[core], res.labels[core]) > 0.95
    assert res.fit_seconds >= 0


@pytest.mark.parametrize("name", CLUSTERING_ALGORITHMS)
def test_deterministic(blobs, name):
    X, _ = blobs
    a = fit_clustering(name, X, PARAMS[name], seed=5).labels
    b = fit_clustering(name, X, PARAMS[name], seed=5).labels
    np.testing.assert_array_equal(a, b)


class TestPrediction:
    def test_supported_algorithms_assign_unseen(self, blobs):
        X, y = blobs
        for name in ("kmeans", "gmm"):
            res = fit_clustering(name, X[:200], PARAMS[name], seed=0)
            pred = predict_clusters(res, X[200:])
            assert adjusted_rand_score(y[200:], pred) > 0.95
            assert res.supports_predict

    @pytest.mark.parametrize("name", ["agglomerative", "dbscan"])
    def test_unsupported_algorithms_raise(self, blobs, name):
        X, _ = blobs
        res = fit_clustering(name, X, PARAMS[name])
        assert not res.supports_predict and not SUPPORTS_PREDICT[name]
        with pytest.raises(PredictionNotSupportedError):
            predict_clusters(res, X[:5])


class TestDBSCAN:
    def test_noise_points_flagged_and_excluded_from_metrics(self, blobs):
        X, _ = blobs
        Xo = np.vstack([X, [[40, 40, 40, 40], [-40, -40, -40, -40]]])
        res = fit_clustering("dbscan", Xo, {"min_samples": 5})
        assert (res.labels[-2:] == -1).all()
        m = cluster_metrics(Xo, res.labels)
        assert m["noise_points"] == (res.labels == -1).sum()
        assert m["noise_fraction"] == pytest.approx(m["noise_points"] / len(Xo))
        core = res.labels != -1
        assert m["silhouette"] == pytest.approx(silhouette_score(Xo[core], res.labels[core]))
        assert "-1" not in m["cluster_sizes"]

    def test_all_noise_and_eps(self, blobs):
        X, _ = blobs
        res = fit_clustering("dbscan", X, {"eps": 1e-6, "min_samples": 5})
        assert res.n_clusters == 0 and res.noise_fraction == 1.0
        assert any("noise" in n for n in res.notes)
        m = cluster_metrics(X, res.labels)
        assert m["silhouette"] is None and m["largest_cluster_fraction"] == 0
        assert auto_eps(X, 5, 0.9) > auto_eps(X, 5, 0.5) > 0
        sweep = dbscan_eps_sweep(X, 5, (0.5, 0.9))
        assert [r["eps_quantile"] for r in sweep] == [0.5, 0.9]


class TestMetrics:
    def test_match_sklearn(self, blobs):
        X, y = blobs
        m = cluster_metrics(X, y)
        assert m["silhouette"] == pytest.approx(silhouette_score(X, y))
        assert m["davies_bouldin"] == pytest.approx(davies_bouldin_score(X, y))
        assert m["calinski_harabasz"] == pytest.approx(calinski_harabasz_score(X, y))
        assert m["cluster_sizes"] == {"0": 100, "1": 100, "2": 100}
        assert m["noise_fraction"] == 0.0 and m["largest_cluster_fraction"] == pytest.approx(1 / 3)

    def test_single_cluster_undefined(self, blobs):
        X, _ = blobs
        m = cluster_metrics(X, np.zeros(len(X), dtype=int))
        assert m["n_clusters"] == 1
        assert m["silhouette"] is None and m["davies_bouldin"] is None
        res = fit_clustering("kmeans", X, {"n_clusters": 1})
        assert any("undefined" in n for n in res.notes)

    def test_retrospective_agreement(self, blobs):
        _, y = blobs
        perfect = retrospective_agreement(y, y)
        assert perfect == {"adjusted_rand_index": 1.0, "normalized_mutual_info": 1.0}
        assert retrospective_agreement(y, np.zeros_like(y))["adjusted_rand_index"] is None
        with pytest.raises(ValueError):
            retrospective_agreement(y, y[:5])


class TestKSelection:
    def test_elbow_point_known_curve(self):
        assert elbow_point([1, 2, 3, 4, 5, 6], [100, 40, 20, 17, 15, 14]) == 3
        assert elbow_point([2, 3], [10, 5]) == 2

    def test_select_k_finds_three_blobs(self, blobs):
        X, _ = blobs
        sel = select_k(X, range(2, 7), seed=0)
        assert sel["silhouette_k"] == 3 and sel["elbow_k"] == 3
        inertias = [r["inertia"] for r in sel["curve"]]
        assert inertias == sorted(inertias, reverse=True)
        with pytest.raises(ValueError):
            select_k(X[:3], [5, 6])


class TestStability:
    def test_stable_vs_degenerate(self, blobs):
        X, _ = blobs
        s = stability("kmeans", X, {"n_clusters": 3}, seeds=(0, 1, 2))
        assert s["pairwise_ari_mean"] > 0.95 and s["n_pairs"] == 3
        d = stability("dbscan", X, {"eps": 1e-6}, seeds=(0, 1))
        assert d["pairwise_ari_mean"] is None and "undefined" in d["note"]
        with pytest.raises(ValueError):
            stability("kmeans", X, seeds=(0,))

    def test_random_noise_is_less_stable(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 5))
        s = stability("kmeans", X, {"n_clusters": 5}, seeds=(0, 1, 2, 3))
        assert s["pairwise_ari_mean"] < 0.9


class TestInvalid:
    @pytest.mark.parametrize(
        ("name", "params"),
        [
            ("kmeans", {"n_clusters": 0}),
            ("gmm", {"n_components": 2.5}),
            ("dbscan", {"eps": -1}),
            ("dbscan", {"min_samples": 0}),
            ("dbscan", {"eps_quantile": 1.5}),
            ("agglomerative", {"linkage": "centroid"}),
            ("gmm", {"covariance_type": "weird"}),
            ("kmeans", {"bogus": 1}),
            ("spectral", {}),
        ],
    )
    def test_bad_params(self, name, params):
        with pytest.raises(ValueError):
            resolve_params(name, params)

    def test_bad_inputs(self, blobs):
        X, _ = blobs
        with pytest.raises(ValueError, match="exceeds"):
            fit_clustering("kmeans", X[:3], {"n_clusters": 4})
        with pytest.raises(ValueError, match="NaN"):
            fit_clustering("kmeans", np.array([[1.0, np.nan], [2.0, 1.0]]))
        with pytest.raises(ValueError):
            fit_clustering("kmeans", X[:1])

    def test_small_dataset(self):
        X = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
        for name in ("kmeans", "agglomerative", "gmm"):
            res = fit_clustering(
                name, X, {**({"n_components": 2} if name == "gmm" else {"n_clusters": 2})}
            )
            assert res.n_clusters == 2
        res = fit_clustering("dbscan", X, {"eps": 1.0, "min_samples": 2})
        assert res.n_clusters == 2


class TestPCA:
    def test_variance_and_transform(self, blobs):
        X, _ = blobs
        pca = fit_pca(X[:200], ["a", "b", "c", "d"], 3, seed=0)
        assert pca.n_components == 3
        np.testing.assert_allclose(pca.cumulative_variance, np.cumsum(pca.explained_variance_ratio))
        assert np.all(np.diff(pca.explained_variance_ratio) <= 1e-12)
        assert pca.cumulative_variance[-1] <= 1 + 1e-12
        before = pca.model.components_.copy()
        P = pca.transform(X[200:] * 3)  # unseen data is transformed, never refitted
        np.testing.assert_array_equal(pca.model.components_, before)
        np.testing.assert_allclose(P, (X[200:] * 3 - pca.model.mean_) @ before.T)

    def test_contributions_identify_dominant_feature(self):
        rng = np.random.default_rng(0)
        X = np.column_stack([rng.normal(0, 10, 500), rng.normal(0, 1, 500), rng.normal(0, 1, 500)])
        pca = fit_pca(X, ["big", "s1", "s2"], 2)
        top = pca.contributions(1, top=1)[0]
        assert top["feature"] == "big" and top["share"] > 0.95
        loadings = pca.loadings()
        np.testing.assert_allclose((loadings**2).sum(axis=0), 1.0)
        assert set(pca.summary()["top_contributions"]) == {"PC1", "PC2"}
        with pytest.raises(ValueError):
            pca.contributions(3)

    def test_fractional_and_capped_components(self, blobs):
        X, _ = blobs
        assert fit_pca(X, list("abcd"), 0.9).cumulative_variance[-1] >= 0.9
        assert fit_pca(X[:3], list("abcd"), 10).n_components == 3

    @pytest.mark.parametrize("bad", [0, 1.5, -0.1])
    def test_invalid(self, blobs, bad):
        X, _ = blobs
        with pytest.raises(ValueError):
            fit_pca(X, list("abcd"), bad)

    def test_invalid_inputs(self, blobs):
        X, _ = blobs
        with pytest.raises(ValueError):
            fit_pca(X, list("abc"), 2)
        with pytest.raises(ValueError):
            fit_pca(np.array([[1.0, np.nan], [0.0, 1.0]]), list("ab"), 1)
        pca = fit_pca(X, list("abcd"), 2)
        with pytest.raises(ValueError):
            pca.transform(X[:, :3])
