from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import (
    FeatureConfig,
    GeneratorConfig,
    build_features,
    generate_patient_data,
    get_feature_columns,
)
from sepsis_synth.features import feature_frame_for_columns


@pytest.fixture(scope="module")
def obs():
    return generate_patient_data(
        GeneratorConfig(
            n_patients=12, hours=30, seed=21, missing_rate=0.2, lab_interval_hours=4, min_hours=10
        )
    )


@pytest.fixture(scope="module")
def feats(obs):
    return build_features(obs)


def _single(values, start="2025-01-01", pid="SYN-00001", times=None):
    n = len(values)
    ts = pd.date_range(start, periods=n, freq="h") if times is None else pd.to_datetime(times)
    return pd.DataFrame(
        {
            "patient_id": [pid] * n,
            "timestamp": ts,
            "age": [60] * n,
            "heart_rate": np.asarray(values, dtype=float),
            "risk_label": [0] * n,
        }
    )


CFG_HR = FeatureConfig(columns=("heart_rate",), windows=(3,), trend_window=3)


class TestStructure:
    def test_shape_keys_and_label(self, obs, feats):
        assert len(feats) == len(obs)
        assert {"patient_id", "timestamp", "risk_label"} <= set(feats.columns)
        cols = get_feature_columns(feats)
        assert "risk_label" not in cols and "patient_id" not in cols and "timestamp" not in cols
        # 9 signals x (12 rolling + last, delta, trend, since, missing, count) + age + elapsed
        assert len(cols) == 9 * 18 + 2

    def test_sorted_output(self, feats):
        assert feats.equals(
            feats.sort_values(["patient_id", "timestamp"], kind="stable").reset_index(drop=True)
        )

    def test_labels_carried_unchanged(self, obs, feats):
        merged = obs.merge(feats, on=["patient_id", "timestamp"], suffixes=("", "_f"))
        assert (merged["risk_label"] == merged["risk_label_f"]).all()

    def test_feature_names_follow_config(self, obs):
        cfg = FeatureConfig(
            columns=("heart_rate", "lactate"),
            windows=(2, 5),
            trend_window=4,
            rolling_stats=("mean", "max"),
        )
        cols = get_feature_columns(build_features(obs, cfg))
        assert "heart_rate_mean_2h" in cols and "lactate_max_5h" in cols
        assert "heart_rate_min_2h" not in cols
        assert "lactate_trend_4h" in cols

    def test_toggle_families_off(self, obs):
        cfg = FeatureConfig(
            columns=("heart_rate",),
            rolling_stats=(),
            include_trend=False,
            include_delta=False,
            include_time_since=False,
            include_counts=False,
            include_missing_indicators=False,
            include_static=False,
        )
        assert get_feature_columns(build_features(obs, cfg)) == ["heart_rate_last"]


class TestCorrectness:
    def test_rolling_stats_brute_force(self, obs, feats):
        """Compare every rolling statistic against an explicit window computation."""
        for _, row in feats.sample(60, random_state=0).iterrows():
            p = obs[obs["patient_id"] == row["patient_id"]]
            for w in (3, 6, 12):
                window = p[
                    (p["timestamp"] > row["timestamp"] - pd.Timedelta(hours=w))
                    & (p["timestamp"] <= row["timestamp"])
                ]
                for col in ("heart_rate", "lactate", "mean_arterial_pressure"):
                    vals = window[col].dropna()
                    for stat, exp in (
                        ("mean", vals.mean()),
                        ("min", vals.min()),
                        ("max", vals.max()),
                        ("std", vals.std()),
                    ):
                        got = row[f"{col}_{stat}_{w}h"]
                        if np.isnan(exp):
                            assert np.isnan(got)
                        else:
                            assert got == pytest.approx(exp), (col, stat, w)

    def test_known_values(self):
        f = build_features(_single([80, np.nan, 90, 100]), CFG_HR)
        assert f["heart_rate_last"].tolist() == [80, 80, 90, 100]
        np.testing.assert_allclose(f["heart_rate_delta"], [np.nan, np.nan, 10, 10])
        assert f["heart_rate_mean_3h"].tolist() == [80, 80, 85, 95]
        assert f["heart_rate_min_3h"].tolist() == [80, 80, 80, 90]
        assert f["heart_rate_max_3h"].tolist() == [80, 80, 90, 100]
        assert f["heart_rate_hours_since"].tolist() == [0, 1, 0, 0]
        assert f["heart_rate_missing"].tolist() == [0, 1, 0, 0]
        assert f["heart_rate_count"].tolist() == [1, 1, 2, 3]
        assert f["hours_since_admission"].tolist() == [0, 1, 2, 3]
        assert (f["age"] == 60).all()

    def test_never_observed_time_since_sentinel(self):
        f = build_features(_single([np.nan, np.nan, 70.0]), CFG_HR)
        assert f["heart_rate_hours_since"].tolist() == [1.0, 2.0, 0.0]
        assert f["heart_rate_last"].isna().tolist() == [True, True, False]
        assert f["heart_rate_count"].tolist() == [0, 0, 1]

    def test_trend_on_linear_signal(self):
        f = build_features(_single([60, 62, 64, 66, 68]), CFG_HR)
        np.testing.assert_allclose(f["heart_rate_trend_3h"], [np.nan, 2, 2, 2, 2])

    def test_trend_ignores_missing_and_uses_time(self):
        f = build_features(_single([60, np.nan, 66, np.nan]), CFG_HR)
        # Window at t=2 holds (0, 60) and (2, 66): slope 3/h. At t=3 only (2, 66) remains.
        np.testing.assert_allclose(f["heart_rate_trend_3h"], [np.nan, np.nan, 3, np.nan])

    def test_irregular_timestamps_use_clock_time(self):
        times = ["2025-01-01 00:00", "2025-01-01 01:00", "2025-01-01 05:00"]
        f = build_features(_single([50, 70, 90], times=times), CFG_HR)
        assert f["heart_rate_mean_3h"].tolist() == [50, 60, 90]
        assert f["hours_since_admission"].tolist() == [0, 1, 5]


class TestLeakagePrevention:
    def test_future_rows_do_not_change_past_features(self, obs, feats):
        cutoff = obs["timestamp"].min() + pd.Timedelta(hours=8)
        truncated = build_features(obs[obs["timestamp"] <= cutoff])
        past = feats[feats["timestamp"] <= cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(truncated, past)

    def test_altering_future_values_keeps_past_identical(self, obs, feats):
        cutoff = obs["timestamp"].min() + pd.Timedelta(hours=8)
        altered = obs.copy()
        future = altered["timestamp"] > cutoff
        altered.loc[future, ["heart_rate", "lactate", "systolic_bp"]] = 999.0
        altered.loc[future, "wbc_count"] = np.nan
        out = build_features(altered)
        mask = out["timestamp"] <= cutoff
        pd.testing.assert_frame_equal(out[mask], feats[mask])

    def test_labels_do_not_influence_features(self, obs, feats):
        shuffled = obs.copy()
        shuffled["risk_label"] = np.random.default_rng(0).permutation(shuffled["risk_label"])
        out = build_features(shuffled)
        cols = get_feature_columns(feats)
        pd.testing.assert_frame_equal(out[cols], feats[cols])

    def test_works_without_label_column(self, obs, feats):
        out = build_features(obs.drop(columns="risk_label"))
        assert "risk_label" not in out.columns
        cols = get_feature_columns(feats)
        pd.testing.assert_frame_equal(out[cols], feats[cols])

    def test_label_cannot_be_feature_source(self):
        with pytest.raises(ValueError):
            FeatureConfig(columns=("risk_label",))
        with pytest.raises(ValueError):
            feature_frame_for_columns(pd.DataFrame({"risk_label": [0]}), ["risk_label"])


class TestPatientIsolation:
    def test_features_independent_of_other_patients(self, obs, feats):
        pid = obs["patient_id"].iloc[0]
        alone = build_features(obs[obs["patient_id"] == pid])
        pd.testing.assert_frame_equal(
            alone, feats[feats["patient_id"] == pid].reset_index(drop=True)
        )

    def test_row_order_invariance(self, obs, feats):
        out = build_features(obs.sample(frac=1.0, random_state=3))
        pd.testing.assert_frame_equal(out, feats)

    def test_no_carry_over_between_patients(self):
        a = _single([100.0, 101.0], pid="SYN-00001")
        b = _single([np.nan, 70.0], pid="SYN-00002")
        f = build_features(pd.concat([a, b], ignore_index=True), CFG_HR)
        p2 = f[f["patient_id"] == "SYN-00002"]
        assert np.isnan(p2["heart_rate_last"].iloc[0])
        assert np.isnan(p2["heart_rate_mean_3h"].iloc[0])
        assert p2["heart_rate_count"].tolist() == [0, 1]
        assert p2["hours_since_admission"].tolist() == [0, 1]


class TestEdgeCases:
    def test_single_row(self):
        f = build_features(_single([75.0]), CFG_HR)
        assert len(f) == 1
        assert np.isnan(f["heart_rate_std_3h"].iloc[0])
        assert np.isnan(f["heart_rate_trend_3h"].iloc[0])

    def test_entirely_missing_signal(self):
        f = build_features(_single([np.nan] * 4), CFG_HR)
        assert f["heart_rate_mean_3h"].isna().all()
        assert (f["heart_rate_missing"] == 1).all()

    def test_input_errors(self, obs):
        with pytest.raises(KeyError):
            build_features(obs.drop(columns="heart_rate"))
        bad_ts = obs.copy()
        bad_ts["timestamp"] = bad_ts["timestamp"].astype(str)
        with pytest.raises(TypeError):
            build_features(bad_ts)
        with pytest.raises(ValueError, match="duplicate"):
            build_features(pd.concat([obs, obs.iloc[[0]]]))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"windows": (0,)},
            {"windows": (3, 3)},
            {"rolling_stats": ("median",)},
            {"trend_window": 1},
            {"columns": ()},
            {"columns": ("patient_id",)},
        ],
    )
    def test_invalid_config(self, kwargs):
        with pytest.raises(ValueError):
            FeatureConfig(**kwargs)

    def test_config_to_dict(self):
        d = FeatureConfig().to_dict()
        assert d["windows"] == [3, 6, 12]
        assert d["trend_window"] == 6
