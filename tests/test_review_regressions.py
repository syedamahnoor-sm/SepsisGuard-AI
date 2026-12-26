"""Regression tests for defects confirmed in the post-Phase-2 code review."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from sepsis_synth import (
    GeneratorConfig,
    MissingValueImputer,
    PreprocessingPipeline,
    build_features,
    classification_metrics,
    generate_patient_data,
    get_feature_columns,
    make_model,
    run_baselines,
    split_by_patient,
)
from sepsis_synth.cli import main
from sepsis_synth.export import write_csv
from sepsis_synth.models import cross_validate_model

# --- Imputer: max_ffill_hours is clock time, not rows -------------------------------------


def test_ffill_limit_uses_elapsed_hours_on_irregular_timestamps():
    ts = pd.to_datetime(["2025-01-01 00:00", "2025-01-01 10:00", "2025-01-02 10:00"])
    df = pd.DataFrame(
        {
            "patient_id": ["SYN-00001"] * 3 + ["SYN-00002"],
            "timestamp": [*ts, ts[0]],
            "heart_rate": [80.0, np.nan, np.nan, 60.0],
        }
    )
    imp = MissingValueImputer(["heart_rate"], max_ffill_hours=1).fit(df)  # median 70
    # 10 h and 34 h after the last observation: both exceed the 1 h limit -> median.
    assert imp.transform(df)["heart_rate"].tolist() == [80.0, 70.0, 70.0, 60.0]
    imp12 = MissingValueImputer(["heart_rate"], max_ffill_hours=12).fit(df)
    assert imp12.transform(df)["heart_rate"].tolist() == [80.0, 80.0, 70.0, 60.0]


def test_ffill_limit_zero_disables_carry_forward():
    df = generate_patient_data(GeneratorConfig(n_patients=5, hours=8, missing_rate=0.3, seed=2))
    imp = MissingValueImputer(["heart_rate"], max_ffill_hours=0, recompute_map=False).fit(df)
    out = imp.transform(df)
    missing = df["heart_rate"].isna()
    assert (out.loc[missing, "heart_rate"] == imp.medians_["heart_rate"]).all()


def test_negative_ffill_limit_rejected():
    with pytest.raises(ValueError):
        MissingValueImputer(["heart_rate"], max_ffill_hours=-1)


# --- Imputer / pipeline: output order matches input order ---------------------------------


@pytest.fixture
def shuffled():
    df = generate_patient_data(GeneratorConfig(n_patients=8, hours=10, missing_rate=0.2, seed=3))
    return df.sample(frac=1.0, random_state=0)


def test_imputer_preserves_row_order_and_index(shuffled):
    out = MissingValueImputer().fit(shuffled).transform(shuffled)
    assert out.index.equals(shuffled.index)
    pd.testing.assert_frame_equal(
        out[["patient_id", "timestamp"]], shuffled[["patient_id", "timestamp"]]
    )
    # Values equal those obtained from sorted input (ordering does not change imputation).
    sorted_out = MissingValueImputer().fit(shuffled).transform(shuffled.sort_index())
    pd.testing.assert_frame_equal(out.sort_index(), sorted_out)


def test_pipeline_output_rows_align_with_input_labels(shuffled):
    """Pairing pipeline output with the input's labels by position must be correct."""
    out = PreprocessingPipeline().fit(shuffled).transform(shuffled)
    np.testing.assert_array_equal(out["risk_label"].to_numpy(), shuffled["risk_label"].to_numpy())
    np.testing.assert_array_equal(out["patient_id"].to_numpy(), shuffled["patient_id"].to_numpy())
    np.testing.assert_array_equal(out["timestamp"].to_numpy(), shuffled["timestamp"].to_numpy())


# --- run_baselines: single-class validation / test / CV folds -----------------------------


@pytest.fixture(scope="module")
def features():
    obs = generate_patient_data(GeneratorConfig(n_patients=60, hours=24, seed=31, missing_rate=0.1))
    return build_features(obs)


def _relabel(features, split_name, value, seed=0, keep_one_positive=False):
    split = getattr(split_by_patient(features, 0.6, 0.2, 0.2, seed=seed), split_name)
    ids = sorted(split["patient_id"].unique())
    if keep_one_positive:
        positives = sorted(split.loc[split["risk_label"] == 1, "patient_id"].unique())
        ids = [i for i in ids if i != positives[0]]
    out = features.copy()
    out.loc[out["patient_id"].isin(ids), "risk_label"] = value
    return out


def test_single_class_validation_raises_unless_threshold_fixed(features):
    data = _relabel(features, "validation", 0)
    with pytest.raises(ValueError, match="validation split contains a single class"):
        run_baselines(data, models=["logistic_regression"], seed=0, cv_folds=2)
    res = run_baselines(data, models=["logistic_regression"], seed=0, cv_folds=2, threshold=0.5)
    assert res.to_dict()["models"]["logistic_regression"]["threshold"]["value"] == 0.5


def test_single_class_test_split_is_flagged(features):
    data = _relabel(features, "test", 0)
    d = run_baselines(data, models=["logistic_regression"], seed=0, cv_folds=2).to_dict()
    assert any("test split contains a single class" in w for w in d["warnings"])
    assert d["models"]["logistic_regression"]["test"]["auroc"] is None


def test_undefined_cv_folds_are_flagged(features):
    data = _relabel(features, "train", 0, keep_one_positive=True)
    d = run_baselines(data, models=["logistic_regression"], seed=0, cv_folds=3).to_dict()
    assert any("CV folds skipped or had undefined AUROC" in w for w in d["warnings"])


# --- CV: each fold fits its own preprocessing ---------------------------------------------


def test_cv_folds_match_independent_per_fold_fit(features):
    """Fold metrics equal a manual loop that fits a fresh pipeline on fold-train rows only."""
    train = split_by_patient(features, 0.6, 0.2, 0.2, seed=0).train
    cols = get_feature_columns(features)
    cv = cross_validate_model("logistic_regression", train, cols, n_splits=3, seed=0)
    x, y, groups = train[cols], train["risk_label"].to_numpy(), train["patient_id"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    for fold, (tr, va) in zip(cv["folds"], splitter.split(x, y, groups), strict=True):
        model = make_model("logistic_regression", 0).fit(x.iloc[tr], y[tr])
        expected = classification_metrics(y[va], model.predict_proba(x.iloc[va])[:, 1])
        assert fold["auroc"] == pytest.approx(expected["auroc"])
        assert fold["brier"] == pytest.approx(expected["brier"])


# --- CLI accepts unsorted (but otherwise valid) observation files -------------------------


def test_cli_features_accepts_unsorted_csv(tmp_path):
    df = generate_patient_data(GeneratorConfig(n_patients=5, hours=6, seed=1))
    path = write_csv(df.sample(frac=1.0, random_state=0), tmp_path / "unsorted.csv")
    assert main(["validate", str(path)]) == 0
    assert main(["features", str(path), "-o", str(tmp_path / "f.csv")]) == 0
