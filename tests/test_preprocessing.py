from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import (
    FEATURE_COLUMNS,
    DataSplits,
    GeneratorConfig,
    MissingValueImputer,
    NotFittedError,
    PreprocessingPipeline,
    StandardScaler,
    check_no_patient_overlap,
    generate_patient_data,
    missing_rate_by_patient,
    missing_value_summary,
    preprocess_splits,
    split_by_patient,
    split_features_labels,
)


@pytest.fixture
def df():
    return generate_patient_data(
        GeneratorConfig(n_patients=60, hours=24, seed=8, missing_rate=0.15)
    )


def _toy_frame():
    """Two patients, three hours, hand-crafted missingness."""
    ts = pd.date_range("2025-01-01", periods=3, freq="h")
    return pd.DataFrame(
        {
            "patient_id": ["SYN-00001"] * 3 + ["SYN-00002"] * 3,
            "timestamp": list(ts) * 2,
            "heart_rate": [np.nan, 80.0, np.nan, 100.0, np.nan, 120.0],
            "risk_label": [0, 0, 1, 0, 0, 0],
        }
    )


# --- Missing-value analysis -------------------------------------------------------------


def test_missing_value_summary(df):
    summary = missing_value_summary(df, FEATURE_COLUMNS)
    assert list(summary.columns) == ["n_missing", "n_total", "missing_rate"]
    assert summary.loc["age", "n_missing"] == 0
    assert summary.loc["heart_rate", "missing_rate"] == pytest.approx(
        df["heart_rate"].isna().mean()
    )
    assert summary["missing_rate"].is_monotonic_decreasing


def test_missing_value_summary_empty_and_unknown_column(df):
    empty = missing_value_summary(df.iloc[0:0], ["heart_rate"])
    assert empty.loc["heart_rate", "n_missing"] == 0
    with pytest.raises(KeyError):
        missing_value_summary(df, ["nope"])


def test_missing_rate_by_patient(df):
    per_patient = missing_rate_by_patient(df)
    assert len(per_patient) == df["patient_id"].nunique()
    assert per_patient.to_numpy().max() <= 1.0


# --- Splitting --------------------------------------------------------------------------


def test_split_is_patient_disjoint_and_complete(df):
    splits = split_by_patient(df, seed=0)
    ids = splits.patient_ids()
    assert not (ids["train"] & ids["validation"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["validation"] & ids["test"])
    assert ids["train"] | ids["validation"] | ids["test"] == set(df["patient_id"])
    assert len(splits.train) + len(splits.validation) + len(splits.test) == len(df)


def test_split_sizes(df):
    splits = split_by_patient(df, 0.6, 0.2, 0.2, seed=0)
    sizes = {k: len(v) for k, v in splits.patient_ids().items()}
    assert sizes == {"train": 36, "validation": 12, "test": 12}


def test_split_reproducible_and_order_independent(df):
    a = split_by_patient(df, seed=5)
    b = split_by_patient(df.sample(frac=1.0, random_state=1), seed=5)
    assert a.patient_ids() == b.patient_ids()
    c = split_by_patient(df, seed=6)
    assert a.patient_ids() != c.patient_ids()


def test_all_rows_of_patient_kept_together(df):
    splits = split_by_patient(df, seed=0)
    for part in (splits.train, splits.validation, splits.test):
        assert (part.groupby("patient_id").size() == 24).all()


@pytest.mark.parametrize(
    "sizes",
    [(0.5, 0.3, 0.3), (0.0, 0.5, 0.5), (1.2, -0.1, -0.1), (0.7, 0.2, 0.05)],
)
def test_split_invalid_sizes(df, sizes):
    with pytest.raises(ValueError):
        split_by_patient(df, *sizes)


def test_split_single_patient_goes_to_train():
    one = generate_patient_data(n_patients=1, hours=5)
    splits = split_by_patient(one)
    assert len(splits.train) == 5
    assert splits.validation.empty and splits.test.empty


def test_split_too_few_patients_raises():
    two = generate_patient_data(n_patients=2, hours=3)
    with pytest.raises(ValueError, match="not enough patients"):
        split_by_patient(two, 0.1, 0.45, 0.45)


def test_split_empty_and_missing_ids(df):
    with pytest.raises(ValueError):
        split_by_patient(df.iloc[0:0])
    bad = df.copy()
    bad["patient_id"] = bad["patient_id"].astype(object)
    bad.loc[0, "patient_id"] = None
    with pytest.raises(ValueError):
        split_by_patient(bad)


def test_check_no_patient_overlap_detects_leak(df):
    splits = split_by_patient(df, seed=0)
    leaked = DataSplits(
        train=splits.train,
        validation=pd.concat([splits.validation, splits.train.iloc[:1]]),
        test=splits.test,
    )
    with pytest.raises(ValueError, match="overlap"):
        check_no_patient_overlap(leaked)


# --- Imputation -------------------------------------------------------------------------


def test_imputer_forward_fill_then_median():
    toy = _toy_frame()
    imp = MissingValueImputer(["heart_rate"]).fit(toy)
    assert imp.medians_["heart_rate"] == 100.0
    out = imp.transform(toy)
    # P1: first value has no past -> median; third forward-filled from 80.
    # P2: second forward-filled from 100. No backward fill from 120.
    assert out["heart_rate"].tolist() == [100.0, 80.0, 80.0, 100.0, 100.0, 120.0]


def test_imputer_does_not_fill_across_patients():
    toy = _toy_frame()
    toy.loc[3, "heart_rate"] = np.nan  # P2 starts missing; must not inherit P1's last value
    toy.loc[1, "heart_rate"] = 60.0  # observed values now 60 and 120 -> median 90
    out = MissingValueImputer(["heart_rate"]).fit(toy).transform(toy)
    p2 = out[out["patient_id"] == "SYN-00002"]["heart_rate"].tolist()
    assert p2 == [90.0, 90.0, 120.0]


def test_imputer_ffill_limit_and_indicators():
    ts = pd.date_range("2025-01-01", periods=4, freq="h")
    frame = pd.DataFrame(
        {
            "patient_id": ["SYN-00001"] * 4,
            "timestamp": ts,
            "heart_rate": [70.0, np.nan, np.nan, 90.0],
        }
    )
    imp = MissingValueImputer(["heart_rate"], max_ffill_hours=1, add_indicators=True)
    out = imp.fit_transform(frame)
    assert out["heart_rate"].tolist() == [70.0, 70.0, 80.0, 90.0]
    assert out["heart_rate_missing"].tolist() == [0, 1, 1, 0]


def test_imputer_no_forward_fill():
    toy = _toy_frame()
    out = MissingValueImputer(["heart_rate"], forward_fill=False).fit_transform(toy)
    assert out["heart_rate"].tolist() == [100.0, 80.0, 100.0, 100.0, 100.0, 120.0]


def test_imputer_handles_unsorted_input():
    toy = _toy_frame().iloc[::-1].reset_index(drop=True)
    out = MissingValueImputer(["heart_rate"]).fit_transform(toy)
    p1 = out[out["patient_id"] == "SYN-00001"].sort_values("timestamp")
    assert p1["heart_rate"].tolist() == [100.0, 80.0, 80.0]


def test_imputer_errors():
    toy = _toy_frame()
    with pytest.raises(NotFittedError):
        MissingValueImputer(["heart_rate"]).transform(toy)
    toy["heart_rate"] = np.nan
    with pytest.raises(ValueError, match="entirely missing"):
        MissingValueImputer(["heart_rate"]).fit(toy)


def test_imputed_output_has_no_missing(df):
    out = MissingValueImputer().fit_transform(df)
    assert not out[list(FEATURE_COLUMNS)].isna().any().any()


# --- Scaling ----------------------------------------------------------------------------


def test_scaler_standardises_training_data():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [5.0, 5.0, 5.0, 5.0]})
    scaler = StandardScaler(["a", "b"])
    out = scaler.fit_transform(frame)
    assert out["a"].mean() == pytest.approx(0.0)
    assert out["a"].std(ddof=0) == pytest.approx(1.0)
    assert (out["b"] == 0.0).all()  # zero variance: centred, not divided by zero
    pd.testing.assert_frame_equal(scaler.inverse_transform(out), frame)


def test_scaler_errors():
    frame = pd.DataFrame({"a": [1.0, np.nan]})
    with pytest.raises(NotFittedError):
        StandardScaler(["a"]).transform(frame)
    with pytest.raises(ValueError, match="impute"):
        StandardScaler(["a"]).fit(frame)
    with pytest.raises(ValueError, match="empty"):
        StandardScaler(["a"]).fit(frame.iloc[0:0])


@pytest.mark.parametrize(
    "bad", [["risk_label"], ["heart_rate", "patient_id"], ["timestamp"], [], ["a", "a"]]
)
def test_forbidden_or_invalid_feature_columns(bad):
    with pytest.raises(ValueError):
        StandardScaler(bad)
    with pytest.raises(ValueError):
        MissingValueImputer(bad)
    with pytest.raises(ValueError):
        PreprocessingPipeline(bad)


# --- Leakage prevention -----------------------------------------------------------------


def test_transforms_fit_on_train_only(df):
    splits = split_by_patient(df, seed=1)
    processed, pipe = preprocess_splits(splits)

    train_medians = splits.train[list(FEATURE_COLUMNS)].median()
    pd.testing.assert_series_equal(pipe.imputer.medians_, train_medians.astype(float))

    imputed_train = pipe.imputer.transform(splits.train)
    pd.testing.assert_series_equal(
        pipe.scaler.mean_, imputed_train[list(FEATURE_COLUMNS)].astype(float).mean()
    )
    # Train is centred; held-out splits generally are not exactly.
    assert processed.train[list(FEATURE_COLUMNS)].mean().abs().max() < 1e-9


def test_fitted_parameters_unaffected_by_test_data(df):
    splits = split_by_patient(df, seed=1)
    _, pipe_a = preprocess_splits(splits)

    corrupted_test = splits.test.copy()
    corrupted_test[list(FEATURE_COLUMNS[1:])] = 1e6
    _, pipe_b = preprocess_splits(DataSplits(splits.train, splits.validation, corrupted_test))
    pd.testing.assert_series_equal(pipe_a.scaler.mean_, pipe_b.scaler.mean_)
    pd.testing.assert_series_equal(pipe_a.imputer.medians_, pipe_b.imputer.medians_)


def test_no_future_information_in_imputation(df):
    """Changing a patient's later observations must not change earlier transformed rows."""
    splits = split_by_patient(df, seed=1)
    pipe = PreprocessingPipeline().fit(splits.train)
    test = splits.test.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)
    before = pipe.transform(test)

    cutoff = test["timestamp"].min() + pd.Timedelta(hours=12)
    future = test["timestamp"] >= cutoff
    altered = test.copy()
    altered.loc[future, "heart_rate"] = 250.0
    altered.loc[future, "lactate"] = np.nan
    after = pipe.transform(altered)

    past = before["timestamp"] < cutoff
    pd.testing.assert_frame_equal(before[past], after[past])


def test_labels_not_in_features(df):
    splits = split_by_patient(df, seed=1)
    processed, pipe = preprocess_splits(splits, PreprocessingPipeline(add_missing_indicators=True))
    x, y = split_features_labels(processed.train, pipe.output_feature_columns)
    assert "risk_label" not in x.columns
    assert "patient_id" not in x.columns and "timestamp" not in x.columns
    assert y.name == "risk_label"
    # Labels are carried through unchanged (not scaled or imputed).
    expected = splits.train.sort_values(["patient_id", "timestamp"])["risk_label"]
    assert y.tolist() == expected.tolist()


def test_pipeline_output(df):
    splits = split_by_patient(df, seed=2)
    processed, pipe = preprocess_splits(splits, PreprocessingPipeline(add_missing_indicators=True))
    for part in (processed.train, processed.validation, processed.test):
        assert not part[pipe.output_feature_columns].isna().any().any()
        assert {"patient_id", "timestamp", "risk_label"} <= set(part.columns)
    assert len(pipe.output_feature_columns) == 2 * len(FEATURE_COLUMNS)


def test_pipeline_not_fitted(df):
    with pytest.raises(NotFittedError):
        PreprocessingPipeline().transform(df)


def test_pipeline_reproducible():
    cfg = GeneratorConfig(n_patients=30, hours=12, seed=99, missing_rate=0.2)
    results = []
    for _ in range(2):
        splits = split_by_patient(generate_patient_data(cfg), seed=3)
        processed, _ = preprocess_splits(splits)
        results.append(processed.test)
    pd.testing.assert_frame_equal(results[0], results[1])


def test_pipeline_handles_empty_split():
    one = generate_patient_data(n_patients=1, hours=6, missing_rate=0.2, seed=4)
    splits = split_by_patient(one)
    processed, _ = preprocess_splits(splits)
    assert processed.validation.empty
    assert len(processed.train) == 6
