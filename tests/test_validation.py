from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import DataValidationError, assert_valid, validate_dataframe


def test_clean_data_has_no_issues(clean_df):
    report = validate_dataframe(clean_df)
    assert report.is_valid
    assert report.issues == []
    assert "passed" in report.summary()


def test_non_dataframe_input():
    report = validate_dataframe([1, 2, 3])  # type: ignore[arg-type]
    assert not report.is_valid
    assert report.checks_failed() == {"type"}


def test_missing_required_column(clean_df):
    report = validate_dataframe(clean_df.drop(columns=["lactate", "risk_label"]))
    assert not report.is_valid
    err = next(e for e in report.errors if e.check == "required_columns")
    assert "lactate" in err.message and "risk_label" in err.message


def test_empty_frame_warns(clean_df):
    report = validate_dataframe(clean_df.iloc[0:0])
    assert report.is_valid
    assert "empty" in report.checks_failed("warning")


@pytest.mark.parametrize(
    ("column", "value"),
    [("heart_rate", "fast"), ("age", "old"), ("risk_label", 0.5)],
)
def test_wrong_dtype(clean_df, column, value):
    df = clean_df.copy()
    df[column] = df[column].astype(object)
    df.loc[0, column] = value
    report = validate_dataframe(df)
    assert any(e.check == "dtype" and e.column == column for e in report.errors)


def test_timestamp_wrong_dtype_but_parseable(clean_df):
    df = clean_df.copy()
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    report = validate_dataframe(df)
    assert any(e.check == "dtype" and e.column == "timestamp" for e in report.errors)
    assert not any(e.check == "timestamps" for e in report.errors)


def test_unparseable_timestamps(clean_df):
    df = clean_df.copy()
    df["timestamp"] = df["timestamp"].astype(str).astype(object)
    df.loc[3, "timestamp"] = "yesterday-ish"
    report = validate_dataframe(df)
    err = next(e for e in report.errors if e.check == "timestamps")
    assert "cannot be parsed" in err.message
    assert err.count == 1


def test_nat_timestamps(clean_df):
    df = clean_df.copy()
    df.loc[2, "timestamp"] = pd.NaT
    report = validate_dataframe(df)
    assert any(e.check == "timestamps" and "NaT" in e.message for e in report.errors)


def test_out_of_order_timestamps_warn(clean_df):
    # Changed after review: row order carries no meaning (downstream code sorts), so
    # out-of-order rows are a warning; repeated timestamps remain duplicate errors.
    df = clean_df.copy()
    df.loc[1, "timestamp"] = df.loc[0, "timestamp"] - pd.Timedelta(hours=3)
    report = validate_dataframe(df)
    assert report.is_valid
    assert any(w.check == "timestamps" and "order" in w.message for w in report.warnings)


def test_shuffled_rows_validate_regression(clean_df):
    """Regression: shuffled but otherwise valid data used to fail validation."""
    shuffled = clean_df.sample(frac=1.0, random_state=0)
    report = validate_dataframe(shuffled)
    assert report.is_valid
    assert "timestamps" in report.checks_failed("warning")
    assert validate_dataframe(clean_df).issues == []


def test_repeated_timestamp_still_error(clean_df):
    df = clean_df.copy()
    df.loc[1, "timestamp"] = df.loc[0, "timestamp"]
    report = validate_dataframe(df)
    assert "duplicates" in report.checks_failed("error")


def test_misaligned_timestamps_warn(clean_df):
    df = clean_df.copy()
    df.loc[5, "timestamp"] = df.loc[5, "timestamp"] + pd.Timedelta(minutes=17)
    report = validate_dataframe(df)
    assert report.is_valid
    assert any(w.check == "timestamps" and "aligned" in w.message for w in report.warnings)
    assert not any(
        i.check == "timestamps" for i in validate_dataframe(df, expected_frequency=None).issues
    )


def test_duplicate_observations(clean_df):
    df = pd.concat([clean_df, clean_df.iloc[[0]]], ignore_index=True)
    report = validate_dataframe(df)
    err = next(e for e in report.errors if e.check == "duplicates")
    assert err.count == 2


def test_missing_values_warn_on_vitals(clean_df):
    df = clean_df.copy()
    df.loc[:4, "heart_rate"] = np.nan
    report = validate_dataframe(df)
    assert report.is_valid
    warn = next(w for w in report.warnings if w.check == "missing_values")
    assert warn.column == "heart_rate" and warn.count == 5


def test_missing_values_thresholds(clean_df):
    df = clean_df.copy()
    df.loc[:4, "heart_rate"] = np.nan  # 5 / 120 ~ 4%
    assert not validate_dataframe(df, missing_warning_threshold=0.1).warnings
    report = validate_dataframe(df, missing_error_threshold=0.03)
    assert any(e.check == "missing_values" for e in report.errors)


def test_fully_missing_column_is_error(clean_df):
    df = clean_df.copy()
    df["lactate"] = np.nan
    report = validate_dataframe(df)
    assert any(e.check == "missing_values" and e.column == "lactate" for e in report.errors)


def test_missing_label_is_error(clean_df):
    df = clean_df.copy()
    df["risk_label"] = df["risk_label"].astype(float)
    df.loc[0, "risk_label"] = np.nan
    report = validate_dataframe(df)
    assert any(e.check == "missing_values" and e.column == "risk_label" for e in report.errors)


def test_out_of_range_values(clean_df):
    df = clean_df.copy()
    df.loc[0, "heart_rate"] = 400
    df.loc[1, "oxygen_saturation"] = 105
    report = validate_dataframe(df)
    cols = {e.column for e in report.errors if e.check == "range"}
    assert cols == {"heart_rate", "oxygen_saturation"}


def test_custom_ranges(clean_df):
    report = validate_dataframe(clean_df, ranges={"heart_rate": (0, 10)})
    assert any(e.check == "range" and e.column == "heart_rate" for e in report.errors)
    # Only the custom range is applied.
    assert {e.column for e in report.errors} == {"heart_rate"}


def test_inverted_blood_pressure_warns(clean_df):
    df = clean_df.copy()
    df.loc[0, "diastolic_bp"] = df.loc[0, "systolic_bp"] + 5
    report = validate_dataframe(df)
    assert any(w.check == "range" and w.column == "diastolic_bp" for w in report.warnings)


@pytest.mark.parametrize("bad_id", ["PAT-00001", "SYN-1", "syn-00001", "SYN-000001", ""])
def test_invalid_patient_ids(clean_df, bad_id):
    df = clean_df.copy()
    df.loc[df["patient_id"] == "SYN-00001", "patient_id"] = bad_id
    report = validate_dataframe(df)
    assert any(e.check == "patient_id" for e in report.errors)


def test_missing_patient_id(clean_df):
    df = clean_df.copy()
    df.loc[0, "patient_id"] = None
    report = validate_dataframe(df)
    assert any(e.check == "patient_id" and "missing" in e.message for e in report.errors)


def test_custom_patient_id_pattern(clean_df):
    report = validate_dataframe(clean_df, patient_id_pattern=r"^P\d+$")
    assert any(e.check == "patient_id" for e in report.errors)


def test_inconsistent_age_warns(clean_df):
    df = clean_df.copy()
    df.loc[0, "age"] = df.loc[0, "age"] + 1
    report = validate_dataframe(df)
    assert any(w.check == "patient_id" and w.column == "age" for w in report.warnings)


@pytest.mark.parametrize("bad_label", [2, -1])
def test_invalid_labels(clean_df, bad_label):
    df = clean_df.copy()
    df.loc[0, "risk_label"] = bad_label
    report = validate_dataframe(df)
    err = next(e for e in report.errors if e.check == "labels")
    assert err.count == 1


def test_assert_valid_raises_with_report(clean_df):
    df = clean_df.copy()
    df.loc[0, "risk_label"] = 7
    with pytest.raises(DataValidationError) as exc_info:
        assert_valid(df)
    assert "labels" in exc_info.value.report.checks_failed()
    assert assert_valid(clean_df).is_valid


def test_multiple_problems_reported_together(clean_df):
    df = pd.concat([clean_df, clean_df.iloc[[0]]], ignore_index=True)
    df.loc[1, "risk_label"] = 3
    df.loc[2, "temperature"] = 50.0
    report = validate_dataframe(df)
    assert {"duplicates", "labels", "range"} <= report.checks_failed("error")
