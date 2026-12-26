from unittest.mock import patch

import numpy as np
from scripts.train_physionet import held_out

from sepsisguard.data.physionet import FEATURE_COLUMNS, PatientRecord
from sepsisguard.features.physionet import make_physionet_preprocessor


def record(patient_id, scores, labels):
    features = tuple(
        (score, *([0.0] * (len(FEATURE_COLUMNS) - 2)), float(hour))
        for hour, score in enumerate(scores, start=1)
    )
    return PatientRecord(patient_id, "training_setA", features, tuple(labels))


class ProbabilityFixture:
    def predict_proba(self, matrix):
        risk = matrix[:, 0]
        return np.column_stack((1 - risk, risk))


def test_early_warning_uses_observed_transition_and_counts_negative_alerts():
    patients = [
        record("p1", [0.1, 0.9, 0.8], [0, 1, 1]),
        record("p2", [0.8, 0.7], [1, 1]),
        record("p3", [0.9, 0.1], [0, 0]),
        record("p4", [0.9, 0.9], [0, 0]),
    ]
    assignment = {"p1": "test", "p2": "test", "p3": "test", "p4": "validation"}
    with patch("scripts.train_physionet.iter_patients", return_value=iter(patients)):
        metrics, early = held_out(None, assignment, ProbabilityFixture(), 0.5)

    assert metrics["n"] == 7
    assert early["observed_label_transitions"] == 1
    assert early["left_censored_label_transitions"] == 1
    assert early["median_first_alarm_lead_hours_when_alarm_exists"] == 6
    assert early["first_alarm_at_least_six_hours_before_onset_proxy"] == 1
    assert early["negative_patients"] == 1
    assert early["negative_patients_with_any_alarm"] == 1


def test_physionet_preprocessor_keeps_width_and_training_medians():
    pipeline = make_physionet_preprocessor(scale=True)
    pipeline.fit([[1.0, np.nan], [3.0, np.nan]])
    transformed = pipeline.transform([[np.nan, np.nan], [20.0, np.nan]])
    assert transformed.tolist() == [[0.0, 0.0], [18.0, 0.0]]
    assert pipeline.named_steps["impute"].statistics_.tolist() == [2.0, 0.0]
