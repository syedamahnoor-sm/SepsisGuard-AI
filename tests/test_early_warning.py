from __future__ import annotations

import pandas as pd
import pytest

from sepsis_synth import AlertPolicy, evaluate_early_warning, generate_alerts
from sepsis_synth.early_warning import early_warning_report

T0 = pd.Timestamp("2025-01-01")


def _preds(pid: str, probs: list[float], start: pd.Timestamp = T0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": pid,
            "timestamp": [start + pd.Timedelta(hours=h) for h in range(len(probs))],
            "probability": probs,
        }
    )


def _patients(rows):
    return pd.DataFrame(rows, columns=["patient_id", "deteriorates", "onset_hour"])


class TestAlerts:
    def test_threshold_inclusive(self):
        a = generate_alerts(_preds("P1", [0.49, 0.5, 0.51]), AlertPolicy(0.5))
        assert a["alert"].tolist() == [False, True, True]

    def test_cooldown_suppresses_repeats(self):
        probs = [0.9] * 10
        a = generate_alerts(_preds("P1", probs), AlertPolicy(0.5, cooldown_hours=4))
        assert a.index[a["alert"]].tolist() == [0, 4, 8]

    def test_cooldown_counts_from_issued_alert_not_suppressed_rows(self):
        probs = [0.9, 0.9, 0.1, 0.9, 0.1, 0.1, 0.9]
        a = generate_alerts(_preds("P1", probs), AlertPolicy(0.5, cooldown_hours=3))
        # alert at 0; rows 1 (suppressed) and 3 (exactly 3 h later -> allowed); next at 6.
        assert a.index[a["alert"]].tolist() == [0, 3, 6]

    def test_cooldown_resets_per_patient(self):
        df = pd.concat([_preds("P1", [0.9, 0.9]), _preds("P2", [0.9, 0.9])])
        a = generate_alerts(df, AlertPolicy(0.5, cooldown_hours=24))
        assert a.groupby("patient_id")["alert"].sum().tolist() == [1, 1]

    def test_irregular_time_cooldown_uses_clock(self):
        df = pd.DataFrame(
            {
                "patient_id": "P1",
                "timestamp": pd.to_datetime(
                    ["2025-01-01 00:00", "2025-01-01 00:30", "2025-01-01 02:10"]
                ),
                "probability": [0.9, 0.9, 0.9],
            }
        )
        a = generate_alerts(df, AlertPolicy(0.5, cooldown_hours=2))
        assert a["alert"].tolist() == [True, False, True]

    def test_unsorted_input_and_errors(self):
        df = _preds("P1", [0.9, 0.1, 0.9]).iloc[::-1]
        a = generate_alerts(df, AlertPolicy(0.5, cooldown_hours=2))
        assert a["alert"].tolist() == [True, False, True]
        with pytest.raises(KeyError):
            generate_alerts(df.drop(columns="probability"), AlertPolicy(0.5))
        with pytest.raises(ValueError):
            AlertPolicy(1.5)
        with pytest.raises(ValueError):
            AlertPolicy(0.5, cooldown_hours=-1)


def _evaluate(preds, patients, threshold=0.5, cooldown=0.0, windows=(3, 6, 12)):
    return early_warning_report(preds, patients, AlertPolicy(threshold, cooldown), windows)


class TestPatientMetrics:
    def test_pre_onset_detection_and_lead_time(self):
        # Onset at hour 20; first alert at hour 15 -> 5 h lead.
        probs = [0.1] * 15 + [0.9] + [0.1] * 14
        r = _evaluate(_preds("E1", probs), _patients([("E1", True, 20.0)]))
        assert r["n_event_patients"] == 1
        assert r["pre_onset_detection_rate"] == 1.0
        assert r["detection_within_window"] == {"3h": 0.0, "6h": 1.0, "12h": 1.0}
        assert r["lead_time_hours"]["median"] == 5.0
        assert r["missed_events"] == 0
        assert r["false_alerts"] == 0

    def test_post_onset_only_detection(self):
        probs = [0.1] * 22 + [0.9] + [0.1] * 7
        r = _evaluate(_preds("E1", probs), _patients([("E1", True, 20.0)]))
        assert r["pre_onset_detection_rate"] == 0.0
        assert r["patient_detection_rate"] == 1.0
        assert r["post_onset_only_detection_rate"] == 1.0
        assert r["post_onset_detection_delay_hours"]["median"] == 2.0
        assert r["lead_time_hours"]["n"] == 0

    def test_too_early_alert_is_false_and_event_missed(self):
        # Alert at hour 2, onset at 20 (> 12 h before onset): false alert; no other alert.
        probs = [0.1, 0.1, 0.9] + [0.1] * 27
        r = _evaluate(_preds("E1", probs), _patients([("E1", True, 20.0)]))
        assert r["false_alerts"] == 1
        assert r["missed_events"] == 1 and r["missed_event_rate"] == 1.0
        assert r["patient_detection_rate"] == 0.0
        # Exposure: (20 - 12) - 0 = 8 h for the event patient.
        assert r["false_alert_exposure_patient_days"] == pytest.approx(8 / 24)
        assert r["false_alerts_per_patient_day"] == pytest.approx(3.0)

    def test_non_event_false_alerts_and_exposure(self):
        preds = pd.concat([_preds("N1", [0.9, 0.1, 0.9, 0.1]), _preds("N2", [0.1] * 8)])
        r = _evaluate(preds, _patients([("N1", False, None), ("N2", False, None)]))
        assert r["n_event_patients"] == 0
        assert r["pre_onset_detection_rate"] is None  # undefined without events
        assert r["false_alerts"] == 2
        assert r["false_alert_exposure_patient_days"] == pytest.approx((4 + 8) / 24)
        assert r["non_event_patients_with_false_alert_rate"] == 0.5

    def test_cooldown_reduces_false_alerts(self):
        preds = _preds("N1", [0.9] * 24)
        patients = _patients([("N1", False, None)])
        assert _evaluate(preds, patients, cooldown=0)["false_alerts"] == 24
        assert _evaluate(preds, patients, cooldown=6)["false_alerts"] == 4

    def test_patient_without_alerts(self):
        r = _evaluate(_preds("E1", [0.1] * 30), _patients([("E1", True, 20.0)]))
        assert r["n_alerts"] == 0 and r["missed_events"] == 1
        assert r["false_alerts_per_patient_day"] == 0.0

    def test_short_observation_lookback(self):
        # Onset at hour 4: 6 h and 12 h windows are truncated by admission.
        probs = [0.9, 0.1, 0.1, 0.1, 0.1, 0.1]
        r = _evaluate(_preds("E1", probs), _patients([("E1", True, 4.0)]))
        assert r["event_patients_with_short_lookback"] == {"3h": 0, "6h": 1, "12h": 1}
        assert r["pre_onset_detection_rate"] == 1.0
        assert r["detection_within_window"]["3h"] == 0.0
        assert r["lead_time_hours"]["median"] == 4.0
        assert r["false_alert_exposure_patient_days"] == 0.0
        assert r["false_alerts_per_patient_day"] is None  # no exposure

    def test_onset_after_stay_is_not_an_event(self):
        r = _evaluate(_preds("E1", [0.1, 0.9, 0.1]), _patients([("E1", True, 10.0)]))
        assert r["n_event_patients"] == 0 and r["false_alerts"] == 1

    def test_metadata_errors(self):
        preds = _preds("E1", [0.1])
        with pytest.raises(KeyError, match="lack metadata"):
            _evaluate(preds, _patients([("OTHER", False, None)]))
        with pytest.raises(KeyError):
            _evaluate(preds, pd.DataFrame({"patient_id": ["E1"]}))
        with pytest.raises(KeyError, match="alert"):
            evaluate_early_warning(preds, _patients([("E1", False, None)]))
        with pytest.raises(ValueError):
            _evaluate(preds, _patients([("E1", False, None)]), windows=())

    def test_mixed_cohort_rates(self):
        preds = pd.concat(
            [
                _preds("E1", [0.1] * 15 + [0.9] + [0.1] * 14),  # early detection
                _preds("E2", [0.1] * 25 + [0.9] + [0.1] * 4),  # post-onset only
                _preds("E3", [0.1] * 30),  # missed
                _preds("N1", [0.9] + [0.1] * 23),  # false alert
            ]
        )
        patients = _patients(
            [("E1", True, 20.0), ("E2", True, 20.0), ("E3", True, 20.0), ("N1", False, None)]
        )
        r = _evaluate(preds, patients)
        assert r["pre_onset_detection_rate"] == pytest.approx(1 / 3)
        assert r["patient_detection_rate"] == pytest.approx(2 / 3)
        assert r["missed_events"] == 1
        assert r["false_alerts"] == 1
        assert r["policy"] == {"threshold": 0.5, "cooldown_hours": 0.0}
