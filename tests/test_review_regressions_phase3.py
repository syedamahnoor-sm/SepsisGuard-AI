"""Regression tests for defects confirmed in the Phase 3 independent review."""

from __future__ import annotations

import warnings
from dataclasses import replace

import pandas as pd
import pytest

from sepsis_synth import (
    AlertPolicy,
    StratificationWarning,
    load_artifact,
    patient_outcomes,
    save_artifact,
    split_by_patient,
)
from sepsis_synth.calibration import Calibrator
from sepsis_synth.early_warning import early_warning_report
from sepsis_synth.persistence import ModelArtifact, default_risk_bands


class _Constant:
    """Picklable stand-in pipeline returning a fixed probability."""

    def predict_proba(self, X):
        import numpy as np

        return np.column_stack([np.full(len(X), 0.9), np.full(len(X), 0.1)])


def test_zero_threshold_artifact_saves_and_categorises(tmp_path):
    # Previously: "risk band upper bounds must be strictly increasing".
    assert default_risk_bands(0.0) == [("high", float("inf"))]
    art = ModelArtifact("x", _Constant(), Calibrator("none"), 0.0, ["a"], {})
    assert art.risk_category([0.0, 0.5]).tolist() == ["high", "high"]
    save_artifact(art, tmp_path / "m")
    assert load_artifact(tmp_path / "m").threshold == 0.0


def _cohort(n_event: int, n_total: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": [f"P{i:03d}" for i in range(n_total)],
            "timestamp": pd.Timestamp("2025-01-01"),
            "risk_label": [int(i < n_event) for i in range(n_total)],
        }
    )


@pytest.mark.parametrize("n_event", [1, 2])
@pytest.mark.parametrize("sizes", [(0.34, 0.33, 0.33), (0.6, 0.2, 0.2), (0.2, 0.4, 0.4)])
def test_small_class_goes_to_training_first(n_event, sizes):
    # Previously 2 event patients at 0.34/0.33/0.33 went to validation+test, none to train.
    for seed in range(5):
        with pytest.warns(StratificationWarning):
            s = split_by_patient(_cohort(n_event, 30), *sizes, seed=seed, stratify=True)
        assert patient_outcomes(s.train).sum() >= 1
        total = sum(len(p) for p in (s.train, s.validation, s.test))
        assert total == 30


def test_feasible_allocation_unchanged_for_large_classes():
    with warnings.catch_warnings():
        warnings.simplefilter("error", StratificationWarning)
        s = split_by_patient(_cohort(10, 50), 0.6, 0.2, 0.2, seed=0, stratify=True)
    assert [patient_outcomes(p).sum() for p in (s.train, s.validation, s.test)] == [6, 2, 2]


def test_too_early_alert_cooldown_can_mask_early_window():
    # Onset 20 h, M=12: alerts above threshold at hours 7 and 10. With a 6 h cooldown the
    # hour-7 alert (false, too early) suppresses hour 10 -> event missed (documented).
    probs = [0.1] * 30
    probs[7] = probs[10] = 0.9
    preds = pd.DataFrame(
        {
            "patient_id": "E1",
            "timestamp": [pd.Timestamp("2025-01-01") + pd.Timedelta(hours=h) for h in range(30)],
            "probability": probs,
        }
    )
    patients = pd.DataFrame({"patient_id": ["E1"], "deteriorates": [True], "onset_hour": [20.0]})
    masked = early_warning_report(preds, patients, AlertPolicy(0.5, cooldown_hours=6))
    assert masked["false_alerts"] == 1 and masked["missed_events"] == 1
    unmasked = early_warning_report(preds, patients, AlertPolicy(0.5, cooldown_hours=0))
    assert unmasked["pre_onset_detection_rate"] == 1.0
    assert unmasked["lead_time_hours"]["median"] == 10.0


def test_calibration_folds_differ_from_search_folds():
    import numpy as np

    from sepsis_synth.experiment import CALIBRATION_FOLD_SEED_OFFSET
    from sepsis_synth.tuning import grouped_cv

    y = np.tile([0, 0, 0, 1], 50)
    groups = np.repeat(np.arange(40), 5)
    a = [tuple(v) for _, v in grouped_cv(3, 42).split(y, y, groups)]
    b = [tuple(v) for _, v in grouped_cv(3, 42 + CALIBRATION_FOLD_SEED_OFFSET).split(y, y, groups)]
    assert set(a) != set(b)


def test_experiment_with_full_recall_target_saves_model(tmp_path):
    from sepsis_synth.experiment import QUICK, run_experiment
    from sepsis_synth.tuning import SearchConfig

    cfg = replace(
        QUICK,
        generator=replace(QUICK.generator, n_patients=60, hours=36, min_hours=24),
        algorithms=("decision_tree",),
        search=SearchConfig(cv_folds=2),
        target_recall=1.0,
        calibration_methods=("none",),
        n_jobs=1,
    )
    report = run_experiment(cfg, output_dir=tmp_path, make_plots=False)
    assert load_artifact(report["artifacts"]["model_dir"]).name == "decision_tree"
