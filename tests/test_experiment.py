"""End-to-end tests of the Phase 3 experiment protocol on tiny cohorts."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from sepsis_synth import generate_dataset, load_artifact
from sepsis_synth.experiment import (
    EXTENDED,
    PRESETS,
    QUICK,
    ExperimentConfig,
    comparison_table,
    run_experiment,
    run_seed_study,
    run_signal_study,
    with_seed,
)
from sepsis_synth.tuning import SearchConfig

TINY = replace(
    QUICK,
    name="tiny",
    generator=replace(QUICK.generator, n_patients=70, hours=36, min_hours=24),
    algorithms=("logistic_regression", "decision_tree", "knn"),
    search=SearchConfig(budget="quick", cv_folds=2),
    n_jobs=1,
)
VOLATILE = {"created_at", "runtime_seconds", "artifacts"}


def _stable(report):
    r = {k: v for k, v in json.loads(json.dumps(report)).items() if k not in VOLATILE}
    for m in r["models"].values():
        m.pop("timing")
        m["tuning"].pop("search_seconds")
        m["tuning"].pop("refit_seconds")
        for c in m["tuning"]["candidates"]:
            c.pop("mean_fit_seconds")
    return r


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("exp")
    return run_experiment(TINY, output_dir=out), out


def test_report_structure(run):
    report, out = run
    assert report["schema_version"] == "3.0"
    for key in (
        "experiment",
        "dataset",
        "features",
        "splits",
        "leakage_checks",
        "models",
        "selection",
        "test",
        "warnings",
        "limitations",
        "library_versions",
    ):
        assert key in report
    assert "synthetic" in report["disclaimer"]
    assert set(report["models"]) == set(TINY.algorithms)
    for m in report["models"].values():
        assert m["tuning"]["best_params"]
        assert m["calibration"]["selected_method"] in ("none", "sigmoid", "isotonic")
        for k in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "specificity",
            "balanced_accuracy",
            "auroc",
            "auprc",
            "brier",
            "confusion_matrix",
        ):
            assert k in m["validation"]["metrics"]
        assert m["timing"]["tuning_seconds"] > 0
        assert m["validation"]["patient_level"]["n_event_patients"] >= 1
    assert (out / "report.json").exists() and (out / "model_comparison.csv").exists()


def test_no_leakage_and_single_test_evaluation(run):
    report, _ = run
    lc = report["leakage_checks"]
    assert lc["patient_overlap_train_validation"] == 0
    assert lc["patient_overlap_train_test"] == 0
    assert lc["patient_overlap_validation_test"] == 0
    assert lc["label_in_features"] is False and lc["hidden_onset_in_features"] is False
    assert lc["test_evaluations"] == 1
    assert report["test"]["algorithm"] == report["selection"]["selected"]
    for m in report["models"].values():
        assert "test" not in m  # only the selected model touches the test split


def test_threshold_meets_recall_target_on_validation(run):
    report, _ = run
    for m in report["models"].values():
        assert m["validation"]["metrics"]["recall"] >= TINY.target_recall


def test_selection_follows_documented_rule(run):
    report, _ = run
    ranking = report["selection"]["ranking"]
    best = max(r["validation_auprc"] for r in ranking)
    chosen = next(r for r in ranking if r["algorithm"] == report["selection"]["selected"])
    assert chosen["validation_auprc"] >= best - TINY.selection_tolerance
    contenders = [r for r in ranking if r["validation_auprc"] >= best - TINY.selection_tolerance]
    assert chosen["validation_precision_at_target_recall"] == max(
        r["validation_precision_at_target_recall"] for r in contenders
    )


def test_stratified_splits_recorded(run):
    report, _ = run
    s = report["splits"]
    assert s["stratified_by"].startswith("patient outcome")
    rates = [s[k]["patient_event_rate"] for k in ("train", "validation", "test")]
    assert max(rates) - min(rates) < 0.1


def test_artifacts_plots_and_model(run):
    report, out = run
    plots = report["artifacts"]["plots"]
    assert len(plots) == 7
    for p in plots:
        assert p.endswith(".png") and (out / "figures").exists()
        assert pd.io.common.file_exists(p)
    artifact = load_artifact(report["artifacts"]["model_dir"])
    assert artifact.name == report["selection"]["selected"]
    assert artifact.threshold == pytest.approx(report["test"]["threshold"])


def test_comparison_table(run):
    report, _ = run
    table = comparison_table(report)
    assert list(table.index) == list(TINY.algorithms)
    for col in (
        "val_auprc",
        "balanced_accuracy",
        "train_seconds",
        "predict_ms_per_1000_rows",
        "pre_onset_detection",
        "false_alerts_per_patient_day",
    ):
        assert col in table.columns


def test_reproducible(run):
    report, _ = run
    again = run_experiment(TINY, make_plots=False, save_model=False)
    assert _stable(again) == _stable(report)


def test_test_labels_do_not_affect_selection_threshold_or_calibration(run):
    """Change test-split row labels: everything decided before testing is unchanged.

    Stratification legitimately uses each patient's *outcome class* (ever positive), so
    the perturbation keeps that class: every row of a test event patient becomes 1.
    """
    report, _ = run
    ds = generate_dataset(TINY.generator)
    from sepsis_synth import build_features, patient_outcomes, split_by_patient

    feats = build_features(ds.observations, TINY.features)
    test = split_by_patient(feats, *TINY.split, seed=TINY.seed, stratify=True).test
    outcomes = patient_outcomes(test)
    test_events = set(outcomes.index[outcomes == 1])
    obs = ds.observations.copy()
    mask = obs["patient_id"].isin(test_events)
    assert (obs.loc[mask, "risk_label"] == 0).any()  # the perturbation changes labels
    obs.loc[mask, "risk_label"] = 1
    flipped = run_experiment(
        TINY, observations=obs, patients=ds.patients, make_plots=False, save_model=False
    )
    assert flipped["selection"] == report["selection"]
    for name in TINY.algorithms:
        a, b = flipped["models"][name], report["models"][name]
        assert a["threshold"] == b["threshold"]
        assert a["calibration"]["selected_params"] == b["calibration"]["selected_params"]
        assert a["tuning"]["best_params"] == b["tuning"]["best_params"]
    assert flipped["test"]["metrics"] != report["test"]["metrics"]


def test_without_patient_metadata(run):
    ds = generate_dataset(TINY.generator)
    rep = run_experiment(
        replace(TINY, algorithms=("logistic_regression",)),
        observations=ds.observations,
        make_plots=False,
        save_model=False,
    )
    assert rep["test"]["patient_level"] is None
    assert any("patient-level" in w for w in rep["warnings"])


def test_invalid_observations_rejected():
    ds = generate_dataset(TINY.generator)
    bad = ds.observations.copy()
    bad.loc[0, "heart_rate"] = 999
    with pytest.raises(ValueError, match="validation"):
        run_experiment(TINY, observations=bad, make_plots=False, save_model=False)


def test_presets_and_config_validation():
    assert set(PRESETS) == {"quick", "extended"}
    assert EXTENDED.search.budget == "extended" and EXTENDED.search.cv_folds == 5
    assert QUICK.search.budget == "quick"
    assert len(QUICK.algorithms) == 7
    s = with_seed(QUICK, 7)
    assert s.seed == 7 and s.generator.seed == 7
    assert QUICK.to_dict()["generator"]["pre_onset_signal"] == 0.15
    with pytest.raises(ValueError):
        ExperimentConfig(algorithms=("lasso",))
    with pytest.raises(ValueError):
        ExperimentConfig(target_recall=0)


def test_seed_and_signal_studies():
    cfg = replace(TINY, algorithms=("logistic_regression", "decision_tree"))
    study = run_seed_study(cfg, [1, 2])
    assert study["seeds"] == [1, 2]
    assert sum(m["times_selected"] for m in study["per_model"].values()) == 2
    assert study["selected_model_test"]["auprc"]["n"] == 2
    sig = run_signal_study(
        replace(cfg, algorithms=("logistic_regression",)), {"absent": 0.0, "strong": 0.4}, [3]
    )
    assert set(sig["results"]) == {"absent", "strong"}
    assert sig["results"]["strong"]["experiment"]["generator"]["pre_onset_signal"] == 0.4
    with pytest.raises(ValueError):
        run_seed_study(cfg, [])
