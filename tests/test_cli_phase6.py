"""Phase 6 CLI commands (saved artifacts, CSV inputs, schema 6.0 outputs, errors)."""

from __future__ import annotations

import json

import pytest

from sepsis_synth.cli import build_parser, main
from sepsis_synth.config import PATIENT_ID
from sepsis_synth.explain_local import validate_response
from sepsis_synth.export import write_csv
from sepsis_synth.persistence import save_artifact


@pytest.fixture(scope="module")
def files(tmp_path_factory, xai_data, xai_artifacts):
    d = tmp_path_factory.mktemp("phase6_cli")
    obs = xai_data.observations
    train_ids = set(xai_data.splits.train[PATIENT_ID])
    test_ids = set(xai_data.splits.test[PATIENT_ID])
    write_csv(obs[obs[PATIENT_ID].isin(train_ids)], d / "train_obs.csv")
    write_csv(obs[obs[PATIENT_ID].isin(test_ids)], d / "test_obs.csv")
    write_csv(xai_data.patients, d / "patients.csv")
    for name in ("logistic_regression", "random_forest"):
        save_artifact(xai_artifacts(name), d / name)
    meta = xai_data.patients.set_index(PATIENT_ID)
    pid = next(p for p in sorted(test_ids) if bool(meta.loc[p, "deteriorates"]))
    return {"dir": d, "pid": pid, "train_pid": sorted(train_ids)[0]}


def _run(*argv) -> int:
    return main([str(a) for a in argv])


def test_all_previous_commands_still_registered():
    sub = next(a for a in build_parser()._actions if a.dest == "command")
    names = set(sub.choices)
    for old in (
        "generate",
        "validate",
        "features",
        "train",
        "demo",
        "experiment",
        "train-model",
        "evaluate-model",
        "predict",
        "cluster",
        "reduce",
        "detect-anomalies",
        "unsupervised",
        "generate-notes",
        "train-nlp",
        "nlp-compare",
        "classify-text",
        "extract-concepts",
        "multimodal",
    ):
        assert old in names
    for new in (
        "explain",
        "explain-global",
        "explain-prediction",
        "explain-trajectory",
        "explain-text",
        "feature-ablation",
    ):
        assert new in names


def test_explain_prediction_cli(files, capsys):
    d = files["dir"]
    out, png = d / "pred.json", d / "pred.png"
    rc = _run(
        "explain-prediction",
        "--model",
        d / "logistic_regression",
        "--input",
        d / "test_obs.csv",
        "--background",
        d / "train_obs.csv",
        "--background-size",
        50,
        "--patient-id",
        files["pid"],
        "--output",
        out,
        "--plot",
        png,
    )
    assert rc == 0
    r = json.loads(out.read_text())
    validate_response(r)
    assert r["patient_id"] == files["pid"] and r["model"]["background_size"] == 50
    assert png.exists() and png.stat().st_size > 10_000
    assert "Calibrated risk" in capsys.readouterr().out


def test_explain_trajectory_cli_with_tree_model_needs_no_background(files):
    d = files["dir"]
    out = d / "traj.json"
    rc = _run(
        "explain-trajectory",
        "--model",
        d / "random_forest",
        "--input",
        d / "test_obs.csv",
        "--patient-id",
        files["pid"],
        "--patients",
        d / "patients.csv",
        "--output",
        out,
        "--plot-dir",
        d / "plots",
    )
    assert rc == 0
    tr = json.loads(out.read_text())
    validate_response(tr)
    assert tr["retrospective"]["available"] and tr["model"]["background_size"] == 0
    assert (d / "plots" / f"trajectory_{files['pid']}.png").exists()


def test_explain_global_cli(files):
    d = files["dir"]
    out = d / "global"
    rc = _run(
        "explain-global",
        "--model",
        d / "logistic_regression",
        "--input",
        d / "test_obs.csv",
        "--background",
        d / "train_obs.csv",
        "--max-rows",
        80,
        "--permutation-repeats",
        2,
        "--output-dir",
        out,
    )
    assert rc == 0
    g = json.loads((out / "global_explanation.json").read_text())
    assert g["schema_version"] == "6.0" and g["type"] == "global_explanation"
    assert g["additivity_max_error"] < 1e-6 and g["builtin"]["available"]
    assert "permutation" in g and (out / "permutation_importance.csv").exists()
    assert (out / "shap_beeswarm.png").exists()


def test_background_must_be_training_only(files, capsys):
    d = files["dir"]
    rc = _run(
        "explain-prediction",
        "--model",
        d / "logistic_regression",
        "--input",
        d / "test_obs.csv",
        "--background",
        d / "test_obs.csv",
        "--patient-id",
        files["pid"],
        "--output",
        d / "x.json",
    )
    assert rc == 2 and "training patients only" in capsys.readouterr().err


def test_missing_background_for_linear_model(files, capsys):
    d = files["dir"]
    rc = _run(
        "explain-prediction",
        "--model",
        d / "logistic_regression",
        "--input",
        d / "test_obs.csv",
        "--patient-id",
        files["pid"],
        "--output",
        d / "x.json",
    )
    assert rc == 2 and "--background" in capsys.readouterr().err


def test_invalid_inputs(files, capsys):
    d = files["dir"]
    bad = d / "bad.csv"
    bad.write_text("patient_id,timestamp,heart_rate\nA,not-a-time,80\n")
    assert (
        _run(
            "explain-prediction",
            "--model",
            d / "random_forest",
            "--input",
            bad,
            "--patient-id",
            "A",
            "--output",
            d / "x.json",
        )
        == 2
    )
    assert (
        _run(
            "explain-prediction",
            "--model",
            d / "random_forest",
            "--input",
            d / "test_obs.csv",
            "--patient-id",
            "NOPE",
            "--output",
            d / "x.json",
        )
        == 2
    )
    assert (
        _run(
            "explain-prediction",
            "--model",
            d / "missing_dir",
            "--input",
            d / "test_obs.csv",
            "--patient-id",
            files["pid"],
            "--output",
            d / "x.json",
        )
        == 2
    )
    capsys.readouterr()


def test_explain_text_cli(files, tmp_path, capsys):
    from sepsis_synth.nlp_models import make_text_pipeline, save_text_model
    from sepsis_synth.text_generator import TextGeneratorConfig, generate_text_dataset

    notes = generate_text_dataset(TextGeneratorConfig(n_notes=300, seed=2))
    pipe = make_text_pipeline("logistic_regression", "tfidf_bigram", 2).fit(
        notes["text"], notes["category"]
    )
    save_text_model(pipe, tmp_path / "tm", {"configuration": "logistic_regression|tfidf_bigram"})
    out = tmp_path / "note.json"
    assert (
        _run(
            "explain-text",
            "--model-dir",
            tmp_path / "tm",
            "--text",
            "Febrile, no cough. Hx of UTI.",
            "--output",
            out,
        )
        == 0
    )
    r = json.loads(out.read_text())
    assert r["type"] == "text_explanation" and r["additivity_error"] < 1e-8
    assert "not a diagnosis" in capsys.readouterr().out
    assert (
        _run("explain-text", "--model-dir", tmp_path / "tm", "--output", tmp_path / "g.json") == 0
    )
    assert "per_class" in json.loads((tmp_path / "g.json").read_text())


def test_feature_ablation_cli(tmp_path):
    out = tmp_path / "abl"
    assert (
        _run(
            "feature-ablation",
            "--output-dir",
            out,
            "--seeds",
            3,
            "--n-patients",
            60,
            "--algorithms",
            "logistic_regression",
            "--no-plots",
        )
        == 0
    )
    r = json.loads((out / "ablation_report.json").read_text())
    assert r["schema_version"] == "6.0" and len(r["rows"]) == 4


def test_explain_full_run_cli(tmp_path):
    out = tmp_path / "full"
    rc = _run(
        "explain",
        "--output-dir",
        out,
        "--n-patients",
        60,
        "--algorithms",
        "logistic_regression",
        "random_forest",
        "--primary",
        "logistic_regression",
        "--skip",
        "ablation",
        "nlp",
        "multimodal",
        "robustness",
        "--no-plots",
    )
    assert rc == 0
    rep = json.loads((out / "explain_report.json").read_text())
    assert rep["schema_version"] == "6.0"
    assert set(rep["models"]) == {"logistic_regression", "random_forest"}
    assert rep["leakage_checks"]["background_patients_in_test"] == 0
    assert rep["leakage_checks"]["trajectory_prefix_check"]["prefix_identical"] is True
    for f in (out / "examples").glob("prediction_*.json"):
        validate_response(json.loads(f.read_text()))
    assert (out / "explanation_schema.json").exists()
