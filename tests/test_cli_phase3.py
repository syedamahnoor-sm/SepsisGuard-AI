from __future__ import annotations

import json

import pandas as pd
import pytest

from sepsis_synth.cli import main
from sepsis_synth.export import read_csv

SMALL = ["--n-patients", "60", "--cv-folds", "2", "--n-jobs", "1"]
GEN = [
    "--n-patients",
    "60",
    "--hours",
    "36",
    "--min-hours",
    "24",
    "--seed",
    "5",
    "--lab-interval",
    "6",
    "--pre-onset-signal",
    "0.3",
    "--min-onset-hour",
    "12",
    "--confounder-fraction",
    "0.2",
    "--state-dependent-lab-prob",
    "0.2",
]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli3")
    assert (
        main(
            [
                "generate",
                "-o",
                str(d / "obs.csv"),
                "--patients-output",
                str(d / "patients.csv"),
                *GEN,
            ]
        )
        == 0
    )
    return d


@pytest.fixture(scope="module")
def model_dir(data):
    out = data / "trained"
    code = main(
        [
            "train-model",
            "--input",
            str(data / "obs.csv"),
            "--patients",
            str(data / "patients.csv"),
            "--algorithm",
            "logistic_regression",
            "-o",
            str(out),
            "--no-plots",
            *SMALL,
        ]
    )
    assert code == 0
    return out / "model"


def test_generate_with_patient_metadata(data):
    patients = read_csv(data / "patients.csv")
    assert {"patient_id", "deteriorates", "onset_hour", "confounder_type"} <= set(patients)
    assert (patients.loc[patients["deteriorates"], "onset_hour"] >= 12).all()


def test_experiment_command(tmp_path, capsys):
    out = tmp_path / "exp"
    code = main(
        [
            "experiment",
            "-o",
            str(out),
            "--models",
            "logistic_regression",
            "decision_tree",
            "--no-plots",
            *SMALL,
        ]
    )
    assert code == 0
    report = json.loads((out / "report.json").read_text())
    assert set(report["models"]) == {"logistic_regression", "decision_tree"}
    assert report["experiment"]["search"]["cv_folds"] == 2
    assert "not evidence of clinical effectiveness" in capsys.readouterr().out
    assert (out / "model" / "metadata.json").exists()


def test_train_model_from_csv(model_dir):
    meta = json.loads((model_dir / "metadata.json").read_text())
    assert meta["model_name"] == "logistic_regression"


def test_predict_batch_and_single_patient(data, model_dir, tmp_path):
    batch = tmp_path / "preds.csv"
    assert (
        main(
            [
                "predict",
                "--model",
                str(model_dir),
                "--input",
                str(data / "obs.csv"),
                "-o",
                str(batch),
            ]
        )
        == 0
    )
    preds = pd.read_csv(batch)
    assert {"probability", "risk_category", "alert"} <= set(preds)
    single = tmp_path / "one.csv"
    assert (
        main(
            [
                "predict",
                "--model",
                str(model_dir),
                "--input",
                str(data / "obs.csv"),
                "--patient-id",
                "SYN-00002",
                "-o",
                str(single),
            ]
        )
        == 0
    )
    one = pd.read_csv(single)
    assert set(one["patient_id"]) == {"SYN-00002"}
    pd.testing.assert_series_equal(
        one["probability"],
        preds.loc[preds["patient_id"] == "SYN-00002", "probability"].reset_index(drop=True),
        check_exact=False,
    )


def test_evaluate_model(data, model_dir, tmp_path):
    out = tmp_path / "eval.json"
    assert (
        main(
            [
                "evaluate-model",
                "--model",
                str(model_dir),
                "--input",
                str(data / "obs.csv"),
                "--patients",
                str(data / "patients.csv"),
                "--cooldown-hours",
                "4",
                "-o",
                str(out),
            ]
        )
        == 0
    )
    res = json.loads(out.read_text())
    assert res["row_level"]["auroc"] is not None
    assert res["patient_level"]["policy"]["cooldown_hours"] == 4
    assert "synthetic" in res["disclaimer"].lower()


def test_tampered_model_exit_code(data, model_dir, tmp_path, capsys):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(model_dir, copy)
    with (copy / "model.joblib").open("ab") as fh:
        fh.write(b"x")
    code = main(
        [
            "predict",
            "--model",
            str(copy),
            "--input",
            str(data / "obs.csv"),
            "-o",
            str(tmp_path / "p.csv"),
        ]
    )
    assert code == 2
    assert "SHA-256" in capsys.readouterr().err


def test_seed_and_signal_study_commands(tmp_path):
    seed_out = tmp_path / "seeds.json"
    assert (
        main(
            [
                "seed-study",
                "--seeds",
                "1",
                "2",
                "-o",
                str(seed_out),
                "--models",
                "logistic_regression",
                *SMALL,
            ]
        )
        == 0
    )
    assert json.loads(seed_out.read_text())["seeds"] == [1, 2]
    sig_out = tmp_path / "signal.json"
    assert (
        main(
            [
                "signal-study",
                "--strengths",
                "absent",
                "strong",
                "--seeds",
                "3",
                "-o",
                str(sig_out),
                "--models",
                "logistic_regression",
                *SMALL,
            ]
        )
        == 0
    )
    assert set(json.loads(sig_out.read_text())["results"]) == {"absent", "strong"}


def test_invalid_choices():
    with pytest.raises(SystemExit):
        main(["experiment", "--models", "lasso"])
    with pytest.raises(SystemExit):
        main(["experiment", "--config", "huge"])
