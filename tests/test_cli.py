from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest

from sepsis_synth.cli import main
from sepsis_synth.export import read_csv, write_csv

GEN = ["--n-patients", "40", "--hours", "18", "--seed", "4", "--lab-interval", "4"]


@pytest.fixture
def data_csv(tmp_path):
    path = tmp_path / "obs.csv"
    assert main(["generate", "-o", str(path), *GEN]) == 0
    return path


def test_generate_writes_csv(data_csv, capsys):
    df = read_csv(data_csv)
    assert len(df) == 40 * 18
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df["patient_id"].iloc[0] == "SYN-00001"
    assert df["lactate"].notna().mean() == pytest.approx(0.25, abs=0.02)


def test_generate_is_reproducible(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    main(["generate", "-o", str(a), *GEN])
    main(["generate", "-o", str(b), *GEN])
    assert a.read_bytes() == b.read_bytes()


def test_csv_round_trip_preserves_data(tmp_path):
    from sepsis_synth import GeneratorConfig, generate_patient_data

    df = generate_patient_data(GeneratorConfig(n_patients=5, hours=6, seed=1))
    path = write_csv(df, tmp_path / "sub" / "x.csv")
    pd.testing.assert_frame_equal(read_csv(path), df, check_dtype=False)


def test_validate_ok_and_json(data_csv, tmp_path, capsys):
    report = tmp_path / "report.json"
    assert main(["validate", str(data_csv), "--report-json", str(report)]) == 0
    payload = json.loads(report.read_text())
    assert payload["is_valid"] is True
    assert payload["n_errors"] == 0
    assert "passed" in capsys.readouterr().out


def test_validate_detects_errors(data_csv, tmp_path, capsys):
    df = pd.read_csv(data_csv)
    df.loc[0, "risk_label"] = 5
    df.loc[1, "timestamp"] = "not-a-time"
    bad = tmp_path / "bad.csv"
    df.to_csv(bad, index=False)
    report = tmp_path / "r.json"
    assert main(["validate", str(bad), "--report-json", str(report)]) == 1
    checks = {i["check"] for i in json.loads(report.read_text())["issues"]}
    assert {"labels", "timestamps"} <= checks


def test_features_command(data_csv, tmp_path):
    out = tmp_path / "features.csv"
    assert main(["features", str(data_csv), "-o", str(out), "--windows", "2", "4"]) == 0
    feats = read_csv(out)
    assert "heart_rate_mean_2h" in feats.columns and "heart_rate_mean_4h" in feats.columns
    assert "heart_rate_mean_12h" not in feats.columns
    assert len(feats) == 40 * 18


def test_features_refuses_invalid_data(data_csv, tmp_path):
    df = pd.read_csv(data_csv)
    df.loc[0, "heart_rate"] = 900
    bad = tmp_path / "bad.csv"
    df.to_csv(bad, index=False)
    assert main(["features", str(bad), "-o", str(tmp_path / "f.csv")]) == 1
    assert not (tmp_path / "f.csv").exists()


def test_train_command(data_csv, tmp_path, capsys):
    feats = tmp_path / "features.csv"
    main(["features", str(data_csv), "-o", str(feats)])
    results = tmp_path / "results.json"
    code = main(
        [
            "train",
            str(feats),
            "-o",
            str(results),
            "--cv-folds",
            "2",
            "--threshold-method",
            "youden",
            "--models",
            "logistic_regression",
        ]
    )
    assert code == 0
    payload = json.loads(results.read_text())
    assert list(payload["models"]) == ["logistic_regression"]
    assert payload["models"]["logistic_regression"]["threshold"]["method"] == "youden"
    assert "not evidence of clinical effectiveness" in capsys.readouterr().out


def test_demo_end_to_end(tmp_path):
    out = tmp_path / "demo"
    code = main(["demo", "-o", str(out), *GEN, "--min-hours", "10", "--cv-folds", "2"])
    assert code == 0
    for name in ("observations.csv", "validation.json", "features.csv", "results.json"):
        assert (out / name).exists()
    payload = json.loads((out / "results.json").read_text())
    assert payload["metadata"]["generator_config"]["lab_interval_hours"] == 4
    assert payload["metadata"]["feature_config"]["windows"] == [3, 6, 12]
    assert payload["leakage_checks"]["patient_overlap_train_test"] == 0


def test_errors_return_code_2(tmp_path, capsys):
    assert main(["validate", str(tmp_path / "missing.csv")]) == 2
    assert main(["generate", "-o", str(tmp_path / "x.csv"), "--n-patients", "0"]) == 2
    assert "error" in capsys.readouterr().err


def test_argparse_errors_and_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    from sepsis_synth import __version__

    assert __version__ in capsys.readouterr().out


def test_python_dash_m_entry_point(tmp_path):
    out = tmp_path / "m.csv"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "sepsis_synth",
            "generate",
            "-o",
            str(out),
            "--n-patients",
            "3",
            "--hours",
            "4",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert len(pd.read_csv(out)) == 12
