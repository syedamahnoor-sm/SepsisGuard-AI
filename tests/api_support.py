"""Shared builders for the Phase 7 API tests (temporary directories only)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

from sepsis_synth.api.bootstrap import train_model, write_iqr_fences
from sepsis_synth.api.config import Settings
from sepsis_synth.experiment import PHASE3_GENERATOR
from sepsis_synth.explain_models import fit_artifact, prepare_data
from sepsis_synth.nlp_models import make_text_pipeline, save_text_model
from sepsis_synth.persistence import save_artifact
from sepsis_synth.text_generator import TextGeneratorConfig, generate_text_dataset


def make_directory_link(target: Path, link: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as error:
        if os.name != "nt" or error.winerror != 1314:
            raise
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)],
            check=True,
            capture_output=True,
        )
        assert link.is_junction()

GEN = replace(PHASE3_GENERATOR, n_patients=60, hours=36, seed=5)
PROVENANCE_MODELS = {"lr-t": "logistic_regression", "xgb-t": "xgboost", "knn-t": "knn"}
LEGACY_MODELS = {"legacy-lr": "logistic_regression", "legacy-rf": "random_forest"}

LIMITS = dict(
    max_history_rows=200,
    max_batch_patients=3,
    max_batch_rows=300,
    max_page_size=50,
    max_cohort_patients=40,
    max_cohort_hours=48,
    max_sessions=3,
    max_session_patients=5,
    max_steps_per_request=10,
    max_text_chars=500,
    max_request_bytes=200_000,
    job_queue_size=2,
    global_explain_rows=60,
    global_explain_rows_agnostic=4,
    agnostic_background_rows=20,
    log_level="WARNING",
    # Starlette's TestClient sends "Host: testserver".
    allowed_hosts=("127.0.0.1", "localhost", "::1", "testserver"),
)

SUPERVISED_REPORT = {
    "schema_version": "3.0",
    "report_type": "sepsis_synth_experiment",
    "created_at": "2026-01-01T00:00:00+00:00",
    "disclaimer": "synthetic",
    "experiment": {"name": "fixture"},
    "models": {
        "xgboost": {
            "display_name": "XGBoost",
            "tuning": {"best_cv_score": 0.41},
            "validation": {
                "auprc_uncalibrated": 0.44,
                "metrics": {"auroc": 0.81, "auprc": 0.44, "precision": 0.3},
                "patient_level": {"patient_detection_rate": 0.9},
            },
            "threshold": {"value": 0.2, "rule": "recall"},
            "calibration": {"selected_method": "sigmoid"},
        }
    },
    "test": {
        "algorithm": "xgboost",
        "threshold": 0.2,
        "metrics": {
            "auroc": 0.8,
            "auprc": 0.4,
            "confusion_matrix": {"tn": 50, "fp": 10, "fn": 4, "tp": 9},
        },
    },
    "warnings": ["model written to /home/someone/outputs/x/model"],
    "artifacts": {"model_dir": "/abs/secret/model", "plots": ["/abs/a.png"]},
}
UNSUPERVISED_REPORT = {
    "schema_version": "4.0",
    "report_type": "sepsis_synth_unsupervised",
    "created_at": "2026-01-02T00:00:00+00:00",
    "clustering": {
        "kmeans": {
            "params": {"k": 2},
            "supports_prediction_on_unseen": True,
            "train": {"silhouette": 0.1},
            "test": {"silhouette": 0.12},
            "profiles": [{"cluster": "C0", "n_patients": 3}],
        },
        "agglomerative": {
            "params": {"k": 2},
            "supports_prediction_on_unseen": False,
            "train": {"silhouette": 0.09},
            "test": None,
            "profiles": [],
        },
    },
    "pca": {"n_components": 2, "explained_variance_ratio": [0.3, 0.2]},
    "anomaly_detection": {"iqr": {"threshold": 3.0}},
}
EXPLAIN_REPORT = {
    "schema_version": "6.0",
    "report_type": "sepsis_synth_explainability",
    "created_at": "2026-01-03T00:00:00+00:00",
    "models": {"xgboost": {"explainer": "tree_interventional", "mean_abs_shap": {"a": 1.0}}},
    "ablation": None,
}
NLP_REPORT = {
    "schema_version": "5.0",
    "report_type": "sepsis_synth_nlp",
    "created_at": "2026-01-04T00:00:00+00:00",
    "models": {"logistic_regression|bow_unigram": {"validation": {"macro_f1": 0.9}}},
    "test": {
        "macro_f1": 0.88,
        "confusion_matrix": {"labels": ["a", "b"], "matrix": [[3, 1], [0, 4]]},
    },
    "exploratory": {"corpus": {"n_documents": 2, "top_unigrams": [["fever", 3]]}},
}


def write_reports(reports_dir: Path) -> None:
    for rid, name, doc in (
        ("sup-fixture", "report.json", SUPERVISED_REPORT),
        ("unsup-fixture", "report.json", UNSUPERVISED_REPORT),
        ("explain-fixture", "explain_report.json", EXPLAIN_REPORT),
        ("nlp-fixture", "nlp_report.json", NLP_REPORT),
        ("old-fixture", "report.json", {**SUPERVISED_REPORT, "schema_version": "2.0"}),
    ):
        d = reports_dir / rid
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps(doc))


def build_base(root: Path) -> dict:
    settings = Settings(data_dir=root).resolved()
    data = prepare_data(GEN, seed=42)
    statuses = {
        mid: train_model(settings, data, mid, algo, GEN, background_rows=60)
        for mid, algo in PROVENANCE_MODELS.items()
    }
    for mid, algo in LEGACY_MODELS.items():
        save_artifact(fit_artifact(algo, data, seed=1, cv_folds=2), settings.models_dir / mid)
    write_iqr_fences(settings, data)
    notes = generate_text_dataset(TextGeneratorConfig(n_notes=300, seed=3))
    pipe = make_text_pipeline("logistic_regression", "tfidf_unigram").fit(
        notes["text"], notes["category"]
    )
    save_text_model(
        pipe,
        settings.text_models_dir / "nlp-t",
        {"configuration": "logistic_regression|tfidf_unigram"},
    )
    write_reports(settings.reports_dir)
    return {"root": root, "data": data, "statuses": statuses}


def copy_env(base: Path, dest: Path) -> Path:
    shutil.copytree(base, dest)
    return dest


def obs_records(df, n: int | None = None) -> list[dict]:
    """Observation rows -> API JSON (model-input columns only)."""
    from sepsis_synth.api.services.cohorts import records

    rows = records(df.sort_values("timestamp"))
    return rows if n is None else rows[:n]
