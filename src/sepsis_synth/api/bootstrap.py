"""Demo bootstrap: everything the backend needs, generated locally once.

``sepsis-synth api-bootstrap --data-dir outputs/app`` writes (all synthetic, all under
``data_dir``, excluded from version control via ``outputs/``):

* ``models/{lr,rf,xgb,knn}-demo/``: four models trained on the training split of one
  synthetic training cohort, each with ``split.json`` + ``background.csv`` provenance;
* ``unsupervised/iqr_fences.json``: IQR anomaly fences fitted on the training patients;
* ``reports/nlp-demo/``: Phase 5 NLP report (schema 5.0) and its hash-checked text model;
* ``reports/{supervised,unsupervised,multimodal,explain}-demo/`` (``--reports fast``):
  small Phase 3, 4, 5 and 6 reports (schema 3.0, 4.0, 5.0, 6.0);
* ``app.db``: SQLite with two registered cohorts (the training cohort, flagged as model
  training data, and an unseen monitoring cohort);
* ``bootstrap.json``: what was generated, with timings.

The server never trains anything at start-up; it only discovers these files.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from sepsis_synth.api.config import Settings
from sepsis_synth.api.registry import ModelRegistry
from sepsis_synth.api.services.anomaly import FENCES_FILE
from sepsis_synth.api.services.cohorts import CohortService
from sepsis_synth.api.storage import Storage, now_iso
from sepsis_synth.config import MEASURED_COLUMNS, PATIENT_ID
from sepsis_synth.evaluation import to_jsonable
from sepsis_synth.experiment import PHASE3_GENERATOR

DEMO_MODELS = {
    "lr-demo": "logistic_regression",
    "rf-demo": "random_forest",
    "xgb-demo": "xgboost",
    "knn-demo": "knn",
}
TRAINING_GENERATOR = replace(PHASE3_GENERATOR, n_patients=160, hours=48, seed=42)
MONITORING_GENERATOR = replace(PHASE3_GENERATOR, n_patients=40, hours=48, seed=2026)
SPLIT_PARAMS = {
    "train_size": 0.7,
    "validation_size": 0.15,
    "test_size": 0.15,
    "seed": 42,
    "stratify": True,
}
BOOTSTRAP_DIRS = ("models", "text_models", "reports", "unsupervised", "cache")
BOOTSTRAP_FILES = ("app.db", "app.db-wal", "app.db-shm", "bootstrap.json")


def _clear(data_dir: Path) -> list[str]:
    """Remove only what a previous bootstrap created (fixed names inside data_dir)."""
    removed = []
    for name in BOOTSTRAP_DIRS:
        p = data_dir / name
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
            removed.append(name + "/")
    for name in BOOTSTRAP_FILES:
        p = data_dir / name
        if p.is_file():
            p.unlink()
            removed.append(name)
    return removed


def train_model(
    settings: Settings,
    data,
    model_id: str,
    algorithm: str,
    generator,
    *,
    seed: int = 42,
    background_rows: int = 200,
) -> str:
    """Fit ``algorithm`` on ``data``'s training split and save it with provenance.
    Returns the deep provenance status (``verified`` expected)."""
    from sepsis_synth.evaluation import classification_metrics
    from sepsis_synth.explain_models import fit_artifact
    from sepsis_synth.provenance import (
        save_artifact_with_provenance,
        training_background,
        verify_provenance,
    )

    art = fit_artifact(algorithm, data, seed=seed)
    x_va, y_va = data.xy("validation", art.feature_columns)
    art.metadata["validation_metrics"] = classification_metrics(
        y_va, art.calibrator.transform(art.pipeline.predict_proba(x_va)[:, 1]), art.threshold
    )
    art.metadata["experiment"] = "api-bootstrap demo"
    bg = training_background(data.splits, data.columns, n=background_rows, seed=seed)
    save_artifact_with_provenance(
        art,
        settings.models_dir / model_id,
        splits=data.splits,
        background=bg,
        generator=generator,
        split_params={**SPLIT_PARAMS, "seed": seed},
        training_seed=seed,
    )
    return verify_provenance(settings.models_dir / model_id, deep=True).status


def write_iqr_fences(settings: Settings, data) -> dict[str, Any]:
    """Fit Phase 4 IQR fences on training patients' valid observations; store as JSON."""
    from sepsis_synth.anomaly import AnomalyConfig, fit_detector, split_invalid_rows
    from sepsis_synth.provenance import fingerprint_ids

    train_ids = sorted(data.splits.patient_ids()["train"])
    train_obs = data.observations[data.observations[PATIENT_ID].isin(train_ids)]
    valid, invalid = split_invalid_rows(train_obs)
    det = fit_detector("iqr", valid, AnomalyConfig())
    doc = {
        "method": "iqr",
        "iqr_k": det.threshold,
        "fences": {
            s: {k: float(det.fences.loc[s, k]) for k in ("q1", "q3", "iqr")}
            for s in MEASURED_COLUMNS
        },
        "fit_on": {
            "cohort": "demo training cohort",
            "split": "train",
            "n_patients": len(train_ids),
            "n_rows": len(valid),
            "n_invalid_rows_excluded": len(invalid),
            "train_fingerprint": fingerprint_ids(train_ids),
        },
        "created_at": now_iso(),
    }
    path = settings.data_dir / "unsupervised" / FENCES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))
    return doc


def bootstrap(
    data_dir: str | Path,
    *,
    reports: str = "fast",
    force: bool = False,
    verbose: bool = True,
    without_xgboost: bool = False,
) -> dict[str, Any]:
    from sepsis_synth.explain_models import prepare_data

    log = print if verbose else (lambda *_: None)
    if reports not in ("fast", "none"):
        raise ValueError("reports must be 'fast' or 'none'")
    if without_xgboost and reports != "none":
        raise ValueError("--without-xgboost requires --reports none")
    if not without_xgboost:
        from importlib.util import find_spec

        if find_spec("xgboost") is None:
            raise RuntimeError("Install xgboost-cpu, or request --without-xgboost --reports none")
    settings = Settings(data_dir=Path(data_dir)).resolved()
    root = settings.data_dir
    if settings.models_dir.exists() and any(settings.models_dir.iterdir()) and not force:
        raise ValueError(f"{root} is already bootstrapped; pass --force to regenerate it")
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    root.mkdir(parents=True, exist_ok=True)
    removed = _clear(root) if force else []

    def timed(name: str, fn):
        t = time.perf_counter()
        out = fn()
        timings[name] = round(time.perf_counter() - t, 2)
        log(f"  {name}: {timings[name]:.1f} s")
        return out

    log(f"bootstrapping {root}")
    data = timed("training_cohort", lambda: prepare_data(TRAINING_GENERATOR, seed=42))
    models: dict[str, Any] = {}
    for model_id, algo in DEMO_MODELS.items():
        if without_xgboost and algo == "xgboost":
            log("  xgb-demo: skipped by --without-xgboost")
            continue
        status = timed(
            f"model_{model_id}",
            lambda m=model_id, a=algo: train_model(settings, data, m, a, TRAINING_GENERATOR),
        )
        models[model_id] = {"algorithm": algo, "provenance": status}
    write_iqr_fences(settings, data)

    # SQLite: storage plus two cohorts (training cohort flagged; unseen monitoring cohort).
    storage = Storage(settings.db_path)
    storage.init()
    registry = ModelRegistry(settings.models_dir)
    registry.refresh()
    cohorts = CohortService(settings, storage, registry)
    training = cohorts.create_from_config(TRAINING_GENERATOR, "demo training cohort")
    monitoring = timed(
        "monitoring_cohort",
        lambda: cohorts.create_from_config(
            MONITORING_GENERATOR, "demo monitoring cohort (unseen patients)"
        ),
    )
    storage.set_preferences(
        {
            "default_cohort_id": monitoring["cohort_id"],
            "selected_model_id": "rf-demo" if without_xgboost else "xgb-demo",
        }
    )

    # NLP report + text model (Phase 5 quick preset).
    from sepsis_synth.nlp_experiment import QUICK as NLP_QUICK
    from sepsis_synth.nlp_experiment import run_nlp_experiment

    timed(
        "nlp_report_and_text_model",
        lambda: run_nlp_experiment(
            NLP_QUICK, settings.reports_dir / "nlp-demo", make_plots=False, save_model=True
        ),
    )

    generated_reports = ["nlp-demo"]
    if reports == "fast":
        generated_reports += _fast_reports(settings.reports_dir, timed)

    manifest = to_jsonable(
        {
            "created_at": now_iso(),
            "skipped_models": ["xgb-demo"] if without_xgboost else [],
            "data_dir_contents": {
                "models": models,
                "text_models": ["nlp-demo (reports/nlp-demo/text_model)"],
                "reports": generated_reports,
                "anomaly_fences": f"unsupervised/{FENCES_FILE}",
                "database": "app.db",
                "cohorts": {
                    "training": training["cohort_id"],
                    "monitoring": monitoring["cohort_id"],
                },
            },
            "training_cohort": {"generator": TRAINING_GENERATOR.__dict__, "split": SPLIT_PARAMS},
            "removed_before_regeneration": removed,
            "timings_seconds": timings,
            "total_seconds": round(time.perf_counter() - t0, 2),
            "note": "Synthetic demo data only. Regenerate with --force.",
        }
    )
    (root / "bootstrap.json").write_text(json.dumps(manifest, indent=2, default=str))
    log(f"done in {manifest['total_seconds']:.1f} s")
    return manifest


def _fast_reports(reports_dir: Path, timed) -> list[str]:
    from sepsis_synth.algorithms import ALGORITHMS
    from sepsis_synth.experiment import ExperimentConfig, run_experiment
    from sepsis_synth.explain_experiment import ExplainConfig, run_explain
    from sepsis_synth.multimodal import MultimodalConfig, run_multimodal
    from sepsis_synth.tuning import SearchConfig
    from sepsis_synth.unsupervised_experiment import QUICK as UNSUP_QUICK
    from sepsis_synth.unsupervised_experiment import run_unsupervised

    timed(
        "supervised_report",
        lambda: run_experiment(
            ExperimentConfig(
                name="api-demo",
                generator=TRAINING_GENERATOR,
                # All seven implemented algorithms, so the comparison page shows each
                # one (quick search budget keeps the bootstrap to a few minutes).
                algorithms=ALGORITHMS,
                search=SearchConfig(budget="quick", cv_folds=3),
            ),
            output_dir=reports_dir / "supervised-demo",
            make_plots=False,
            save_model=False,
        ),
    )
    timed(
        "unsupervised_report",
        lambda: run_unsupervised(UNSUP_QUICK, reports_dir / "unsupervised-demo", make_plots=False),
    )
    timed(
        "multimodal_report",
        lambda: run_multimodal(
            MultimodalConfig(), reports_dir / "multimodal-demo", make_plots=False
        ),
    )
    timed(
        "explain_report",
        lambda: run_explain(
            ExplainConfig(
                name="api-demo",
                generator=replace(TRAINING_GENERATOR, n_patients=120),
                algorithms=("logistic_regression", "xgboost"),
                primary="xgboost",
                background_size=100,
                n_explain=60,
                n_explain_agnostic=5,
                permutation_repeats=2,
                permutation_rows=300,
                permutation_algorithms=("logistic_regression", "xgboost"),
                ablation_seeds=(42,),
                stability_seeds=(1, 2),
                include_nlp=False,
                include_multimodal=False,
                include_robustness=False,
            ),
            reports_dir / "explain-demo",
            make_plots=False,
        ),
    )
    return ["supervised-demo", "unsupervised-demo", "multimodal-demo", "explain-demo"]
