"""Command-line interface: ``sepsis-synth <command> ...``.

Commands:
    generate   Generate a synthetic observation CSV.
    validate   Validate an observation CSV (exit code 1 if there are errors).
    features   Build causal temporal features from an observation CSV.
    train      Train and evaluate baseline models on a feature CSV, writing JSON results.
    demo       Run every step end to end into an output directory.

Phase 3:
    experiment      Tune, calibrate and compare seven algorithms; select, test, report.
    seed-study      Repeat the experiment over several seeds.
    signal-study    Compare absent / weak / strong pre-onset signals.
    train-model     Tune, calibrate and save one algorithm from an observation CSV.
    evaluate-model  Evaluate a saved model (row and patient level).
    predict         Batch or single-patient predictions with risk categories.

Phase 4 (unsupervised):
    cluster           Cluster patients (admission window) or observations.
    reduce            PCA: explained variance, loadings and component scores.
    detect-anomalies  Isolation Forest / LOF / IQR anomaly scores and flags.
    unsupervised      Full comparison: K selection, 4 clustering algorithms, PCA,
                      phenotype profiles, stability and anomaly detection.

Phase 5 (NLP on synthetic notes; see sepsis_synth.nlp_cli):
    generate-notes    Standalone labelled notes or time-aligned patient notes.
    preprocess-text   Preprocessing stages for a text, or corpus vocabulary statistics.
    train-nlp         Train and save one text classifier (held-out template families).
    nlp-compare       4 classifiers x 4 representations, selection, test, report, plots.
    classify-text     Classify text with a saved text model.
    extract-concepts  Rule-based concept mentions (affirmed / negated / historical).
    multimodal        Structured vs text vs combined on the same patient split.

Phase 6 (explainability; see sepsis_synth.explain_cli):
    explain             Full explanation experiment: all models, report, CSVs, figures.
    explain-global      Global importance (SHAP, permutation, built-in) of a saved model.
    explain-prediction  Explain one patient's prediction (JSON schema 6.0, waterfall).
    explain-trajectory  Risk, alerts and contributions over a patient's stay.
    explain-text        N-gram contributions of a saved text classifier.
    feature-ablation    Timing-shortcut ablation (same split, validation selection).

All data is synthetic. Results are not evidence of clinical effectiveness.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from sepsis_synth import __version__
from sepsis_synth.algorithms import ALGORITHMS
from sepsis_synth.api.cli import add_api_parsers
from sepsis_synth.config import PATIENT_ID, SIGNAL_STRENGTHS, GeneratorConfig
from sepsis_synth.early_warning import AlertPolicy, early_warning_report
from sepsis_synth.evaluation import calibration_summary, classification_metrics
from sepsis_synth.experiment import (
    PRESETS,
    ExperimentConfig,
    comparison_table,
    run_experiment,
    run_seed_study,
    run_signal_study,
    with_seed,
)
from sepsis_synth.explain_cli import add_explain_parsers
from sepsis_synth.export import read_csv, write_csv, write_json
from sepsis_synth.features import FeatureConfig, build_features
from sepsis_synth.generator import generate_dataset, generate_patient_data
from sepsis_synth.models import MODEL_NAMES, run_baselines
from sepsis_synth.nlp_cli import add_nlp_parsers
from sepsis_synth.persistence import ArtifactIntegrityError, load_artifact
from sepsis_synth.preprocessing import split_by_patient
from sepsis_synth.validation import ValidationReport, validate_dataframe


def _add_generator_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("generator")
    g.add_argument("--n-patients", type=int, default=200)
    g.add_argument("--hours", type=int, default=48)
    g.add_argument("--min-hours", type=int, default=None, help="enable variable lengths")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--missing-rate", type=float, default=0.05)
    g.add_argument("--abnormal-rate", type=float, default=0.01)
    g.add_argument("--deterioration-fraction", type=float, default=0.3)
    g.add_argument("--prediction-horizon", type=int, default=6, help="hours before onset")
    g.add_argument("--vital-interval", type=int, default=1, help="hours between vitals")
    g.add_argument("--lab-interval", type=int, default=1, help="hours between scheduled labs")
    g.add_argument("--lab-extra-draw-prob", type=float, default=0.0)
    g3 = p.add_argument_group("phase 3 realism (defaults reproduce Phase 1/2 data)")
    g3.add_argument(
        "--pre-onset-signal",
        type=float,
        default=0.0,
        help="fraction of the deterioration effect present at onset (0-1)",
    )
    g3.add_argument("--pre-onset-hours", type=int, default=12)
    g3.add_argument("--effect-variability", type=float, default=0.0)
    g3.add_argument("--baseline-sd-scale", type=float, default=1.0)
    g3.add_argument("--confounder-fraction", type=float, default=0.0)
    g3.add_argument("--state-dependent-lab-prob", type=float, default=0.0)
    g3.add_argument("--min-onset-hour", type=int, default=None)


def _generator_config(args: argparse.Namespace) -> GeneratorConfig:
    return GeneratorConfig(
        pre_onset_signal=args.pre_onset_signal,
        pre_onset_hours=args.pre_onset_hours,
        effect_variability=args.effect_variability,
        baseline_sd_scale=args.baseline_sd_scale,
        confounder_fraction=args.confounder_fraction,
        state_dependent_lab_prob=args.state_dependent_lab_prob,
        min_onset_hour=args.min_onset_hour,
        n_patients=args.n_patients,
        hours=args.hours,
        min_hours=args.min_hours,
        seed=args.seed,
        missing_rate=args.missing_rate,
        abnormal_rate=args.abnormal_rate,
        deterioration_fraction=args.deterioration_fraction,
        prediction_horizon_hours=args.prediction_horizon,
        vital_interval_hours=args.vital_interval,
        lab_interval_hours=args.lab_interval,
        lab_extra_draw_prob=args.lab_extra_draw_prob,
    )


def _add_feature_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--windows", type=int, nargs="+", default=[3, 6, 12], help="hours")
    p.add_argument("--trend-window", type=int, default=6)


def _feature_config(args: argparse.Namespace) -> FeatureConfig:
    return FeatureConfig(windows=tuple(args.windows), trend_window=args.trend_window)


def _add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--train-seed", type=int, default=None, help="defaults to --seed / 42")
    p.add_argument("--threshold-method", choices=["f1", "youden", "recall"], default="f1")
    p.add_argument("--threshold", type=float, default=None, help="fixed threshold")
    p.add_argument("--target-recall", type=float, default=0.8)


def _report_dict(report: ValidationReport) -> dict:
    return {
        "is_valid": report.is_valid,
        "n_errors": len(report.errors),
        "n_warnings": len(report.warnings),
        "issues": [dataclasses.asdict(i) for i in report.issues],
    }


def _train(features, args, seed: int, metadata: dict) -> dict:
    res = run_baselines(
        features,
        models=args.models,
        seed=seed,
        cv_folds=args.cv_folds,
        threshold_method=args.threshold_method,
        threshold=args.threshold,
        target_recall=args.target_recall,
        metadata=metadata,
    )
    print(res.comparison_table().round(3).to_string())
    print("\nNOTE: synthetic-data performance only; not evidence of clinical effectiveness.")
    return res.to_dict()


def cmd_generate(args: argparse.Namespace) -> int:
    cfg = _generator_config(args)
    ds = generate_dataset(cfg)
    write_csv(ds.observations, args.output)
    print(
        f"Wrote {len(ds.observations):,} rows for {cfg.n_patients} synthetic patients "
        f"to {args.output}"
    )
    if args.patients_output:
        write_csv(ds.patients, args.patients_output)
        print(
            f"Wrote hidden patient metadata (evaluation only, never a model input) to "
            f"{args.patients_output}"
        )
    if getattr(args, "artifacts_output", None):
        write_csv(ds.artifacts, args.artifacts_output)
        print(
            f"Wrote {len(ds.artifacts):,} injected artifact readings (evaluation only) to "
            f"{args.artifacts_output}"
        )
    return 0


# --- Phase 3 commands ------------------------------------------------------------------


def _add_experiment_args(p: argparse.ArgumentParser, *, algorithms: bool = True) -> None:
    p.add_argument(
        "--config",
        choices=sorted(PRESETS),
        default="quick",
        help="quick (laptop-friendly) or extended preset",
    )
    p.add_argument("--seed", type=int, default=None, help="override the preset seed")
    p.add_argument("--n-patients", type=int, default=None, help="override cohort size")
    if algorithms:
        p.add_argument("--models", nargs="+", choices=ALGORITHMS, default=None)
    p.add_argument("--cv-folds", type=int, default=None)
    p.add_argument("--n-iter", type=int, default=None, help="candidates for extended search")
    p.add_argument("--target-recall", type=float, default=None)
    p.add_argument("--cooldown-hours", type=float, default=None)
    p.add_argument("--n-jobs", type=int, default=None)
    p.add_argument("--verbose", action="store_true")


def _experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    cfg = PRESETS[args.config]
    if args.seed is not None:
        cfg = with_seed(cfg, args.seed)
    if args.n_patients is not None:
        cfg = dataclasses.replace(
            cfg, generator=dataclasses.replace(cfg.generator, n_patients=args.n_patients)
        )
    search = cfg.search
    if args.cv_folds is not None:
        search = dataclasses.replace(search, cv_folds=args.cv_folds)
    if args.n_iter is not None:
        search = dataclasses.replace(search, n_iter=args.n_iter)
    changes: dict = {"search": search}
    if getattr(args, "models", None):
        changes["algorithms"] = tuple(args.models)
    if args.target_recall is not None:
        changes["target_recall"] = args.target_recall
    if args.cooldown_hours is not None:
        changes["alert_cooldown_hours"] = args.cooldown_hours
    if args.n_jobs is not None:
        changes["n_jobs"] = args.n_jobs
    return dataclasses.replace(cfg, **changes)


def _print_comparison(report: dict) -> None:
    cols = [
        "val_auprc",
        "val_auroc",
        "precision",
        "recall",
        "balanced_accuracy",
        "brier",
        "pre_onset_detection",
        "train_seconds",
    ]
    print(comparison_table(report)[cols].astype(float).round(3).to_string())
    test = report["test"]
    m = test["metrics"]
    print(f"\nSelected: {report['selection']['selected']} - {report['selection']['rationale']}")
    print(
        f"Test (once): AUPRC {m['auprc']:.3f}  AUROC {m['auroc']:.3f}  recall {m['recall']:.3f}"
        f"  precision {m['precision']:.3f}  Brier {m['brier']:.3f}"
    )
    if test["patient_level"]:
        pl = test["patient_level"]
        print(
            f"Patient level: pre-onset detection {pl['pre_onset_detection_rate']}, "
            f"false alerts/patient-day {pl['false_alerts_per_patient_day']}"
        )
    print("NOTE: synthetic-data performance only; not evidence of clinical effectiveness.")


def cmd_experiment(args: argparse.Namespace) -> int:
    cfg = _experiment_config(args)
    report = run_experiment(
        cfg, output_dir=args.output_dir, make_plots=not args.no_plots, verbose=args.verbose
    )
    _print_comparison(report)
    print(f"Report: {Path(args.output_dir) / 'report.json'}")
    return 0


def cmd_seed_study(args: argparse.Namespace) -> int:
    cfg = _experiment_config(args)
    study = run_seed_study(cfg, args.seeds, verbose=args.verbose)
    write_json(study, args.output)
    for name, s in study["per_model"].items():
        v = s["validation_auprc"]
        print(
            f"{name:24s} val AUPRC {v['mean']:.3f} +/- {v['sd']:.3f}  "
            f"selected {s['times_selected']}x"
        )
    print(f"Wrote {args.output}")
    return 0


def cmd_signal_study(args: argparse.Namespace) -> int:
    cfg = _experiment_config(args)
    strengths = {name: SIGNAL_STRENGTHS[name] for name in args.strengths}
    study = run_signal_study(cfg, strengths, args.seeds, verbose=args.verbose)
    write_json(study, args.output)
    for label, res in study["results"].items():
        t = res["selected_model_test"]
        print(
            f"{label:7s} test AUPRC {t['auprc']['mean']:.3f}  pre-onset detection "
            f"{t['pre_onset_detection_rate']['mean']}"
        )
    print(f"Wrote {args.output}")
    return 0


def cmd_train_model(args: argparse.Namespace) -> int:
    obs = read_csv(args.input)
    patients = read_csv(args.patients) if args.patients else None
    args.models = [args.algorithm]
    cfg = _experiment_config(args)
    report = run_experiment(
        cfg,
        output_dir=args.output_dir,
        observations=obs,
        patients=patients,
        make_plots=not args.no_plots,
        verbose=args.verbose,
    )
    _print_comparison(report)
    print(f"Model saved to {report['artifacts']['model_dir']}")
    return 0


def cmd_evaluate_model(args: argparse.Namespace) -> int:
    artifact = load_artifact(args.model)
    obs = read_csv(args.input)
    preds = artifact.predict_observations(obs)
    threshold = args.threshold if args.threshold is not None else artifact.threshold
    merged = preds.merge(
        obs[["patient_id", "timestamp", "risk_label"]], on=["patient_id", "timestamp"], how="left"
    )
    result: dict = {
        "disclaimer": "Synthetic-data evaluation only; not evidence of clinical effectiveness.",
        "model": artifact.name,
        "threshold": threshold,
        "row_level": None,
        "patient_level": None,
    }
    if merged["risk_label"].notna().all():
        result["row_level"] = classification_metrics(
            merged["risk_label"].astype(int), merged["probability"], threshold
        )
        result["calibration"] = calibration_summary(
            merged["risk_label"].astype(int), merged["probability"]
        )
    if args.patients:
        result["patient_level"] = early_warning_report(
            preds, read_csv(args.patients), AlertPolicy(threshold, args.cooldown_hours)
        )
    write_json(result, args.output)
    if result["row_level"]:
        m = result["row_level"]
        print(
            f"AUPRC {m['auprc']}  AUROC {m['auroc']}  recall {m['recall']}  "
            f"precision {m['precision']}"
        )
    print(f"Wrote {args.output}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    artifact = load_artifact(args.model)
    obs = read_csv(args.input)
    preds = artifact.predict_observations(obs, patient_ids=args.patient_id)
    write_csv(preds, args.output)
    counts = preds["risk_category"].value_counts().to_dict()
    print(f"Wrote {len(preds):,} predictions to {args.output}; risk categories: {counts}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    report = validate_dataframe(read_csv(args.input))
    print(report.summary())
    if args.report_json:
        write_json(_report_dict(report), args.report_json)
    return 0 if report.is_valid else 1


def cmd_features(args: argparse.Namespace) -> int:
    df = read_csv(args.input)
    report = validate_dataframe(df)
    if not report.is_valid:
        print(report.summary(), file=sys.stderr)
        return 1
    feats = build_features(df, _feature_config(args))
    write_csv(feats, args.output)
    n_feat = feats.shape[1] - 3
    print(f"Wrote {len(feats):,} rows x {n_feat} features to {args.output}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    feats = read_csv(args.input)
    seed = args.train_seed if args.train_seed is not None else 42
    results = _train(feats, args, seed, {"features_file": Path(args.input).name})
    write_json(results, args.output)
    print(f"Wrote results to {args.output}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out = Path(args.output_dir)
    gen_cfg = _generator_config(args)
    feat_cfg = _feature_config(args)
    df = generate_patient_data(gen_cfg)
    write_csv(df, out / "observations.csv")
    report = validate_dataframe(df)
    write_json(_report_dict(report), out / "validation.json")
    print(report.summary().splitlines()[0])
    if not report.is_valid:
        print(report.summary(), file=sys.stderr)
        return 1
    feats = build_features(df, feat_cfg)
    write_csv(feats, out / "features.csv")
    print(f"Features: {len(feats):,} rows x {feats.shape[1] - 3} features")
    seed = args.train_seed if args.train_seed is not None else gen_cfg.seed
    metadata = {
        "generator_config": dataclasses.asdict(gen_cfg),
        "feature_config": feat_cfg.to_dict(),
    }
    results = _train(feats, args, seed, metadata)
    write_json(results, out / "results.json")
    print(f"Wrote observations.csv, validation.json, features.csv, results.json to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sepsis-synth",
        description="Educational synthetic sepsis data toolkit (not clinically validated).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="generate a synthetic observation CSV")
    p.add_argument("--output", "-o", required=True)
    p.add_argument(
        "--patients-output",
        default=None,
        help="also write hidden per-patient metadata (for evaluation only)",
    )
    p.add_argument(
        "--artifacts-output",
        default=None,
        help="also write injected artifact readings (anomaly ground truth, evaluation only)",
    )
    _add_generator_args(p)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("validate", help="validate an observation CSV")
    p.add_argument("input")
    p.add_argument("--report-json", default=None)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("features", help="build temporal features from an observation CSV")
    p.add_argument("input")
    p.add_argument("--output", "-o", required=True)
    _add_feature_args(p)
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("train", help="train and evaluate baselines on a feature CSV")
    p.add_argument("input")
    p.add_argument("--output", "-o", required=True, help="results JSON path")
    _add_train_args(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("demo", help="generate -> validate -> features -> train")
    p.add_argument("--output-dir", "-o", default="outputs")
    _add_generator_args(p)
    _add_feature_args(p)
    _add_train_args(p)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("experiment", help="tune, calibrate and compare the seven algorithms")
    p.add_argument("--output-dir", "-o", default="outputs/experiment")
    p.add_argument("--no-plots", action="store_true")
    _add_experiment_args(p)
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("seed-study", help="repeat the experiment over several seeds")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--output", "-o", required=True)
    _add_experiment_args(p)
    p.set_defaults(func=cmd_seed_study)

    p = sub.add_parser("signal-study", help="compare absent/weak/strong pre-onset signals")
    p.add_argument(
        "--strengths", nargs="+", choices=list(SIGNAL_STRENGTHS), default=list(SIGNAL_STRENGTHS)
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--output", "-o", required=True)
    _add_experiment_args(p)
    p.set_defaults(func=cmd_signal_study)

    p = sub.add_parser("train-model", help="tune, calibrate and save one algorithm from CSV")
    p.add_argument("--input", required=True, help="observation CSV")
    p.add_argument("--patients", default=None, help="patient metadata CSV (optional)")
    p.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    p.add_argument("--output-dir", "-o", required=True)
    p.add_argument("--no-plots", action="store_true")
    _add_experiment_args(p, algorithms=False)
    p.set_defaults(func=cmd_train_model)

    p = sub.add_parser("evaluate-model", help="evaluate a saved model on an observation CSV")
    p.add_argument("--model", required=True, help="artifact directory (trusted, local)")
    p.add_argument("--input", required=True)
    p.add_argument("--patients", default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--cooldown-hours", type=float, default=6.0)
    p.add_argument("--output", "-o", required=True)
    p.set_defaults(func=cmd_evaluate_model)

    p = sub.add_parser("predict", help="predict with a saved model (batch or single patient)")
    p.add_argument("--model", required=True, help="artifact directory (trusted, local)")
    p.add_argument("--input", required=True)
    p.add_argument("--patient-id", nargs="+", default=None)
    p.add_argument("--output", "-o", required=True)
    p.set_defaults(func=cmd_predict)

    _add_unsupervised_parsers(sub)
    add_nlp_parsers(sub)
    add_explain_parsers(sub)
    add_api_parsers(sub)
    return parser


# --- Phase 4 commands ------------------------------------------------------------------


def _load_observations(args: argparse.Namespace):
    """Observations (validated, invalid rows removed) and optional artifacts/patients."""
    from sepsis_synth.anomaly import split_invalid_rows

    df = read_csv(args.input)
    valid, invalid = split_invalid_rows(df)
    if len(invalid):
        print(f"Excluded {len(invalid):,} invalid (out-of-range) rows before analysis")
    report = validate_dataframe(valid)
    if not report.is_valid:
        print(report.summary(), file=sys.stderr)
        raise ValueError("input failed validation")
    artifacts = read_csv(args.artifacts) if getattr(args, "artifacts", None) else None
    patients = read_csv(args.patients) if getattr(args, "patients", None) else None
    return valid, artifacts, patients, len(invalid)


def _data_config(args: argparse.Namespace, level: str):
    from sepsis_synth.unsupervised_data import UnsupervisedDataConfig

    default_window = 12 if level == "patient" else 6
    return UnsupervisedDataConfig(
        level=level,
        window_hours=args.window_hours or default_window,
        include=tuple(args.include or ()),
        exclude=tuple(args.exclude or ()),
        max_rows=args.max_rows,
        seed=args.seed,
    )


def _matrix(args: argparse.Namespace, level: str):
    from sepsis_synth.unsupervised_data import observation_matrix, patient_matrix

    obs, artifacts, patients, n_invalid = _load_observations(args)
    cfg = _data_config(args, level)
    data = (
        patient_matrix(obs, cfg, patients)
        if level == "patient"
        else observation_matrix(obs, cfg, artifacts)
    )
    return data, n_invalid


def cmd_cluster(args: argparse.Namespace) -> int:
    from sepsis_synth.clustering import (
        cluster_metrics,
        fit_clustering,
        retrospective_agreement,
        select_k,
    )
    from sepsis_synth.dimensionality import fit_pca
    from sepsis_synth.unsupervised_data import OUTCOME, UnsupervisedPreprocessor

    data, n_invalid = _matrix(args, args.level)
    Z = UnsupervisedPreprocessor().fit_transform(data.X)
    space = Z
    if args.pca_components:
        space = fit_pca(Z, data.feature_names, args.pca_components, args.seed).transform(Z)
    k = args.k
    selection = None
    if k is None and any(a in ("kmeans", "agglomerative", "gmm") for a in args.algorithms):
        selection = select_k(space, range(2, args.max_k + 1), args.seed)
        k = selection["silhouette_k"]
        print(f"Selected K={k} by silhouette (elbow K={selection['elbow_k']})")
    params = {
        "kmeans": {"n_clusters": k},
        "agglomerative": {"n_clusters": k, "linkage": args.linkage},
        "gmm": {"n_components": k, "covariance_type": args.covariance_type},
        "dbscan": {
            "eps": args.eps if args.eps is not None else "auto",
            "min_samples": args.min_samples,
        },
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    assignments = data.meta.copy()
    results = {}
    for name in args.algorithms:
        res = fit_clustering(name, space, params[name], args.seed)
        assignments[name] = res.labels
        entry = {
            "params": res.params,
            "supports_prediction_on_unseen": res.supports_predict,
            "fit_seconds": res.fit_seconds,
            "metrics": cluster_metrics(space, res.labels, args.seed),
            "notes": res.notes,
        }
        ref = OUTCOME if args.level == "patient" else "risk_label"
        if ref in data.meta:
            entry["retrospective_vs_simulated_outcome"] = retrospective_agreement(
                res.labels, data.meta[ref]
            )
        results[name] = entry
        m = entry["metrics"]
        print(
            f"{name}: {m['n_clusters']} clusters, noise {m['noise_fraction']:.1%}, "
            f"silhouette {m['silhouette']}"
        )
    write_csv(assignments, out / "clusters.csv")
    write_json(
        {
            "schema_version": "4.0",
            "report_type": "sepsis_synth_clustering",
            "disclaimer": "Synthetic data; clusters are statistical groupings, not diagnoses.",
            "level": args.level,
            "data_config": data.config.to_dict(),
            "n_rows": len(data.X),
            "n_features": len(data.feature_names),
            "n_invalid_rows_excluded": n_invalid,
            "pca_components": args.pca_components,
            "k_selection": selection,
            "fit_on": "all input rows (descriptive clustering of this cohort)",
            "results": results,
        },
        out / "clustering.json",
    )
    print(f"Wrote clusters.csv and clustering.json to {out}")
    return 0


def cmd_reduce(args: argparse.Namespace) -> int:
    from sepsis_synth.dimensionality import fit_pca
    from sepsis_synth.unsupervised_data import UnsupervisedPreprocessor
    from sepsis_synth.unsupervised_plots import plot_explained_variance

    data, n_invalid = _matrix(args, args.level)
    Z = UnsupervisedPreprocessor().fit_transform(data.X)
    pca = fit_pca(Z, data.feature_names, args.n_components, args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(pca.transform(Z), columns=[f"PC{i + 1}" for i in range(pca.n_components)])
    write_csv(pd.concat([data.meta.reset_index(drop=True), scores], axis=1), out / "components.csv")
    write_csv(pca.loadings().reset_index(names="feature"), out / "loadings.csv")
    write_json(
        {
            "schema_version": "4.0",
            "report_type": "sepsis_synth_pca",
            "level": args.level,
            "n_invalid_rows_excluded": n_invalid,
            "data_config": data.config.to_dict(),
            **pca.summary(),
        },
        out / "pca.json",
    )
    if not args.no_plots:
        plot_explained_variance(pca.explained_variance_ratio, out / "explained_variance.png")
    print(
        f"PCA: {pca.n_components} components explain {pca.cumulative_variance[-1]:.1%} "
        f"of variance; wrote components.csv, loadings.csv, pca.json to {out}"
    )
    return 0


def cmd_detect_anomalies(args: argparse.Namespace) -> int:
    from sepsis_synth.anomaly import AnomalyConfig, evaluate_anomalies, fit_detector
    from sepsis_synth.unsupervised_data import observation_matrix

    obs, artifacts, _, n_invalid = _load_observations(args)
    data = observation_matrix(obs, _data_config(args, "observation"), artifacts)
    split = (
        split_by_patient(
            data.meta, 1 - args.score_fraction, 0.0, args.score_fraction, seed=args.seed
        )
        if args.score_fraction > 0
        else None
    )
    fit_ids = set(split.train[PATIENT_ID]) if split is not None else set(data.meta[PATIENT_ID])
    fit_rows = data.meta[PATIENT_ID].isin(fit_ids).to_numpy()
    cfg = AnomalyConfig(
        contamination=args.contamination, threshold=args.threshold, iqr_k=args.iqr_k
    )
    out_rows = data.meta.copy()
    out_rows["split"] = np.where(fit_rows, "fit", "held_out")
    summary = {}
    for method in args.methods:
        det = fit_detector(method, data.X[fit_rows], cfg, args.seed)
        s = det.score(data.X)
        out_rows[f"{method}_score"] = s
        out_rows[f"{method}_flag"] = s > det.threshold
        held = ~fit_rows if (~fit_rows).any() else fit_rows
        summary[method] = {
            "threshold": det.threshold,
            "evaluated_on": "held-out patients" if (~fit_rows).any() else "fit rows (no hold-out)",
            "evaluation": evaluate_anomalies(
                s[held], s[held] > det.threshold, data.meta[held].reset_index(drop=True)
            ),
        }
        ev = summary[method]["evaluation"]
        art = ev["vs_artifacts"]
        accuracy = (
            f"vs injected artifacts precision {art['precision']} recall {art['recall']}"
            if art is not None
            else "no artifact ground truth supplied (--artifacts); accuracy not evaluated"
        )
        print(f"{method}: flagged {ev['flagged_fraction']:.2%}; {accuracy}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out_rows, out / "anomaly_scores.csv")
    write_json(
        {
            "schema_version": "4.0",
            "report_type": "sepsis_synth_anomalies",
            "disclaimer": "Anomalies are unusual synthetic readings, not sepsis predictions.",
            "config": cfg.to_dict(),
            "n_invalid_rows_excluded": n_invalid,
            "n_fit_rows": int(fit_rows.sum()),
            "results": summary,
        },
        out / "anomalies.json",
    )
    print(f"Wrote anomaly_scores.csv and anomalies.json to {out}")
    return 0


def cmd_unsupervised(args: argparse.Namespace) -> int:
    from sepsis_synth.unsupervised_experiment import (
        PRESETS as UPRESETS,
    )
    from sepsis_synth.unsupervised_experiment import (
        report_to_text,
        run_unsupervised,
    )
    from sepsis_synth.unsupervised_experiment import (
        with_seed as u_with_seed,
    )

    cfg = UPRESETS[args.config]
    if args.seed is not None:
        cfg = u_with_seed(cfg, args.seed)
    if args.n_patients is not None:
        cfg = dataclasses.replace(
            cfg, generator=dataclasses.replace(cfg.generator, n_patients=args.n_patients)
        )
    if args.algorithms:
        cfg = dataclasses.replace(cfg, algorithms=tuple(args.algorithms))
    report = run_unsupervised(
        cfg, args.output_dir, make_plots=not args.no_plots, verbose=args.verbose
    )
    print(report_to_text(report))
    print(f"Report: {Path(args.output_dir) / 'report.json'} ({report['runtime_seconds']:.1f} s)")
    return 0


def _add_matrix_args(p: argparse.ArgumentParser, *, artifacts: bool = False) -> None:
    p.add_argument("--input", required=True, help="observation CSV")
    p.add_argument("--output-dir", "-o", required=True)
    p.add_argument(
        "--window-hours",
        type=int,
        default=None,
        help="patient: admission window (default 12); observation: rolling window (6)",
    )
    p.add_argument("--include", nargs="+", default=None, help="glob patterns of features to keep")
    p.add_argument("--exclude", nargs="+", default=None, help="glob patterns of features to drop")
    p.add_argument("--max-rows", type=int, default=None, help="reproducible sample size")
    p.add_argument("--seed", type=int, default=42)
    if artifacts:
        p.add_argument(
            "--artifacts",
            default=None,
            help="injected-artifact CSV from `generate --artifacts-output` (evaluation)",
        )


def _add_unsupervised_parsers(sub) -> None:
    from sepsis_synth.anomaly import ANOMALY_METHODS
    from sepsis_synth.clustering import CLUSTERING_ALGORITHMS

    p = sub.add_parser("cluster", help="cluster patients or observations (descriptive)")
    _add_matrix_args(p)
    p.add_argument("--patients", default=None, help="patient metadata CSV (retrospective only)")
    p.add_argument("--level", choices=("patient", "observation"), default="patient")
    p.add_argument(
        "--algorithms",
        nargs="+",
        choices=CLUSTERING_ALGORITHMS,
        default=list(CLUSTERING_ALGORITHMS),
    )
    p.add_argument("--k", type=int, default=None, help="clusters (default: silhouette choice)")
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--pca-components", type=int, default=10, help="0 = cluster raw features")
    p.add_argument("--linkage", choices=("ward", "complete", "average", "single"), default="ward")
    p.add_argument(
        "--covariance-type", choices=("full", "tied", "diag", "spherical"), default="diag"
    )
    p.add_argument("--eps", type=float, default=None, help="DBSCAN radius (default: auto)")
    p.add_argument("--min-samples", type=int, default=5)
    p.set_defaults(func=cmd_cluster)

    p = sub.add_parser("reduce", help="PCA explained variance, loadings and scores")
    _add_matrix_args(p)
    p.add_argument("--level", choices=("patient", "observation"), default="patient")
    p.add_argument("--n-components", type=int, default=10)
    p.add_argument("--no-plots", action="store_true")
    p.set_defaults(func=cmd_reduce)

    p = sub.add_parser("detect-anomalies", help="observation-level anomaly scores and flags")
    _add_matrix_args(p, artifacts=True)
    p.add_argument("--methods", nargs="+", choices=ANOMALY_METHODS, default=list(ANOMALY_METHODS))
    p.add_argument("--contamination", type=float, default=0.02)
    p.add_argument("--threshold", type=float, default=None, help="fixed IF/LOF score threshold")
    p.add_argument("--iqr-k", type=float, default=3.0)
    p.add_argument(
        "--score-fraction",
        type=float,
        default=0.3,
        help="fraction of patients held out (fit on the rest); 0 = fit on all",
    )
    p.set_defaults(func=cmd_detect_anomalies)

    p = sub.add_parser("unsupervised", help="compare clustering, PCA and anomaly detection")
    p.add_argument("--config", choices=("quick", "extended"), default="quick")
    p.add_argument("--output-dir", "-o", default="outputs/unsupervised")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--n-patients", type=int, default=None)
    p.add_argument("--algorithms", nargs="+", choices=CLUSTERING_ALGORITHMS, default=None)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_unsupervised)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (
        ValueError,
        KeyError,
        TypeError,
        FileNotFoundError,
        ArtifactIntegrityError,
        NotImplementedError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
