"""Phase 6 command-line interface: explanations for saved models and full experiments.

Commands (registered in :mod:`sepsis_synth.cli` by :func:`add_explain_parsers`):

``explain``              full explanation experiment (all models, report, CSVs, figures)
``explain-global``       global importance of a saved model on an observation CSV
``explain-prediction``   explanation of one patient's prediction at one time
``explain-trajectory``   risk and contributions over a patient's stay
``explain-text``         n-gram contributions of a saved text classifier for a note
``feature-ablation``     timing-shortcut ablation (same split, validation selection)

Every JSON output carries ``schema_version`` 6.0 (see
:func:`sepsis_synth.explain_local.response_json_schema`). The background for SHAP is
built only from ``--background``, which must contain **training** patients: the command
refuses to explain a patient that also appears in the background. scikit-learn tree
models (decision tree, random forest, HGB) need no background.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from sepsis_synth.config import LABEL, PATIENT_ID
from sepsis_synth.evaluation import to_jsonable
from sepsis_synth.export import read_csv, write_csv, write_json
from sepsis_synth.persistence import ModelArtifact, feature_config_from_dict, load_artifact
from sepsis_synth.validation import validate_dataframe


def _observations(path: str) -> pd.DataFrame:
    df = read_csv(path)
    report = validate_dataframe(df)
    if not report.is_valid:
        raise ValueError(f"{path} failed validation:\n{report.summary()}")
    return df


def _background(args, art: ModelArtifact, exclude: set[str] | None = None):
    """Training-background feature rows, or None when the explainer needs none."""
    from sepsis_synth.explain_shap import EXPLAINERS, algorithm_of, sample_background
    from sepsis_synth.features import build_features

    method = EXPLAINERS[algorithm_of(art.pipeline)]
    if args.background is None:
        if method == "tree_path_dependent":
            return None
        stored = _stored_background(args.model, art, exclude)
        if stored is not None:
            return stored
        raise ValueError(
            f"{art.name} is explained with the {method} explainer, which needs "
            "--background (an observation CSV of training patients); this artifact has no "
            "verified stored background"
        )
    obs = _observations(args.background)
    overlap = sorted(set(obs[PATIENT_ID]) & (exclude or set()))
    if overlap:
        raise ValueError(
            f"background contains explained patient(s) {overlap[:5]}; the background must "
            "come from training patients only"
        )
    feats = build_features(obs, feature_config_from_dict(art.feature_config))
    return sample_background(feats, args.background_size, args.seed, columns=None)


def _stored_background(model_dir, art: ModelArtifact, exclude: set[str] | None):
    """The artifact's provenance-verified training background (Phase 7), else None."""
    from sepsis_synth.provenance import load_background, verify_provenance

    if verify_provenance(model_dir).status != "verified":
        return None
    bg = load_background(model_dir, art.feature_columns)
    overlap = sorted(set(bg[PATIENT_ID]) & (exclude or set()))
    if overlap:
        raise ValueError(
            f"explained patient(s) {overlap[:5]} are in the model's training background; "
            "explain held-out patients"
        )
    return bg


def _explainer(args, art, exclude):
    from sepsis_synth.explain_local import PredictionExplainer

    return PredictionExplainer(
        art, _background(args, art, exclude), top_k=args.top_k, seed=args.seed
    )


def cmd_explain(args: argparse.Namespace) -> int:
    from sepsis_synth.explain_experiment import PRESETS, run_explain

    cfg = PRESETS[args.preset]
    changes = {"seed": args.seed}
    if args.n_patients:
        changes["generator"] = replace(cfg.generator, n_patients=args.n_patients)
    if args.algorithms:
        changes["algorithms"] = tuple(args.algorithms)
        if cfg.primary not in args.algorithms:
            changes["primary"] = args.algorithms[0]
    if args.primary:
        changes["primary"] = args.primary
    if args.skip:
        for part in args.skip:
            if part == "ablation":
                changes["ablation_seeds"] = ()
            else:
                changes[f"include_{part}"] = False
    cfg = replace(cfg, **changes)
    report = run_explain(cfg, args.output_dir, make_plots=not args.no_plots, verbose=True)
    print(
        f"wrote {Path(args.output_dir) / 'explain_report.json'} ({report['runtime_seconds']:.1f} s)"
    )
    for name, m in report["models"].items():
        top = ", ".join(list(m["mean_abs_shap"])[:3])
        print(
            f"  {name:24s} {m['explainer']:20s} additivity {m['additivity_max_error']:.1e}  "
            f"top: {top}"
        )
    return 0


def cmd_explain_global(args: argparse.Namespace) -> int:
    from sepsis_synth.explain_global import (
        feature_permutation_importance,
        global_explanation,
        group_permutation_importance,
    )
    from sepsis_synth.explain_models import stratified_rows
    from sepsis_synth.features import build_features

    art = load_artifact(args.model)
    obs = _observations(args.input)
    feats = build_features(obs, feature_config_from_dict(art.feature_config))
    bg = _background(args, art, set(feats[PATIENT_ID]))
    rows = (
        stratified_rows(feats, args.max_rows, args.seed)
        if LABEL in feats
        else feats.sample(min(args.max_rows, len(feats)), random_state=args.seed)
    )
    X = art.validate_features(rows)
    e, result = global_explanation(art, X, bg, seed=args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    imp = e.mean_abs().rename("mean_abs_shap").rename_axis("feature").reset_index()
    write_csv(imp, out / "shap_global_importance.csv")
    if LABEL in feats and feats[LABEL].nunique() == 2 and args.permutation_repeats > 0:
        x_all = art.validate_features(feats)
        y = feats[LABEL].to_numpy()
        pi = feature_permutation_importance(
            art.pipeline, x_all, y, n_repeats=args.permutation_repeats, seed=args.seed
        )
        gpi = group_permutation_importance(
            art.pipeline, x_all, y, n_repeats=args.permutation_repeats, seed=args.seed
        )
        write_csv(pi.rename_axis("feature").reset_index(), out / "permutation_importance.csv")
        result["permutation"] = {
            "baseline_auprc": pi.attrs["baseline_auprc"],
            "n_rows": pi.attrs["n_rows"],
            "top": pi.iloc[:20].reset_index().to_dict(orient="records"),
            "groups": gpi.reset_index().to_dict(orient="records"),
            "note": "use held-out (not training) patients for this CSV",
        }
    if not args.no_plots:
        from sepsis_synth.explain_plots import plot_beeswarm, plot_importance_bars

        plot_importance_bars(
            e.mean_abs(),
            out / "shap_summary_bar.png",
            f"Mean |SHAP| ({art.name})",
            f"Mean |contribution| ({e.output_space.replace('_', '-')})",
        )
        plot_beeswarm(
            e.values,
            e.raw_input,
            out / "shap_beeswarm.png",
            f"SHAP beeswarm ({art.name})",
            e.output_space,
        )
        if "permutation" in result:
            plot_importance_bars(
                pi["mean"],
                out / "permutation_importance.png",
                f"Permutation importance ({art.name})",
                "AUPRC drop (±1 SD)",
                err=pi["std"],
            )
    write_json(to_jsonable(result), out / "global_explanation.json")
    print(
        f"{art.name}: {e.method} on {len(X)} rows, additivity {e.additivity_max_error:.1e}; "
        f"top features: {', '.join(list(result['mean_abs_shap'])[:5])}"
    )
    print(f"wrote {out / 'global_explanation.json'}")
    return 0


def cmd_explain_prediction(args: argparse.Namespace) -> int:
    from sepsis_synth.explain_local import validate_response

    art = load_artifact(args.model)
    obs = _observations(args.input)
    resp = _explainer(args, art, {args.patient_id}).explain_observations(
        obs, args.patient_id, args.timestamp
    )
    validate_response(resp)
    write_json(to_jsonable(resp), args.output)
    if args.plot:
        from sepsis_synth.explain_plots import plot_waterfall

        plot_waterfall(resp, Path(args.plot))
    print(resp["summary"])
    for c in resp["top_contributions"][:5]:
        print(
            f"  {c['contribution']:+.3f}  {c['feature']} = "
            f"{'missing' if c['is_missing'] else round(c['value'], 3)}"
        )
    print(f"wrote {args.output}")
    return 0


def cmd_explain_trajectory(args: argparse.Namespace) -> int:
    from sepsis_synth.explain_local import validate_response

    art = load_artifact(args.model)
    obs = _observations(args.input)
    patients = read_csv(args.patients) if args.patients else None
    tr = _explainer(args, art, {args.patient_id}).trajectory(
        obs,
        args.patient_id,
        until=args.until,
        cooldown_hours=args.cooldown_hours,
        patients=patients,
    )
    validate_response(tr)
    write_json(to_jsonable(tr), args.output)
    if args.plot_dir:
        from sepsis_synth.explain_plots import plot_contribution_heatmap, plot_trajectory

        d = Path(args.plot_dir)
        plot_trajectory(
            tr, d / f"trajectory_{args.patient_id}.png", f"Risk trajectory ({args.patient_id})"
        )
        plot_contribution_heatmap(
            tr,
            d / f"trajectory_heatmap_{args.patient_id}.png",
            f"Feature contributions over time ({args.patient_id})",
        )
    pts = tr["points"]
    print(
        f"{args.patient_id}: {len(pts)} time points, peak risk "
        f"{max(p['probability'] for p in pts):.2f}, {len(tr['alert_events'])} alert(s)"
    )
    print(f"wrote {args.output}")
    return 0


def cmd_explain_text(args: argparse.Namespace) -> int:
    from sepsis_synth.explain_text import explain_note, global_text_importance
    from sepsis_synth.nlp_models import load_text_model

    pipe, meta = load_text_model(args.model_dir)
    if args.text is None:
        result = {"model": meta.get("configuration"), **global_text_importance(pipe, args.top_k)}
    else:
        result = explain_note(pipe, args.text, top_k=args.top_k)
        result["model"] = meta.get("configuration")
        print(
            f"{result['predicted_category']} (vs {result['runner_up_category']}, margin "
            f"{result['margin']:.3f}; note category, not a diagnosis)"
        )
        for t in result["influential_terms"]:
            print(f"  {t['contribution_to_margin']:+.3f}  {t['term']}")
        if result["extracted_concepts"]:
            print(
                "concepts (rule-based annotations, not classifier features): "
                + ", ".join(f"{c['concept']}:{c['status']}" for c in result["extracted_concepts"])
            )
    if args.output:
        write_json(to_jsonable(result), args.output)
        print(f"wrote {args.output}")
    return 0


def cmd_feature_ablation(args: argparse.Namespace) -> int:
    from sepsis_synth.experiment import PHASE3_GENERATOR
    from sepsis_synth.explain_ablation import ABLATION_ALGORITHMS, run_ablation

    gen = (
        replace(PHASE3_GENERATOR, n_patients=args.n_patients)
        if args.n_patients
        else PHASE3_GENERATOR
    )
    r = run_ablation(tuple(args.seeds), gen, tuple(args.algorithms or ABLATION_ALGORITHMS))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(to_jsonable({"schema_version": "6.0", **r}), out / "ablation_report.json")
    write_csv(pd.DataFrame(r["rows"]), out / "ablation.csv")
    if not args.no_plots:
        from sepsis_synth.explain_plots import plot_ablation

        plot_ablation(r["summary"], r["rows"], out / "feature_ablation.png")
    for fs, s in r["summary"].items():
        sd = f"{s['test_auprc_sd']:.3f}" if s["test_auprc_sd"] is not None else "n/a"
        print(
            f"  {fs:26s} {s['n_features']:4d} features  test AUPRC {s['test_auprc_mean']:.3f} "
            f"(SD {sd}, change vs all {s['delta_vs_all_mean']:+.3f})"
        )
    print(f"wrote {out / 'ablation_report.json'}")
    return 0


def add_explain_parsers(sub) -> None:
    from sepsis_synth.explain_ablation import ABLATION_ALGORITHMS
    from sepsis_synth.explain_experiment import ALL_ALGORITHMS, PRESETS

    def model_args(
        p,
        background_help="observation CSV of training patients for the SHAP "
        "background (not needed for decision tree, random forest, HGB)",
    ):
        p.add_argument("--model", required=True, help="artifact directory (trusted, local)")
        p.add_argument("--input", required=True, help="observation CSV")
        p.add_argument("--background", default=None, help=background_help)
        p.add_argument("--background-size", type=int, default=200)
        p.add_argument("--top-k", type=int, default=8)
        p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("explain", help="full explanation experiment (report, CSVs, figures)")
    p.add_argument("--preset", choices=sorted(PRESETS), default="quick")
    p.add_argument("--output-dir", "-o", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-patients", type=int, default=None)
    p.add_argument("--algorithms", nargs="+", choices=ALL_ALGORITHMS, default=None)
    p.add_argument("--primary", choices=ALL_ALGORITHMS, default=None)
    p.add_argument(
        "--skip", nargs="+", choices=("ablation", "nlp", "multimodal", "robustness"), default=None
    )
    p.add_argument("--no-plots", action="store_true")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("explain-global", help="global importance of a saved model")
    model_args(p)
    p.add_argument("--output-dir", "-o", required=True)
    p.add_argument("--max-rows", type=int, default=300, help="rows explained with SHAP")
    p.add_argument(
        "--permutation-repeats",
        type=int,
        default=5,
        help="0 disables permutation importance (needs a label column)",
    )
    p.add_argument("--no-plots", action="store_true")
    p.set_defaults(func=cmd_explain_global)

    p = sub.add_parser("explain-prediction", help="explain one patient's prediction")
    model_args(p)
    p.add_argument("--patient-id", required=True)
    p.add_argument("--timestamp", default=None, help="default: the last observation")
    p.add_argument("--output", "-o", required=True)
    p.add_argument("--plot", default=None, help="optional waterfall PNG path")
    p.set_defaults(func=cmd_explain_prediction)

    p = sub.add_parser("explain-trajectory", help="risk and contributions over a stay")
    model_args(p)
    p.add_argument("--patient-id", required=True)
    p.add_argument("--until", default=None, help="only use observations up to this time")
    p.add_argument("--cooldown-hours", type=float, default=6.0)
    p.add_argument(
        "--patients",
        default=None,
        help="patient metadata CSV: adds the simulated onset retrospectively",
    )
    p.add_argument("--output", "-o", required=True)
    p.add_argument("--plot-dir", default=None)
    p.set_defaults(func=cmd_explain_trajectory)

    p = sub.add_parser("explain-text", help="n-gram contributions of a saved text model")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--text", default=None, help="omit for global per-class importance")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--output", default=None)
    p.set_defaults(func=cmd_explain_text)

    p = sub.add_parser("feature-ablation", help="timing-shortcut feature ablation")
    p.add_argument("--output-dir", "-o", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 11, 22])
    p.add_argument("--n-patients", type=int, default=None)
    p.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALL_ALGORITHMS,
        default=None,
        help=f"default: {' '.join(ABLATION_ALGORITHMS)}",
    )
    p.add_argument("--no-plots", action="store_true")
    p.set_defaults(func=cmd_feature_ablation)
