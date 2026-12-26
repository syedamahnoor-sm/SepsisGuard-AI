"""End-to-end Phase 6 explanation experiment (report schema 6.0).

Steps (one synthetic cohort, one patient split, all seeded):

1. Fit every configured algorithm on the training split, with Platt calibration on
   grouped out-of-fold training scores and a validation-chosen threshold.
2. Global explanations per model: mean |SHAP| on a stratified sample of **test** rows
   (explained, never refitted), permutation importance on the **validation** split
   (single features and feature groups, repeated), and built-in importance.
3. Additivity and calibration checks per model.
4. Local explanations for the primary model: individual predictions and four example
   patient trajectories (stable, detected deterioration, false-positive alert, missed
   deterioration), chosen from test patients by retrospective outcome.
5. Feature groups, feature ablation, NLP explanations, multimodal block contributions,
   robustness checks.

Explanations describe the synthetic models only. They are not clinical evidence and do
not identify causes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis_synth.config import LABEL, PATIENT_ID, TIMESTAMP, GeneratorConfig
from sepsis_synth.early_warning import AlertPolicy, generate_alerts
from sepsis_synth.evaluation import to_jsonable
from sepsis_synth.experiment import PHASE3_GENERATOR
from sepsis_synth.explain_ablation import run_ablation
from sepsis_synth.explain_global import (
    GROUPS,
    aggregate_groups,
    feature_permutation_importance,
    group_permutation_importance,
    model_specific_importance,
)
from sepsis_synth.explain_local import (
    DISCLAIMER,
    EXPLANATION_SCHEMA_VERSION,
    PredictionExplainer,
    response_json_schema,
    validate_response,
)
from sepsis_synth.explain_models import ExplainData, fit_artifact, prepare_data, stratified_rows
from sepsis_synth.explain_shap import EXPLAINERS, OUTPUT_SPACE, explain, sample_background
from sepsis_synth.export import write_csv, write_json
from sepsis_synth.persistence import ModelArtifact, _library_versions

ALL_ALGORITHMS = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "hist_gradient_boosting",
    "xgboost",
    "knn",
    "svm",
)
AGNOSTIC = frozenset({"knn", "svm"})


@dataclass(frozen=True)
class ExplainConfig:
    name: str = "quick"
    generator: GeneratorConfig = PHASE3_GENERATOR
    algorithms: tuple[str, ...] = ALL_ALGORITHMS
    primary: str = "xgboost"
    background_size: int = 200
    n_explain: int = 300
    n_explain_agnostic: int = 20
    agnostic_background: int = 50
    permutation_repeats: int = 5
    permutation_rows: int = 1500
    permutation_algorithms: tuple[str, ...] = (
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "hist_gradient_boosting",
        "xgboost",
    )
    ablation_seeds: tuple[int, ...] = (42, 11, 22)
    stability_seeds: tuple[int, ...] = (1, 2, 3)
    cooldown_hours: float = 6.0
    include_nlp: bool = True
    include_multimodal: bool = True
    include_robustness: bool = True
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bad = set(self.algorithms) - set(ALL_ALGORITHMS)
        if bad or not self.algorithms:
            raise ValueError(f"unknown algorithms {sorted(bad)}")
        if self.primary not in self.algorithms:
            raise ValueError("primary model must be one of the algorithms")
        if self.background_size < 1 or self.n_explain < 2 or self.n_explain_agnostic < 1:
            raise ValueError("sample sizes must be positive")
        if self.permutation_repeats < 2:
            raise ValueError("permutation_repeats must be >= 2 to report variability")

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k not in ("generator", "extra")}
        d["generator"] = {
            k: v
            for k, v in self.generator.__dict__.items()
            if isinstance(v, int | float | str | bool)
        }
        return d


QUICK = ExplainConfig()
EXTENDED = ExplainConfig(
    name="extended",
    generator=replace(PHASE3_GENERATOR, n_patients=480),
    n_explain=600,
    n_explain_agnostic=40,
    permutation_repeats=10,
    ablation_seeds=(42, 11, 22, 33, 44),
)
PRESETS = {"quick": QUICK, "extended": EXTENDED}


def select_example_patients(
    art: ModelArtifact, data: ExplainData, cooldown_hours: float
) -> dict[str, str | None]:
    """Test patients by retrospective outcome (for illustration only).

    stable: no deterioration, no alert; detected: deterioration with an alert at or before
    onset; false_positive: no deterioration but an alert; missed: deterioration with no
    alert at or before onset.
    """
    if data.patients is None:
        return {}
    test = data.splits.test
    preds = art.predict_features(test)
    alerts = generate_alerts(
        preds.rename(columns={"alert": "_a"}), AlertPolicy(art.threshold, cooldown_hours)
    )
    meta = data.patients.set_index(PATIENT_ID)
    first = test.groupby(PATIENT_ID)[TIMESTAMP].min()
    found: dict[str, str | None] = {
        "stable": None,
        "detected_deterioration": None,
        "false_positive": None,
        "missed_deterioration": None,
    }
    for pid, g in alerts.groupby(PATIENT_ID, sort=True):
        m = meta.loc[pid]
        times = g.loc[g["alert"], TIMESTAMP]
        if bool(m["deteriorates"]):
            onset = first[pid] + pd.Timedelta(hours=float(m["onset_hour"]))
            kind = "detected_deterioration" if (times <= onset).any() else "missed_deterioration"
        else:
            kind = "false_positive" if len(times) else "stable"
        if found[kind] is None:
            found[kind] = pid
    return found


def _global_for_model(name, art, data, bg, X_exp, cfg, log) -> tuple[dict, Any]:
    cols = art.feature_columns
    agn = name in AGNOSTIC
    # Random (stratified) subsets, never the first rows: both frames are index-sorted, so a
    # prefix would hold only the earliest rows of the first few patients.
    Xe = stratified_rows(X_exp, cfg.n_explain_agnostic, cfg.seed) if agn else X_exp
    b = (
        None
        if EXPLAINERS[name] == "tree_path_dependent"
        else (sample_background(bg, cfg.agnostic_background, cfg.seed) if agn else bg)
    )
    e = explain(art.pipeline, Xe[cols], None if b is None else b[cols], seed=cfg.seed)
    cal = e.calibrated(art.calibrator)
    groups = aggregate_groups(e.values, cols)
    out = {
        "algorithm": name,
        "explainer": e.method,
        "output_space": e.output_space,
        "n_explained": len(Xe),
        "explained_positive_share": float(Xe[LABEL].mean()),
        "explained_patients": int(Xe[PATIENT_ID].nunique()),
        "background_size": e.background_size,
        "shap_seconds": e.seconds,
        "additivity_max_error": e.additivity_max_error,
        "base_value": float(e.base_values[0]),
        "calibration": art.calibrator.describe(),
        "calibrated_exact": bool(cal["exact"]),
        "calibrated_reason": cal["reason"],
        "calibrated_max_error": cal.get("max_error"),
        "threshold": art.threshold,
        "mean_abs_shap": e.mean_abs().iloc[:25].to_dict(),
        "group_mean_abs": groups.abs().mean().sort_values(ascending=False).to_dict(),
        "builtin": None,
    }
    spec = model_specific_importance(art.pipeline, cols)
    out["builtin"] = {
        k: (
            v.iloc[:20].reset_index().to_dict(orient="records")
            if isinstance(v, pd.DataFrame)
            else v
        )
        for k, v in spec.items()
    }
    if name in cfg.permutation_algorithms:
        x_va, y_va = data.xy("validation", cols)
        pi = feature_permutation_importance(
            art.pipeline,
            x_va,
            y_va,
            n_repeats=cfg.permutation_repeats,
            seed=cfg.seed,
            max_rows=cfg.permutation_rows,
        )
        gpi = group_permutation_importance(
            art.pipeline,
            x_va,
            y_va,
            n_repeats=cfg.permutation_repeats,
            seed=cfg.seed,
            max_rows=cfg.permutation_rows,
        )
        out["permutation"] = {
            "data": "validation split",
            "n_rows": pi.attrs["n_rows"],
            "baseline_auprc": pi.attrs["baseline_auprc"],
            "seconds": pi.attrs["seconds"],
            "repeats": cfg.permutation_repeats,
            "top": pi.iloc[:20].reset_index().to_dict(orient="records"),
            "n_negative_mean": int((pi["mean"] < 0).sum()),
            "groups": gpi.reset_index().to_dict(orient="records"),
        }
        out["_pi"], out["_gpi"] = pi, gpi
    log(
        f"[{name}] {e.method} additivity {e.additivity_max_error:.1e} "
        f"calibrated exact={cal['exact']} ({e.seconds:.2f}s)"
    )
    return out, e


def run_explain(
    cfg: ExplainConfig = QUICK,
    output_dir: str | Path | None = None,
    *,
    make_plots: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    log = print if verbose else (lambda *_: None)
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    data = prepare_data(cfg.generator, cfg.seed)
    train, test = data.splits.train, data.splits.test
    bg = sample_background(train, cfg.background_size, cfg.seed)
    X_exp = stratified_rows(test, cfg.n_explain, cfg.seed)
    leak = {
        "background_rows_from": "training split",
        "background_patients_in_test": len(set(bg[PATIENT_ID]) & set(test[PATIENT_ID])),
        "background_patients_in_validation": len(
            set(bg[PATIENT_ID]) & set(data.splits.validation[PATIENT_ID])
        ),
        "explained_rows_from": "test split (models never refitted on them)",
        "permutation_importance_data": "validation split",
        "label_in_features": LABEL in data.columns,
    }

    t0 = time.perf_counter()
    arts = {a: fit_artifact(a, data, seed=cfg.seed) for a in cfg.algorithms}
    timings["fit_models"] = time.perf_counter() - t0
    models, shap_by_model = {}, {}
    t0 = time.perf_counter()
    for a, art in arts.items():
        models[a], shap_by_model[a] = _global_for_model(a, art, data, bg, X_exp, cfg, log)
    timings["global_explanations"] = time.perf_counter() - t0

    # Local: individual predictions and trajectories for the primary model.
    t0 = time.perf_counter()
    prim = arts[cfg.primary]
    pb = None if EXPLAINERS[cfg.primary] == "tree_path_dependent" else bg
    explainer = PredictionExplainer(prim, pb, seed=cfg.seed)
    e = shap_by_model[cfg.primary]
    probs = prim.predict_proba(X_exp)
    yv = X_exp[LABEL].to_numpy()
    pick = {
        "highest_risk_positive": int(np.argmax(np.where(yv == 1, probs, -1))),
        "lowest_risk_negative": int(np.argmin(np.where(yv == 0, probs, 2))),
        "borderline": int(np.argmin(np.abs(probs - prim.threshold))),
    }
    individual = {}
    for k, i in pick.items():
        resp = explainer.explain_features(X_exp.iloc[[i]])[0]
        validate_response(resp)
        resp["retrospective_label"] = int(yv[i])
        individual[k] = resp
    examples = select_example_patients(prim, data, cfg.cooldown_hours)
    trajectories = {}
    for kind, pid in examples.items():
        if pid is None:
            continue
        tr = explainer.trajectory(
            data.observations, pid, cooldown_hours=cfg.cooldown_hours, patients=data.patients
        )
        validate_response(tr)
        trajectories[kind] = tr
    # Temporal leakage check: truncating a history at t reproduces the prefix exactly.
    leak_check = None
    if trajectories:
        kind, tr = next(iter(trajectories.items()))
        mid = tr["points"][len(tr["points"]) // 2]["timestamp"]
        tr_cut = explainer.trajectory(
            data.observations, tr["patient_id"], until=mid, cooldown_hours=cfg.cooldown_hours
        )
        n = len(tr_cut["points"])
        same = all(
            abs(p["probability"] - q["probability"]) < 1e-12
            and p["top_features"] == q["top_features"]
            and p["alert_event"] == q["alert_event"]
            for p, q in zip(tr["points"][:n], tr_cut["points"], strict=True)
        )
        leak_check = {
            "patient": tr["patient_id"],
            "truncated_at": mid,
            "points_compared": n,
            "prefix_identical": bool(same),
        }
    timings["local_explanations"] = time.perf_counter() - t0

    # Groups.
    group_summary = {a: m["group_mean_abs"] for a, m in models.items()}
    prim_groups = aggregate_groups(e.values, e.feature_names)
    # Labels of the rows the primary model was actually explained on (a subset for KNN/SVM).
    y_prim = X_exp.loc[e.raw_input.index, LABEL].to_numpy()
    group_by_label = {str(lbl): prim_groups[y_prim == lbl].mean().to_dict() for lbl in (0, 1)}

    report: dict[str, Any] = {
        "schema_version": EXPLANATION_SCHEMA_VERSION,
        "report_type": "sepsis_synth_explainability",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "config": cfg.to_dict(),
        "library_versions": {**_library_versions(), **_shap_version()},
        "data": {
            "n_patients": int(data.features[PATIENT_ID].nunique()),
            "n_rows": len(data.features),
            "n_features": len(data.columns),
            "split_rows": {
                k: len(getattr(data.splits, k)) for k in ("train", "validation", "test")
            },
            "explained_rows": len(X_exp),
            "explained_positive_share": float(yv.mean()),
        },
        "leakage_checks": {**leak, "trajectory_prefix_check": leak_check},
        "supported_explainers": {
            a: {"explainer": EXPLAINERS[a], "output_space": OUTPUT_SPACE[a]} for a in cfg.algorithms
        },
        "models": {
            a: {k: v for k, v in m.items() if not k.startswith("_")} for a, m in models.items()
        },
        "individual_examples": individual,
        "trajectory_patients": examples,
        "trajectories": trajectories,
        "feature_groups": {
            "method": "sum of member contributions per row (additive); global "
            "importance = mean |group sum|",
            "by_model": group_summary,
            "primary_mean_signed_by_label": group_by_label,
            "groups": list(GROUPS),
        },
    }

    t0 = time.perf_counter()
    # Reuse this cohort for the first ablation seed only if it is exactly what
    # run_ablation would build for that seed (same generator seed and split seed).
    reuse = bool(cfg.ablation_seeds) and (cfg.seed == cfg.ablation_seeds[0] == cfg.generator.seed)
    report["ablation"] = (
        run_ablation(cfg.ablation_seeds, cfg.generator, first_data=data if reuse else None)
        if cfg.ablation_seeds
        else None
    )
    timings["ablation"] = time.perf_counter() - t0
    if cfg.include_nlp:
        t0 = time.perf_counter()
        report["nlp"] = _nlp_section(cfg)
        timings["nlp"] = time.perf_counter() - t0
    if cfg.include_multimodal:
        t0 = time.perf_counter()
        report["multimodal"] = _multimodal_section(cfg, data)
        timings["multimodal"] = time.perf_counter() - t0
    if cfg.include_robustness:
        t0 = time.perf_counter()
        report["robustness"] = _robustness_section(cfg, data, arts, bg, X_exp, models)
        timings["robustness"] = time.perf_counter() - t0
    report["timings_seconds"] = timings

    if output_dir is not None:
        out = Path(output_dir)
        _write_outputs(report, models, shap_by_model, X_exp, out, cfg, make_plots)
    report["runtime_seconds"] = time.perf_counter() - t_start
    if output_dir is not None:
        write_json(to_jsonable(report), Path(output_dir) / "explain_report.json")
    return report


def _shap_version() -> dict[str, str]:
    import shap

    return {"shap": shap.__version__}


def _nlp_section(cfg: ExplainConfig) -> dict[str, Any]:
    from sepsis_synth.explain_text import explain_note, global_text_importance
    from sepsis_synth.nlp_experiment import QUICK as NLP_QUICK
    from sepsis_synth.nlp_experiment import family_split
    from sepsis_synth.nlp_models import make_text_pipeline
    from sepsis_synth.text_generator import generate_text_dataset

    notes = generate_text_dataset(replace(NLP_QUICK.text, seed=cfg.seed))
    split = family_split(notes["family"], notes["category"], NLP_QUICK.families_per_split, cfg.seed)
    tr = notes[notes["family"].isin(split["train"])]
    te = notes[notes["family"].isin(split["test"])]
    out: dict[str, Any] = {"train_families": split["train"], "test_families": split["test"]}
    pipes = {}
    for algo, rep in (
        ("logistic_regression", "tfidf_bigram"),
        ("linear_svm", "tfidf_unigram"),
        ("multinomial_nb", "bow_bigram"),
    ):
        pipes[f"{algo}|{rep}"] = make_text_pipeline(algo, rep, cfg.seed).fit(
            tr["text"], tr["category"]
        )
    main = pipes["logistic_regression|tfidf_bigram"]
    out["global"] = {k: global_text_importance(p) for k, p in pipes.items()}
    pred = main.predict(te["text"])
    wrong = te[pred != te["category"].to_numpy()]
    neg_only = te[te["has_negation"] & ~te["has_history"]]
    hist_only = te[te["has_history"] & ~te["has_negation"]]
    probes = {
        "negated": neg_only["text"].iloc[0] if len(neg_only) else None,
        "historical": hist_only["text"].iloc[0] if len(hist_only) else None,
        "misclassified": wrong["text"].iloc[0] if len(wrong) else None,
        "fever_with_history_probe": "Pt febrile with rigors, no chest pain. Hx of pneumonia.",
        "negated_only_probe": "No fever, no cough, denies chest pain. Obs stable.",
    }
    out["note_explanations"] = {k: explain_note(main, t) for k, t in probes.items() if t}
    out["model_agreement_on_probes"] = {
        k: {name: explain_note(p, t)["predicted_category"] for name, p in pipes.items()}
        for k, t in probes.items()
        if t
    }
    out["test_accuracy_explained_model"] = float((pred == te["category"].to_numpy()).mean())
    return out


def _multimodal_section(cfg: ExplainConfig, data: ExplainData) -> dict[str, Any]:
    from sepsis_synth.explain_text import multimodal_contributions
    from sepsis_synth.multimodal import (
        HAS_NOTE,
        MultimodalConfig,
        build_multimodal_frame,
        make_view_pipeline,
    )

    mcfg = MultimodalConfig(generator=cfg.generator, seed=cfg.seed)
    frame, _, cols = build_multimodal_frame(data.observations, mcfg)
    ids = {k: set(getattr(data.splits, k)[PATIENT_ID]) for k in ("train", "test")}
    tr = frame[frame[PATIENT_ID].isin(ids["train"])]
    te = frame[frame[PATIENT_ID].isin(ids["test"])]
    pipe = make_view_pipeline("combined", cols, mcfg).fit(tr, tr[LABEL])
    contrib = multimodal_contributions(pipe, tr, te)
    blocks = [c for c in contrib.columns if c not in ("base", "score")]
    has = te[HAS_NOTE].to_numpy() > 0
    return {
        "same_patient_split_as_structured": True,
        "blocks": blocks,
        "mean_abs_block_contribution": contrib[blocks].abs().mean().to_dict(),
        "rows_with_note": contrib.loc[has, blocks].abs().mean().to_dict(),
        "rows_without_note": contrib.loc[~has, blocks].abs().mean().to_dict(),
        "share_rows_text_block_larger_than_structured": float(
            (contrib["txt"].abs() > contrib["num"].abs()).mean()
        ),
        "caveat": "The notes are generated from the same synthetic vital signs, so text and "
        "structured contributions are not independent evidence.",
    }


def _robustness_section(cfg, data, arts, bg, X_exp, models) -> dict[str, Any]:
    from sepsis_synth import explain_robustness as rb

    out: dict[str, Any] = {}
    x_small = stratified_rows(X_exp, 60, cfg.seed)  # random, half positive
    for a in ("logistic_regression", "xgboost"):
        if a in arts:
            out.setdefault("repeatability", {})[a] = rb.repeatability(arts[a], x_small, bg)
            out.setdefault("background_sensitivity", {})[a] = rb.background_sensitivity(
                arts[a], x_small, data.splits.train, seed=cfg.seed
            )
    # The permutation explainer's seed dependence is a property of the explainer, so it is
    # measured on KNN (about 0.7 s/row); SVM uses the same explainer at about 8 s/row.
    if "knn" in arts:
        out.setdefault("repeatability", {})["knn"] = rb.repeatability(
            arts["knn"],
            stratified_rows(X_exp, 6, cfg.seed),
            sample_background(bg, cfg.agnostic_background, cfg.seed),
        )

    def fit(name, s):
        return fit_artifact(name, data, seed=s, calibration="none")

    out["seed_stability"] = rb.seed_stability(
        fit,
        [a for a in ("random_forest", "hist_gradient_boosting", "xgboost") if a in arts],
        cfg.stability_seeds,
        x_small,
        bg,
    )
    prim = models.get(cfg.primary, {})
    if "_pi" in prim:
        x_va, _ = data.xy("validation")
        out["correlated_features"] = rb.correlation_effects(x_va, prim["_pi"], prim["_gpi"])
    if "logistic_regression" in arts and "xgboost" in arts:
        out["model_disagreement"] = rb.model_disagreement(
            arts["logistic_regression"],
            arts["xgboost"],
            X_exp,
            bg[arts["xgboost"].feature_columns],
            bg[arts["xgboost"].feature_columns],
        )
    prim_art = arts[cfg.primary]
    pb = None if EXPLAINERS[cfg.primary] == "tree_path_dependent" else bg
    expl = PredictionExplainer(prim_art, pb, seed=cfg.seed)
    pos = X_exp[X_exp[LABEL] == 1]
    row = pos.iloc[0] if len(pos) else X_exp.iloc[0]
    out["missing_and_unusual"] = rb.missing_and_unusual(
        expl, data.observations, row[PATIENT_ID], row[TIMESTAMP]
    )
    # Cost: wall-clock of the global SHAP runs above (no re-computation).
    out["cost"] = [
        {
            "algorithm": a,
            "method": m["explainer"],
            "rows": m["n_explained"],
            "background_size": m["background_size"],
            "seconds": m["shap_seconds"],
            "ms_per_row": 1000 * m["shap_seconds"] / m["n_explained"],
        }
        for a, m in models.items()
    ]
    return out


def _write_outputs(report, models, shap_by_model, X_exp, out: Path, cfg, make_plots) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ex = out / "examples"
    ex.mkdir(exist_ok=True)
    rows = []
    for a, e in shap_by_model.items():
        for f, v in e.mean_abs().items():
            rows.append(
                {"algorithm": a, "feature": f, "mean_abs_shap": v, "output_space": e.output_space}
            )
    files = [write_csv(pd.DataFrame(rows), out / "shap_global_importance.csv")]
    pi_rows = []
    for a, m in models.items():
        if "_pi" in m:
            pi = m["_pi"].reset_index()
            pi.insert(0, "algorithm", a)
            pi_rows.append(pi)
    if pi_rows:
        files.append(write_csv(pd.concat(pi_rows), out / "permutation_importance.csv"))
    grp = pd.DataFrame(report["feature_groups"]["by_model"]).rename_axis("group").reset_index()
    files.append(write_csv(grp, out / "group_importance.csv"))
    if report.get("ablation"):
        files.append(write_csv(pd.DataFrame(report["ablation"]["rows"]), out / "ablation.csv"))
    for k, resp in report["individual_examples"].items():
        write_json(to_jsonable(resp), ex / f"prediction_{k}.json")
    for k, tr in report["trajectories"].items():
        write_json(to_jsonable(tr), ex / f"trajectory_{k}.json")
    for k, n in (report.get("nlp") or {}).get("note_explanations", {}).items():
        write_json(to_jsonable(n), ex / f"note_{k}.json")
    write_json(response_json_schema(), out / "explanation_schema.json")
    report["artifacts"] = {"tables": [str(f) for f in files], "examples": str(ex), "plots": []}
    if make_plots:
        from sepsis_synth.explain_plots import make_explain_plots

        report["artifacts"]["plots"] = [
            str(p) for p in make_explain_plots(report, models, shap_by_model, out / "figures", cfg)
        ]
