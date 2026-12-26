"""End-to-end synthetic note classification experiment (Phase 5).

Task: classify a synthetic note into a **note category** (``routine``,
``infection_concern``, ``non_infectious_concern``). These are text-classification labels,
**not** sepsis diagnoses.

Protocol (seeded):

1. Generate notes. Within each category, assign whole **template families** to
   train, validation and test (5 / 2 / 2 of the 9 families; the ambiguous families,
   which share a template across classes, always go to the same split). No sentence structure in
   validation or test is seen in training, and each family's synonym subset adds unseen
   vocabulary.
2. For every representation (BoW/TF-IDF x unigram/uni+bigram) and every classifier, fit
   the full pipeline on training notes. Cross-validate inside the training families twice:
   with folds grouped by family (``StratifiedGroupKFold``) and with ordinary stratified
   folds (families shared). The gap between the two measures how much a model relies on
   familiar templates.
3. Select the combination with the highest **validation macro-F1** (ties within 0.005
   are broken by grouped-CV macro-F1). Evaluate it **once** on the held-out test
   families.
4. Template-held-out evaluation: half of the test-family notes are also scored by the
   selected configuration trained with the other half added (familiar templates). The
   difference on identical notes is the template-generalisation gap.
5. Error analysis, exploratory text analysis, representation summaries, influential
   features and concept extraction (scored against the generator's gold mentions).
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

from sepsis_synth.concepts import evaluate_extraction, extract_concepts
from sepsis_synth.export import write_csv, write_json
from sepsis_synth.nlp_models import (
    NLP_ALGORITHMS,
    REPRESENTATIONS,
    VectorizerConfig,
    classification_report_dict,
    influential_features,
    make_text_pipeline,
    make_vectorizer,
    representation_summary,
    save_text_model,
    timed_fit_predict,
)
from sepsis_synth.persistence import _library_versions
from sepsis_synth.text_generator import (
    FAMILIES,
    NOTE_CATEGORIES,
    TextGeneratorConfig,
    generate_text_dataset,
)
from sepsis_synth.text_preprocessing import (
    TextPreprocessConfig,
    TextPreprocessor,
    preprocess_stages,
    vocabulary_analysis,
)

SCHEMA_VERSION = "5.0"
DISCLAIMER = (
    "All notes are synthetic and generated from hand-written templates; labels are note "
    "categories, not diagnoses. The intended PhysioNet structured dataset contains no "
    "clinical notes. Results describe this simulation only and are not clinical evidence."
)
SELECTION_RULE = (
    "Highest validation macro-F1 on held-out template families; ties within 0.005 broken by "
    "family-grouped CV macro-F1. Test families are used once, for the selected model only."
)
EXAMPLE_NOTES = (
    "Pt c/o SOB since AM; denies chest pain. Temp 38.6, HR 112. Hx of pneumonia.",
    "No fever, no cough. Obs stable, NAD.",
    "Drowsy after missed medication; afebrile. Medical review requested.",
)


@dataclass(frozen=True)
class NLPExperimentConfig:
    name: str = "quick"
    text: TextGeneratorConfig = field(default_factory=TextGeneratorConfig)
    algorithms: tuple[str, ...] = NLP_ALGORITHMS
    representations: tuple[str, ...] = REPRESENTATIONS
    min_df: int = 2
    max_features: int | None = 5000
    cv_folds: int = 4
    families_per_split: tuple[int, int, int] = (5, 2, 2)
    selection_tolerance: float = 0.005
    preprocess: TextPreprocessConfig = field(default_factory=TextPreprocessConfig)
    seed: int = 42

    def __post_init__(self) -> None:
        if not set(self.algorithms) <= set(NLP_ALGORITHMS) or not self.algorithms:
            raise ValueError(f"algorithms must be a non-empty subset of {NLP_ALGORITHMS}")
        if not set(self.representations) <= set(REPRESENTATIONS) or not self.representations:
            raise ValueError(f"representations must be a non-empty subset of {REPRESENTATIONS}")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be >= 2")
        if any(n < 1 for n in self.families_per_split):
            raise ValueError("each split needs at least one family per category")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "text": self.text.to_dict(),
            "algorithms": list(self.algorithms),
            "representations": list(self.representations),
            "min_df": self.min_df,
            "max_features": self.max_features,
            "cv_folds": self.cv_folds,
            "families_per_split": list(self.families_per_split),
            "selection_tolerance": self.selection_tolerance,
            "preprocess": self.preprocess.to_dict(),
            "seed": self.seed,
        }


QUICK = NLPExperimentConfig()
EXTENDED = NLPExperimentConfig(name="extended", text=TextGeneratorConfig(n_notes=12000), cv_folds=4)
PRESETS = {"quick": QUICK, "extended": EXTENDED}


def family_split(
    families: pd.Series, categories: pd.Series, sizes: tuple[int, int, int], seed: int
) -> dict[str, list[str]]:
    """Assign whole template families to train/validation/test, ``sizes`` per category.

    Ambiguous families (``FAMILIES[f][2]``) are linked: the infection and non-infectious
    ambiguous families share one template, so all ambiguous families go to the **same**
    split (chosen at random with probability proportional to ``sizes``). Otherwise the
    same sentence structure could appear in training with one label and in evaluation
    with the other.
    """
    rng = np.random.default_rng([seed, 55])
    names = ("train", "validation", "test")
    out: dict[str, list[str]] = {k: [] for k in names}
    pairs = pd.DataFrame({"f": families, "c": categories}).drop_duplicates()
    amb_split = names[int(rng.choice(3, p=np.asarray(sizes) / sum(sizes)))]
    for cat in sorted(pairs["c"].unique()):
        fams = sorted(pairs.loc[pairs["c"] == cat, "f"])
        if len(fams) < sum(sizes):
            raise ValueError(f"category {cat!r} has {len(fams)} families; need {sum(sizes)}")
        amb = [f for f in fams if FAMILIES.get(f, ("", "", False))[2]]
        clear = [f for f in fams if f not in amb]
        clear = [clear[i] for i in rng.permutation(len(clear))]
        need = dict(zip(names, sizes, strict=True))
        need[amb_split] -= len(amb)
        if need[amb_split] < 0:
            raise ValueError(f"too many ambiguous families in {cat!r} for split sizes {sizes}")
        out[amb_split] += amb
        i = 0
        for k in names:
            out[k] += clear[i : i + need[k]]
            i += need[k]
    return {k: sorted(v) for k, v in out.items()}


AMBIGUOUS_GROUP = "ambiguous"


def cv_groups(families: pd.Series) -> pd.Series:
    """CV group per note: its family, except that all ambiguous families (which share a
    template across classes) form one linked group and never straddle a fold boundary."""
    amb = {f for f, v in FAMILIES.items() if v[2]}
    return families.where(~families.isin(amb), AMBIGUOUS_GROUP)


def _cv_macro_f1(pipe, X, y, groups, folds: int, seed: int, grouped: bool) -> float:
    cv = (
        StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        if grouped
        else StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    )
    pred = cross_val_predict(clone(pipe), X, y, groups=groups if grouped else None, cv=cv)
    return classification_report_dict(y, pred, NOTE_CATEGORIES)["macro_f1"]


def _subset_accuracy(df: pd.DataFrame, pred: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "accuracy": None}
    return {"n": n, "accuracy": float((df["category"].to_numpy()[mask] == pred[mask]).mean())}


def error_analysis(
    test: pd.DataFrame, pred: np.ndarray, pipe, train_texts=None, n_examples: int = 8
) -> dict[str, Any]:
    """Accuracy on note subsets plus the commonest confusions and example errors.

    "Unseen vocabulary" means a preprocessed token that never occurs in ``train_texts``
    (if given); otherwise, a token outside the fitted (pruned) model vocabulary.
    """
    vocab = set(pipe.named_steps["vec"].vocabulary_)
    pre = TextPreprocessor(pipe.named_steps["vec"].analyzer.config)
    if train_texts is not None:
        vocab = set().union(*(pre(x) for x in train_texts))
    oov = np.array([any(t not in vocab for t in pre(x) if t != ".") for x in test["text"]])
    wrong = test["category"].to_numpy() != pred
    pairs = Counter(
        f"{t} -> {p}" for t, p in zip(test["category"].to_numpy()[wrong], pred[wrong], strict=True)
    )
    ex = test.loc[wrong].head(n_examples)
    return {
        "overall": _subset_accuracy(test, pred, np.ones(len(test), bool)),
        "negated_symptoms": _subset_accuracy(test, pred, test["has_negation"].to_numpy()),
        "historical_symptoms": _subset_accuracy(test, pred, test["has_history"].to_numpy()),
        "ambiguous_notes": _subset_accuracy(test, pred, test["ambiguous"].to_numpy()),
        "clear_notes": _subset_accuracy(test, pred, ~test["ambiguous"].to_numpy()),
        "unseen_vocabulary": _subset_accuracy(test, pred, oov),
        "no_unseen_vocabulary": _subset_accuracy(test, pred, ~oov),
        "abbreviations": _subset_accuracy(test, pred, test["has_abbreviation"].to_numpy()),
        "misspellings": _subset_accuracy(test, pred, test["has_misspelling"].to_numpy()),
        "fraction_with_unseen_vocabulary": float(oov.mean()),
        "confusions": dict(pairs.most_common()),
        "examples": [
            {"text": r.text, "true": r.category, "predicted": p, "family": r.family}
            for r, p in zip(ex.itertuples(), pred[wrong][: len(ex)], strict=True)
        ],
    }


def exploratory_analysis(
    df: pd.DataFrame, cfg: TextPreprocessConfig, top: int = 15
) -> dict[str, Any]:
    pre = TextPreprocessor(cfg)
    toks = df["text"].map(pre)
    per_class_vocab = {c: set().union(*toks[df["category"] == c]) for c in NOTE_CATEGORIES}
    overlap = {
        f"{a}|{b}": len(per_class_vocab[a] & per_class_vocab[b])
        / max(1, len(per_class_vocab[a] | per_class_vocab[b]))
        for i, a in enumerate(NOTE_CATEGORIES)
        for b in NOTE_CATEGORIES[i + 1 :]
    }
    lengths = df.assign(n_tokens=toks.map(len)).groupby("category")["n_tokens"].describe()
    return {
        "corpus": vocabulary_analysis(df["text"], cfg, top),
        "class_distribution": df["category"].value_counts().to_dict(),
        "family_distribution": df["family"].value_counts().sort_index().to_dict(),
        "token_length_by_class": {
            c: {k: float(v) for k, v in lengths.loc[c].items()} for c in lengths.index
        },
        "top_unigrams_by_class": {
            c: Counter(t for ts in toks[df["category"] == c] for t in ts).most_common(top)
            for c in NOTE_CATEGORIES
        },
        "vocabulary_size_by_class": {c: len(v) for c, v in per_class_vocab.items()},
        "vocabulary_jaccard_overlap": overlap,
        "phenomena_rates": df[
            ["ambiguous", "has_negation", "has_history", "has_abbreviation", "has_misspelling"]
        ]
        .mean()
        .to_dict(),
    }


def run_nlp_experiment(
    config: NLPExperimentConfig = QUICK,
    output_dir: str | Path | None = None,
    *,
    notes: pd.DataFrame | None = None,
    make_plots: bool = True,
    save_model: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    cfg = config
    log = print if verbose else (lambda *_: None)
    t_start = time.perf_counter()
    df = generate_text_dataset(cfg.text) if notes is None else notes.copy()
    missing = {"text", "category", "family"} - set(df.columns)
    if missing:
        raise KeyError(f"notes are missing columns: {sorted(missing)}")
    for col in ("ambiguous", "has_negation", "has_history", "has_abbreviation", "has_misspelling"):
        if col not in df:
            df[col] = False
    split = family_split(df["family"], df["category"], cfg.families_per_split, cfg.seed)
    parts = {k: df[df["family"].isin(v)].reset_index(drop=True) for k, v in split.items()}
    tr, va, te = parts["train"], parts["validation"], parts["test"]
    for name, part in parts.items():
        absent = set(NOTE_CATEGORIES) - set(part["category"])
        if absent:
            raise ValueError(f"{name} split lacks categories {sorted(absent)}")
    log(f"notes: train {len(tr)}, validation {len(va)}, test {len(te)}; families {split}")

    # Representations (fitted on training notes only).
    reps = {}
    for rep in cfg.representations:
        vcfg = VectorizerConfig.from_name(rep, min_df=cfg.min_df, max_features=cfg.max_features)
        vec = make_vectorizer(vcfg, cfg.preprocess)
        Xtr = vec.fit_transform(tr["text"])
        reps[rep] = {**representation_summary(vec, Xtr), "config": vcfg.to_dict()}

    results: dict[str, Any] = {}
    rows = []
    for rep in cfg.representations:
        vcfg = VectorizerConfig.from_name(rep, min_df=cfg.min_df, max_features=cfg.max_features)
        for algo in cfg.algorithms:
            key = f"{algo}|{rep}"
            pipe = make_text_pipeline(algo, vcfg, cfg.seed, cfg.preprocess)
            g_f1 = _cv_macro_f1(
                pipe,
                tr["text"],
                tr["category"],
                cv_groups(tr["family"]),
                cfg.cv_folds,
                cfg.seed,
                grouped=True,
            )
            r_f1 = _cv_macro_f1(
                pipe,
                tr["text"],
                tr["category"],
                tr["family"],
                cfg.cv_folds,
                cfg.seed,
                grouped=False,
            )
            pred, fit_s, pred_s = timed_fit_predict(pipe, tr["text"], tr["category"], va["text"])
            val = classification_report_dict(va["category"], pred, NOTE_CATEGORIES)
            results[key] = {
                "algorithm": algo,
                "representation": rep,
                "cv_family_grouped_macro_f1": g_f1,
                "cv_random_macro_f1": r_f1,
                "template_gap": r_f1 - g_f1,
                "validation": val,
                "fit_seconds": fit_s,
                "predict_ms_per_1000": 1e6 * pred_s / max(len(va), 1),
            }
            rows.append(
                {
                    "algorithm": algo,
                    "representation": rep,
                    "val_macro_f1": val["macro_f1"],
                    "cv_grouped": g_f1,
                }
            )
            log(
                f"[{key}] val macro-F1 {val['macro_f1']:.3f} grouped-CV {g_f1:.3f} "
                f"random-CV {r_f1:.3f}"
            )

    best = max(r["val_macro_f1"] for r in rows)
    contenders = [r for r in rows if r["val_macro_f1"] >= best - cfg.selection_tolerance]
    chosen = max(contenders, key=lambda r: (r["cv_grouped"], r["val_macro_f1"]))
    sel_key = f"{chosen['algorithm']}|{chosen['representation']}"
    vcfg = VectorizerConfig.from_name(
        chosen["representation"], min_df=cfg.min_df, max_features=cfg.max_features
    )
    final = make_text_pipeline(chosen["algorithm"], vcfg, cfg.seed, cfg.preprocess)
    test_pred, fit_s, pred_s = timed_fit_predict(final, tr["text"], tr["category"], te["text"])
    test = classification_report_dict(te["category"], test_pred, NOTE_CATEGORIES)
    log(f"selected {sel_key}; test macro-F1 {test['macro_f1']:.3f}")

    # Template-held-out vs familiar-template comparison on the SAME test families:
    # half of the test-family notes (the "probe" half) is scored by (a) the selected model,
    # which never saw these families, and (b) the same configuration trained on the
    # training families plus the other half of the test-family notes. Only template
    # familiarity differs; family mix, ambiguity share and evaluation notes are identical.
    rng = np.random.default_rng([cfg.seed, 56])
    in_probe = np.zeros(len(te), dtype=bool)
    for cat in NOTE_CATEGORIES:
        idx = np.flatnonzero(te["category"].to_numpy() == cat)
        in_probe[rng.permutation(idx)[: len(idx) // 2]] = True
    probe, seen_half = te[in_probe], te[~in_probe]
    fam_pipe = make_text_pipeline(chosen["algorithm"], vcfg, cfg.seed, cfg.preprocess)
    fam_train = pd.concat([tr, seen_half], ignore_index=True)
    rpred, _, _ = timed_fit_predict(
        fam_pipe, fam_train["text"], fam_train["category"], probe["text"]
    )
    familiar = classification_report_dict(probe["category"], rpred, NOTE_CATEGORIES)
    held_out_probe = classification_report_dict(
        probe["category"], test_pred[in_probe], NOTE_CATEGORIES
    )

    # Rule-based extraction needs no training, so it is scored on every note (all
    # families, so negation/history support is never empty), with a per-split breakdown.
    concepts_all = None
    if "gold_mentions" in df:
        concepts_all = evaluate_extraction(
            [extract_concepts(x) for x in df["text"]], df["gold_mentions"]
        )
        concepts_all["evaluated_on"] = "all notes (rule-based, no training)"
        concepts_all["test_families_only"] = evaluate_extraction(
            [extract_concepts(x) for x in te["text"]], te["gold_mentions"]
        )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "report_type": "sepsis_synth_nlp",
        "disclaimer": DISCLAIMER,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "experiment": cfg.to_dict(),
        "library_versions": _library_versions(),
        "task": {
            "labels": list(NOTE_CATEGORIES),
            "note": "Note categories for a synthetic text task, not sepsis diagnoses.",
        },
        "data": {
            "n_notes": len(df),
            "split_sizes": {k: len(v) for k, v in parts.items()},
            "families": split,
            "class_counts": {k: v["category"].value_counts().to_dict() for k, v in parts.items()},
        },
        "leakage_checks": {
            "family_overlap_train_validation": len(set(split["train"]) & set(split["validation"])),
            "family_overlap_train_test": len(set(split["train"]) & set(split["test"])),
            "family_overlap_validation_test": len(set(split["validation"]) & set(split["test"])),
            "note_overlap_train_validation": len(set(tr["text"]) & set(va["text"])),
            "note_overlap_train_test": len(set(tr["text"]) & set(te["text"])),
            "note_overlap_validation_test": len(set(va["text"]) & set(te["text"])),
            "vectorizers_fit_on": "training notes only (inside each pipeline / CV fold)",
            "test_evaluations": 1,
        },
        "preprocessing_examples": [preprocess_stages(t, cfg.preprocess) for t in EXAMPLE_NOTES],
        "representations": reps,
        "models": results,
        "selection": {
            "rule": SELECTION_RULE,
            "selected": sel_key,
            "ranking": sorted(rows, key=lambda r: -r["val_macro_f1"]),
        },
        "test": {
            "configuration": sel_key,
            **test,
            "fit_seconds": fit_s,
            "predict_ms_per_1000": 1e6 * pred_s / max(len(te), 1),
        },
        "template_generalisation": {
            "protocol": "half of the test-family notes scored by the held-out-family model "
            "and by the same configuration also trained on the other half",
            "n_probe_notes": int(in_probe.sum()),
            "held_out_families_probe_macro_f1": held_out_probe["macro_f1"],
            "familiar_templates_probe_macro_f1": familiar["macro_f1"],
            "gap": familiar["macro_f1"] - held_out_probe["macro_f1"],
            "held_out_families_test_macro_f1": test["macro_f1"],
            "familiar_templates_report": familiar,
            "held_out_probe_report": held_out_probe,
        },
        "error_analysis": error_analysis(te, test_pred, final, tr["text"]),
        "influential_features": influential_features(final, 12),
        "exploratory": exploratory_analysis(df, cfg.preprocess),
        "concept_extraction_test": concepts_all,
        "limitations": [
            "Notes come from 27 hand-written template families; real notes are far more varied.",
            "Validation and test each hold two families per category, so scores depend on "
            "which families are held out (see the seed-robustness runs).",
            "The concept lexicon and the generator share vocabulary, so extraction scores "
            "mostly test negation/history logic, not coverage.",
        ],
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        files = [
            write_csv(comparison_table(report).reset_index(), out / "nlp_model_comparison.csv")
        ]
        files.append(
            write_csv(
                df.drop(columns=["gold_mentions"], errors="ignore"), out / "synthetic_notes.csv"
            )
        )
        art: dict[str, Any] = {"tables": [str(f) for f in files], "plots": []}
        if save_model:
            save_text_model(
                final,
                out / "text_model",
                {
                    "configuration": sel_key,
                    "experiment": cfg.to_dict(),
                    "test_macro_f1": test["macro_f1"],
                    "trained_on": "training families",
                },
            )
            art["model_dir"] = str(out / "text_model")
        if make_plots:
            from sepsis_synth import nlp_plots as npl

            art["plots"] = [str(p) for p in npl.make_nlp_plots(report, df, out / "figures")]
        report["artifacts"] = art
    report["runtime_seconds"] = time.perf_counter() - t_start
    if output_dir is not None:
        write_json(report, Path(output_dir) / "nlp_report.json")
    return report


def comparison_table(report: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for key, m in report["models"].items():
        v = m["validation"]
        rows.append(
            {
                "configuration": key,
                "algorithm": m["algorithm"],
                "representation": m["representation"],
                "val_accuracy": v["accuracy"],
                "val_macro_precision": v["macro_precision"],
                "val_macro_recall": v["macro_recall"],
                "val_macro_f1": v["macro_f1"],
                "val_weighted_f1": v["weighted_f1"],
                "cv_grouped_macro_f1": m["cv_family_grouped_macro_f1"],
                "cv_random_macro_f1": m["cv_random_macro_f1"],
                "template_gap": m["template_gap"],
                "fit_seconds": m["fit_seconds"],
                "predict_ms_per_1000": m["predict_ms_per_1000"],
            }
        )
    return pd.DataFrame(rows).set_index("configuration")


def with_seed(cfg: NLPExperimentConfig, seed: int) -> NLPExperimentConfig:
    return replace(cfg, seed=seed, text=replace(cfg.text, seed=seed))
