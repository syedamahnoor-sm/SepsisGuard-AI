"""Phase 5 NLP sub-commands for ``sepsis-synth`` (registered by :mod:`sepsis_synth.cli`).

generate-notes    Standalone labelled notes, or time-aligned notes for observations.
preprocess-text   Show every preprocessing stage for a text, or corpus vocabulary stats.
train-nlp         Train one classifier/representation on held-out-family splits; save it.
nlp-compare       Full comparison of 4 classifiers x 4 representations with report/plots.
classify-text     Classify text with a saved (trusted) text model.
extract-concepts  Rule-based concept mentions with affirmed/negated/historical status.
multimodal        Structured vs text vs combined on one patient split.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from sepsis_synth.config import GeneratorConfig
from sepsis_synth.evaluation import to_jsonable
from sepsis_synth.export import read_csv, write_csv, write_json
from sepsis_synth.nlp_models import NLP_ALGORITHMS, REPRESENTATIONS

DEFAULT_TEXT_COLUMN = "text"


def _texts(args: argparse.Namespace) -> tuple[list[str], pd.DataFrame | None]:
    if args.text is not None:
        return [args.text], None
    if args.input is None:
        raise ValueError("give --text or --input")
    df = pd.read_csv(args.input)
    if args.column not in df:
        raise KeyError(f"column {args.column!r} not in {args.input}")
    return df[args.column].tolist(), df


def _preprocess_config(args: argparse.Namespace):
    from sepsis_synth.text_preprocessing import TextPreprocessConfig

    return TextPreprocessConfig(
        expand_abbreviations=not args.no_abbreviations, remove_stopwords=not args.keep_stopwords
    )


def cmd_generate_notes(args: argparse.Namespace) -> int:
    from sepsis_synth.text_generator import (
        PatientNoteConfig,
        TextGeneratorConfig,
        generate_patient_notes,
        generate_text_dataset,
    )

    if args.kind == "standalone":
        cfg = TextGeneratorConfig(
            n_notes=args.n_notes,
            seed=args.seed,
            ambiguous_fraction=args.ambiguous_fraction,
            abbreviation_prob=args.abbreviation_prob,
            misspelling_prob=args.misspelling_prob,
            cross_class_prob=args.cross_class_prob,
            max_extra_sentences=args.max_extra_sentences,
        )
        df = generate_text_dataset(cfg)
        df["gold_mentions"] = df["gold_mentions"].map(json.dumps)
        write_csv(df, args.output)
        counts = df["category"].value_counts().to_dict()
        print(f"wrote {len(df)} synthetic notes to {args.output}: {counts}")
    else:
        if args.input:
            obs = read_csv(args.input)
        else:
            from sepsis_synth.generator import generate_dataset

            obs = generate_dataset(
                GeneratorConfig(n_patients=args.n_patients, hours=args.hours, seed=args.seed)
            ).observations
        notes = generate_patient_notes(
            obs,
            PatientNoteConfig(
                interval_hours=args.interval_hours, note_prob=args.note_prob, seed=args.seed
            ),
        )
        write_csv(notes, args.output)
        print(
            f"wrote {len(notes)} time-aligned notes for {notes['patient_id'].nunique()} "
            f"patients to {args.output} (built from past/current observations only)"
        )
    return 0


def cmd_preprocess_text(args: argparse.Namespace) -> int:
    from sepsis_synth.text_preprocessing import preprocess_stages, vocabulary_analysis

    texts, _ = _texts(args)
    cfg = _preprocess_config(args)
    if args.text is not None:
        out = preprocess_stages(args.text, cfg)
        for k, v in out.items():
            print(f"{k:>11}: {v}")
    else:
        out = vocabulary_analysis(texts, cfg, top=args.top)
        print(
            f"{out['n_documents']} documents ({out['n_empty_documents']} empty), "
            f"{out['n_tokens']} tokens, vocabulary {out['vocabulary_size']}, "
            f"{out['n_bigram_types']} bigram types"
        )
        print("top unigrams:", ", ".join(f"{t} ({c})" for t, c in out["top_unigrams"][:10]))
        print("top bigrams:", ", ".join(f"{t} ({c})" for t, c in out["top_bigrams"][:10]))
    if args.output:
        write_json(out, args.output)
    return 0


def _load_notes(path: str | None, n_notes: int, seed: int) -> pd.DataFrame:
    from sepsis_synth.text_generator import TextGeneratorConfig, generate_text_dataset

    if path is None:
        return generate_text_dataset(TextGeneratorConfig(n_notes=n_notes, seed=seed))
    df = pd.read_csv(path)
    if "gold_mentions" in df:
        df["gold_mentions"] = df["gold_mentions"].map(
            lambda s: [tuple(x) for x in json.loads(s)] if isinstance(s, str) else []
        )
    df["text"] = df["text"].fillna("")
    return df


def cmd_train_nlp(args: argparse.Namespace) -> int:
    from sepsis_synth.nlp_experiment import NLPExperimentConfig, run_nlp_experiment

    notes = _load_notes(args.input, args.n_notes, args.seed)
    cfg = NLPExperimentConfig(
        name="train-nlp",
        algorithms=(args.algorithm,),
        representations=(args.representation,),
        seed=args.seed,
        preprocess=_preprocess_config(args),
    )
    report = run_nlp_experiment(cfg, args.output_dir, notes=notes, make_plots=not args.no_plots)
    t = report["test"]
    print(
        f"{t['configuration']}: validation macro-F1 "
        f"{report['models'][t['configuration']]['validation']['macro_f1']:.3f}, "
        f"test macro-F1 {t['macro_f1']:.3f} (held-out template families)"
    )
    print(f"saved model to {report['artifacts']['model_dir']}")
    return 0


def cmd_nlp_compare(args: argparse.Namespace) -> int:
    from sepsis_synth.nlp_experiment import PRESETS, comparison_table, run_nlp_experiment, with_seed

    cfg = with_seed(PRESETS[args.preset], args.seed)
    if args.n_notes:
        cfg = replace(cfg, text=replace(cfg.text, n_notes=args.n_notes))
    notes = _load_notes(args.input, cfg.text.n_notes, args.seed) if args.input else None
    report = run_nlp_experiment(
        cfg, args.output_dir, notes=notes, make_plots=not args.no_plots, verbose=args.verbose
    )
    table = comparison_table(report)
    cols = ["val_macro_f1", "val_accuracy", "cv_grouped_macro_f1", "cv_random_macro_f1"]
    print(table[cols].sort_values("val_macro_f1", ascending=False).round(3).to_string())
    t, g = report["test"], report["template_generalisation"]
    print(
        f"\nselected {t['configuration']}; test macro-F1 {t['macro_f1']:.3f}, accuracy "
        f"{t['accuracy']:.3f}\ntemplate gap on {g['n_probe_notes']} probe notes: held-out "
        f"{g['held_out_families_probe_macro_f1']:.3f} vs familiar "
        f"{g['familiar_templates_probe_macro_f1']:.3f} (gap {g['gap']:+.3f})"
    )
    print(f"report: {Path(args.output_dir) / 'nlp_report.json'}")
    return 0


def cmd_classify_text(args: argparse.Namespace) -> int:
    from sepsis_synth.nlp_models import load_text_model

    pipe, meta = load_text_model(args.model_dir)
    texts, df = _texts(args)
    texts = ["" if not isinstance(t, str) else t for t in texts]
    pred = pipe.predict(texts)
    if df is None:
        print(
            f"category: {pred[0]}  (model {meta.get('configuration')}; note category, "
            "not a diagnosis)"
        )
    else:
        out = df.assign(predicted_category=pred)
        if args.output:
            write_csv(out, args.output)
            print(f"wrote {len(out)} predictions to {args.output}")
        print(out["predicted_category"].value_counts().to_string())
    return 0


def cmd_extract_concepts(args: argparse.Namespace) -> int:
    from sepsis_synth.concepts import extract_concepts

    texts, df = _texts(args)
    rows = []
    for i, t in enumerate(texts):
        for m in extract_concepts(t, window=args.window):
            rows.append({"row": i, **m.to_dict()})
    if df is None:
        for r in rows:
            print(f"{r['concept']:<24} {r['status']:<10} '{r['text']}'")
        if not rows:
            print("no concept mentions found")
    else:
        res = pd.DataFrame(rows, columns=["row", "concept", "status", "text", "start", "end"])
        print(
            res.pivot_table(
                index="concept", columns="status", values="row", aggfunc="size", fill_value=0
            ).to_string()
            if len(res)
            else "no concept mentions found"
        )
        if args.output:
            write_csv(res, args.output)
    if args.output and df is None:
        write_json(to_jsonable(rows), args.output)
    print("(concept mentions in text, not diagnoses)")
    return 0


def cmd_multimodal(args: argparse.Namespace) -> int:
    from sepsis_synth.multimodal import MultimodalConfig, run_multimodal

    cfg = MultimodalConfig(seed=args.seed)
    cfg = replace(
        cfg,
        generator=replace(
            cfg.generator, seed=args.seed, n_patients=args.n_patients or cfg.generator.n_patients
        ),
    )
    obs = read_csv(args.input) if args.input else None
    rep = run_multimodal(cfg, args.output_dir, observations=obs, make_plots=not args.no_plots)
    for view, r in rep["results"].items():
        auprc, auroc = (_fmt(r["test"][m]) for m in ("auprc", "auroc"))
        print(f"{view:<11} test AUPRC {auprc}  AUROC {auroc}")
    print(rep["caveat"])
    return 0


def _fmt(value) -> str:
    return "n/a (one class)" if value is None else f"{value:.3f}"


def add_nlp_parsers(sub) -> None:
    def text_io(p, output_help: str = "optional output file") -> None:
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--text", help="a single text")
        g.add_argument("--input", help="CSV with a text column")
        p.add_argument("--column", default=DEFAULT_TEXT_COLUMN)
        p.add_argument("--output", help=output_help)

    p = sub.add_parser("generate-notes", help="generate synthetic clinical-style notes")
    p.add_argument("--kind", choices=("standalone", "patient"), default="standalone")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-notes", type=int, default=3000)
    p.add_argument("--ambiguous-fraction", type=float, default=0.12)
    p.add_argument("--abbreviation-prob", type=float, default=0.3)
    p.add_argument("--misspelling-prob", type=float, default=0.04)
    p.add_argument("--cross-class-prob", type=float, default=0.2)
    p.add_argument("--max-extra-sentences", type=int, default=2)
    p.add_argument("--input", help="observation CSV (patient kind); generated if omitted")
    p.add_argument("--n-patients", type=int, default=50)
    p.add_argument("--hours", type=int, default=48)
    p.add_argument("--interval-hours", type=int, default=8)
    p.add_argument("--note-prob", type=float, default=0.75)
    p.set_defaults(func=cmd_generate_notes)

    def prep_flags(p) -> None:
        p.add_argument(
            "--no-abbreviations", action="store_true", help="disable abbreviation expansion"
        )
        p.add_argument("--keep-stopwords", action="store_true")

    p = sub.add_parser("preprocess-text", help="show preprocessing stages / vocabulary stats")
    text_io(p, "JSON output")
    p.add_argument("--top", type=int, default=20)
    prep_flags(p)
    p.set_defaults(func=cmd_preprocess_text)

    p = sub.add_parser("train-nlp", help="train and save one text classifier")
    p.add_argument("--input", help="notes CSV (text, category, family); generated if omitted")
    p.add_argument("--algorithm", choices=NLP_ALGORITHMS, default="logistic_regression")
    p.add_argument("--representation", choices=REPRESENTATIONS, default="tfidf_bigram")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--n-notes", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plots", action="store_true")
    prep_flags(p)
    p.set_defaults(func=cmd_train_nlp)

    p = sub.add_parser("nlp-compare", help="compare 4 classifiers x 4 representations")
    p.add_argument("--preset", choices=("quick", "extended"), default="quick")
    p.add_argument("--input", help="notes CSV; generated if omitted")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--n-notes", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_nlp_compare)

    p = sub.add_parser("classify-text", help="classify text with a saved text model")
    p.add_argument("--model-dir", required=True)
    text_io(p, "CSV of predictions")
    p.set_defaults(func=cmd_classify_text)

    p = sub.add_parser("extract-concepts", help="rule-based concept mentions with status")
    text_io(p, "CSV (with --input) or JSON (with --text)")
    p.add_argument("--window", type=int, default=5, help="negation/history look-back tokens")
    p.set_defaults(func=cmd_extract_concepts)

    p = sub.add_parser("multimodal", help="structured vs text vs combined (same split)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--input", help="observation CSV; generated if omitted")
    p.add_argument("--n-patients", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plots", action="store_true")
    p.set_defaults(func=cmd_multimodal)
