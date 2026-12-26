"""Phase 5: end-to-end NLP experiment, multimodal integration, reports and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from sepsis_synth import GeneratorConfig, generate_dataset
from sepsis_synth.cli import main
from sepsis_synth.config import LABEL, PATIENT_ID, TIMESTAMP
from sepsis_synth.multimodal import (
    HAS_NOTE,
    NOTE_COLUMN,
    VIEWS,
    MultimodalConfig,
    build_multimodal_frame,
    make_view_pipeline,
    run_multimodal,
)
from sepsis_synth.nlp_experiment import (
    NLPExperimentConfig,
    comparison_table,
    run_nlp_experiment,
)
from sepsis_synth.text_generator import TextGeneratorConfig, generate_text_dataset

SMALL = NLPExperimentConfig(
    name="test",
    text=TextGeneratorConfig(n_notes=900, seed=3),
    algorithms=("complement_nb", "logistic_regression"),
    representations=("bow_unigram", "tfidf_bigram"),
    cv_folds=3,
    seed=3,
)


@pytest.fixture(scope="module")
def nlp_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("nlp")
    return run_nlp_experiment(SMALL, out), out


def test_report_structure(nlp_run):
    r, out = nlp_run
    assert r["schema_version"] == "5.0"
    assert "not sepsis diagnoses" in r["task"]["note"]
    assert "PhysioNet" in r["disclaimer"]
    assert len(r["models"]) == 4
    assert r["selection"]["selected"] in r["models"]
    assert r["test"]["configuration"] == r["selection"]["selected"]
    for key in (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "per_class",
        "confusion_matrix",
        "fit_seconds",
        "predict_ms_per_1000",
    ):
        assert key in r["test"]
    saved = json.loads((out / "nlp_report.json").read_text())
    assert saved["selection"]["selected"] == r["selection"]["selected"]
    assert (out / "nlp_model_comparison.csv").exists()
    assert (out / "text_model" / "text_model.joblib").exists()
    for p in r["artifacts"]["plots"]:
        assert Path(p).exists() and Path(p).stat().st_size > 5000


def test_selection_uses_validation_not_test(nlp_run):
    r, _ = nlp_run
    best_val = max(m["validation"]["macro_f1"] for m in r["models"].values())
    chosen = r["models"][r["selection"]["selected"]]["validation"]["macro_f1"]
    assert chosen >= best_val - SMALL.selection_tolerance
    assert r["leakage_checks"]["test_evaluations"] == 1


def test_template_isolation_in_report(nlp_run):
    r, _ = nlp_run
    lc = r["leakage_checks"]
    assert lc["family_overlap_train_validation"] == 0
    assert lc["family_overlap_train_test"] == 0
    assert lc["family_overlap_validation_test"] == 0
    fams = r["data"]["families"]
    assert len(fams["train"]) == 15 and len(fams["validation"]) == 6 and len(fams["test"]) == 6
    tg = r["template_generalisation"]
    assert tg["gap"] == pytest.approx(
        tg["familiar_templates_probe_macro_f1"] - tg["held_out_families_probe_macro_f1"]
    )
    # both scores are computed on the very same probe notes, drawn from the test families
    assert tg["familiar_templates_report"]["n"] == tg["held_out_probe_report"]["n"]
    assert tg["n_probe_notes"] == tg["held_out_probe_report"]["n"]
    assert tg["n_probe_notes"] < r["data"]["split_sizes"]["test"]


def test_error_analysis_and_exploration(nlp_run):
    r, _ = nlp_run
    ea = r["error_analysis"]
    for k in (
        "negated_symptoms",
        "historical_symptoms",
        "ambiguous_notes",
        "unseen_vocabulary",
        "abbreviations",
        "misspellings",
    ):
        assert "n" in ea[k]
    assert ea["overall"]["n"] == r["data"]["split_sizes"]["test"]
    ex = r["exploratory"]
    assert set(ex["class_distribution"]) == {
        "routine",
        "infection_concern",
        "non_infectious_concern",
    }
    assert all(0 < v < 1 for v in ex["vocabulary_jaccard_overlap"].values())
    assert r["concept_extraction_test"]["micro"]["f1"] > 0.8
    assert r["preprocessing_examples"][0]["bigrams"]


def test_comparison_table(nlp_run):
    t = comparison_table(nlp_run[0])
    assert len(t) == 4
    assert {"val_macro_f1", "cv_grouped_macro_f1", "cv_random_macro_f1"} <= set(t.columns)


def test_experiment_reproducible():
    cfg = NLPExperimentConfig(
        text=TextGeneratorConfig(n_notes=600, seed=1),
        algorithms=("linear_svm",),
        representations=("tfidf_unigram",),
        cv_folds=3,
        seed=1,
    )
    a = run_nlp_experiment(cfg)
    b = run_nlp_experiment(cfg)
    assert a["test"]["confusion_matrix"] == b["test"]["confusion_matrix"]
    assert a["models"]["linear_svm|tfidf_unigram"]["cv_family_grouped_macro_f1"] == pytest.approx(
        b["models"]["linear_svm|tfidf_unigram"]["cv_family_grouped_macro_f1"]
    )


def test_experiment_accepts_external_notes_and_validates():
    notes = generate_text_dataset(TextGeneratorConfig(n_notes=500, seed=2))
    cfg = NLPExperimentConfig(
        algorithms=("complement_nb",), representations=("bow_unigram",), cv_folds=2
    )
    r = run_nlp_experiment(cfg, notes=notes.drop(columns=["gold_mentions", "ambiguous"]))
    assert r["concept_extraction_test"] is None
    with pytest.raises(KeyError):
        run_nlp_experiment(cfg, notes=notes.drop(columns=["family"]))
    with pytest.raises(ValueError):
        NLPExperimentConfig(algorithms=("bert",))


# --- multimodal ----------------------------------------------------------------------------

MM = MultimodalConfig(
    generator=GeneratorConfig(n_patients=60, hours=36, seed=4, deterioration_fraction=0.4)
)


@pytest.fixture(scope="module")
def mm_report(tmp_path_factory):
    out = tmp_path_factory.mktemp("mm")
    return run_multimodal(MM, out), out


def test_multimodal_frame_alignment_and_missing_notes():
    obs = generate_dataset(MM.generator).observations
    frame, notes, cols = build_multimodal_frame(obs, MM)
    assert NOTE_COLUMN not in cols and HAS_NOTE not in cols and LABEL not in cols
    assert 0 < frame[HAS_NOTE].mean() < 1
    assert (frame.loc[frame[HAS_NOTE] == 0, NOTE_COLUMN] == "").all()
    # every attached note was written at or before the row time
    first = notes.groupby([PATIENT_ID, "text"])[TIMESTAMP].min()
    with_note = frame[frame[HAS_NOTE] == 1]
    t_first = first.reindex(
        pd.MultiIndex.from_arrays([with_note[PATIENT_ID], with_note[NOTE_COLUMN]])
    ).to_numpy()
    assert (t_first <= with_note[TIMESTAMP].to_numpy()).all()


def test_multimodal_report(mm_report):
    r, out = mm_report
    assert set(r["results"]) == set(VIEWS)
    lc = r["leakage_checks"]
    assert lc["patient_overlap"] == 0 and lc["notes_from_future"] == 0
    assert "not independent" in r["caveat"]
    for v in VIEWS:
        assert 0 <= r["results"][v]["test"]["auprc"] <= 1
    assert r["results"]["text"]["text_vocabulary_size"] > 0
    assert (out / "multimodal_report.json").exists()
    assert (out / "patient_notes.csv").exists()


def test_multimodal_text_vectorizer_fit_on_train_only():
    obs = generate_dataset(MM.generator).observations
    frame, _, cols = build_multimodal_frame(obs, MM)
    pids = sorted(frame[PATIENT_ID].unique())
    tr = frame[frame[PATIENT_ID].isin(pids[:30])]
    pipe = make_view_pipeline("text", cols, MM).fit(tr, tr[LABEL])
    vocab = pipe.named_steps["features"].named_transformers_["txt"].vocabulary_
    pipe2 = make_view_pipeline("text", cols, MM).fit(frame, frame[LABEL])
    vocab2 = pipe2.named_steps["features"].named_transformers_["txt"].vocabulary_
    assert vocab != vocab2
    with pytest.raises(ValueError):
        make_view_pipeline("audio", cols, MM)


# --- CLI ----------------------------------------------------------------------------------


def test_cli_nlp_workflow(tmp_path, capsys):
    notes = tmp_path / "notes.csv"
    assert main(["generate-notes", "--output", str(notes), "--n-notes", "700", "--seed", "5"]) == 0
    df = pd.read_csv(notes)
    assert len(df) == 700 and {"text", "category", "family"} <= set(df.columns)
    assert (
        main(
            [
                "generate-notes",
                "--kind",
                "patient",
                "--n-patients",
                "5",
                "--hours",
                "24",
                "--output",
                str(tmp_path / "p.csv"),
            ]
        )
        == 0
    )
    assert main(["preprocess-text", "--text", "Pt c/o SOB, no fever"]) == 0
    assert "shortness" in capsys.readouterr().out
    assert (
        main(["preprocess-text", "--input", str(notes), "--output", str(tmp_path / "v.json")]) == 0
    )
    assert (
        main(
            [
                "train-nlp",
                "--input",
                str(notes),
                "--algorithm",
                "complement_nb",
                "--representation",
                "bow_unigram",
                "--output-dir",
                str(tmp_path / "m"),
                "--no-plots",
            ]
        )
        == 0
    )
    model = tmp_path / "m" / "text_model"
    assert (
        main(
            [
                "classify-text",
                "--model-dir",
                str(model),
                "--text",
                "Febrile with rigors, cultures sent",
            ]
        )
        == 0
    )
    assert "not a diagnosis" in capsys.readouterr().out
    assert (
        main(
            [
                "classify-text",
                "--model-dir",
                str(model),
                "--input",
                str(notes),
                "--output",
                str(tmp_path / "pred.csv"),
            ]
        )
        == 0
    )
    assert len(pd.read_csv(tmp_path / "pred.csv")) == 700
    assert main(["extract-concepts", "--text", "No fever. Hx of pneumonia."]) == 0
    out = capsys.readouterr().out
    assert "negated" in out and "historical" in out
    assert (
        main(["extract-concepts", "--input", str(notes), "--output", str(tmp_path / "c.csv")]) == 0
    )
    assert main(["classify-text", "--model-dir", str(tmp_path / "none"), "--text", "x"]) == 2
    assert main(["preprocess-text", "--input", str(notes), "--column", "nope"]) == 2


def test_cli_compare_and_multimodal(tmp_path, capsys):
    assert (
        main(["nlp-compare", "--n-notes", "600", "--output-dir", str(tmp_path / "c"), "--no-plots"])
        == 0
    )
    assert "selected" in capsys.readouterr().out
    assert (tmp_path / "c" / "nlp_report.json").exists()
    assert (
        main(
            ["multimodal", "--n-patients", "40", "--output-dir", str(tmp_path / "mm"), "--no-plots"]
        )
        == 0
    )
    assert "not independent" in capsys.readouterr().out


def test_existing_commands_still_registered():
    from sepsis_synth.cli import build_parser

    sub = next(a for a in build_parser()._actions if a.dest == "command")
    for name in (
        "generate",
        "validate",
        "features",
        "train",
        "demo",
        "experiment",
        "train-model",
        "predict",
        "cluster",
        "unsupervised",
        "generate-notes",
        "nlp-compare",
        "multimodal",
    ):
        assert name in sub.choices
