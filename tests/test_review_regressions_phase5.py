"""Regression tests for the Phase 5 independent review findings (each reproduced first)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import GeneratorConfig, generate_dataset
from sepsis_synth.concepts import evaluate_extraction, extract_concepts
from sepsis_synth.config import PATIENT_ID, TIMESTAMP
from sepsis_synth.multimodal import (
    HAS_NOTE,
    NOTE_TIME,
    MultimodalConfig,
    build_multimodal_frame,
    make_view_pipeline,
)
from sepsis_synth.nlp_experiment import NLPExperimentConfig, family_split, run_nlp_experiment
from sepsis_synth.text_generator import (
    FAMILIES,
    PatientNoteConfig,
    TextGeneratorConfig,
    align_notes,
    generate_patient_notes,
    generate_text_dataset,
)
from sepsis_synth.text_preprocessing import TextPreprocessConfig, TextPreprocessor

T0 = pd.Timestamp("2025-01-01")


def _h(h: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(hours=h)


def pairs(text):
    return [(m.concept, m.status) for m in extract_concepts(text)]


# Finding 1: align_notes ignored non-default indexes (lost notes or attached future notes).
@pytest.mark.parametrize(
    "transform",
    [
        lambda f: f.set_axis([10, 11, 12]),
        lambda f: f.iloc[::-1],
        lambda f: f.rename_axis("row_id"),
        lambda f: f.set_axis([5, 5, 5]),
    ],
)
def test_align_notes_any_index(transform):
    frame = pd.DataFrame({PATIENT_ID: ["A"] * 3, TIMESTAMP: [_h(0), _h(5), _h(10)]})
    notes = pd.DataFrame(
        {PATIENT_ID: ["A"] * 3, TIMESTAMP: [_h(0), _h(5), _h(10)], "text": ["n0", "n5", "n10"]}
    )
    f = transform(frame)
    text, when = align_notes(f, notes, return_note_time=True)
    expected = {_h(0): "n0", _h(5): "n5", _h(10): "n10"}
    assert text.tolist() == [expected[t] for t in f[TIMESTAMP]]
    assert (when.to_numpy() <= f[TIMESTAMP].to_numpy()).all()
    assert text.index.equals(f.index)


# Finding 3: identical ambiguous templates must never straddle splits; no wording shortcut.
@pytest.mark.parametrize("seed", range(20))
def test_ambiguous_families_share_a_split(seed):
    notes = generate_text_dataset(TextGeneratorConfig(n_notes=600, seed=1))
    split = family_split(notes["family"], notes["category"], (5, 2, 2), seed)
    amb = {f for f, v in FAMILIES.items() if v[2]}
    homes = {k for k, fams in split.items() if amb & set(fams)}
    assert len(homes) == 1
    assert amb <= set(split[homes.pop()])
    for fams in split.values():  # still 5/2/2 per category
        assert len(fams) in (15, 6)


def test_ambiguous_families_use_shared_vocabulary():
    df = generate_text_dataset(TextGeneratorConfig(n_notes=6000, seed=2, ambiguous_fraction=1.0))
    sentences = {
        f: set(df.loc[df["family"] == f, "text"].str.split(".").str[0].str.lower())
        for f in ("I6", "N6")
    }
    # With shared pools, the two families' first sentences come from the same set.
    jacc = len(sentences["I6"] & sentences["N6"]) / len(sentences["I6"] | sentences["N6"])
    assert jacc > 0.6


# Finding 4: R6 ("ambiguous") no longer contains a normal-observations sentence.
def test_r6_has_no_obs_sentence():
    assert "{obs}" not in FAMILIES["R6"][1]


# Findings 5-7: negation scope, pseudo-negation, negation over history, "non-febrile".
@pytest.mark.parametrize(
    "text,expected",
    [
        ("Patient not quite right, deteriorating.", [("general_deterioration", "affirmed")]),
        (
            "Denies fever, tachycardic and hypotensive.",
            [("fever", "negated"), ("cardiovascular", "affirmed"), ("cardiovascular", "affirmed")],
        ),
        ("Known COPD, new wheeze.", [("respiratory", "affirmed")]),
        ("No history of fever.", [("fever", "negated")]),
        ("Had no fever overnight.", [("fever", "negated")]),
        ("non-febrile, tachycardic", [("fever", "negated"), ("cardiovascular", "affirmed")]),
        ("had chest pain on last admission", [("cardiovascular", "historical")]),
    ],
)
def test_negation_and_history_scope(text, expected):
    assert pairs(text) == expected


# Finding 8: gold and lexicon agree (no systematic false positives from slot phrases).
def test_gold_lexicon_consistency():
    df = generate_text_dataset(TextGeneratorConfig(n_notes=3000, seed=42, misspelling_prob=0.0))
    ev = evaluate_extraction([extract_concepts(t) for t in df["text"]], df["gold_mentions"])
    assert ev["micro"]["precision"] > 0.99
    assert ev["micro"]["recall"] > 0.99
    assert not ev["status_confusions"]


# Finding 9: extraction evaluated on all notes, so every status has support.
def test_extraction_scored_on_all_notes():
    cfg = NLPExperimentConfig(
        text=TextGeneratorConfig(n_notes=600, seed=42),
        algorithms=("complement_nb",),
        representations=("bow_unigram",),
        cv_folds=2,
    )
    r = run_nlp_experiment(cfg)
    ce = r["concept_extraction_test"]
    assert ce["n_notes"] == 600
    assert all(ce["by_status"][s]["support"] > 0 for s in ("affirmed", "negated", "historical"))
    lc = r["leakage_checks"]
    for k in ("note_overlap_train_validation", "note_overlap_train_test"):
        assert k in lc


# Finding 10: notes are prefix-stable even with irregular (dropped) observation rows.
def test_patient_notes_prefix_stable_with_irregular_rows():
    obs = generate_dataset(GeneratorConfig(n_patients=15, hours=30, seed=3)).observations
    rng = np.random.default_rng(0)
    obs = obs[rng.random(len(obs)) > 0.3]
    full = generate_patient_notes(obs, PatientNoteConfig(interval_hours=3))
    for cut_h in (5, 13, 24):
        cut = obs[TIMESTAMP].min() + pd.Timedelta(hours=cut_h)
        trunc = generate_patient_notes(
            obs[obs[TIMESTAMP] <= cut], PatientNoteConfig(interval_hours=3)
        )
        early = full[full[TIMESTAMP] <= cut].reset_index(drop=True)
        pd.testing.assert_frame_equal(early, trunc[trunc[TIMESTAMP] <= cut].reset_index(drop=True))


# Finding 11: text-only view uses note content only (no note-presence indicator).
def test_text_view_excludes_has_note():
    cfg = MultimodalConfig(generator=GeneratorConfig(n_patients=20, hours=24, seed=1))
    obs = generate_dataset(cfg.generator).observations
    frame, _, cols = build_multimodal_frame(obs, cfg)
    text = make_view_pipeline("text", cols, cfg)
    combined = make_view_pipeline("combined", cols, cfg)
    names = lambda p: [n for n, *_ in p.named_steps["features"].transformers]  # noqa: E731
    assert "has_note" not in names(text)
    assert "has_note" in names(combined)
    assert (
        frame.loc[frame[HAS_NOTE] == 1, NOTE_TIME] <= frame.loc[frame[HAS_NOTE] == 1, TIMESTAMP]
    ).all()
    assert frame.loc[frame[HAS_NOTE] == 0, NOTE_TIME].isna().all()


# Finding 12: history cues survive stop-word removal, even with a custom list.
def test_history_cues_not_removed():
    assert TextPreprocessor()("had pneumonia")[:1] == ["had"]
    custom = TextPreprocessor(
        TextPreprocessConfig(stopwords=frozenset({"history", "known", "the"}))
    )
    assert custom("the known history") == ["known", "history"]


# Follow-up to finding 3: grouped CV inside training also keeps ambiguous families linked.
def test_grouped_cv_links_ambiguous_families():
    from sklearn.model_selection import StratifiedGroupKFold

    from sepsis_synth.nlp_experiment import AMBIGUOUS_GROUP, cv_groups

    notes = generate_text_dataset(TextGeneratorConfig(n_notes=1500, seed=4, ambiguous_fraction=0.3))
    groups = cv_groups(notes["family"])
    assert set(groups[notes["family"].isin(["R6", "I6", "N6"])]) == {AMBIGUOUS_GROUP}
    clear = ~notes["family"].isin(["R6", "I6", "N6"])
    assert (groups[clear] == notes["family"][clear]).all()
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0)
    for a, b in cv.split(notes["text"], notes["category"], groups):
        fa = set(notes["family"].iloc[a]) & {"I6", "N6"}
        fb = set(notes["family"].iloc[b]) & {"I6", "N6"}
        assert not (fa and fb)
