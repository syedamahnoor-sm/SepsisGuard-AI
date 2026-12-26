"""Phase 5: synthetic note generation, reproducibility and temporal alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import GeneratorConfig, generate_dataset
from sepsis_synth.config import LABEL, PATIENT_ID, TIMESTAMP
from sepsis_synth.text_generator import (
    FAMILIES,
    NOTE_CATEGORIES,
    PatientNoteConfig,
    TextGeneratorConfig,
    align_notes,
    generate_patient_notes,
    generate_text_dataset,
)


@pytest.fixture(scope="module")
def notes() -> pd.DataFrame:
    return generate_text_dataset(TextGeneratorConfig(n_notes=1500, seed=5))


@pytest.fixture(scope="module")
def cohort():
    return generate_dataset(
        GeneratorConfig(n_patients=12, hours=36, seed=8, deterioration_fraction=0.5)
    )


def test_reproducible_and_seed_sensitive():
    a = generate_text_dataset(TextGeneratorConfig(n_notes=200, seed=1))
    b = generate_text_dataset(TextGeneratorConfig(n_notes=200, seed=1))
    c = generate_text_dataset(TextGeneratorConfig(n_notes=200, seed=2))
    pd.testing.assert_frame_equal(a, b)
    assert not a["text"].equals(c["text"])


@pytest.mark.parametrize("n", [1, 37, 400])
def test_configurable_size(n):
    df = generate_text_dataset(TextGeneratorConfig(n_notes=n, seed=0))
    assert len(df) == n
    assert df["note_id"].is_unique


def test_schema_categories_and_families(notes):
    assert set(notes["category"]) == set(NOTE_CATEGORIES)
    for fam, cat in notes[["family", "category"]].drop_duplicates().itertuples(index=False):
        assert FAMILIES[fam][0] == cat
    assert notes["text"].str.len().gt(0).all()
    # Each category has 9 families, one of them ambiguous.
    for cat in NOTE_CATEGORIES:
        fams = [f for f, v in FAMILIES.items() if v[0] == cat]
        assert len(fams) == 9
        assert sum(FAMILIES[f][2] for f in fams) == 1


def test_labels_are_not_diagnoses(notes):
    assert not any(c == "sepsis" for c in notes["category"])
    assert "routine" in NOTE_CATEGORIES


def test_phenomena_present(notes):
    for col in ("ambiguous", "has_negation", "has_history", "has_abbreviation", "has_misspelling"):
        assert notes[col].any(), col
    # negated fever appears in routine and non-infectious notes (vocabulary overlap)
    neg_fever = notes["gold_mentions"].map(lambda m: ("fever", "negated") in m)
    assert set(notes.loc[neg_fever, "category"]) >= {"routine", "non_infectious_concern"}
    # affirmed fever also appears outside infection notes (transfusion reaction family)
    aff_fever = notes["gold_mentions"].map(lambda m: ("fever", "affirmed") in m)
    assert "non_infectious_concern" in set(notes.loc[aff_fever, "category"])


def test_ambiguous_families_share_structure():
    # Infection and non-infectious ambiguous families have identical templates.
    assert FAMILIES["I6"][1] == FAMILIES["N6"][1]


def test_class_weights_and_imbalance():
    df = generate_text_dataset(
        TextGeneratorConfig(
            n_notes=2000,
            seed=3,
            class_weights={
                "routine": 0.8,
                "infection_concern": 0.15,
                "non_infectious_concern": 0.05,
            },
        )
    )
    share = df["category"].value_counts(normalize=True)
    assert share["routine"] == pytest.approx(0.8, abs=0.03)
    assert share["non_infectious_concern"] == pytest.approx(0.05, abs=0.02)


def test_configurable_noise_levels():
    clean = generate_text_dataset(
        TextGeneratorConfig(
            n_notes=500, seed=4, abbreviation_prob=0.0, misspelling_prob=0.0, max_extra_sentences=0
        )
    )
    assert not clean["has_misspelling"].any()
    noisy = generate_text_dataset(
        TextGeneratorConfig(n_notes=500, seed=4, misspelling_prob=1.0, max_extra_sentences=3)
    )
    assert noisy["has_misspelling"].mean() > 0.3
    assert noisy["n_words"].mean() > clean["n_words"].mean()


def test_vocabulary_override():
    vocab = {"fever": [("zorblax pyrexia", None)]}
    df = generate_text_dataset(TextGeneratorConfig(n_notes=300, seed=1, vocabulary=vocab))
    inf = df[df["family"].isin(["I1", "I3", "I9"])]
    assert inf["text"].str.contains("zorblax", case=False).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_notes": 0},
        {"class_weights": {"routine": 1.0}},
        {"ambiguous_fraction": 1.5},
        {"families": ("ZZ",)},
        {"families": ("R1", "I1")},  # no non-infectious family
        {"vocabulary": {"nonsense": []}},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        TextGeneratorConfig(**kwargs)


# --- time-aligned notes -------------------------------------------------------------------


def test_patient_notes_never_see_label(cohort):
    obs = cohort.observations
    a = generate_patient_notes(obs)
    flipped = obs.assign(**{LABEL: 1 - obs[LABEL]})
    b = generate_patient_notes(flipped)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.columns) == {PATIENT_ID, TIMESTAMP, "text", "n_findings"}


def test_patient_notes_use_only_past_values(cohort):
    """Changing future observations never changes earlier notes."""
    obs = cohort.observations
    full = generate_patient_notes(obs)
    cut = obs[TIMESTAMP].min() + pd.Timedelta(hours=18)
    future_changed = obs.copy()
    late = future_changed[TIMESTAMP] > cut
    future_changed.loc[late, "temperature"] = 41.0
    future_changed.loc[late, "heart_rate"] = 160.0
    changed = generate_patient_notes(future_changed)
    early_a = full[full[TIMESTAMP] <= cut].reset_index(drop=True)
    early_b = changed[changed[TIMESTAMP] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(early_a, early_b)
    # ...and truncating the stay gives the same early notes
    trunc = generate_patient_notes(obs[obs[TIMESTAMP] <= cut])
    pd.testing.assert_frame_equal(early_a, trunc[trunc[TIMESTAMP] <= cut].reset_index(drop=True))


def test_patient_notes_reflect_observations():
    rows = []
    t0 = pd.Timestamp("2025-01-01")
    for h in range(10):
        rows.append(
            {
                PATIENT_ID: "P1",
                TIMESTAMP: t0 + pd.Timedelta(hours=h),
                "temperature": 39.5,
                "heart_rate": 130.0,
                "systolic_bp": 120.0,
                "oxygen_saturation": 97.0,
                "respiratory_rate": 16.0,
                "lactate": np.nan,
            }
        )
    notes = generate_patient_notes(
        pd.DataFrame(rows),
        PatientNoteConfig(
            interval_hours=2,
            note_prob=1.0,
            omit_prob=0.0,
            abbreviation_prob=0.0,
            subjective_prob=0.0,
        ),
    )
    assert len(notes) >= 4
    assert notes["text"].str.contains("febrile").all()
    assert notes["text"].str.contains("tachycardic").all()
    # notes sit on the opportunity grid, at most one look-back window after the last row
    last = pd.DataFrame(rows)[TIMESTAMP].max()
    assert (notes[TIMESTAMP] <= last + pd.Timedelta(hours=PatientNoteConfig().lookback_hours)).all()
    assert (
        (notes[TIMESTAMP] - t0) / pd.Timedelta(hours=1) % 2 == notes[TIMESTAMP].iloc[0].hour % 2
    ).all()


def test_patient_notes_missing_columns_and_missing_notes(cohort):
    with pytest.raises(KeyError):
        generate_patient_notes(cohort.observations.drop(columns=["temperature"]))
    none = generate_patient_notes(cohort.observations, PatientNoteConfig(note_prob=0.0))
    assert none.empty


def test_align_notes_backward_only_with_tolerance():
    t0 = pd.Timestamp("2025-01-01")
    frame = pd.DataFrame(
        {
            PATIENT_ID: ["A"] * 5 + ["B"],
            TIMESTAMP: [t0 + pd.Timedelta(hours=h) for h in (0, 1, 2, 3, 12)]
            + [t0 + pd.Timedelta(hours=2)],
        }
    )
    notes = pd.DataFrame(
        {
            PATIENT_ID: ["A", "A"],
            TIMESTAMP: [t0 + pd.Timedelta(hours=1), t0 + pd.Timedelta(hours=3)],
            "text": ["first", "second"],
        }
    )
    out = align_notes(frame, notes, max_age_hours=4).tolist()
    assert out == ["", "first", "first", "second", "", ""]
    assert align_notes(frame, notes.iloc[:0]).eq("").all()
    with pytest.raises(ValueError):
        align_notes(frame, notes, max_age_hours=0)
