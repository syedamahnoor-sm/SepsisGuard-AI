"""NLP explanations: exact n-gram contributions, concept separation, multimodal blocks."""

from __future__ import annotations

import numpy as np
import pytest

from sepsis_synth.explain_text import (
    explain_note,
    global_text_importance,
    multimodal_contributions,
)
from sepsis_synth.nlp_models import NLP_ALGORITHMS, make_text_pipeline
from sepsis_synth.text_generator import TextGeneratorConfig, generate_text_dataset

PROBE = "Pt febrile with rigors, no chest pain. Hx of pneumonia. Zorbex noted."


@pytest.fixture(scope="module")
def notes():
    return generate_text_dataset(TextGeneratorConfig(n_notes=500, seed=3))


@pytest.fixture(scope="module")
def pipes(notes):
    return {
        (a, r): make_text_pipeline(a, r, 3).fit(notes["text"], notes["category"])
        for a in NLP_ALGORITHMS
        for r in ("bow_bigram", "tfidf_unigram")
    }


@pytest.mark.parametrize("algo", NLP_ALGORITHMS)
@pytest.mark.parametrize("rep", ["bow_bigram", "tfidf_unigram"])
def test_note_contributions_add_up_and_match_prediction(algo, rep, pipes, notes):
    pipe = pipes[(algo, rep)]
    for text in [PROBE, *notes["text"].iloc[:5]]:
        r = explain_note(pipe, text)
        assert r["additivity_error"] < 1e-8
        assert r["predicted_category"] == pipe.predict([text])[0]
        scores = r["class_scores"]
        assert max(scores, key=scores.get) == r["predicted_category"]
        assert r["margin"] >= 0
        mags = [abs(t["contribution_to_margin"]) for t in r["influential_terms"]]
        assert mags == sorted(mags, reverse=True)
        vocab = pipe.named_steps["vec"].vocabulary_
        assert all(t["term"] in vocab for t in r["influential_terms"])


def test_concepts_are_kept_separate_from_classifier_features(pipes):
    r = explain_note(pipes[("logistic_regression", "tfidf_unigram")], PROBE)
    concepts = {(c["concept"], c["status"]) for c in r["extracted_concepts"]}
    assert ("cardiovascular", "negated") in concepts
    assert ("infection_concern", "historical") in concepts
    assert "zorbex" in r["out_of_vocabulary_terms"]
    assert all("term" in t and "concept" not in t for t in r["influential_terms"])
    assert "not what the classifier used" in r["note"] and "diagnosis" in r["note"]
    assert r["preprocessing"]["final"]


def test_empty_and_non_string_notes(pipes):
    pipe = pipes[("multinomial_nb", "bow_bigram")]
    for text in ("", None, float("nan")):
        r = explain_note(pipe, text)
        assert r["influential_terms"] == [] and r["n_terms_in_vocabulary"] == 0
        assert r["additivity_error"] < 1e-8


def test_global_text_importance(pipes):
    g = global_text_importance(pipes[("logistic_regression", "bow_bigram")], top=5)
    assert set(g["per_class"]) == {"infection_concern", "non_infectious_concern", "routine"}
    assert all(len(v) == 5 for v in g["per_class"].values())
    assert g["n_bigrams"] > 0 and g["vocabulary_size"] > g["n_bigrams"]


def test_multimodal_block_contributions_are_exact(xai_data):
    from sepsis_synth.config import LABEL, PATIENT_ID
    from sepsis_synth.multimodal import MultimodalConfig, build_multimodal_frame, make_view_pipeline

    cfg = MultimodalConfig(seed=5)
    frame, _, cols = build_multimodal_frame(xai_data.observations, cfg)
    train_ids = set(xai_data.splits.train[PATIENT_ID])
    tr = frame[frame[PATIENT_ID].isin(train_ids)]
    te = frame[~frame[PATIENT_ID].isin(train_ids)]
    pipe = make_view_pipeline("combined", cols, cfg).fit(tr, tr[LABEL])
    c = multimodal_contributions(pipe, tr, te)
    assert {"num", "txt", "base", "score"} <= set(c.columns)
    blocks = [k for k in c.columns if k not in ("base", "score")]
    np.testing.assert_allclose(c["base"] + c[blocks].sum(axis=1), c["score"], atol=1e-8)
    np.testing.assert_allclose(c["score"], pipe.decision_function(te), atol=1e-8)
