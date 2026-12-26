"""Phase 5: rule-based concept extraction with negation and history."""

from __future__ import annotations

import pytest

from sepsis_synth.concepts import Mention, evaluate_extraction, extract_concepts
from sepsis_synth.text_generator import TextGeneratorConfig, generate_text_dataset


def pairs(text, **kw):
    return [(m.concept, m.status) for m in extract_concepts(text, **kw)]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Pt febrile", [("fever", "affirmed")]),
        ("No fever", [("fever", "negated")]),
        ("Afebrile", [("fever", "negated")]),
        ("denies chest pain", [("cardiovascular", "negated")]),
        ("without SOB", [("respiratory", "negated")]),
        ("not reporting wheeze", [("respiratory", "negated")]),
        ("rigors absent", [("infection_concern", "negated")]),
        ("History of pneumonia", [("infection_concern", "historical")]),
        ("hx of confusion", [("altered_mental_status", "historical")]),
        ("had palpitations on last admission", [("cardiovascular", "historical")]),
        ("chest pain last week, now resolved", [("cardiovascular", "historical")]),
        ("new confusion", [("altered_mental_status", "affirmed")]),
        ("looks unwell, deteriorating", [("general_deterioration", "affirmed")] * 2),
    ],
)
def test_status_detection(text, expected):
    assert pairs(text) == expected


def test_negation_scope_stops_at_clause_boundary():
    assert pairs("No fever. Tachycardic") == [("fever", "negated"), ("cardiovascular", "affirmed")]
    assert pairs("No fever but new confusion") == [
        ("fever", "negated"),
        ("altered_mental_status", "affirmed"),
    ]
    assert pairs("No cough; febrile") == [("respiratory", "negated"), ("fever", "affirmed")]


def test_negation_window_limit():
    far = "no bleeding seen on the ward round this morning and patient febrile"
    assert pairs(far, window=3) == [("fever", "affirmed")]
    with pytest.raises(ValueError):
        extract_concepts("x", window=0)


def test_longest_match_and_spans():
    ms = extract_concepts("Possible chest infection")
    assert [m.concept for m in ms] == ["infection_concern"]
    m = ms[0]
    assert "possible chest infection"[m.start : m.end] == m.text


@pytest.mark.parametrize("value", [None, "", "   ", float("nan"), 12])
def test_empty_or_missing(value):
    assert extract_concepts(value) == []


def test_known_failure_cases_are_documented():
    # Misspellings outside the lexicon are missed.
    assert pairs("fevre overnight") == []
    # Hedged mentions are treated as affirmed (no uncertainty status).
    assert pairs("query fever") == [("fever", "affirmed")]


def test_evaluate_extraction_against_gold():
    df = generate_text_dataset(TextGeneratorConfig(n_notes=600, seed=9, misspelling_prob=0.0))
    ev = evaluate_extraction([extract_concepts(t) for t in df["text"]], df["gold_mentions"])
    assert ev["n_notes"] == 600
    assert ev["micro"]["f1"] > 0.9
    for s in ("affirmed", "negated", "historical"):
        assert ev["by_status"][s]["support"] > 0


def test_evaluate_extraction_arithmetic():
    pred = [
        [Mention("fever", "negated", "fever", 0, 5)],
        [Mention("fever", "affirmed", "fever", 0, 5)],
    ]
    gold = [[("fever", "negated")], [("fever", "negated"), ("respiratory", "affirmed")]]
    ev = evaluate_extraction(pred, gold)
    assert ev["micro"]["precision"] == pytest.approx(1 / 2)
    assert ev["micro"]["recall"] == pytest.approx(1 / 3)
    assert ev["status_confusions"] == {"gold negated -> predicted affirmed": 1}
    with pytest.raises(ValueError):
        evaluate_extraction(pred, gold[:1])
