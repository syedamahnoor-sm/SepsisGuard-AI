"""Phase 5: text preprocessing (normalisation, tokens, negation, abbreviations, n-grams)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from sepsis_synth.text_preprocessing import (
    NEGATION_WORDS,
    STOP_WORDS,
    NgramAnalyzer,
    TextPreprocessConfig,
    TextPreprocessor,
    ngrams,
    normalize,
    preprocess_stages,
    tokenize,
    vocabulary_analysis,
)


def test_normalize_lowercase_whitespace_unicode():
    assert normalize("  Pt\tFEBRILE \n\n now ") == "pt febrile now"
    assert normalize("Temp\u00a038.5 \u2013 rising") == "temp 38.5 - rising"
    assert normalize("ABC", lowercase=False) == "ABC"


def test_tokenize_numbers_slashes_and_boundaries():
    assert tokenize("temp 38.5, hr 112; c/o sob!") == [
        "temp",
        "38.5",
        ".",
        "hr",
        "112",
        ".",
        "c/o",
        "sob",
        ".",
    ]
    assert tokenize("w/o pain") == ["w/o", "pain"]
    assert tokenize("((??))") == [".", "."]


@pytest.mark.parametrize("value", [None, float("nan"), np.nan, "", "   ", "...", object()])
def test_empty_and_missing_inputs(value):
    pre = TextPreprocessor()
    assert pre(value) == []
    assert NgramAnalyzer((1, 2))(value) == []


def test_numeric_input_is_text():
    assert TextPreprocessor()(38.5) == ["38.5"]


def test_negations_never_removed():
    assert NEGATION_WORDS.isdisjoint(STOP_WORDS)
    toks = TextPreprocessor()("No fever, not confused, without pain and denies cough")
    for w in ("no", "not", "without", "denies"):
        assert w in toks
    assert "and" not in toks


def test_negation_cannot_be_configured_as_stopword():
    with pytest.raises(ValueError):
        TextPreprocessConfig(extra_stopwords=("no",))


def test_abbreviation_expansion_configurable():
    on = TextPreprocessor()("Pt c/o SOB, hx of UTI")
    assert on[:4] == ["patient", "complains", "shortness", "breath"]
    assert "history" in on
    off = TextPreprocessor(TextPreprocessConfig(expand_abbreviations=False))("Pt c/o SOB")
    assert off == ["pt", "c/o", "sob"]
    custom = TextPreprocessor(TextPreprocessConfig(abbreviations={"uti": "urinary infection"}))
    assert custom("hx UTI") == ["hx", "urinary", "infection"]


def test_stopwords_optional_and_numbers_optional():
    keep = TextPreprocessor(TextPreprocessConfig(remove_stopwords=False))("the patient is well")
    assert keep == ["the", "patient", "is", "well"]
    nonum = TextPreprocessor(TextPreprocessConfig(keep_numbers=False))("temp 38.5")
    assert nonum == ["temperature"]


def test_bigrams_do_not_cross_clauses():
    grams = NgramAnalyzer((1, 2))("No fever. Cough present")
    assert "no fever" in grams and "cough present" in grams
    assert "fever cough" not in grams
    assert ngrams(["a", ".", "b", "c"], 2) == ["b c"]
    with pytest.raises(ValueError):
        ngrams(["a"], 0)
    with pytest.raises(ValueError):
        NgramAnalyzer((2, 1))


def test_analyzer_is_picklable():
    a = NgramAnalyzer((1, 2))
    b = pickle.loads(pickle.dumps(a))
    assert a("No fever. SOB") == b("No fever. SOB")


def test_stage_by_stage_example():
    st = preprocess_stages("Pt c/o SOB; denies CP.")
    assert st["raw"] == "Pt c/o SOB; denies CP."
    assert st["normalized"] == "pt c/o sob; denies cp."
    assert st["tokens"][:3] == ["pt", "c/o", "sob"]
    assert st["expanded"][:4] == ["patient", "complains", "of", "shortness"]
    assert "of" not in st["final"]
    assert "denies cp" in st["bigrams"]
    assert "breath denies" not in st["bigrams"]


def test_vocabulary_analysis_counts():
    out = vocabulary_analysis(["no fever", "fever and cough", "", None])
    assert out["n_documents"] == 4
    assert out["n_empty_documents"] == 2
    assert dict(out["top_unigrams"])["fever"] == 2
    assert out["vocabulary_size"] == 3
    assert vocabulary_analysis([])["mean_tokens_per_document"] is None


def test_min_token_length_validation():
    with pytest.raises(ValueError):
        TextPreprocessConfig(min_token_length=0)
