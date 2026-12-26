"""Phase 5: representations, classifiers, metrics, isolation and persistence."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from sepsis_synth.nlp_experiment import family_split
from sepsis_synth.nlp_models import (
    NLP_ALGORITHMS,
    REPRESENTATIONS,
    VectorizerConfig,
    classification_report_dict,
    influential_features,
    load_text_model,
    make_text_pipeline,
    make_vectorizer,
    representation_summary,
    save_text_model,
)
from sepsis_synth.persistence import ArtifactIntegrityError
from sepsis_synth.text_generator import NOTE_CATEGORIES, TextGeneratorConfig, generate_text_dataset


@pytest.fixture(scope="module")
def notes() -> pd.DataFrame:
    return generate_text_dataset(TextGeneratorConfig(n_notes=1200, seed=21))


@pytest.fixture(scope="module")
def split(notes):
    fams = family_split(notes["family"], notes["category"], (5, 2, 2), seed=21)
    return {k: notes[notes["family"].isin(v)] for k, v in fams.items()}


def test_vectorizer_kinds_and_ngrams(notes):
    bow = make_vectorizer(VectorizerConfig.from_name("bow_unigram"))
    tf = make_vectorizer(VectorizerConfig.from_name("tfidf_bigram"))
    assert isinstance(bow, CountVectorizer) and not isinstance(bow, TfidfVectorizer)
    assert isinstance(tf, TfidfVectorizer)
    Xb = bow.fit_transform(notes["text"])
    Xt = tf.fit_transform(notes["text"])
    assert all(" " not in v for v in bow.get_feature_names_out())
    assert any(" " in v for v in tf.get_feature_names_out())
    assert np.issubdtype(Xb.dtype, np.integer)
    assert Xt.max() <= 1.0 + 1e-9


def test_vocabulary_limits_and_df_thresholds(notes):
    small = make_vectorizer(VectorizerConfig(kind="bow", ngram_range=(1, 2), max_features=50))
    small.fit(notes["text"])
    assert len(small.vocabulary_) == 50
    strict = make_vectorizer(
        VectorizerConfig(kind="bow", ngram_range=(1, 1), min_df=50, max_features=None)
    )
    X = strict.fit_transform(notes["text"])
    assert (np.asarray((X > 0).sum(axis=0)).ravel() >= 50).all()
    capped = make_vectorizer(
        VectorizerConfig(kind="bow", ngram_range=(1, 1), max_df=0.2, min_df=1, max_features=None)
    )
    X = capped.fit_transform(notes["text"])
    assert (np.asarray((X > 0).sum(axis=0)).ravel() <= 0.2 * len(notes)).all()


def test_negation_words_in_vocabulary(notes):
    vec = make_vectorizer(VectorizerConfig.from_name("bow_bigram"))
    vec.fit(notes["text"])
    vocab = set(vec.vocabulary_)
    assert {"no", "denies", "without"} <= vocab
    assert "no fever" in vocab


def test_representation_summary(notes):
    vec = make_vectorizer(VectorizerConfig.from_name("tfidf_bigram"))
    X = vec.fit_transform(notes["text"])
    s = representation_summary(vec, X, top=5)
    assert s["vocabulary_size"] == X.shape[1]
    assert 0.9 < s["sparsity"] < 1.0
    assert len(s["most_frequent_terms"]) == 5
    assert len(s["highest_idf_terms"]) == 5
    assert s["n_bigrams"] > 0


@pytest.mark.parametrize("algorithm", NLP_ALGORITHMS)
@pytest.mark.parametrize("representation", ["bow_unigram", "tfidf_bigram"])
def test_all_classifiers_train_and_generalise(split, algorithm, representation):
    pipe = make_text_pipeline(algorithm, representation)
    pipe.fit(split["train"]["text"], split["train"]["category"])
    pred = pipe.predict(split["test"]["text"])
    rep = classification_report_dict(split["test"]["category"], pred, NOTE_CATEGORIES)
    assert rep["macro_f1"] > 0.5  # well above the 0.33 chance level
    assert set(pipe.named_steps["clf"].classes_) == set(NOTE_CATEGORIES)
    feats = influential_features(pipe, top=3)
    assert set(feats) == set(NOTE_CATEGORIES)
    assert all(len(v) == 3 for v in feats.values())


def test_class_imbalance_handling():
    for name, attr, value in [
        ("logistic_regression", "class_weight", "balanced"),
        ("linear_svm", "class_weight", "balanced"),
        ("multinomial_nb", "fit_prior", False),
    ]:
        assert getattr(make_text_pipeline(name).named_steps["clf"], attr) == value


def test_unknown_names_rejected():
    with pytest.raises(ValueError):
        make_text_pipeline("bert")
    with pytest.raises(ValueError):
        VectorizerConfig.from_name("word2vec")
    with pytest.raises(ValueError):
        VectorizerConfig(kind="bow", ngram_range=(1, 3))
    assert set(REPRESENTATIONS) == {"bow_unigram", "bow_bigram", "tfidf_unigram", "tfidf_bigram"}


def test_template_isolation(split):
    tr, va, te = (set(split[k]["family"]) for k in ("train", "validation", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    for k in split:
        assert set(split[k]["category"]) == set(NOTE_CATEGORIES)


def test_family_split_requires_enough_families(notes):
    with pytest.raises(ValueError):
        family_split(notes["family"], notes["category"], (8, 1, 1), seed=0)


def test_vectorizer_fitted_on_training_only(split):
    """No vocabulary entry can exist only in held-out notes."""
    pipe = make_text_pipeline("logistic_regression", "bow_bigram")
    pipe.fit(split["train"]["text"], split["train"]["category"])
    vocab = set(pipe.named_steps["vec"].vocabulary_)
    probe = make_vectorizer(
        VectorizerConfig(kind="bow", ngram_range=(1, 2), min_df=1, max_df=1.0, max_features=None)
    )
    probe.fit(split["train"]["text"])
    assert vocab <= set(probe.vocabulary_)
    probe_test = make_vectorizer(
        VectorizerConfig(kind="bow", ngram_range=(1, 2), min_df=1, max_df=1.0, max_features=None)
    )
    probe_test.fit(split["test"]["text"])
    test_only = set(probe_test.vocabulary_) - set(probe.vocabulary_)
    assert test_only and not (test_only & vocab)


def test_vectorizer_refit_inside_cv_folds(split):
    """In grouped CV each fold's vectorizer sees only its own training families."""
    tr = split["train"].reset_index(drop=True)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    seen = []
    for a, _ in cv.split(tr["text"], tr["category"], tr["family"]):
        pipe = make_text_pipeline("complement_nb", "bow_unigram").fit(
            tr["text"].iloc[a], tr["category"].iloc[a]
        )
        seen.append(set(pipe.named_steps["vec"].vocabulary_))
    assert len({frozenset(s) for s in seen}) == 3
    pred = cross_val_predict(
        make_text_pipeline("complement_nb", "bow_unigram"),
        tr["text"],
        tr["category"],
        groups=tr["family"],
        cv=cv,
    )
    assert len(pred) == len(tr)


def test_metrics_report_shape():
    rep = classification_report_dict(["a", "a", "b", "c"], ["a", "b", "b", "c"], ["a", "b", "c"])
    assert rep["accuracy"] == 0.75
    assert rep["confusion_matrix"]["matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert rep["per_class"]["a"]["recall"] == 0.5
    assert rep["macro_f1"] == pytest.approx(np.mean([2 / 3, 2 / 3, 1.0]))


def test_save_load_roundtrip_and_integrity(split, tmp_path):
    pipe = make_text_pipeline("linear_svm", "tfidf_unigram").fit(
        split["train"]["text"], split["train"]["category"]
    )
    d = save_text_model(pipe, tmp_path / "m", {"configuration": "linear_svm|tfidf_unigram"})
    loaded, meta = load_text_model(d)
    texts = split["test"]["text"].head(50)
    assert (loaded.predict(texts) == pipe.predict(texts)).all()
    assert meta["schema_version"] == "5.0"
    assert sorted(meta["classes"]) == sorted(NOTE_CATEGORIES)
    assert "pickle" in meta["security_note"]
    with open(d / "text_model.joblib", "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ArtifactIntegrityError):
        load_text_model(d)
    meta["artifact_type"] = "other"
    (d / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        load_text_model(d, verify_hash=False)
    with pytest.raises(FileNotFoundError):
        load_text_model(tmp_path / "missing")


def test_predict_handles_empty_text(split):
    pipe = make_text_pipeline("multinomial_nb", "bow_unigram").fit(
        split["train"]["text"], split["train"]["category"]
    )
    assert len(pipe.predict(["", "   ", "zzzz qqqq"])) == 3
