"""Text representations, classifiers, metrics and persistence for synthetic notes (Phase 5).

Representations: Bag of Words (``CountVectorizer``) or TF-IDF (``TfidfVectorizer``),
each with unigrams or with unigrams and bigrams, all built on
:class:`~sepsis_synth.text_preprocessing.NgramAnalyzer`. That analyzer keeps negation
words and expands abbreviations. A vectorizer always sits **inside** the
scikit-learn pipeline, so it is fitted only on whatever data the pipeline is fitted on:
training data, or the training folds inside cross-validation.

Classifiers and class-imbalance handling:

========================  =====================================================
``multinomial_nb``        Multinomial Naive Bayes; ``fit_prior=False`` (uniform
                          class prior) to offset imbalance
``complement_nb``         Complement Naive Bayes (designed for imbalanced text)
``logistic_regression``   multinomial LR, ``class_weight="balanced"``
``linear_svm``            ``LinearSVC``, ``class_weight="balanced"``
========================  =====================================================
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from sepsis_synth.text_preprocessing import NgramAnalyzer, TextPreprocessConfig

NLP_ALGORITHMS = ("multinomial_nb", "complement_nb", "logistic_regression", "linear_svm")
NLP_DISPLAY = {
    "multinomial_nb": "Multinomial NB",
    "complement_nb": "Complement NB",
    "logistic_regression": "Logistic regression",
    "linear_svm": "Linear SVM",
}
REPRESENTATIONS = ("bow_unigram", "bow_bigram", "tfidf_unigram", "tfidf_bigram")
REPR_DISPLAY = {
    "bow_unigram": "BoW 1-gram",
    "bow_bigram": "BoW 1-2-gram",
    "tfidf_unigram": "TF-IDF 1-gram",
    "tfidf_bigram": "TF-IDF 1-2-gram",
}
TEXT_MODEL_FILE = "text_model.joblib"
TEXT_METADATA_FILE = "metadata.json"
TEXT_SECURITY_NOTE = (
    "This model is a joblib/pickle file. Loading a pickle can execute arbitrary code: only "
    "load text models you created yourself or obtained from a fully trusted source. The "
    "SHA-256 check detects accidental corruption, not deliberate tampering."
)


@dataclass(frozen=True)
class VectorizerConfig:
    """Representation settings."""

    kind: str = "tfidf"  # "bow" or "tfidf"
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int | float = 2
    max_df: float = 0.95
    max_features: int | None = 5000
    sublinear_tf: bool = True

    def __post_init__(self) -> None:
        if self.kind not in ("bow", "tfidf"):
            raise ValueError("kind must be 'bow' or 'tfidf'")
        if self.ngram_range not in ((1, 1), (1, 2), (2, 2)):
            raise ValueError("ngram_range must be (1, 1), (1, 2) or (2, 2)")
        if self.max_features is not None and self.max_features < 1:
            raise ValueError("max_features must be >= 1 or None")
        if not 0 < self.max_df <= 1:
            raise ValueError("max_df must be in (0, 1]")

    @classmethod
    def from_name(cls, name: str, **overrides) -> VectorizerConfig:
        if name not in REPRESENTATIONS:
            raise ValueError(f"unknown representation {name!r}; choose {REPRESENTATIONS}")
        kind, grams = name.split("_")
        return cls(kind=kind, ngram_range=(1, 1) if grams == "unigram" else (1, 2), **overrides)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "ngram_range": list(self.ngram_range)}


def make_vectorizer(cfg: VectorizerConfig, preprocess: TextPreprocessConfig | None = None):
    common = dict(
        analyzer=NgramAnalyzer(cfg.ngram_range, preprocess),
        min_df=cfg.min_df,
        max_df=cfg.max_df,
        max_features=cfg.max_features,
        lowercase=False,
    )
    if cfg.kind == "bow":
        return CountVectorizer(**common)
    return TfidfVectorizer(sublinear_tf=cfg.sublinear_tf, **common)


def make_classifier(name: str, seed: int = 42, params: Mapping[str, Any] | None = None):
    p = dict(params or {})
    if name == "multinomial_nb":
        return MultinomialNB(**{"alpha": 0.5, "fit_prior": False, **p})
    if name == "complement_nb":
        return ComplementNB(**{"alpha": 0.5, **p})
    if name == "logistic_regression":
        return LogisticRegression(**{"class_weight": "balanced", "max_iter": 2000, **p})
    if name == "linear_svm":
        return LinearSVC(**{"class_weight": "balanced", "C": 0.5, "random_state": seed, **p})
    raise ValueError(f"unknown NLP algorithm {name!r}; choose {NLP_ALGORITHMS}")


def make_text_pipeline(
    algorithm: str,
    representation: str | VectorizerConfig = "tfidf_bigram",
    seed: int = 42,
    preprocess: TextPreprocessConfig | None = None,
    params: Mapping[str, Any] | None = None,
) -> Pipeline:
    vcfg = (
        VectorizerConfig.from_name(representation)
        if isinstance(representation, str)
        else representation
    )
    return Pipeline(
        [
            ("vec", make_vectorizer(vcfg, preprocess)),
            ("clf", make_classifier(algorithm, seed, params)),
        ]
    )


def representation_summary(vectorizer, X, top: int = 15) -> dict[str, Any]:
    """Vocabulary size, sparsity and representative terms of a *fitted* vectorizer."""
    vocab = vectorizer.get_feature_names_out()
    nnz = X.nnz if hasattr(X, "nnz") else int(np.count_nonzero(X))
    df = np.asarray((X > 0).sum(axis=0)).ravel()
    order = np.argsort(-df)[:top]
    out = {
        "vocabulary_size": len(vocab),
        "n_bigrams": int(sum(" " in v for v in vocab)),
        "sparsity": 1.0 - nnz / (X.shape[0] * X.shape[1]) if X.shape[0] * X.shape[1] else None,
        "mean_nonzero_per_document": nnz / X.shape[0] if X.shape[0] else None,
        "most_frequent_terms": [(str(vocab[i]), int(df[i])) for i in order],
    }
    if hasattr(vectorizer, "idf_"):
        idf_order = np.argsort(-vectorizer.idf_)[:top]
        out["highest_idf_terms"] = [str(vocab[i]) for i in idf_order]
    return out


def classification_report_dict(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> dict[str, Any]:
    labels = list(labels)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "per_class": {
            lab: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, lab in enumerate(labels)
        },
        "confusion_matrix": {
            "labels": labels,
            "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
    }


def timed_fit_predict(pipe: Pipeline, X_train, y_train, X_eval) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = pipe.predict(X_eval)
    return pred, fit_s, time.perf_counter() - t0


def influential_features(
    pipe: Pipeline, top: int = 10
) -> dict[str, list[tuple[str, float]]] | None:
    """Most class-indicative n-grams.

    Linear models use coefficients per class (one-vs-rest weight). Naive Bayes uses the
    log-probability of the term in the class minus its mean over classes.
    """
    vec, clf = pipe.named_steps["vec"], pipe.named_steps["clf"]
    names = vec.get_feature_names_out()
    classes = list(clf.classes_)
    if hasattr(clf, "coef_"):
        W = np.asarray(clf.coef_)
        if W.shape[0] == 1 and len(classes) == 2:
            W = np.vstack([-W[0], W[0]])
    elif hasattr(clf, "feature_log_prob_"):
        L = np.asarray(clf.feature_log_prob_)
        if isinstance(clf, ComplementNB):
            L = -L  # ComplementNB stores complement-class weights
        W = L - L.mean(axis=0, keepdims=True)
    else:
        return None
    return {
        c: [(str(names[j]), float(W[i, j])) for j in np.argsort(-W[i])[:top]]
        for i, c in enumerate(classes)
    }


# --- persistence -------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_text_model(pipe: Pipeline, directory: str | Path, metadata: Mapping[str, Any]) -> Path:
    """Write ``text_model.joblib`` + ``metadata.json`` (SHA-256, versions, labels)."""
    from sepsis_synth.evaluation import to_jsonable
    from sepsis_synth.persistence import _library_versions

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / TEXT_MODEL_FILE
    joblib.dump(pipe, path)
    meta = {
        **metadata,
        "artifact_type": "sepsis_synth_text_classifier",
        "schema_version": "5.0",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_file": TEXT_MODEL_FILE,
        "model_sha256": _sha256(path),
        "classes": [str(c) for c in pipe.named_steps["clf"].classes_],
        "library_versions": _library_versions(),
        "security_note": TEXT_SECURITY_NOTE,
        "disclaimer": "Trained on synthetic notes; labels are note categories, not diagnoses.",
    }
    (directory / TEXT_METADATA_FILE).write_text(json.dumps(to_jsonable(meta), indent=2) + "\n")
    return directory


def load_text_model(directory: str | Path, *, verify_hash: bool = True) -> tuple[Pipeline, dict]:
    """Load a trusted local text model; raises on a SHA-256 mismatch."""
    from sepsis_synth.persistence import ArtifactIntegrityError

    directory = Path(directory)
    meta_path, model_path = directory / TEXT_METADATA_FILE, directory / TEXT_MODEL_FILE
    if not meta_path.exists() or not model_path.exists():
        raise FileNotFoundError(f"{directory} does not contain a text model")
    meta = json.loads(meta_path.read_text())
    if meta.get("artifact_type") != "sepsis_synth_text_classifier":
        raise ValueError(f"{directory} is not a sepsis_synth text model")
    if verify_hash and _sha256(model_path) != meta.get("model_sha256"):
        raise ArtifactIntegrityError(
            f"SHA-256 of {model_path} does not match metadata; refusing to load"
        )
    return joblib.load(model_path), meta
