"""Explanations for the Phase 5 text classifiers and the multimodal linear model.

All four text classifiers are linear in the vectorised note, so a note's class score is
an exact sum of per-n-gram terms (no sampling, no SHAP needed):

=====================  =====================================================================
Classifier             Class score explained (``predict`` takes the arg-max)
=====================  =====================================================================
Logistic regression    ``decision_function`` = ``x @ coef_[c] + intercept_[c]``
Linear SVM             ``decision_function`` = ``x @ coef_[c] + intercept_[c]`` (one-vs-rest)
Multinomial NB         joint log-likelihood = ``x @ feature_log_prob_[c] + class_log_prior_[c]``
Complement NB          joint log-likelihood = ``x @ feature_log_prob_[c]`` (+ prior only for
                       a single class, as in scikit-learn)
=====================  =====================================================================

Each n-gram's contribution is its vectorised value (count or TF-IDF) times its weight.
The class with the highest score wins, so the most informative view is the **margin**
contribution: weight for the predicted class minus weight for the runner-up class. The
additivity of each class score is checked against scikit-learn.

Extracted clinical **concepts** (:mod:`sepsis_synth.concepts`) are reported separately.
They are rule-based annotations, *not* the features the classifier used.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.naive_bayes import ComplementNB, MultinomialNB

from sepsis_synth.concepts import extract_concepts
from sepsis_synth.explain_local import EXPLANATION_SCHEMA_VERSION
from sepsis_synth.explain_shap import AdditivityError
from sepsis_synth.nlp_models import influential_features
from sepsis_synth.text_preprocessing import preprocess_stages


def _weights(clf) -> tuple[np.ndarray, np.ndarray, str]:
    """(W, b, score name) so that score = X @ W.T + b, with shape (classes, features)."""
    if isinstance(clf, MultinomialNB):
        return (
            np.asarray(clf.feature_log_prob_),
            np.asarray(clf.class_log_prior_),
            ("joint log-likelihood"),
        )
    if isinstance(clf, ComplementNB):
        W = np.asarray(clf.feature_log_prob_)
        b = clf.class_log_prior_ if len(clf.classes_) == 1 else np.zeros(len(clf.classes_))
        return W, np.asarray(b), "joint log-likelihood"
    if hasattr(clf, "coef_"):
        W, b = np.asarray(clf.coef_), np.asarray(clf.intercept_)
        if W.shape[0] == 1 and len(clf.classes_) == 2:  # binary: score for classes_[1]
            W, b = np.vstack([-W, W]) / 2, np.array([-b[0], b[0]]) / 2
        return W, b, "decision function"
    raise ValueError(f"unsupported text classifier {type(clf).__name__}")


def _reference_scores(clf, X) -> np.ndarray:
    if isinstance(clf, MultinomialNB | ComplementNB):
        return clf.predict_joint_log_proba(X)
    s = clf.decision_function(X)
    return np.column_stack([-s / 2, s / 2]) if s.ndim == 1 else s


def explain_note(pipe, text: Any, *, top_k: int = 8) -> dict[str, Any]:
    """Exact per-n-gram contributions for one note, plus separate concept annotations."""
    vec, clf = pipe.named_steps["vec"], pipe.named_steps["clf"]
    X = vec.transform([text if isinstance(text, str) else ""])
    W, b, score_name = _weights(clf)
    classes = [str(c) for c in clf.classes_]
    x = X.toarray().ravel()
    contrib = W * x  # (classes, features)
    scores = contrib.sum(axis=1) + b
    ref = _reference_scores(clf, X).ravel()
    err = float(np.max(np.abs(scores - ref)))
    if err > 1e-8:
        raise AdditivityError(f"text contributions do not add up (max error {err:.3g})")
    order = np.argsort(-scores)
    pred, runner = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
    names = vec.get_feature_names_out()
    present = np.flatnonzero(x)
    margin = contrib[pred] - contrib[runner]
    ranked = present[np.argsort(-np.abs(margin[present]))]
    terms = [
        {
            "term": str(names[j]),
            "value": float(x[j]),
            "contribution_to_predicted": float(contrib[pred, j]),
            "contribution_to_margin": float(margin[j]),
            "direction": "supports" if margin[j] > 0 else "opposes",
        }
        for j in ranked[:top_k]
    ]
    analyzer = vec.analyzer if callable(vec.analyzer) else None
    tokens = analyzer(text) if analyzer is not None else []
    vocab = vec.vocabulary_
    stages = preprocess_stages(text, analyzer.config if analyzer is not None else None)
    return {
        "schema_version": EXPLANATION_SCHEMA_VERSION,
        "type": "text_explanation",
        "text": text if isinstance(text, str) else "",
        "predicted_category": classes[pred],
        "runner_up_category": classes[runner],
        "score_name": score_name,
        "class_scores": dict(zip(classes, map(float, scores), strict=True)),
        "intercepts": dict(zip(classes, map(float, b), strict=True)),
        "margin": float(scores[pred] - scores[runner]),
        "additivity_error": err,
        "influential_terms": terms,
        "n_terms_in_vocabulary": len(present),
        "out_of_vocabulary_terms": sorted({t for t in tokens if t not in vocab}),
        "preprocessing": {k: stages[k] for k in ("normalized", "final", "bigrams")},
        "extracted_concepts": [m.to_dict() for m in extract_concepts(text)],
        "note": "Influential terms are classifier features. Extracted concepts are rule-based "
        "annotations shown for context; they are not what the classifier used, and neither "
        "is a diagnosis.",
    }


def global_text_importance(pipe, top: int = 12) -> dict[str, Any]:
    """Per-class most indicative n-grams (reuses Phase 5 logic) plus vocabulary facts."""
    vec = pipe.named_steps["vec"]
    feats = influential_features(pipe, top)
    return {
        "per_class": feats,
        "vocabulary_size": len(vec.vocabulary_),
        "n_bigrams": int(sum(" " in v for v in vec.vocabulary_)),
        "negation_terms_in_vocabulary": sorted(
            v for v in vec.vocabulary_ if v.split()[0] in {"no", "not", "without", "denies"}
        )[:30],
    }


def multimodal_contributions(pipe, train: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Exact block contributions of the multimodal logistic regression.

    ``score = w . z + b`` on the transformed inputs ``z``. With the training mean ``m`` of
    ``z`` as reference, ``score = (w . m + b) + sum_j w_j (z_j - m_j)``; summing within the
    ColumnTransformer blocks gives structured, text and note-presence contributions.
    Returns one row per input row: ``base``, one column per block, ``score``.
    """
    ct, clf = pipe.named_steps["features"], pipe.named_steps["clf"]
    w = np.asarray(clf.coef_).ravel()
    m = np.asarray(ct.transform(train).mean(axis=0)).ravel()
    Z = ct.transform(rows)
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
    base = float(w @ m + clf.intercept_[0])
    out = {"base": np.full(len(rows), base)}
    for name, sl in ct.output_indices_.items():
        if sl.stop > sl.start:
            out[name] = (Z[:, sl] - m[sl]) @ w[sl]
    df = pd.DataFrame(out, index=rows.index)
    df["score"] = clf.decision_function(Z)
    blocks = [c for c in df.columns if c not in ("base", "score")]
    err = float(np.max(np.abs(df["base"] + df[blocks].sum(axis=1) - df["score"])))
    if err > 1e-6:
        raise AdditivityError(f"multimodal block contributions do not add up ({err:.3g})")
    return df
