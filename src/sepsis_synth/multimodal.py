"""Optional multimodal experiment: structured features vs synthetic note text vs both.

**Read this first.** The time-aligned notes come from
:func:`~sepsis_synth.text_generator.generate_patient_notes`, which writes them from the
**same synthetic vital signs** that the structured features use, with omissions, noise
and missing notes added. The text is therefore a degraded and partly redundant view of
the structured data, **not independent clinical evidence**. Nothing here shows that
real clinical notes would help sepsis prediction, and the experiment does not assume
that text helps. It reports whatever the numbers show.

Protocol:

* One synthetic cohort and one patient-level stratified split
  (:func:`~sepsis_synth.preprocessing.split_by_patient`), shared by all three models.
* For each feature row (patient, hour) the note is the latest one written at or before
  that hour and no older than ``note_max_age_hours`` (``merge_asof`` backward, never
  from the future). Rows without such a note get an empty string and ``has_note = 0``.
  ``has_note`` is used only by the combined view; the text view sees note content only.
* Every pipeline (imputer, scaler, TF-IDF vectorizer and classifier) is fitted on
  **training patients only**. Model and threshold choices are fixed in advance; the
  validation split is reported but not used for tuning, and the test split is scored once.
* Model: balanced logistic regression for all three views, so the comparison isolates
  the input, not the algorithm.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sepsis_synth.algorithms import _LR_USES_ALPHA
from sepsis_synth.config import LABEL, PATIENT_ID, TIMESTAMP, GeneratorConfig
from sepsis_synth.experiment import PHASE3_GENERATOR
from sepsis_synth.export import write_json
from sepsis_synth.features import FeatureConfig, build_features, get_feature_columns
from sepsis_synth.generator import generate_dataset
from sepsis_synth.persistence import _library_versions
from sepsis_synth.preprocessing import split_by_patient
from sepsis_synth.text_generator import PatientNoteConfig, align_notes, generate_patient_notes
from sepsis_synth.text_preprocessing import NgramAnalyzer

VIEWS = ("structured", "text", "combined")
NOTE_COLUMN = "note_text"
HAS_NOTE = "has_note"
NOTE_TIME = "note_time"
MULTIMODAL_CAVEAT = (
    "Synthetic notes are generated from the same synthetic vital signs used by the "
    "structured features. They are a noisy, partly redundant view, not independent "
    "evidence, so any gain or loss from text says nothing about real clinical notes."
)


@dataclass(frozen=True)
class MultimodalConfig:
    generator: GeneratorConfig = field(default_factory=lambda: PHASE3_GENERATOR)
    notes: PatientNoteConfig = field(default_factory=PatientNoteConfig)
    note_max_age_hours: float = 8.0
    min_df: int = 3
    max_features: int = 2000
    C: float = 0.5
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "generator": {
                k: v
                for k, v in self.generator.__dict__.items()
                if isinstance(v, int | float | str | bool)
            },
            "notes": self.notes.to_dict(),
            "note_max_age_hours": self.note_max_age_hours,
            "min_df": self.min_df,
            "max_features": self.max_features,
            "C": self.C,
            "seed": self.seed,
        }


def build_multimodal_frame(
    observations: pd.DataFrame, cfg: MultimodalConfig
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Structured features plus aligned note text. Notes never see the label."""
    feats = build_features(observations, FeatureConfig())
    cols = get_feature_columns(feats)
    notes = generate_patient_notes(observations.drop(columns=[LABEL], errors="ignore"), cfg.notes)
    feats[NOTE_COLUMN], feats[NOTE_TIME] = align_notes(
        feats, notes, cfg.note_max_age_hours, return_note_time=True
    )
    feats[HAS_NOTE] = (feats[NOTE_COLUMN] != "").astype(float)
    return feats, notes, cols


def make_view_pipeline(view: str, structured_cols: list[str], cfg: MultimodalConfig) -> Pipeline:
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; choose {VIEWS}")
    parts = []
    if view in ("structured", "combined"):
        parts.append(
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(structured_cols),
            )
        )
    if view in ("text", "combined"):
        parts.append(
            (
                "txt",
                TfidfVectorizer(
                    analyzer=NgramAnalyzer((1, 2)),
                    lowercase=False,
                    min_df=cfg.min_df,
                    max_features=cfg.max_features,
                    sublinear_tf=True,
                ),
                NOTE_COLUMN,
            )
        )
        if view == "combined":
            # Note presence tracks time since admission (notes start at a random offset),
            # which the structured view already has. The text-only view gets note
            # content only, so it cannot score on presence alone.
            parts.append(("has_note", "passthrough", [HAS_NOTE]))
    return Pipeline(
        [
            ("features", ColumnTransformer(parts, sparse_threshold=0.3)),
            (
                "clf",
                LogisticRegression(class_weight="balanced", max_iter=3000, **_lr_strength(cfg.C)),
            ),
        ]
    )


def _lr_strength(c: float) -> dict[str, float]:
    """Inverse regularisation ``C`` mapped to this scikit-learn's parameter name."""
    return {"alpha": 1.0 / c} if _LR_USES_ALPHA else {"C": c}


def _scores(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "prevalence": float(y.mean()) if len(y) else None,
        "auroc": float(roc_auc_score(y, p)) if both else None,
        "auprc": float(average_precision_score(y, p)) if both else None,
    }


def run_multimodal(
    cfg: MultimodalConfig | None = None,
    output_dir: str | Path | None = None,
    *,
    observations: pd.DataFrame | None = None,
    make_plots: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    cfg = cfg or MultimodalConfig()
    log = print if verbose else (lambda *_: None)
    t0 = time.perf_counter()
    obs = generate_dataset(cfg.generator).observations if observations is None else observations
    frame, notes, cols = build_multimodal_frame(obs, cfg)
    splits = split_by_patient(frame, seed=cfg.seed, stratify=True)
    tr, va, te = splits.train, splits.validation, splits.test
    ids = {k: set(v[PATIENT_ID]) for k, v in (("train", tr), ("validation", va), ("test", te))}
    results: dict[str, Any] = {}
    for view in VIEWS:
        pipe = make_view_pipeline(view, cols, cfg)
        t = time.perf_counter()
        pipe.fit(tr, tr[LABEL].to_numpy())
        fit_s = time.perf_counter() - t
        out = {"fit_seconds": fit_s}
        for name, part in (("validation", va), ("test", te)):
            p = pipe.predict_proba(part)[:, 1]
            y = part[LABEL].to_numpy()
            has = part[HAS_NOTE].to_numpy() > 0
            out[name] = _scores(y, p)
            out[f"{name}_rows_with_note"] = _scores(y[has], p[has])
            out[f"{name}_rows_without_note"] = _scores(y[~has], p[~has])
        if view != "structured":
            out["text_vocabulary_size"] = len(
                pipe.named_steps["features"].named_transformers_["txt"].vocabulary_
            )
        results[view] = out
        log(
            f"[{view}] val AUPRC {out['validation']['auprc']:.3f} "
            f"test AUPRC {out['test']['auprc']:.3f} AUROC {out['test']['auroc']:.3f}"
        )

    # Reference: how well note presence alone ranks rows (a time-in-stay proxy, not text).
    has_note_only = _scores(te[LABEL].to_numpy(), te[HAS_NOTE].to_numpy())

    coverage = {
        k: float(v[HAS_NOTE].mean()) for k, v in (("train", tr), ("validation", va), ("test", te))
    }
    report = {
        "schema_version": "5.0",
        "report_type": "sepsis_synth_multimodal",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "caveat": MULTIMODAL_CAVEAT,
        "config": cfg.to_dict(),
        "library_versions": _library_versions(),
        "data": {
            "n_rows": len(frame),
            "n_patients": int(frame[PATIENT_ID].nunique()),
            "n_notes": len(notes),
            "n_structured_features": len(cols),
            "note_coverage_by_split": coverage,
            "split_patients": {k: len(v) for k, v in ids.items()},
            "split_rows": {"train": len(tr), "validation": len(va), "test": len(te)},
        },
        "leakage_checks": {
            "patient_overlap": int(
                len(ids["train"] & ids["validation"])
                + len(ids["train"] & ids["test"])
                + len(ids["validation"] & ids["test"])
            ),
            "notes_generated_without_label": True,
            "notes_from_future": int(
                (frame[NOTE_TIME].notna() & (frame[NOTE_TIME] > frame[TIMESTAMP])).sum()
            ),
            "fitted_on": "training patients only (imputer, scaler, vectorizer, classifier)",
            "same_split_for_all_views": True,
        },
        "results": results,
        "reference_has_note_only_test": has_note_only,
        "runtime_seconds": time.perf_counter() - t0,
    }
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        notes.to_csv(out_dir / "patient_notes.csv", index=False)
        if make_plots:
            from sepsis_synth.nlp_plots import plot_multimodal

            report["artifacts"] = {
                "plots": [
                    str(plot_multimodal(results, out_dir / "figures" / "multimodal_auprc.png")),
                    str(
                        plot_multimodal(
                            results, out_dir / "figures" / "multimodal_auroc.png", "auroc"
                        )
                    ),
                ]
            }
        write_json(report, out_dir / "multimodal_report.json")
    return report
