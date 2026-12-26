"""Read-only analytics over saved Phase 3-6 reports, plus curves for registry models.

Reports are JSON files discovered in trusted directories (``<data_dir>/reports`` and
``extra_report_dirs``); each sub-directory is a report ID. Only known report types and
schema versions are served (3.0, 4.0, 5.0, 6.0). Values are returned as stored: a section
that does not exist is reported with ``available: false`` and a reason - never zero-filled
or synthesised. Filesystem paths are removed from every response.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from sepsis_synth.api.config import Settings
from sepsis_synth.api.errors import NotFoundError, UnavailableError
from sepsis_synth.api.registry import _MODEL_ID, ModelEntry, safe_child, validate_model_id
from sepsis_synth.api.services.prediction import ModelResolver

DISCLAIMER = (
    "Results from entirely synthetic data; not evidence of clinical performance and "
    "not for clinical decisions."
)
MAX_REPORT_BYTES = 25_000_000
REPORT_FILES = {
    "report.json": {("sepsis_synth_experiment", "3.0"), ("sepsis_synth_unsupervised", "4.0")},
    "nlp_report.json": {("sepsis_synth_nlp", "5.0")},
    "multimodal_report.json": {("sepsis_synth_multimodal", "5.0")},
    "explain_report.json": {("sepsis_synth_explainability", "6.0")},
    "seed_study.json": {("sepsis_synth_seed_study", "3.0")},
    "signal_study.json": {("sepsis_synth_signal_study", "3.0")},
}
KIND = {
    "sepsis_synth_experiment": "supervised",
    "sepsis_synth_unsupervised": "unsupervised",
    "sepsis_synth_nlp": "nlp",
    "sepsis_synth_multimodal": "multimodal",
    "sepsis_synth_explainability": "explainability",
    "sepsis_synth_seed_study": "seed_study",
    "sepsis_synth_signal_study": "signal_study",
}
_PATH_KEYS = frozenset(
    {"artifacts", "output_dir", "model_dir", "plots", "path", "paths", "figures", "tables"}
)
NO_CURVES = (
    "schema 3.0 reports store threshold-free summaries (AUROC, AUPRC) but not curve "
    "points; ROC/PR curves for registry models with verified provenance are at "
    "GET /api/v1/analytics/models/{model_id}/curves"
)


# Absolute POSIX/home paths, Windows drive paths (C:\ or C:/), UNC paths, and relative
# paths into project output folders.
_PATHLIKE = re.compile(
    r"^\s*[/~]|^[A-Za-z]:[\\/]|^\\\\|(^|[\s\"'(])\.{0,2}/?(outputs|reports|models|home|tmp)/"
)


def scrub(obj: Any) -> Any:
    """Drop path-bearing keys and path-like strings."""
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items() if k not in _PATH_KEYS}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    if isinstance(obj, str) and _PATHLIKE.search(obj):
        return "[path removed]"
    return obj


def _get(d: Any, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _table(rows: dict[str, dict[str, Any]], key: str = "name") -> dict[str, Any]:
    cols: list[str] = []
    for r in rows.values():
        cols += [c for c in r if c not in cols]
    return {"columns": [key, *cols], "rows": [{key: name, **r} for name, r in rows.items()]}


def _cm(cm: Any) -> dict[str, Any] | None:
    if isinstance(cm, dict) and {"tn", "fp", "fn", "tp"} <= set(cm):
        return {
            "labels": ["negative (0)", "positive (1)"],
            "matrix": [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            "layout": "rows = true label, columns = predicted label",
            "counts": cm,
        }
    if isinstance(cm, dict) and {"labels", "matrix"} <= set(cm):
        return cm
    return cm if cm is not None else None


# --- section builders: report -> data (None = unavailable) ------------------------------
def _supervised_tuning(r):
    """Per-model hyperparameter search as recorded by the experiment (Phase 8.8)."""
    models = r.get("models")
    if not isinstance(models, dict):
        return None
    search = _get(r, "experiment", "search") or {}
    budget = search.get("budget")
    return {
        "search": search,
        "strategy": (
            "GridSearchCV over small per-algorithm grids"
            if budget == "quick"
            else "RandomizedSearchCV over wider distributions"
            if budget == "extended"
            else None
        ),
        "protocol": "patient-grouped cross-validation on the training split only",
        "per_model": {
            name: {
                k: _get(m, "tuning", k)
                for k in (
                    "n_candidates",
                    "n_fits",
                    "best_params",
                    "best_cv_score",
                    "cv_score_std",
                    "search_seconds",
                    "candidates",
                )
            }
            for name, m in models.items()
        },
    }


def _study_summary(r):
    return {
        k: r.get(k) for k in ("experiment", "seeds", "warnings", "runtime_seconds", "provenance")
    }


def _supervised_comparison(r):
    models = r.get("models")
    if not isinstance(models, dict):
        return None
    rows = {}
    for name, m in models.items():
        v = _get(m, "validation", "metrics") or {}
        rows[name] = {
            "display_name": m.get("display_name"),
            "cv_auprc": _get(m, "tuning", "best_cv_score"),
            "validation_auprc_uncalibrated": _get(m, "validation", "auprc_uncalibrated"),
            **{
                f"validation_{k}": v.get(k)
                for k in ("auroc", "auprc", "precision", "recall", "f1", "specificity", "brier")
            },
            "threshold": _get(m, "threshold", "value"),
            "calibration_method": _get(m, "calibration", "selected_method"),
        }
    return {
        "table": _table(rows, "algorithm"),
        "selection": r.get("selection"),
        "split": "validation",
    }


SECTIONS: dict[str, dict[str, Any]] = {
    "supervised": {
        "summary": lambda r: {
            k: r.get(k)
            for k in (
                "experiment",
                "dataset",
                "features",
                "splits",
                "leakage_checks",
                "selection",
                "warnings",
                "limitations",
            )
        },
        "comparison": _supervised_comparison,
        "tuning": _supervised_tuning,
        "metrics": lambda r: (
            _get(r, "test", "metrics")
            and {
                "split": "test",
                "algorithm": _get(r, "test", "algorithm"),
                "threshold": _get(r, "test", "threshold"),
                "metrics": {
                    k: v for k, v in _get(r, "test", "metrics").items() if k != "confusion_matrix"
                },
            }
        ),
        "confusion_matrix": lambda r: (
            _cm(_get(r, "test", "metrics", "confusion_matrix"))
            and {"split": "test", **_cm(_get(r, "test", "metrics", "confusion_matrix"))}
        ),
        "calibration": lambda r: (
            _get(r, "test", "calibration_calibrated")
            and {
                "split": "test",
                "calibrated": _get(r, "test", "calibration_calibrated"),
                "uncalibrated": _get(r, "test", "calibration_uncalibrated"),
                "calibration_method": _get(r, "test", "calibration_method"),
            }
        ),
        "early_warning": lambda r: (
            _get(r, "test", "patient_level")
            and {
                "split": "test",
                "patient_level": _get(r, "test", "patient_level"),
                "validation_by_model": {
                    n: _get(m, "validation", "patient_level")
                    for n, m in (r.get("models") or {}).items()
                },
            }
        ),
        "roc_curve": lambda r: None,
        "pr_curve": lambda r: None,
    },
    "unsupervised": {
        "summary": lambda r: {
            k: r.get(k) for k in ("experiment", "data", "leakage_checks", "warnings", "limitations")
        },
        "clustering": lambda r: (
            r.get("clustering")
            and {
                name: {
                    k: c.get(k)
                    for k in (
                        "params",
                        "supports_prediction_on_unseen",
                        "train",
                        "test",
                        "stability",
                        "notes",
                        "retrospective",
                    )
                }
                for name, c in r["clustering"].items()
            }
        ),
        "cluster_profiles": lambda r: (
            r.get("clustering") and {name: c.get("profiles") for name, c in r["clustering"].items()}
        ),
        "k_selection": lambda r: r.get("k_selection"),
        "pca": lambda r: r.get("pca"),
        "anomaly": lambda r: r.get("anomaly_detection"),
    },
    "nlp": {
        "summary": lambda r: {
            k: r.get(k)
            for k in ("experiment", "task", "data", "leakage_checks", "selection", "limitations")
        },
        "comparison": lambda r: (
            r.get("models")
            and {
                "table": _table(
                    {
                        n: {k: v for k, v in m.items() if k != "validation"}
                        | {"validation_macro_f1": _get(m, "validation", "macro_f1")}
                        for n, m in r["models"].items()
                    },
                    "configuration",
                ),
                "selection": r.get("selection"),
            }
        ),
        "metrics": lambda r: (
            r.get("test") and {k: v for k, v in r["test"].items() if k != "confusion_matrix"}
        ),
        "confusion_matrix": lambda r: _get(r, "test", "confusion_matrix"),
        "template_generalisation": lambda r: r.get("template_generalisation"),
        "error_analysis": lambda r: r.get("error_analysis"),
        "influential_features": lambda r: r.get("influential_features"),
        "concept_extraction": lambda r: r.get("concept_extraction_test"),
        # Read-only views of data already stored in the report (Phase 8.7 NLP workspace).
        "preprocessing_examples": lambda r: r.get("preprocessing_examples"),
        "representations": lambda r: r.get("representations"),
        "exploratory": lambda r: r.get("exploratory"),
    },
    "seed_study": {
        "summary": _study_summary,
        "per_model": lambda r: r.get("per_model"),
        "selected_per_seed": lambda r: r.get("selected_per_seed"),
        "selected_model_test": lambda r: r.get("selected_model_test"),
    },
    "signal_study": {
        "summary": lambda r: {k: r.get(k) for k in ("strengths", "seeds", "provenance")},
        "results": lambda r: (
            r.get("results")
            and {
                label: {
                    k: res.get(k)
                    for k in (
                        "pre_onset_signal",
                        "per_model",
                        "selected_per_seed",
                        "selected_model_test",
                        "warnings",
                    )
                }
                for label, res in r["results"].items()
            }
        ),
    },
    "multimodal": {
        "summary": lambda r: {k: r.get(k) for k in ("caveat", "config", "data", "leakage_checks")},
        "results": lambda r: r.get("results"),
    },
    "explainability": {
        "summary": lambda r: {
            k: r.get(k)
            for k in ("config", "data", "leakage_checks", "supported_explainers", "timings_seconds")
        },
        "models": lambda r: r.get("models"),
        "feature_groups": lambda r: r.get("feature_groups"),
        "ablation": lambda r: r.get("ablation"),
        "robustness": lambda r: r.get("robustness"),
        "nlp": lambda r: r.get("nlp"),
        "multimodal": lambda r: r.get("multimodal"),
        "examples": lambda r: r.get("individual_examples"),
        "trajectories": lambda r: r.get("trajectories"),
    },
}
UNAVAILABLE_REASON = {("supervised", "roc_curve"): NO_CURVES, ("supervised", "pr_curve"): NO_CURVES}


class ReportRepository:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._index: dict[str, dict[str, Any]] = {}
        self._cache: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def refresh(self) -> None:
        index: dict[str, dict[str, Any]] = {}
        for root in self.settings.report_roots:
            if not root.is_dir():
                continue
            for child in sorted(root.iterdir()):
                if not _MODEL_ID.fullmatch(child.name) or child.name in index:
                    continue
                d = safe_child(root, child.name)
                if d is None:
                    continue
                for fname, allowed in REPORT_FILES.items():
                    p = d / fname
                    if not p.is_file() or p.is_symlink():
                        continue
                    head = self._peek(p)
                    if head is None:
                        continue
                    key = (head.get("report_type"), head.get("schema_version"))
                    if key in allowed:
                        index[child.name] = {
                            "report_id": child.name,
                            "path": p,
                            "report_type": key[0],
                            "schema_version": key[1],
                            "kind": KIND[key[0]],
                            "created_at": head.get("created_at"),
                        }
                        break
        with self._lock:
            self._index = index

    def _peek(self, p: Path) -> dict | None:
        try:
            if p.stat().st_size > MAX_REPORT_BYTES:
                return None
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            idx = list(self._index.values())
        return [
            {k: v for k, v in e.items() if k != "path"} | {"sections": list(SECTIONS[e["kind"]])}
            for e in idx
        ]

    def load(self, report_id: str) -> tuple[dict, dict]:
        validate_model_id(report_id)
        with self._lock:
            e = self._index.get(report_id)
        if e is None:
            raise NotFoundError(f"report {report_id!r} not found", code="report_not_found")
        try:
            mtime = e["path"].stat().st_mtime
        except OSError:  # removed or replaced since discovery
            raise UnavailableError(
                "report is no longer available; refresh the server", code="report_unreadable"
            ) from None
        cached = self._cache.get(report_id)
        if cached is None or cached[0] != mtime:
            data = self._peek(e["path"])
            if data is None:
                raise UnavailableError("report could not be read", code="report_unreadable")
            cached = (mtime, data)
            self._cache[report_id] = cached
        return e, cached[1]

    def section(self, report_id: str, section: str) -> dict[str, Any]:
        e, report = self.load(report_id)
        builders = SECTIONS[e["kind"]]
        if section not in builders:
            raise NotFoundError(
                f"section {section!r} does not exist for {e['kind']} reports; "
                f"choose from {sorted(builders)}",
                code="section_not_found",
            )
        data = builders[section](report)
        empty = data is None or (isinstance(data, dict) and all(v is None for v in data.values()))
        reason = None
        if empty:
            reason = UNAVAILABLE_REASON.get(
                (e["kind"], section), "this report does not contain the section"
            )
        return envelope(
            e, section, not empty, None if empty else scrub(data), reason, report.get("disclaimer")
        )

    def latest(self, kind: str) -> str | None:
        with self._lock:
            items = [e for e in self._index.values() if e["kind"] == kind]
        items.sort(key=lambda e: e.get("created_at") or "", reverse=True)
        return items[0]["report_id"] if items else None


def envelope(
    e: dict | None,
    section: str,
    available: bool,
    data: Any,
    reason: str | None,
    disclaimer: str | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "report_id": e and e.get("report_id"),
        "report_type": e and e.get("report_type"),
        "schema_version": e and e.get("schema_version"),
        "created_at": e and e.get("created_at"),
        "section": section,
        "available": available,
        "reason": reason,
        "data": data,
        "notes": notes or [],
        "disclaimer": disclaimer or DISCLAIMER,
    }


class ModelCurves:
    """ROC, PR and calibration for a registry model on its held-out test split."""

    def __init__(self, models: ModelResolver) -> None:
        self.models = models
        self._cache: dict[str, dict] = {}
        self._lock = threading.Lock()

    def curves(self, model_id: str, max_points: int = 200) -> dict[str, Any]:
        entry, art = self.models.registry.artifact(model_id)
        split = entry.split_record()
        source = {
            "report_id": None,
            "report_type": "model_evaluation",
            "schema_version": None,
            "created_at": entry.metadata.get("created_at"),
        }
        if split is None or split.get("generator") is None:
            return envelope(
                source,
                "curves",
                False,
                None,
                "curves need the held-out test split, which can only be "
                "reconstructed from verified provenance; this model's provenance "
                f"status is {entry.provenance.status}",
            )
        key = f"{entry.sha256}-{max_points}"
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        data = self._compute(entry, art, split, max_points)
        result = envelope(
            source,
            "curves",
            True,
            data,
            None,
            notes=[
                "Computed on the model's held-out test split, regenerated from its provenance "
                "record (synthetic data)."
            ],
        )
        with self._lock:
            self._cache[key] = result
        return result

    def _compute(self, entry: ModelEntry, art, split, max_points: int) -> dict[str, Any]:
        from sklearn.metrics import precision_recall_curve, roc_curve

        from sepsis_synth.config import LABEL, PATIENT_ID
        from sepsis_synth.evaluation import calibration_summary, classification_metrics
        from sepsis_synth.features import build_features
        from sepsis_synth.generator import generate_dataset
        from sepsis_synth.persistence import feature_config_from_dict
        from sepsis_synth.provenance import generator_config_from_dict

        ds = generate_dataset(generator_config_from_dict(split["generator"]))
        obs = ds.observations[ds.observations[PATIENT_ID].isin(set(split["patient_ids"]["test"]))]
        feats = build_features(obs, feature_config_from_dict(art.feature_config))
        y = feats[LABEL].to_numpy()
        p = art.predict_proba(feats)
        fpr, tpr, roc_t = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)

        def thin(*arrays):
            n = len(arrays[0])
            idx = np.unique(np.linspace(0, n - 1, min(n, max_points)).round().astype(int))
            return [np.asarray(a)[idx].tolist() for a in arrays]

        fpr_s, tpr_s, roc_ts = thin(fpr, tpr, np.minimum(roc_t, 1.0))
        rec_s, prec_s = thin(rec, prec)
        m = classification_metrics(y, p, art.threshold)
        from sepsis_synth.evaluation import to_jsonable

        return to_jsonable(
            {
                "model_id": entry.model_id,
                "split": "test",
                "n_rows": len(y),
                "n_patients": int(feats[PATIENT_ID].nunique()),
                "prevalence": float(y.mean()),
                "roc": {"fpr": fpr_s, "tpr": tpr_s, "thresholds": roc_ts, "auroc": m["auroc"]},
                "pr": {
                    "recall": rec_s,
                    "precision": prec_s,
                    "auprc": m["auprc"],
                    "baseline_precision": float(y.mean()),
                },
                "calibration": calibration_summary(y, p),
                "metrics_at_threshold": m,
                "point_sampling": f"up to {max_points} evenly spaced points per curve",
            }
        )
