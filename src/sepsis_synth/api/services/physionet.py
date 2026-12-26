"""Read only the allowlisted aggregate PhysioNet fields used by the dashboard."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

MODELS = (
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "K-Nearest Neighbours",
    "Support Vector Machine",
    "Histogram Gradient Boosting",
    "XGBoost",
)


class ValidationRow(BaseModel):
    model: str
    status: Literal["evaluated", "blocked"]
    auprc: float | None = None
    auroc: float | None = None
    f1: float | None = None


class ClusterRow(BaseModel):
    method: str
    n_clusters: int
    silhouette: float | None
    davies_bouldin: float | None


class AnomalyRow(BaseModel):
    method: str
    validation_flag_fraction: float


class ImportanceRow(BaseModel):
    feature: str
    mean_ap_decrease: float


class HeldOutMetrics(BaseModel):
    n: int
    threshold: float
    average_precision: float
    auroc: float
    recall: float
    specificity: float
    f1: float
    brier: float


class EarlyWarningSummary(BaseModel):
    observed_label_transitions: int
    left_censored_label_transitions: int
    first_alarm_at_least_six_hours_before_onset_proxy: int
    first_alarm_in_6_to_12_hour_window_before_onset_proxy: int
    negative_patients: int
    negative_patients_with_any_alarm: int


class ShapRow(BaseModel):
    feature: str
    mean_absolute_contribution: float


class PhysioNetSummary(BaseModel):
    validation: list[ValidationRow]
    clusters: list[ClusterRow]
    anomalies: list[AnomalyRow]
    pca_explained_variance_ratio: list[float]
    explanation_model: str | None
    importance: list[ImportanceRow]
    selected_model: str | None = None
    test: HeldOutMetrics | None = None
    early_warning: EarlyWarningSummary | None = None
    shap: list[ShapRow] = []


def _report(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_summary(directory: Path) -> PhysioNetSummary:
    supervised = _report(directory / "physionet_supervised.json")
    exploratory = _report(directory / "physionet_exploratory.json")
    validation = supervised.get("validation", {})
    explanation = supervised.get("validation_leader_explanation", {})
    test = supervised.get("test")
    early = supervised.get("early_warning")
    shap_values = explanation.get("shap", {}).get("mean_absolute_contributions", {})
    rows = []
    for model in MODELS:
        if model in validation:
            entry = validation[model]
            metrics = entry.get("best", {}).get("metrics", {})
            rows.append(ValidationRow(model=model, status=entry["status"], **metrics))
    return PhysioNetSummary(
        validation=rows,
        selected_model=supervised.get("selected_model"),
        test=HeldOutMetrics(average_precision=test["auprc"], **test) if test else None,
        early_warning=EarlyWarningSummary.model_validate(early) if early else None,
        shap=[
            ShapRow(feature=feature, mean_absolute_contribution=value)
            for feature, value in sorted(shap_values.items(), key=lambda item: -item[1])[:10]
        ],
        clusters=[
            ClusterRow(method=method, **exploratory["clusters"][method])
            for method in ("kmeans", "agglomerative", "dbscan", "gmm")
            if method in exploratory.get("clusters", {})
        ],
        anomalies=[
            AnomalyRow(method=method, **exploratory["anomalies"][method])
            for method in ("iqr", "isolation_forest", "lof")
            if method in exploratory.get("anomalies", {})
        ],
        pca_explained_variance_ratio=exploratory.get("pca_explained_variance_ratio", [])[:2],
        explanation_model=explanation.get("model"),
        importance=[ImportanceRow(**item) for item in explanation.get("importance", [])],
    )
