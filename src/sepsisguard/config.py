"""Typed experiment configuration loaded from TOML (standard library only)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from sepsisguard.paths import DEFAULT_CONFIG

_VALID_SOURCES = {"synthetic", "physionet2019"}


@dataclass(frozen=True)
class DataConfig:
    source: str = "synthetic"
    synthetic_dir: str = "data/synthetic"
    restricted_dir: str = "data/restricted"
    patient_id_column: str = "patient_id"
    time_column: str = "ICULOS"
    label_column: str = "SepsisLabel"


@dataclass(frozen=True)
class SplitConfig:
    test_fraction: float = 0.20
    validation_fraction: float = 0.15
    stratify_by_patient_label: bool = True


@dataclass(frozen=True)
class EvaluationConfig:
    primary_metric: str = "pr_auc"
    metrics: tuple[str, ...] = ("pr_auc", "roc_auc", "recall", "precision", "f1", "specificity")
    threshold_selection: str = "max_f1_on_validation"
    cv_folds: int = 5


@dataclass(frozen=True)
class TrackingConfig:
    runs_dir: str = "artifacts/runs"
    models_dir: str = "artifacts/models"


@dataclass(frozen=True)
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def __post_init__(self) -> None:
        if self.data.source not in _VALID_SOURCES:
            raise ValueError(f"data.source must be one of {sorted(_VALID_SOURCES)}")
        s = self.split
        if not (0 < s.test_fraction < 1 and 0 <= s.validation_fraction < 1):
            raise ValueError("split fractions must lie in (0, 1)")
        if s.test_fraction + s.validation_fraction >= 1:
            raise ValueError("test_fraction + validation_fraction must be < 1")
        if self.evaluation.cv_folds < 2:
            raise ValueError("evaluation.cv_folds must be >= 2")


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """Load and validate a TOML config. Unknown keys raise TypeError (fail loudly)."""
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    ev = dict(raw.get("evaluation", {}))
    if "metrics" in ev:
        ev["metrics"] = tuple(ev["metrics"])
    return Config(
        seed=raw.get("project", {}).get("seed", 42),
        data=DataConfig(**raw.get("data", {})),
        split=SplitConfig(**raw.get("split", {})),
        evaluation=EvaluationConfig(**ev),
        tracking=TrackingConfig(**raw.get("tracking", {})),
    )
