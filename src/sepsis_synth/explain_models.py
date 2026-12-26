"""Data and model preparation for the Phase 6 explanation experiments.

Models are trained with the project's own components so that what is explained is what
the rest of the toolkit produces:

* features: :func:`~sepsis_synth.features.build_features` (causal);
* split: outcome-stratified patient split (:func:`~sepsis_synth.preprocessing.split_by_patient`);
* estimator: :func:`~sepsis_synth.algorithms.make_estimator` defaults (no search, to keep
  the explanation experiments laptop-sized);
* calibration: Platt scaling fitted on patient-grouped out-of-fold training
  probabilities (:mod:`sepsis_synth.calibration`);
* threshold: chosen on the validation split for 80 % row recall;
* container: :class:`~sepsis_synth.persistence.ModelArtifact`, so explanations also work
  for models saved by ``train-model`` / ``experiment``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sepsis_synth.algorithms import make_estimator
from sepsis_synth.calibration import fit_calibrator, grouped_oof_probabilities
from sepsis_synth.config import LABEL, PATIENT_ID, GeneratorConfig
from sepsis_synth.evaluation import select_threshold
from sepsis_synth.experiment import CALIBRATION_FOLD_SEED_OFFSET, PHASE3_GENERATOR
from sepsis_synth.features import FeatureConfig, build_features, get_feature_columns
from sepsis_synth.generator import generate_dataset
from sepsis_synth.persistence import ModelArtifact
from sepsis_synth.preprocessing import DataSplits, split_by_patient


@dataclass
class ExplainData:
    """One cohort, its causal features and a single patient split shared by all models."""

    observations: pd.DataFrame
    patients: pd.DataFrame | None
    features: pd.DataFrame
    columns: list[str]
    splits: DataSplits
    feature_config: FeatureConfig = field(default_factory=FeatureConfig)

    def xy(self, part: str, columns: Sequence[str] | None = None):
        df = getattr(self.splits, part)
        return df[list(columns or self.columns)], df[LABEL].to_numpy()


def prepare_data(
    generator: GeneratorConfig = PHASE3_GENERATOR,
    seed: int = 42,
    *,
    observations: pd.DataFrame | None = None,
    patients: pd.DataFrame | None = None,
) -> ExplainData:
    if observations is None:
        ds = generate_dataset(generator)
        observations, patients = ds.observations, ds.patients
    fcfg = FeatureConfig()
    feats = build_features(observations, fcfg)
    cols = get_feature_columns(feats)
    splits = split_by_patient(feats, seed=seed, stratify=True)
    if splits.validation[LABEL].nunique() < 2 or splits.train[LABEL].nunique() < 2:
        raise ValueError("train and validation splits need both classes; use more patients")
    return ExplainData(observations, patients, feats, cols, splits, fcfg)


def fit_artifact(
    name: str,
    data: ExplainData,
    *,
    columns: Sequence[str] | None = None,
    seed: int = 42,
    calibration: str = "sigmoid",
    target_recall: float = 0.8,
    cv_folds: int = 3,
) -> ModelArtifact:
    """Fit ``name`` on the training split, calibrate on grouped OOF training scores,
    pick the threshold on validation; return a :class:`ModelArtifact`."""
    cols = list(columns or data.columns)
    x_tr, y_tr = data.xy("train", cols)
    groups = data.splits.train[PATIENT_ID].to_numpy()
    pipe = make_estimator(name, seed=seed).fit(x_tr, y_tr)
    if calibration == "none":
        from sepsis_synth.calibration import Calibrator

        cal = Calibrator("none")
    else:
        oof = grouped_oof_probabilities(
            make_estimator(name, seed=seed),
            x_tr,
            y_tr,
            groups,
            cv_folds=cv_folds,
            seed=seed + CALIBRATION_FOLD_SEED_OFFSET,
        )
        cal = fit_calibrator(calibration, oof, y_tr)
    x_va, y_va = data.xy("validation", cols)
    p_va = cal.transform(pipe.predict_proba(x_va)[:, 1])
    threshold = select_threshold(y_va, p_va, "recall", target_recall=target_recall)
    return ModelArtifact(
        name=name,
        pipeline=pipe,
        calibrator=cal,
        threshold=float(threshold),
        feature_columns=cols,
        feature_config=data.feature_config.to_dict(),
        metadata={
            "trained_on": "training split",
            "seed": seed,
            "hyperparameters": "defaults",
            "threshold_rule": f"validation row recall >= {target_recall}",
        },
    )


def patient_ids(data: ExplainData, part: str) -> list[str]:
    return sorted(getattr(data.splits, part)[PATIENT_ID].unique())


def stratified_rows(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Reproducible row sample with both labels represented (for explanation sets)."""
    rng = np.random.default_rng([seed, 67])
    pos = np.flatnonzero(df[LABEL].to_numpy() == 1)
    neg = np.flatnonzero(df[LABEL].to_numpy() == 0)
    k_pos = min(len(pos), max(1, n // 2))
    k_neg = min(len(neg), n - k_pos)
    idx = np.concatenate(
        [
            rng.choice(pos, k_pos, replace=False) if k_pos else [],
            rng.choice(neg, k_neg, replace=False) if k_neg else [],
        ]
    ).astype(int)
    return df.iloc[np.sort(idx)]
