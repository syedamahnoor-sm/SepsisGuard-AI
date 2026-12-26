"""Feature-ablation methodology: same split, validation selection, default untouched."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from sepsis_synth.experiment import PHASE3_GENERATOR
from sepsis_synth.explain_ablation import (
    FEATURE_SETS,
    ablation_on_data,
    feature_set_columns,
    run_ablation,
)
from sepsis_synth.features import build_features, get_feature_columns


def test_feature_sets(xai_data):
    sets = feature_set_columns(xai_data.columns)
    assert tuple(sets) == FEATURE_SETS
    n = len(xai_data.columns)
    assert len(sets["all"]) == n
    assert len(sets["no_hours_since_admission"]) == n - 1
    assert len(sets["no_count_features"]) == n - 9
    assert len(sets["no_timing_no_counts"]) == n - 10
    assert "wbc_count_last" in sets["no_timing_no_counts"]
    assert "hours_since_admission" not in sets["no_timing_no_counts"]


def test_selection_uses_validation_only(xai_data):
    rows = pd.DataFrame(
        ablation_on_data(xai_data, ("logistic_regression", "decision_tree"), seed=1)
    )
    assert len(rows) == 8
    for _, g in rows.groupby("feature_set"):
        assert g["selected"].sum() == 1
        assert g.loc[g["selected"], "val_auprc"].iloc[0] == g["val_auprc"].max()
    assert (rows["test_prevalence"] == rows["test_prevalence"].iloc[0]).all()


def test_every_feature_set_uses_the_same_patient_rows(xai_data, monkeypatch):
    """One shared split: the rows requested per part are identical for every feature set."""
    seen: dict[str, set] = {}
    original = type(xai_data).xy

    def spy(self, part, columns=None):
        X, y = original(self, part, columns)
        seen.setdefault(part, set()).add(tuple(X.index))
        return X, y

    monkeypatch.setattr(type(xai_data), "xy", spy)
    ablation_on_data(xai_data, ("logistic_regression",), seed=1)
    assert set(seen) == {"train", "validation", "test"}
    assert all(len(v) == 1 for v in seen.values())


def test_run_ablation_summary():
    gen = replace(PHASE3_GENERATOR, n_patients=60, hours=30)
    r = run_ablation((5, 6), gen, ("logistic_regression",))
    assert set(r["summary"]) == set(FEATURE_SETS)
    assert r["summary"]["all"]["delta_vs_all_mean"] == 0
    for s in r["summary"].values():
        assert len(s["delta_vs_all_by_seed"]) == 2 and s["test_auprc_sd"] is not None
    assert "validation" in r["protocol"]


def test_default_feature_pipeline_is_unchanged(xai_data):
    """The ablation never alters the default feature set (shortcuts remain present)."""
    cols = get_feature_columns(build_features(xai_data.observations))
    assert "hours_since_admission" in cols and "heart_rate_count" in cols
    assert cols == xai_data.columns


def test_unknown_algorithm_rejected(xai_data):
    with pytest.raises(ValueError):
        ablation_on_data(xai_data, ("not_a_model",))
