from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import (
    GeneratorConfig,
    StratificationWarning,
    generate_patient_data,
    patient_outcomes,
    split_by_patient,
    split_summary,
)
from sepsis_synth.tuning import grouped_cv


@pytest.fixture(scope="module")
def df():
    return generate_patient_data(
        GeneratorConfig(n_patients=150, hours=12, seed=4, deterioration_fraction=0.2)
    )


def _event_rate(part):
    return patient_outcomes(part).mean()


def test_patient_outcomes(df):
    out = patient_outcomes(df)
    assert len(out) == df["patient_id"].nunique()
    assert set(out.unique()) <= {0, 1}
    expected = df.groupby("patient_id")["risk_label"].max()
    assert (out == expected).all()


def test_zero_overlap_and_complete(df):
    s = split_by_patient(df, 0.6, 0.2, 0.2, seed=1, stratify=True)
    ids = s.patient_ids()
    assert not (
        ids["train"] & ids["validation"]
        or ids["train"] & ids["test"]
        or ids["validation"] & ids["test"]
    )
    assert ids["train"] | ids["validation"] | ids["test"] == set(df["patient_id"])
    assert len(s.train) + len(s.validation) + len(s.test) == len(df)


def test_outcome_balance(df):
    s = split_by_patient(df, 0.6, 0.2, 0.2, seed=1, stratify=True)
    overall = _event_rate(df)
    for part in (s.train, s.validation, s.test):
        assert abs(_event_rate(part) - overall) < 0.03


def test_stratification_beats_random_on_balance(df):
    worst_random, worst_strat = 0.0, 0.0
    overall = _event_rate(df)
    for seed in range(15):
        r = split_by_patient(df, 0.6, 0.2, 0.2, seed=seed)
        s = split_by_patient(df, 0.6, 0.2, 0.2, seed=seed, stratify=True)
        worst_random = max(worst_random, abs(_event_rate(r.test) - overall))
        worst_strat = max(worst_strat, abs(_event_rate(s.test) - overall))
    assert worst_strat < worst_random
    assert worst_strat < 0.03


def test_reproducible_and_order_independent(df):
    a = split_by_patient(df, seed=3, stratify=True)
    b = split_by_patient(df.sample(frac=1.0, random_state=0), seed=3, stratify=True)
    assert a.patient_ids() == b.patient_ids()
    assert a.patient_ids() != split_by_patient(df, seed=4, stratify=True).patient_ids()


def test_default_unstratified_behaviour_unchanged(df):
    a = split_by_patient(df, 0.6, 0.2, 0.2, seed=7)
    b = split_by_patient(df, 0.6, 0.2, 0.2, seed=7, stratify=False)
    assert a.patient_ids() == b.patient_ids()


def test_each_split_gets_events_when_feasible():
    # 3 event patients among 30: random splits can miss them; stratified must not.
    df = _tiny(n_event=3, n_total=30)
    assert patient_outcomes(df).sum() == 3
    for seed in range(10):
        s = split_by_patient(df, 0.6, 0.2, 0.2, seed=seed, stratify=True)
        for part in (s.train, s.validation, s.test):
            assert patient_outcomes(part).sum() >= 1


def _tiny(n_event: int, n_total: int = 12) -> pd.DataFrame:
    rows = []
    for i in range(n_total):
        label = 1 if i < n_event else 0
        for h in range(2):
            rows.append(
                {
                    "patient_id": f"SYN-{i + 1:05d}",
                    "timestamp": pd.Timestamp("2025-01-01") + pd.Timedelta(hours=h),
                    "risk_label": label,
                }
            )
    return pd.DataFrame(rows)


def test_infeasible_warns_and_still_splits():
    with pytest.warns(StratificationWarning, match="fewer than"):
        s = split_by_patient(_tiny(n_event=2), 0.6, 0.2, 0.2, seed=0, stratify=True)
    assert len(s.train) + len(s.validation) + len(s.test) == 24


def test_infeasible_raise_mode():
    with pytest.raises(ValueError, match="infeasible"):
        split_by_patient(_tiny(n_event=1), 0.6, 0.2, 0.2, stratify=True, on_infeasible="raise")


def test_single_class_warns():
    with pytest.warns(StratificationWarning, match="only one patient outcome class"):
        split_by_patient(_tiny(n_event=0), 0.6, 0.2, 0.2, stratify=True)


def test_no_warning_when_feasible(df):
    with warnings.catch_warnings():
        warnings.simplefilter("error", StratificationWarning)
        split_by_patient(df, 0.6, 0.2, 0.2, stratify=True)


def test_zero_size_split_allowed():
    s = split_by_patient(_tiny(n_event=4), 0.8, 0.2, 0.0, stratify=True)
    assert s.test.empty
    assert patient_outcomes(s.validation).sum() >= 1


def test_invalid_arguments(df):
    with pytest.raises(ValueError):
        split_by_patient(df, 0.5, 0.3, 0.3, stratify=True)
    with pytest.raises(ValueError):
        split_by_patient(df, stratify=True, on_infeasible="ignore")
    with pytest.raises(ValueError):
        split_by_patient(df.iloc[0:0], stratify=True)


def test_compatible_with_grouped_cv(df):
    s = split_by_patient(df, 0.6, 0.2, 0.2, seed=2, stratify=True)
    groups = s.train["patient_id"].to_numpy()
    y = s.train["risk_label"].to_numpy()
    for tr, va in grouped_cv(3, seed=2).split(np.zeros(len(y)), y, groups):
        assert not set(groups[tr]) & set(groups[va])
        assert y[va].sum() > 0


def test_split_summary(df):
    s = split_by_patient(df, 0.6, 0.2, 0.2, seed=1, stratify=True)
    summary = split_summary(s)
    assert sum(v["n_patients"] for v in summary.values()) == df["patient_id"].nunique()
    for v in summary.values():
        assert 0 <= v["patient_event_rate"] <= 1
        assert v["n_event_patients"] >= 1
