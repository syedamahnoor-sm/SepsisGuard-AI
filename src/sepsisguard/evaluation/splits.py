"""Leakage-safe, patient-level data splitting.

Every row of a patient (all ICU hours) lands in exactly one partition, so a
model is never evaluated on a patient it saw during training. Stratification
is by the patient-level outcome (ever septic), which keeps the rare positive
class represented in every partition.

Dependency-free on purpose: this is a safety-critical utility and is tested
without the scientific stack installed.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass


class PatientLeakageError(AssertionError):
    """Raised when the same patient appears in more than one partition."""


@dataclass(frozen=True)
class PatientSplit:
    train: frozenset[Hashable]
    validation: frozenset[Hashable]
    test: frozenset[Hashable]

    def assignment(self) -> dict[Hashable, str]:
        """Map each patient ID to its partition name."""
        out: dict[Hashable, str] = {}
        for name in ("train", "validation", "test"):
            for pid in getattr(self, name):
                out[pid] = name
        return out


def patient_level_split(
    patient_labels: Mapping[Hashable, int],
    *,
    test_fraction: float = 0.20,
    validation_fraction: float = 0.15,
    seed: int = 42,
    stratify: bool = True,
) -> PatientSplit:
    """Split patient IDs into disjoint train/validation/test sets.

    Args:
        patient_labels: patient ID -> patient-level label (1 if the patient ever
            develops sepsis, else 0). Build this from the label column with a
            per-patient max, never from row counts.
        test_fraction, validation_fraction: fractions of *patients* (not rows).
        seed: RNG seed for reproducibility.
        stratify: preserve the positive-patient ratio in every partition.
    """
    if not (0 < test_fraction < 1 and 0 <= validation_fraction < 1):
        raise ValueError("fractions must lie in [0, 1)")
    if test_fraction + validation_fraction >= 1:
        raise ValueError("test_fraction + validation_fraction must be < 1")
    if not patient_labels:
        raise ValueError("no patients to split")

    rng = random.Random(seed)
    strata: dict[int, list[Hashable]] = {}
    for pid, label in patient_labels.items():
        key = int(label) if stratify else 0
        strata.setdefault(key, []).append(pid)

    train, val, test = set(), set(), set()
    for key in sorted(strata):
        # Sort by repr before shuffling so results don't depend on dict order.
        ids = sorted(strata[key], key=repr)
        rng.shuffle(ids)
        n = len(ids)
        n_test = round(n * test_fraction)
        n_val = round(n * validation_fraction)
        test.update(ids[:n_test])
        val.update(ids[n_test : n_test + n_val])
        train.update(ids[n_test + n_val :])

    split = PatientSplit(frozenset(train), frozenset(val), frozenset(test))
    assert_disjoint_patients(train=split.train, validation=split.validation, test=split.test)
    return split


def assert_disjoint_patients(**partitions: Iterable[Hashable]) -> None:
    """Raise PatientLeakageError if any patient ID occurs in two partitions."""
    seen: dict[Hashable, str] = {}
    for name, ids in partitions.items():
        for pid in set(ids):
            if pid in seen:
                raise PatientLeakageError(
                    f"patient {pid!r} appears in both '{seen[pid]}' and '{name}'"
                )
            seen[pid] = name
