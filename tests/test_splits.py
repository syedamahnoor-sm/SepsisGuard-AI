"""Tests for the patient-level split safeguard (uses toy, fully synthetic IDs)."""

import unittest

from sepsisguard.evaluation import (
    PatientLeakageError,
    assert_disjoint_patients,
    patient_level_split,
)


def _toy_labels(n=200, positive_every=10):
    # Synthetic patient IDs; ~10% positive, mimicking a rare outcome.
    return {f"p{i:04d}": int(i % positive_every == 0) for i in range(n)}


class TestPatientLevelSplit(unittest.TestCase):
    def test_partitions_are_disjoint_and_complete(self):
        labels = _toy_labels()
        s = patient_level_split(labels, test_fraction=0.2, validation_fraction=0.15)
        self.assertFalse(s.train & s.test or s.train & s.validation or s.validation & s.test)
        self.assertEqual(s.train | s.validation | s.test, set(labels))

    def test_fractions_respected(self):
        s = patient_level_split(_toy_labels(), test_fraction=0.2, validation_fraction=0.15)
        self.assertEqual(len(s.test), 40)
        self.assertEqual(len(s.validation), 30)
        self.assertEqual(len(s.train), 130)

    def test_stratification_keeps_positives_in_every_partition(self):
        labels = _toy_labels()
        s = patient_level_split(labels)
        for part in (s.train, s.validation, s.test):
            prevalence = sum(labels[p] for p in part) / len(part)
            self.assertAlmostEqual(prevalence, 0.10, delta=0.02)

    def test_deterministic_given_seed(self):
        a = patient_level_split(_toy_labels(), seed=7)
        b = patient_level_split(_toy_labels(), seed=7)
        c = patient_level_split(_toy_labels(), seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a.test, c.test)

    def test_row_level_assignment_never_splits_a_patient(self):
        # Simulate hourly rows: several rows per patient.
        rows = [(f"p{i:04d}", hour) for i in range(50) for hour in range(5)]
        labels = {pid: 0 for pid, _ in rows}
        assign = patient_level_split(labels).assignment()
        per_patient = {}
        for pid, _ in rows:
            per_patient.setdefault(pid, set()).add(assign[pid])
        self.assertTrue(all(len(v) == 1 for v in per_patient.values()))

    def test_leak_detector_raises(self):
        with self.assertRaises(PatientLeakageError):
            assert_disjoint_patients(train={"a", "b"}, test={"b", "c"})

    def test_invalid_fractions(self):
        with self.assertRaises(ValueError):
            patient_level_split(_toy_labels(), test_fraction=0.7, validation_fraction=0.3)
        with self.assertRaises(ValueError):
            patient_level_split({})


if __name__ == "__main__":
    unittest.main()
