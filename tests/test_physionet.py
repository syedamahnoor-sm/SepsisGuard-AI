import math
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from sepsisguard.data.physionet import COLUMNS, causal_features, iter_patients
from sepsisguard.evaluation.splits import patient_level_split


def patient_text(hours, labels):
    rows = [
        "|".join([str(value), *["NaN"] * 38, str(hour), str(label)])
        for (hour, value), label in zip(hours, labels, strict=True)
    ]
    return "\n".join(["|".join(COLUMNS), *rows])


class TestPhysioNet(unittest.TestCase):
    def test_load_and_split_by_patient(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.zip"
            with ZipFile(path, "w") as archive:
                for index in range(20):
                    cohort = "A" if index < 10 else "B"
                    archive.writestr(
                        f"training_set{cohort}/p{index:06}.psv",
                        patient_text([(3, 70), (4, 80)], [0, index % 2]),
                    )
            patients = list(iter_patients(path))
        split = patient_level_split({patient.patient_id: patient.septic for patient in patients})
        self.assertEqual(len(split.assignment()), 20)
        self.assertFalse(split.train & split.test)
        self.assertFalse(split.train & split.validation)
        self.assertFalse(split.validation & split.test)
        self.assertEqual(len(patients[0].features[0]), 40)

    def test_reject_duplicate_hour(self):
        with tempfile.TemporaryDirectory() as directory:
            cohort = Path(directory) / "training_setA"
            cohort.mkdir()
            (cohort / "p000001.psv").write_text(
                patient_text([(3, 70), (3, 80)], [0, 1]), encoding="ascii"
            )
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                list(iter_patients(Path(directory)))

    def test_features_depend_only_on_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            cohort = Path(directory) / "training_setA"
            cohort.mkdir()
            path = cohort / "p000001.psv"
            hours = [(1, math.nan), (2, 80), (3, math.nan), (8, 100)]
            path.write_text(patient_text(hours, [0, 0, 1, 1]), encoding="ascii")
            with_future = list(causal_features(next(iter_patients(Path(directory)))))
            path.write_text(patient_text(hours[:3], [0, 0, 0]), encoding="ascii")
            prefix = list(causal_features(next(iter_patients(Path(directory)))))
        self.assertEqual(repr(with_future[:3]), repr(prefix))
        self.assertTrue(math.isnan(prefix[0][0]))
        self.assertEqual(prefix[2][0], 80)
        self.assertTrue(prefix[2][40])
        self.assertEqual(with_future[3][80], 100)
