"""Read PhysioNet/CinC 2019 patient files without extracting or altering them."""

import math
import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from zipfile import ZipFile

COLUMNS = (
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "EtCO2",
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
    "Age",
    "Gender",
    "Unit1",
    "Unit2",
    "HospAdmTime",
    "ICULOS",
    "SepsisLabel",
)
FEATURE_COLUMNS = COLUMNS[:-1]
COHORTS = {"training_setA", "training_setB"}


@dataclass(frozen=True)
class PatientRecord:
    patient_id: str
    cohort: str
    features: tuple[tuple[float, ...], ...]
    labels: tuple[int, ...]

    @property
    def septic(self) -> bool:
        return 1 in self.labels


def _read_patient(stream: BinaryIO, path: PurePosixPath, cohort: str) -> PatientRecord:
    header = stream.readline().decode("utf-8-sig").strip().split("|")
    if tuple(header) != COLUMNS:
        raise ValueError(f"{path}: unexpected column schema")

    features = []
    labels = []
    previous_hour = 0
    for row_number, row in enumerate(stream, start=2):
        try:
            values = tuple(map(float, row.rstrip().split(b"|")))
        except ValueError as exc:
            raise ValueError(f"{path}:{row_number}: expected numeric values") from exc
        if len(values) != len(COLUMNS) or any(map(math.isinf, values)):
            raise ValueError(f"{path}:{row_number}: invalid row width or infinite value")
        hour, label = values[-2:]
        if not math.isfinite(hour) or not hour.is_integer() or hour <= previous_hour:
            raise ValueError(f"{path}:{row_number}: ICULOS must be strictly increasing")
        if label not in (0, 1) or (labels and label < labels[-1]):
            raise ValueError(f"{path}:{row_number}: invalid challenge label sequence")
        previous_hour = hour
        features.append(values[:-1])
        labels.append(int(label))

    if not labels:
        raise ValueError(f"{path}: no observations")
    return PatientRecord(path.stem, cohort, tuple(features), tuple(labels))


def iter_patients(source: Path) -> Iterator[PatientRecord]:
    """Stream patients from a ZIP or directory containing both training sets."""
    seen = set()
    cohorts = set()

    def identify(path: PurePosixPath) -> str:
        matches = COHORTS.intersection(path.parts[:-1])
        if len(matches) != 1 or not re.fullmatch(r"p[0-9]+", path.stem):
            raise ValueError(f"{path}: invalid cohort or patient ID")
        if path.stem in seen:
            raise ValueError(f"{path}: duplicate patient ID")
        seen.add(path.stem)
        cohort = matches.pop()
        cohorts.add(cohort)
        return cohort

    if source.is_dir():
        for path in sorted(source.rglob("*.psv")):
            relative = PurePosixPath(path.relative_to(source).as_posix())
            cohort = identify(relative)
            with path.open("rb") as stream:
                yield _read_patient(stream, relative, cohort)
    else:
        with ZipFile(source) as archive:
            for member in sorted(archive.infolist(), key=lambda item: item.filename):
                path = PurePosixPath(member.filename)
                if member.is_dir() or path.suffix != ".psv":
                    continue
                cohort = identify(path)
                with archive.open(member) as stream:
                    yield _read_patient(stream, path, cohort)

    if cohorts != COHORTS:
        raise ValueError(f"Missing training cohorts: {', '.join(sorted(COHORTS - cohorts))}")


CAUSAL_FEATURE_COLUMNS = (
    *FEATURE_COLUMNS,
    *(f"{name}_missing" for name in FEATURE_COLUMNS),
    *(f"{name}_trailing_6h_mean" for name in FEATURE_COLUMNS[:8]),
)


def causal_features(patient: PatientRecord) -> Iterator[tuple[float, ...]]:
    """Forward-fill within a patient and summarize observed vitals over six hours.

    Leading gaps remain NaN so a training-fitted transformer can impute them.
    The trailing window includes the current hour and the five preceding hours.
    """
    last = [math.nan] * len(FEATURE_COLUMNS)
    window = deque()
    for row in patient.features:
        hour = row[-1]
        missing = tuple(math.isnan(value) for value in row)
        for index, value in enumerate(row):
            if not missing[index]:
                last[index] = value
        window.append(row)
        while window[0][-1] <= hour - 6:
            window.popleft()
        means = []
        for index in range(8):
            observed = [record[index] for record in window if not math.isnan(record[index])]
            means.append(sum(observed) / len(observed) if observed else math.nan)
        yield (*last, *missing, *means)
