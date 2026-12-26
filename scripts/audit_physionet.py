"""Print aggregate PhysioNet validation and split statistics."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter

from sepsisguard.data.physionet import FEATURE_COLUMNS, iter_patients
from sepsisguard.evaluation.splits import patient_level_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    cohorts = {}
    missing = Counter()
    labels = {}
    lengths = {}

    for patient in iter_patients(args.dataset):
        cohort = cohorts.setdefault(patient.cohort, Counter())
        cohort["patients"] += 1
        cohort["positive_patients"] += patient.septic
        cohort["hours"] += len(patient.labels)
        cohort["positive_hours"] += sum(patient.labels)
        labels[patient.patient_id] = int(patient.septic)
        lengths[patient.patient_id] = len(patient.labels)
        for row in patient.features:
            missing.update(
                name for name, value in zip(FEATURE_COLUMNS, row, strict=True) if math.isnan(value)
            )

    split = patient_level_split(labels)
    assignment = split.assignment()
    if len(split.train) + len(split.validation) + len(split.test) != len(assignment):
        raise RuntimeError("Patient split overlap")
    if assignment.keys() != labels.keys():
        raise RuntimeError("Patient split does not cover all records")

    partitions = {}
    for name in ("train", "validation", "test"):
        ids = getattr(split, name)
        partitions[name] = {
            "patients": len(ids),
            "positive_patients": sum(labels[pid] for pid in ids),
            "hours": sum(lengths[pid] for pid in ids),
        }
    hours = sum(lengths.values())
    report = {
        "cohorts": cohorts,
        "partitions": partitions,
        "record_length_hours": {
            "minimum": min(lengths.values()),
            "median": statistics.median(lengths.values()),
            "maximum": max(lengths.values()),
        },
        "missing_fraction": {name: missing[name] / hours for name in FEATURE_COLUMNS},
        "elapsed_seconds": round(perf_counter() - start, 2),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
