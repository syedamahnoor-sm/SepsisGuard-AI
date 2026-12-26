"""Training provenance for model artifacts, including the SHAP explanation background.

Phase 6 could only check that a CLI ``--background`` did not contain the explained
patients; it could not show that the background came from the model's training cohort.
Artifacts written with :func:`save_artifact_with_provenance` close that gap. Next to
``model.joblib`` and ``metadata.json`` they store:

* ``split.json``: the dataset (generator) configuration, the split parameters and seed, the
  training seed, the patient IDs of each split and a SHA-256 fingerprint of each ID set;
* ``background.csv``: the explanation background rows (``patient_id``, ``timestamp`` and
  the model's feature columns), sampled from the **training** split only.

The SHA-256 of both files is recorded in ``metadata.json`` (whose own hash check covers the
model file), so the chain model <-> metadata <-> split <-> background is verifiable.

:func:`verify_provenance` performs the file-level checks (hashes, schema, every background
patient in the training split and in no other split). ``deep=True`` additionally regenerates
the synthetic cohort from the stored configuration, recomputes the split and the causal
features, and confirms the recorded IDs and every background value.

As with all joblib artifacts this is an integrity mechanism, **not** a security boundary:
anyone able to rewrite the files can rewrite their hashes. Artifacts without provenance
(Phase 3 and Phase 6 outputs) still load; their provenance is reported as ``unverifiable``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis_synth.config import PATIENT_ID, TIMESTAMP, GeneratorConfig
from sepsis_synth.evaluation import to_jsonable
from sepsis_synth.persistence import METADATA_FILE, ModelArtifact, _sha256, save_artifact
from sepsis_synth.preprocessing import DataSplits

PROVENANCE_SCHEMA_VERSION = "1.0"
SPLIT_FILE = "split.json"
BACKGROUND_FILE = "background.csv"
PARTS = ("train", "validation", "test")
VALUE_TOLERANCE = 1e-9


def fingerprint_ids(ids) -> str:
    """Order-independent SHA-256 of a set of patient identifiers."""
    joined = "\n".join(sorted({str(i) for i in ids}))
    return hashlib.sha256(joined.encode()).hexdigest()


def generator_config_to_dict(cfg: GeneratorConfig) -> dict[str, Any]:
    return to_jsonable(dataclasses.asdict(cfg))


def generator_config_from_dict(d: dict[str, Any]) -> GeneratorConfig:
    names = {f.name: f for f in dataclasses.fields(GeneratorConfig)}
    unknown = set(d) - set(names)
    if unknown:
        raise ValueError(f"unknown generator settings: {sorted(unknown)}")
    kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
    return GeneratorConfig(**kwargs)


DEFAULT_BACKGROUND_SIZE = 200


def training_background(
    splits: DataSplits, columns: list[str], n: int = DEFAULT_BACKGROUND_SIZE, seed: int = 42
) -> pd.DataFrame:
    """Reproducible random sample of training-split rows (keys plus ``columns``)."""
    from sepsis_synth.explain_shap import sample_background

    return sample_background(splits.train, n, seed, columns=[PATIENT_ID, TIMESTAMP, *columns])


def save_artifact_with_provenance(
    artifact: ModelArtifact,
    directory: str | Path,
    *,
    splits: DataSplits,
    background: pd.DataFrame,
    generator: GeneratorConfig | None,
    split_params: dict[str, Any],
    training_seed: int,
    data_source: str = "generated",
) -> Path:
    """Save ``artifact`` plus ``split.json`` and ``background.csv`` (see module docstring).

    ``background`` must contain ``patient_id``, ``timestamp`` and every feature column and
    must come from ``splits.train``; this is checked before anything is written.
    """
    directory = Path(directory)
    cols = list(artifact.feature_columns)
    missing = [c for c in (PATIENT_ID, TIMESTAMP, *cols) if c not in background.columns]
    if missing:
        raise ValueError(f"background is missing columns, e.g. {missing[:5]}")
    ids = splits.patient_ids()
    outside = set(background[PATIENT_ID]) - ids["train"]
    if outside:
        raise ValueError(f"background contains non-training patients, e.g. {sorted(outside)[:3]}")
    directory.mkdir(parents=True, exist_ok=True)
    split_doc = {
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "data_source": data_source,
        "generator": generator_config_to_dict(generator) if generator is not None else None,
        "split_params": split_params,
        "training_seed": training_seed,
        "patient_ids": {p: sorted(ids[p]) for p in PARTS},
        "fingerprints": {p: fingerprint_ids(ids[p]) for p in PARTS},
        "n_rows": {p: len(getattr(splits, p)) for p in PARTS},
    }
    split_path = directory / SPLIT_FILE
    split_path.write_text(json.dumps(split_doc, indent=1) + "\n")
    bg = background[[PATIENT_ID, TIMESTAMP, *cols]].copy()
    bg[TIMESTAMP] = pd.to_datetime(bg[TIMESTAMP]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    bg_path = directory / BACKGROUND_FILE
    bg.to_csv(bg_path, index=False, float_format="%.17g")
    artifact.metadata = {
        **artifact.metadata,
        "provenance": {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "split_file": SPLIT_FILE,
            "split_sha256": _sha256(split_path),
            "train_fingerprint": split_doc["fingerprints"]["train"],
            "background_file": BACKGROUND_FILE,
            "background_sha256": _sha256(bg_path),
            "background_rows": len(bg),
            "background_source": "training split",
            "training_seed": training_seed,
            "data_source": data_source,
        },
    }
    return save_artifact(artifact, directory)


@dataclass
class ProvenanceReport:
    """``status`` is ``verified``, ``unverifiable`` (no provenance) or ``failed``."""

    status: str
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    deep: bool = False
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "checks": self.checks,
            "reasons": self.reasons,
            "deep": self.deep,
            "summary": self.summary,
        }


def _read_metadata(directory: Path) -> dict[str, Any]:
    return json.loads((directory / METADATA_FILE).read_text())


def verify_provenance(directory: str | Path, *, deep: bool = False) -> ProvenanceReport:
    """Check an artifact directory's provenance files (see the module docstring)."""
    directory = Path(directory)
    meta = _read_metadata(directory)
    prov = meta.get("provenance")
    if not prov:
        return ProvenanceReport(
            "unverifiable",
            reasons=[
                "artifact has no provenance record (created before Phase 7); the training "
                "cohort and any explanation background cannot be verified"
            ],
        )
    checks: dict[str, bool] = {}
    reasons: list[str] = []

    def check(name: str, ok: bool, why: str) -> bool:
        checks[name] = bool(ok)
        if not ok:
            reasons.append(why)
        return bool(ok)

    # Fixed file names only: metadata cannot redirect verification to a different file
    # from the one the loaders read.
    if not check(
        "file_names",
        prov.get("split_file", SPLIT_FILE) == SPLIT_FILE
        and prov.get("background_file", BACKGROUND_FILE) == BACKGROUND_FILE,
        "provenance metadata names non-standard files",
    ):
        return ProvenanceReport("failed", checks, reasons)
    split_path = directory / SPLIT_FILE
    bg_path = directory / BACKGROUND_FILE
    if not check("split_file_present", split_path.is_file(), "split.json is missing"):
        return ProvenanceReport("failed", checks, reasons)
    if not check(
        "split_sha256", _sha256(split_path) == prov.get("split_sha256"), "split.json hash mismatch"
    ):
        return ProvenanceReport("failed", checks, reasons)
    split = json.loads(split_path.read_text())
    ids = {p: set(split["patient_ids"][p]) for p in PARTS}
    check(
        "fingerprints",
        all(fingerprint_ids(ids[p]) == split["fingerprints"][p] for p in PARTS)
        and split["fingerprints"]["train"] == prov.get("train_fingerprint"),
        "split fingerprints do not match the recorded patient IDs",
    )
    check(
        "disjoint_splits",
        not (
            ids["train"] & ids["validation"]
            or ids["train"] & ids["test"]
            or ids["validation"] & ids["test"]
        ),
        "patient IDs overlap between splits",
    )
    if not check("background_file_present", bg_path.is_file(), "background.csv is missing"):
        return ProvenanceReport("failed", checks, reasons)
    check(
        "background_sha256",
        _sha256(bg_path) == prov.get("background_sha256"),
        "background.csv hash mismatch",
    )
    bg = pd.read_csv(bg_path)
    cols = list(meta.get("feature_columns", []))
    check(
        "background_schema",
        list(bg.columns) == [PATIENT_ID, TIMESTAMP, *cols],
        "background columns do not match the model's feature schema",
    )
    bg_ids = set(bg[PATIENT_ID])
    check(
        "background_from_training",
        bool(bg_ids) and bg_ids <= ids["train"],
        "background contains patients outside the training split",
    )
    check(
        "background_not_in_evaluation",
        not (bg_ids & (ids["validation"] | ids["test"])),
        "background contains validation or test patients",
    )
    check(
        "background_rows",
        len(bg) == prov.get("background_rows"),
        "background row count differs from metadata",
    )
    summary = {
        "data_source": split.get("data_source"),
        "training_seed": split.get("training_seed"),
        "split_params": split.get("split_params"),
        "n_patients": {p: len(ids[p]) for p in PARTS},
        "train_fingerprint": split["fingerprints"]["train"],
        "background_rows": len(bg),
        "background_patients": len(bg_ids),
        "background_sha256": prov.get("background_sha256"),
        "generator": split.get("generator"),
    }
    if deep and all(checks.values()):
        _deep_checks(split, bg, cols, meta, check)
    status = "verified" if all(checks.values()) else "failed"
    return ProvenanceReport(status, checks, reasons, deep, summary)


def _deep_checks(split, bg, cols, meta, check) -> None:
    """Regenerate the cohort, recompute the split and features, compare everything."""
    from sepsis_synth.features import build_features
    from sepsis_synth.generator import generate_dataset
    from sepsis_synth.persistence import feature_config_from_dict
    from sepsis_synth.preprocessing import split_by_patient

    if split.get("generator") is None:
        check("deep_regeneration", False, "no generator configuration: data was not generated")
        return
    ds = generate_dataset(generator_config_from_dict(split["generator"]))
    feats = build_features(ds.observations, feature_config_from_dict(meta["feature_config"]))
    sp = split["split_params"]
    re_split = split_by_patient(
        feats,
        sp["train_size"],
        sp["validation_size"],
        sp["test_size"],
        seed=sp["seed"],
        stratify=sp.get("stratify", True),
    )
    re_ids = re_split.patient_ids()
    check(
        "deep_split_reproduced",
        all(fingerprint_ids(re_ids[p]) == split["fingerprints"][p] for p in PARTS),
        "re-running the recorded split does not reproduce the recorded patient IDs",
    )
    ref = feats.assign(**{TIMESTAMP: pd.to_datetime(feats[TIMESTAMP])}).set_index(
        [PATIENT_ID, TIMESTAMP]
    )
    key = pd.MultiIndex.from_arrays(
        [bg[PATIENT_ID], pd.to_datetime(bg[TIMESTAMP])], names=[PATIENT_ID, TIMESTAMP]
    )
    present = key.isin(ref.index)
    ok = bool(present.all())
    if ok:
        a = ref.loc[key, cols].to_numpy(dtype=float)
        b = bg[cols].to_numpy(dtype=float)
        same_nan = np.array_equal(np.isnan(a), np.isnan(b))
        ok = same_nan and bool(
            np.nanmax(np.abs(np.nan_to_num(a) - np.nan_to_num(b)), initial=0.0) <= VALUE_TOLERANCE
        )
    check(
        "deep_background_values",
        ok,
        "background rows do not match features recomputed from the training cohort",
    )


class ProvenanceIntegrityError(ValueError):
    """A provenance file changed after verification (hash of the bytes read differs)."""


def _read_verified(path: Path, expected_sha256: str | None) -> bytes:
    data = path.read_bytes()
    if expected_sha256 is None or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ProvenanceIntegrityError(f"{path.name} does not match its recorded SHA-256")
    return data


def load_background(
    directory: str | Path, feature_columns: list[str], expected_sha256: str | None = None
) -> pd.DataFrame:
    """The stored background. The bytes parsed are the bytes hashed and compared with
    ``expected_sha256`` (default: ``metadata.provenance.background_sha256``), so there is
    no check-then-reread window."""
    directory = Path(directory)
    if expected_sha256 is None:
        expected_sha256 = (_read_metadata(directory).get("provenance") or {}).get(
            "background_sha256"
        )
    data = _read_verified(directory / BACKGROUND_FILE, expected_sha256)
    bg = pd.read_csv(io.BytesIO(data))
    bg[TIMESTAMP] = pd.to_datetime(bg[TIMESTAMP])
    return bg[[PATIENT_ID, TIMESTAMP, *feature_columns]]


def load_split(directory: str | Path, expected_sha256: str | None = None) -> dict[str, Any]:
    """``split.json``, hash-checked (default: ``metadata.provenance.split_sha256``)."""
    directory = Path(directory)
    if expected_sha256 is None:
        expected_sha256 = (_read_metadata(directory).get("provenance") or {}).get("split_sha256")
    return json.loads(_read_verified(directory / SPLIT_FILE, expected_sha256))
