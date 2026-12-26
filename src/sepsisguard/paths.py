"""Canonical project paths, resolved relative to the repository root."""

from __future__ import annotations

import os
from pathlib import Path


def _find_root() -> Path:
    """Return the project root: $SEPSISGUARD_ROOT, else the nearest parent with pyproject.toml."""
    env = os.environ.get("SEPSISGUARD_ROOT")
    if env:
        return Path(env).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


PROJECT_ROOT = _find_root()
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
RESTRICTED_DATA_DIR = DATA_DIR / "restricted"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RUNS_DIR = ARTIFACTS_DIR / "runs"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DEFAULT_CONFIG = CONFIGS_DIR / "default.toml"
