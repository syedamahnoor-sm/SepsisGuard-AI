"""Report interpreter, package and disk status for SepsisGuard AI.

Standard library only, so it runs before any dependency is installed:
    python3 scripts/check_environment.py
Exit code 0 = core requirements satisfied; 1 = something required is missing.
"""

from __future__ import annotations

import importlib.metadata as md
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = (3, 12)
CORE = ["numpy", "pandas", "scikit-learn", "matplotlib"]
OPTIONAL = {
    "boost": ["xgboost-cpu", "lightgbm"],
    "xai": ["shap"],
    "api": ["fastapi", "uvicorn"],
    "dev": ["pytest", "ruff", "httpx"],
}
MIN_FREE_GB = 5.0


def _version(dist: str) -> str | None:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def main() -> int:
    ok = True
    py = sys.version_info[:2]
    print(f"Python      : {platform.python_version()} ({sys.executable})")
    if py != TARGET:
        print(f"  [WARN] target is {TARGET[0]}.{TARGET[1]}; run inside the project venv")
        ok = False
    print(f"Platform    : {platform.platform()}")
    print(f"In venv     : {sys.prefix != sys.base_prefix}")

    free_gb = shutil.disk_usage(ROOT).free / 1e9
    print(f"Disk free   : {free_gb:.1f} GB at {ROOT}")
    if free_gb < MIN_FREE_GB:
        print(f"  [WARN] < {MIN_FREE_GB} GB free; the full ML stack needs ~2 GB plus headroom")

    print("Core packages:")
    for d in CORE:
        v = _version(d)
        print(f"  {d:14s} {v or 'MISSING'}")
        ok &= v is not None
    for group, dists in OPTIONAL.items():
        print(f"Optional [{group}]:")
        for d in dists:
            print(f"  {d:14s} {_version(d) or '-'}")

    print("RESULT      :", "OK" if ok else "INCOMPLETE (see warnings above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
