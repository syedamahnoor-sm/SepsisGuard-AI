"""Launch the browser-test API against an isolated copy of the synthetic demo."""

import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from sepsis_synth.api.cli import cmd_serve

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    from argparse import Namespace

    source = ROOT / os.environ.get("SG_E2E_SOURCE", "outputs/app")
    if not (source / "app.db").is_file():
        print(f"Missing bootstrapped synthetic data at {source}", file=sys.stderr)
        return 1
    workspace = ROOT / "artifacts" / "playwright-data"
    workspace.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=workspace) as temp:
        target = Path(temp) / "demo"
        shutil.copytree(source, target)
        os.chdir(ROOT)
        return cmd_serve(
            Namespace(
                host="127.0.0.1",
                port=int(os.environ.get("SG_E2E_API_PORT", "8765")),
                data_dir=str(target),
            )
        )


if __name__ == "__main__":
    raise SystemExit(main())
