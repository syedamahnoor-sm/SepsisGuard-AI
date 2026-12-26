"""Seed and signal-strength studies with the exact configuration of the demo supervised
report written by ``api-bootstrap`` (``reports/supervised-demo``).

Writes two NEW report directories and refuses to overwrite either:

* ``<reports>/signal-study-demo/signal_study.json``: the whole experiment repeated for
  every seed at pre-onset signal strengths absent (0.0), weak (0.15) and strong (0.4);
* ``<reports>/seed-study-demo/seed_study.json``: the weak arm of that study. Weak (0.15)
  is the demo's own setting, so this is the demo experiment repeated over seeds.

Usage (about 30 minutes on a 12-thread laptop; 15 full experiments)::

    uv run python tools/run_demo_studies.py outputs/app/reports

The CLI ``seed-study`` / ``signal-study`` commands use the ``quick``/``extended`` presets,
whose cohort differs from the demo report; this script reuses the demo configuration so
the studies describe the same experiment the app shows. Synthetic data only.
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path

from sepsis_synth.algorithms import ALGORITHMS
from sepsis_synth.api.bootstrap import TRAINING_GENERATOR
from sepsis_synth.config import SIGNAL_STRENGTHS
from sepsis_synth.experiment import ExperimentConfig, run_signal_study
from sepsis_synth.export import write_json
from sepsis_synth.tuning import SearchConfig

SEEDS = [42, 1, 2, 3, 4]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reports", type=Path, help="reports directory, e.g. outputs/app/reports")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()

    sig_dir = args.reports / "signal-study-demo"
    seed_dir = args.reports / "seed-study-demo"
    for d in (sig_dir, seed_dir):
        if d.exists():
            raise SystemExit(f"refusing to overwrite {d}; move it away first")

    cfg = ExperimentConfig(
        name="api-demo",
        generator=TRAINING_GENERATOR,
        algorithms=ALGORITHMS,
        search=SearchConfig(budget="quick", cv_folds=3),
    )
    t0 = time.time()
    study = run_signal_study(cfg, dict(SIGNAL_STRENGTHS), args.seeds, verbose=True)
    created = datetime.now(UTC).isoformat(timespec="seconds")
    study["created_at"] = created
    study["provenance"] = {
        "generated_in": "Phase 8.8",
        "config": "identical to api-bootstrap supervised-demo (api-demo)",
        "seeds": args.seeds,
        "wall_seconds": time.time() - t0,
    }
    sig_dir.mkdir(parents=True)
    write_json(study, sig_dir / "signal_study.json")

    weak = dict(study["results"]["weak"])
    weak.pop("pre_onset_signal", None)
    weak["created_at"] = created
    weak["provenance"] = {
        "generated_in": "Phase 8.8",
        "source": "weak (0.15) arm of signal-study-demo; same configuration as supervised-demo",
        "seeds": args.seeds,
    }
    seed_dir.mkdir(parents=True)
    write_json(weak, seed_dir / "seed_study.json")
    print(f"wrote {sig_dir} and {seed_dir} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
