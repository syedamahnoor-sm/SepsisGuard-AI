"""Phase 2 example: sparse labs -> temporal features -> baseline models -> JSON results.

Run with:  uv run python examples/train_baselines.py

All data is synthetic. The metrics printed here describe performance on illustrative
simulated data and are NOT evidence of clinical effectiveness.
"""

from __future__ import annotations

from pathlib import Path

from sepsis_synth import (
    FeatureConfig,
    GeneratorConfig,
    build_features,
    generate_patient_data,
    run_baselines,
    validate_dataframe,
    write_json,
)


def main() -> None:
    gen = GeneratorConfig(
        n_patients=200,
        hours=48,
        min_hours=24,  # variable observation lengths
        lab_interval_hours=6,  # labs every 6 h (random per-patient offset)
        lab_extra_draw_prob=0.05,  # plus occasional unscheduled draws
        missing_rate=0.05,
        seed=11,
    )
    obs = generate_patient_data(gen)
    print(validate_dataframe(obs).summary().splitlines()[0])

    feats = build_features(obs, FeatureConfig(windows=(3, 6, 12), trend_window=6))
    print(f"{len(feats):,} rows x {feats.shape[1] - 3} causal features")

    results = run_baselines(feats, seed=gen.seed, cv_folds=5, threshold_method="f1")
    print(results.comparison_table().round(3).to_string())
    path = write_json(results.to_dict(), Path("outputs") / "example_results.json")
    print(f"\nSaved {path}  (synthetic-data performance only)")


if __name__ == "__main__":
    main()
