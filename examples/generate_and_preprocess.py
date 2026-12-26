"""End-to-end example: generate -> validate -> split -> preprocess.

Run with:  uv run python examples/generate_and_preprocess.py

All data is synthetic and illustrative; it is not clinically meaningful.
"""

from __future__ import annotations

from sepsis_synth import (
    FEATURE_COLUMNS,
    GeneratorConfig,
    PreprocessingPipeline,
    generate_dataset,
    missing_value_summary,
    preprocess_splits,
    split_by_patient,
    split_features_labels,
    validate_dataframe,
)


def main() -> None:
    config = GeneratorConfig(n_patients=200, hours=48, seed=7, missing_rate=0.08)
    dataset = generate_dataset(config)
    df = dataset.observations
    print(f"Generated {len(df):,} rows for {df['patient_id'].nunique()} synthetic patients")
    print(df.head(), "\n")

    report = validate_dataframe(df)
    print(report.summary(), "\n")

    print("Missing values (top 5):")
    print(missing_value_summary(df, FEATURE_COLUMNS).head(), "\n")

    splits = split_by_patient(df, seed=config.seed)
    for name, ids in splits.patient_ids().items():
        print(f"{name:>10}: {len(ids):3d} patients")

    processed, pipeline = preprocess_splits(
        splits, PreprocessingPipeline(add_missing_indicators=True)
    )
    x_train, y_train = split_features_labels(processed.train, pipeline.output_feature_columns)
    x_test, y_test = split_features_labels(processed.test, pipeline.output_feature_columns)
    print(f"\nX_train {x_train.shape}, positive rate {y_train.mean():.2%}")
    print(f"X_test  {x_test.shape}, positive rate {y_test.mean():.2%}")
    print("\nTrain feature means after scaling (should be ~0):")
    print(x_train[list(FEATURE_COLUMNS)].mean().round(3).to_string())


if __name__ == "__main__":
    main()
