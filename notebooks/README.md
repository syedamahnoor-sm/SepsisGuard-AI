# notebooks/

Notebooks are for **exploration and presentation only**. Reusable logic lives in
`src/sepsisguard/` and is imported here, so results are reproducible from scripts too.

Conventions:
- Name as `NN_topic.ipynb` (e.g. `01_eda_synthetic.ipynb`).
- Clear outputs before committing any notebook that touched restricted data.
- Load configuration via `sepsisguard.config.load_config()`; never hard-code seeds or paths.

Requires the `notebook` extra: `uv sync --extra notebook`.
