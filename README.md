# SepsisGuard AI

## Portfolio project

SepsisGuard AI is an independent portfolio project. The dashboard serves synthetic wards and interactive models. The separate
PhysioNet research panels read aggregate reports through FastAPI. Patient files,
research models and individual explanations remain local. This is an
educational prototype and has no clinical validation.

### Environment and startup

Use Windows PowerShell, Python 3.12.10, Node 22 or newer, and uv 0.14.0.
Verified Python package versions include XGBoost 3.4.1, SHAP 0.54.1,
scikit-learn 1.10.0, NumPy 2.5.5 and pandas 3.1.2.

```powershell
# Run from the extracted project root.
$env:UV_PROJECT_ENVIRONMENT = '.venv-windows'
uv sync --locked
npm.cmd --prefix frontend ci

$python = '.\.venv-windows\Scripts\python.exe'
$env:MPLBACKEND = 'Agg'
& $python -m sepsis_synth api-bootstrap --data-dir outputs/final-demo
& $python -m sepsis_synth serve --data-dir outputs/final-demo
```

Bootstrap runs once. Reuse an existing `outputs/final-demo/app.db` on
subsequent startups. In a separate PowerShell window at the project root, run
`npm.cmd --prefix frontend run dev`. Open `http://127.0.0.1:5173`.
The backend listens on `http://127.0.0.1:8000`.

For an isolated Windows launch or when the default ports are occupied, start
`& $python -m sepsis_synth serve --data-dir outputs/final-demo --port 8001`.
In the other terminal, enter `frontend`, set
`$env:SG_API_TARGET = 'http://127.0.0.1:8001'`, and run
`node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5175 --strictPort`.
The alternate ports were verified with the model evaluation page and the
proxied aggregate research endpoint.

### Reproduce the research and notebook

Acquire training sets A and B via the official PhysioNet challenge release. Place the ZIP at `data/restricted/archive.zip` or set `SEPSIS_PHYSIONET_PATH` to a local directory containing both extracted training sets.
The public release uses CC BY 4.0. Cite [the dataset](https://doi.org/10.13026/v64v-d857)
and the [challenge paper](https://doi.org/10.1097/CCM.0000000000004145).
The project keeps patient records and patient-level derivatives private.

```powershell
$python = '.\.venv-windows\Scripts\python.exe'
$env:SEPSIS_PHYSIONET_PATH = Join-Path (Get-Location) 'data/restricted/archive.zip'
$env:MPLBACKEND = 'Agg'
& $python scripts/audit_physionet.py $env:SEPSIS_PHYSIONET_PATH
& $python scripts/train_physionet.py $env:SEPSIS_PHYSIONET_PATH
& $python scripts/explore_physionet.py $env:SEPSIS_PHYSIONET_PATH

$env:UV_PROJECT_ENVIRONMENT = '.venv-windows'
uv pip install --python $python ipykernel
& $python scripts/execute_notebook.py SepsisGuard_AI_Final.ipynb
```

The report covers 40,336 patients and 1,552,210 hours. Validation average
precision selected Random Forest (0.1098). On 311,646 held-out hours it
achieved average precision 0.0976, AUROC 0.8009 and recall 0.2320 at the
validation F1 threshold. First alerts landed 6?12 hours before the
challenge-defined onset proxy for 21 of 503 patients with an observable
label transition. These results reflect a retrospective patient-disjoint
split of the public training cohorts. The [executed notebook](SepsisGuard_AI_Final.ipynb)
and [aggregate report](reports/physionet_supervised.json) provide the details.

The training command produces the selected pipeline and feature schema under `artifacts/physionet`.
Regenerate them from source and the local archive. Keep the serialized
estimator and signed individual explanations off GitHub. Load serialized
models only from a trusted local training run. The aggregate report contains
no raw records and can be inspected separately.

### Application tests

```powershell
$python = '.\.venv-windows\Scripts\python.exe'
$env:PYTHONPATH = 'src;backend'
$env:MPLBACKEND = 'Agg'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& $python -m pytest
& $python -m ruff check src tests scripts tools frontend/e2e/start_backend.py
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend test -- --maxWorkers=2
npm.cmd --prefix frontend run build

& $python tools/run_demo_studies.py outputs/final-demo/reports --seeds 42 1
$env:SG_E2E_SOURCE = 'outputs/final-demo'
$env:SG_E2E_BROWSER_EXECUTABLE = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
& $python scripts/test_browser_windows.py
```

The Windows Playwright launcher uses the project interpreter and copies the
synthetic demo into its own fixture directory. The explicit Chrome executable
was used for this Windows run. If it is omitted, Playwright uses its bundled
Chromium, installed with `npx playwright install chromium` from `frontend`. The seed
and signal studies were generated with a bounded two-seed configuration for
the private demonstration. Omit `--seeds` to regenerate the original
five-seed protocol in a fresh directory.

Original application source is MIT-licensed. Third-party dependencies and assets retain their own licenses. PhysioNet/CinC 2019 data is licensed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite Reyna et al., *Early Prediction of Sepsis from Clinical Data*, PhysioNet v1.0.0, DOI 10.13026/v64v-d857, and the challenge paper DOI 10.1097/CCM.0000000000004145. The archived study figures and summaries are derived research outputs.

The remaining sections document the transferred synthetic application and its
historical Phase 1?8.8 results. They describe its original environment.


A toolkit for an educational early-sepsis prediction project. It covers:

- generating **synthetic** patient time-series data
- validating that data
- leakage-aware preprocessing
- causal temporal features
- baseline machine-learning models and their evaluation
- (Phase 3) seven tuned and calibrated algorithms, patient-level early-warning metrics,
  saved models with integrity checks, and versioned experiment reports with plots
- (Phase 4) unsupervised learning: patient and observation feature matrices, four
  clustering algorithms, PCA, descriptive cluster profiles, and three anomaly detectors
  evaluated against retained synthetic ground truth
- (Phase 5) NLP on **synthetic** clinical-style notes: an original note generator,
  preprocessing, BoW/TF-IDF, four text classifiers with template-held-out evaluation,
  rule-based concept extraction with negation and history, and an optional multimodal
  comparison. The intended PhysioNet structured dataset has no clinical notes.
- (Phase 6) explainability: global importance (SHAP, held-out permutation, built-in),
  individual and over-time explanations with a stable JSON schema for a future dashboard,
  feature groups, a timing-shortcut ablation, text-model explanations and robustness
  checks. Explanations describe how models trained on synthetic data behave. They are
  not clinical evidence and do not identify causes.
- (Phase 7) a **local-only FastAPI backend** (`sepsis_synth.api`): a model registry with
  integrity and training-provenance checks, prediction, cohorts and patients, a
  step-by-step monitoring simulation with alerts in SQLite, explanations, NLP,
  unsupervised results, read-only analytics and a dashboard summary. See
  [Phase 7](#phase-7-local-fastapi-backend) and `docs/frontend_integration.md`.
- (Phase 8) **SepsisGuard AI**, a local React + TypeScript web interface (`frontend/`) for
  monitoring, prediction, explanations, model comparison, unsupervised results, anomaly
  screening and NLP, with mocked and real-browser tests. See
  [Phase 8](#phase-8-react-frontend-sepsisguard-ai) and `docs/demo_guide.md`.

> **Educational software only. Not a medical device.**
> Every record is fictional and produced by a random generator. The value distributions,
> deterioration patterns, measurement schedules and risk labels are illustrative choices made
> to give software a plausible-looking shape of data. They are **not clinically validated**.
> Model metrics reported by this package describe performance on that synthetic data only and
> are **not evidence of clinical effectiveness**. Do not use any part of it for diagnosis,
> treatment, triage or any other clinical decision.

## Run SepsisGuard AI locally (WSL / Linux)

Everything runs on `127.0.0.1`; nothing is exposed to the network and no external
service is contacted at runtime. Tested on WSL2 (Ubuntu, kernel 6.18) with uv and the
project-local Node LTS.

```bash
# 1. Open the project
cd ~/projects/sepsisguard-public-dev

# 2. Install (once). Python deps into .venv; Node LTS into frontend/.tools (SHA-256
#    verified, no global install); then the locked frontend packages.
uv sync
bash frontend/scripts/setup-node.sh
(cd frontend && source scripts/env.sh && npm ci)

# 3. Prepare models, cohorts and demo reports (once, ~3 min; the server never trains)
uv run sepsis-synth api-bootstrap --data-dir outputs/app
#    Optional, ~30 min: seed and signal-strength studies shown under Model evaluation
uv run python tools/run_demo_studies.py outputs/app/reports

# 4. Start backend (127.0.0.1:8000) and frontend (127.0.0.1:5173) together
cd frontend && source scripts/env.sh
bash scripts/dev.sh
#    or the production build:  npm run build && bash scripts/dev.sh --preview   (port 4173)

# 5. Open http://127.0.0.1:5173 in a browser (Windows browsers reach WSL's loopback).
#    API docs: http://127.0.0.1:8000/docs

# 6. Stop: press Ctrl+C in the dev.sh terminal. Both servers stop; nothing is left behind.
```

Tests (from the repository root unless noted):

```bash
uv run pytest -q                                   # backend
uv run ruff check . && uv run ruff format --check src tests tools
cd frontend && source scripts/env.sh
npm run lint && npm run typecheck && npm test && npm run build
bash scripts/setup-browser.sh                      # once: project-local Chromium + libs
LD_LIBRARY_PATH=$PWD/.tools/syslibs/root/usr/lib/x86_64-linux-gnu npm run test:e2e
#   Playwright starts its own backend (:8765, on a copy of outputs/app) and Vite (:5174),
#   so it never touches your data or running servers. ~20 min for the full suite.
```

Troubleshooting:

| Symptom | Fix |
|---|---|
| `port 8000 ... already in use` from `dev.sh` | The app (or another server) is already running. Use it, stop it, or pick other ports: `SG_API_PORT=8001 SG_WEB_PORT=5175 bash scripts/dev.sh`. A second Vite *dev* server for the same project is refused by Vite itself; `--preview` works alongside. |
| `No backend data in outputs/app` | Run step 3 (`api-bootstrap`). |
| `npm: command not found` | `source scripts/env.sh` in `frontend/` first (project-local Node). |
| Header shows "Backend unavailable" | The backend is not running or crashed; check the `dev.sh` terminal. Pages show an explicit error, never placeholder data. |
| A research view says "Not available" | The stored report predates that section. Re-run `api-bootstrap --force` (rebuilds the demo directories) or the optional studies. |
| Playwright: missing `libnss3` / `libasound` | Run `bash scripts/setup-browser.sh` and pass the `LD_LIBRARY_PATH` above. |
| Monitoring clock does not move | The session is paused or completed, or the API is used directly without `POST /simulations/{id}/sync` (reads never advance it; see [Monitoring simulation](#monitoring-simulation)). |

## Purpose

- Give ML experiments and dashboard prototypes realistic-*looking* hourly vital-sign and lab data, without touching real patient records.
- Catch data-quality problems early with explicit validation errors and warnings.
- Show leakage-safe practice end to end:
  - splits by patient
  - transforms fit on training data only
  - features that only look backwards in time
  - thresholds chosen on validation data
- Produce structured JSON results that a future dashboard can read.

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. uv can provide Python 3.12 itself.

```bash
uv sync            # creates .venv with numpy, pandas, scikit-learn, xgboost-cpu, matplotlib, pytest, ruff
```

Phase 6 adds `shap`; Phase 7 adds `fastapi`, `uvicorn` and `pydantic` (runtime) and
`httpx` (dev, for the test client). SQLite is the standard-library `sqlite3`.

Runtime dependencies are `numpy`, `pandas`, `scikit-learn`, `xgboost-cpu` and `matplotlib`. The CPU-only `xgboost-cpu` wheel provides the usual `import xgboost`. It avoids the large NVIDIA/NCCL packages that the default `xgboost` wheel pulls in on Linux. `pytest` and `ruff` are in the `dev` group, which `uv sync` installs by default.

## Architecture

```
generate ──► validate ──► features ──► split by patient ──► CV / fit / threshold / evaluate ──► JSON
(generator)  (validation)  (features)   (preprocessing)      (models + evaluation)              (export)
```

```
.
├── pyproject.toml                  # metadata, dependencies, `sepsis-synth` entry point, pytest/ruff config
├── README.md
├── examples/
│   ├── generate_and_preprocess.py  # Phase 1 demo: generate → validate → split → impute/scale
│   └── train_baselines.py          # Phase 2 demo: sparse labs → features → baselines → JSON
├── src/sepsis_synth/
│   ├── __init__.py                 # public API
│   ├── __main__.py                 # `python -m sepsis_synth`
│   ├── config.py                   # column names, GeneratorConfig, default valid ranges
│   ├── generator.py                # synthetic time series, measurement schedules, variable lengths
│   ├── validation.py               # data-quality checks → ValidationReport
│   ├── preprocessing.py            # missingness analysis, causal imputation (MAP-consistent), scaling, patient splits
│   ├── features.py                 # causal temporal feature engineering
│   ├── models.py                   # baseline pipelines, grouped CV, run_baselines
│   ├── evaluation.py               # metrics, threshold selection, calibration
│   ├── export.py                   # CSV / JSON helpers
│   ├── algorithms.py               # Phase 3: 7 algorithms, per-model preprocessing, imbalance handling, search spaces
│   ├── tuning.py                   # Phase 3: grouped Grid/RandomizedSearchCV
│   ├── calibration.py              # Phase 3: grouped out-of-fold Platt / isotonic calibration
│   ├── early_warning.py            # Phase 3: alerts with cooldown, patient-level metrics
│   ├── persistence.py              # Phase 3: model artifacts, SHA-256 integrity, schema checks, risk bands
│   ├── plots.py                    # Phase 3: ROC, PR, calibration, confusion matrix, comparison, lead time
│   ├── experiment.py               # Phase 3: end-to-end protocol, presets, seed/signal studies
│   ├── unsupervised_data.py        # Phase 4: patient/observation matrices, train-only preprocessing
│   ├── clustering.py               # Phase 4: K-Means, agglomerative, DBSCAN, GMM, metrics, K selection, stability
│   ├── dimensionality.py           # Phase 4: PCA, explained variance, feature contributions
│   ├── anomaly.py                  # Phase 4: Isolation Forest, LOF, IQR rule, invalid-row separation, evaluation
│   ├── unsupervised_experiment.py  # Phase 4: end-to-end unsupervised protocol, profiles, report
│   ├── unsupervised_plots.py       # Phase 4: elbow, silhouette, PCA, dendrogram, heatmap, anomaly figures
│   ├── text_generator.py           # Phase 5: synthetic labelled notes, time-aligned patient notes, alignment
│   ├── text_preprocessing.py       # Phase 5: normalisation, tokens, abbreviations, negation-safe stop words, n-grams
│   ├── nlp_models.py               # Phase 5: BoW/TF-IDF, NB/CNB/LR/LinearSVC pipelines, metrics, text-model persistence
│   ├── nlp_experiment.py           # Phase 5: template-family splits, selection, test, error analysis, report
│   ├── concepts.py                 # Phase 5: rule-based concepts with affirmed/negated/historical status
│   ├── multimodal.py               # Phase 5: structured vs text vs combined on one patient split
│   ├── nlp_plots.py                # Phase 5: confusion matrices, comparison, template gap, frequencies
│   ├── nlp_cli.py                  # Phase 5: NLP sub-commands
│   └── cli.py                      # command-line interface
└── tests/                          # pytest suite
```

## Command-line interface

`uv sync` installs the `sepsis-synth` command into the project environment. `uv run python -m sepsis_synth` also works.

```bash
# 1. Generate data: labs every 6 h, variable stays of 24–48 h
uv run sepsis-synth generate -o outputs/obs.csv --n-patients 300 --hours 48 --min-hours 24 \
    --lab-interval 6 --lab-extra-draw-prob 0.05 --seed 42

# 2. Validate (exit code 1 if there are errors), optionally save the report as JSON
uv run sepsis-synth validate outputs/obs.csv --report-json outputs/validation.json

# 3. Build causal features (input must pass validation)
uv run sepsis-synth features outputs/obs.csv -o outputs/features.csv --windows 3 6 12 --trend-window 6

# 4. Train and evaluate both baselines and write JSON results
uv run sepsis-synth train outputs/features.csv -o outputs/results.json \
    --cv-folds 5 --threshold-method f1          # or: youden | recall --target-recall 0.8 | --threshold 0.4

# Or run every step in one go:
uv run sepsis-synth demo -o outputs/demo --n-patients 300 --hours 48 --min-hours 24 \
    --lab-interval 6 --lab-extra-draw-prob 0.05 --seed 42
```

Phase 3 commands:

```bash
# Compare all 7 algorithms (quick preset; ~2 min on a laptop). Writes report.json,
# model_comparison.csv, figures/*.png and model/ (the selected model).
uv run sepsis-synth experiment --config quick -o outputs/phase3_quick --verbose
#   --models xgboost knn ...   --cv-folds 5   --n-iter 20   --target-recall 0.8
#   --cooldown-hours 6   --seed 7   --n-patients 400   --no-plots   --config extended

# Repeat over seeds, or over pre-onset signal strengths (absent 0.0 / weak 0.15 / strong 0.4)
uv run sepsis-synth seed-study --seeds 11 22 33 -o outputs/seed_study.json
uv run sepsis-synth signal-study --strengths absent weak strong --seeds 11 22 \
    --models logistic_regression hist_gradient_boosting xgboost -o outputs/signal_study.json

# Generate a cohort together with its hidden metadata (for evaluation only)
uv run sepsis-synth generate -o outputs/new.csv --patients-output outputs/new_patients.csv \
    --n-patients 50 --hours 48 --min-hours 24 --lab-interval 6 --pre-onset-signal 0.15 \
    --confounder-fraction 0.25 --state-dependent-lab-prob 0.25 --min-onset-hour 12 --seed 777

# Train one algorithm on your own observations CSV (same protocol, one model)
uv run sepsis-synth train-model --input outputs/new.csv --patients outputs/new_patients.csv \
    --algorithm xgboost -o outputs/xgb

# Score with a saved model: whole file, or selected patients
uv run sepsis-synth predict --model outputs/phase3_quick/model --input outputs/new.csv -o outputs/preds.csv
uv run sepsis-synth predict --model outputs/phase3_quick/model --input outputs/new.csv \
    --patient-id SYN-00007 -o outputs/one.csv

# Evaluate a saved model on a labelled cohort (row-level + patient-level metrics)
uv run sepsis-synth evaluate-model --model outputs/phase3_quick/model --input outputs/new.csv \
    --patients outputs/new_patients.csv --cooldown-hours 6 -o outputs/eval.json
```

`predict` writes `patient_id, timestamp, probability, risk_category, alert`. If a model file fails its integrity check, the command exits with code 2.

`demo` writes `observations.csv`, `validation.json`, `features.csv` and `results.json`. Exit codes are 0 for success, 1 for validation errors, and 2 for bad input or arguments. Run `sepsis-synth <command> --help` to see every option.

## Python usage

```python
from sepsis_synth import (
    FeatureConfig,
    GeneratorConfig,
    build_features,
    generate_dataset,
    run_baselines,
    validate_dataframe,
    write_json,
)

cfg = GeneratorConfig(
    n_patients=200,
    hours=48,
    min_hours=24,  # variable observation lengths (None = all patients get `hours`)
    vital_interval_hours=1,  # vitals hourly
    lab_interval_hours=6,  # WBC + lactate every 6 h, random per-patient offset
    lab_extra_draw_prob=0.05,  # occasional unscheduled lab draws
    missing_rate=0.05,
    abnormal_rate=0.01,
    seed=7,
)
ds = generate_dataset(cfg)
obs = ds.observations  # one row per patient-hour
# ds.patients holds hidden simulation info (deterioration flag, onset hour, length).
# Use it only for analysis and tests, never as model input.

assert validate_dataframe(obs).is_valid

feats = build_features(obs, FeatureConfig(windows=(3, 6, 12), trend_window=6))
results = run_baselines(feats, seed=7, cv_folds=5, threshold_method="f1")
print(results.comparison_table().round(3))
write_json(results.to_dict(), "outputs/results.json")
```

The Phase 1 preprocessing API is unchanged: `split_by_patient`, `MissingValueImputer`, `StandardScaler`, `PreprocessingPipeline`, `preprocess_splits` and `split_features_labels`. See `examples/generate_and_preprocess.py`.

## Synthetic data generator

**How the data is generated (illustrative):**

- Each patient gets their own baseline for every signal, with small age effects.
- Hourly variation follows an AR(1) process, with a mild 24-hour cycle for heart rate and temperature.
- About `deterioration_fraction` of patients get a random onset hour in the middle half of *their own* observation window. From that hour, signals ramp over `ramp_hours` towards a sepsis-like pattern: higher HR, RR, temperature, WBC and lactate, and lower BP and SpO₂.
- Isolated abnormal readings (artifacts) and MCAR missing values are injected independently of deterioration.
- **Measurement schedules (Phase 2):**
  - Vital signs are recorded every `vital_interval_hours`.
  - Labs (WBC and lactate, drawn together) are scheduled every `lab_interval_hours` from a random per-patient offset, plus unscheduled draws with probability `lab_extra_draw_prob`.
  - Rows stay hourly. Values that were not measured are missing.
- **Variable lengths (Phase 2):** with `min_hours` set, each patient's stay is drawn uniformly from `[min_hours, hours]`.
- `risk_label = 1` from `prediction_horizon_hours` before onset onwards, for deteriorating patients only. It comes from the hidden trajectory, not from the noisy observed values.

**Phase 3 options.** All are off by default, and their randomness comes from a third seeded stream, so default output stays byte-identical to Phase 1 (checked by test).

| Option | Effect |
|---|---|
| `pre_onset_signal` (0–1), `pre_onset_hours` | Gradual change *before* onset. Over the last `pre_onset_hours` before onset the effect ramps linearly from 0 to `pre_onset_signal` × full effect, then continues smoothly to the full effect after onset. Presets: `SIGNAL_STRENGTHS = {absent: 0.0, weak: 0.15, strong: 0.4}`. Labels do not change. |
| `effect_variability` | Per-patient log-normal multiplier on the size of the deterioration effect (mean 1). Some septic patients change only a little. |
| `baseline_sd_scale` | Widens between-patient baseline spread, so healthy and septic ranges overlap more. |
| `confounder_fraction` | Fraction of *non-deteriorating* patients who get one transient non-sepsis episode (3 h rise, 0–8 h plateau, 3 h recovery). Types: `hypovolaemia` (HR↑, BP↓, lactate↑), `inflammatory` (temp↑, HR↑, WBC↑), `respiratory` (SpO₂↓, RR↑). Labels stay 0. |
| `state_dependent_lab_prob` | Extra lab draws with probability ∝ current severity (deterioration or episode). Missingness becomes informative, as in real wards. Only has an effect when labs are scheduled. |
| `min_onset_hour` | Onset is never earlier than this hour. Stays too short to fit it become non-deteriorating, so short stays cannot have unrealistic onsets. |

`generate_dataset(...).patients` now also contains `confounder_type` and `confounder_start_hour`.

**Backward compatibility.** The Phase 2 scheduling options draw their randomness from a separate seeded stream. With their default values, generated data is byte-for-byte identical to Phase 1 for the same seed. The tests check this: switching on sparse labs leaves every non-lab column unchanged.

## Data dictionary

| Column | Type | Unit | Description |
|---|---|---|---|
| `patient_id` | string | | Synthetic identifier `SYN-00001` … `SYN-99999` |
| `age` | int | years | Constant per patient |
| `timestamp` | datetime64 | | Hourly, starting at `start_time` |
| `heart_rate` | float | beats/min | vital sign |
| `oxygen_saturation` | float | % | vital sign (SpO₂) |
| `temperature` | float | °C | vital sign |
| `systolic_bp` | float | mmHg | vital sign |
| `diastolic_bp` | float | mmHg | vital sign. Always kept ≥ 10 mmHg below systolic |
| `mean_arterial_pressure` | float | mmHg | Derived: (SBP + 2·DBP) / 3. Missing if SBP or DBP is missing |
| `respiratory_rate` | float | breaths/min | vital sign |
| `wbc_count` | float | ×10⁹/L | lab value (sparse when `lab_interval_hours > 1`) |
| `lactate` | float | mmol/L | lab value (sparse when `lab_interval_hours > 1`) |
| `risk_label` | int (0/1) | | Simulated target. **Never a feature** |

**Default valid ranges** (used for clipping and validation, and overridable): age 0–120, HR 20–250, SpO₂ 50–100, temp 30–43, SBP 50–250, DBP 20–150, MAP 30–200, RR 4–60, WBC 0.1–100, lactate 0.1–20.

## Validation checks

`validate_dataframe` returns a `ValidationReport`. Errors make `is_valid` false. Warnings do not.

| Check | Error | Warning |
|---|---|---|
| `required_columns` | missing columns | |
| `dtype` | non-string IDs, non-datetime timestamps, non-numeric vitals, non-integer labels | non-integer ages |
| `patient_id` | missing IDs, IDs not matching `^SYN-\d{5}$` (configurable) | age varies within a patient |
| `timestamps` | NaT, unparseable values | not aligned to the hour; rows out of time order within a patient (downstream code sorts them) |
| `duplicates` | repeated `(patient_id, timestamp)` | |
| `missing_values` | missing age/label, a vital 100 % missing (threshold configurable) | any missingness above the warning threshold |
| `range` | values outside configured ranges | diastolic ≥ systolic |
| `labels` | labels not in {0, 1} | |
| `empty` | | frame has no rows |

Sparse labs always produce high-missingness **warnings** for `wbc_count` and `lactate`. This is expected.

## Preprocessing and MAP consistency

- `split_by_patient` puts every row of a patient into exactly one split. It is seeded and does not depend on row order.
- `MissingValueImputer` first forward-fills within each patient, so values only move from past to present. It then fills remaining gaps with **training-set** medians.
  - `max_ffill_hours` limits forward filling by elapsed clock time since the last observation, not by number of rows.
  - Output rows keep the input's order and index. `PreprocessingPipeline` also keeps the order, but resets the index.
- **MAP fix (Phase 2):** with `recompute_map=True` (the default), a row whose MAP was missing gets MAP = (SBP + 2·DBP)/3 from the *imputed* pressures. Observed MAP values are never changed. Pass `recompute_map=False` to get the old behaviour.
- `StandardScaler` and `PreprocessingPipeline` are fit on training data only.

## Temporal features

`build_features(obs, FeatureConfig(...))` returns one row per observation, sorted by patient and time. For each signal (the 8 measured values plus MAP), it adds:

| Feature | Meaning |
|---|---|
| `<col>_last` | Most recent observed value (forward fill within patient) |
| `<col>_delta` | Current observation − previous observed value |
| `<col>_{mean,min,max,std}_<w>h` | Rolling statistics over observed values in `(t − w h, t]`, with `w` ∈ `windows` (default 3, 6, 12) |
| `<col>_trend_<w>h` | Least-squares slope per hour over the trend window (default 6 h). Needs ≥ 2 observations |
| `<col>_hours_since` | Hours since the last observed value. If never observed: hours since admission + 1 |
| `<col>_missing` | 1 if the current value is missing |
| `<col>_count` | Cumulative number of observed values |
| `age`, `hours_since_admission` | Static and time features |

With the defaults that is 164 features. Windows use clock time, not row counts, so they stay correct with irregular timestamps.

**Causality guarantees (tested):**
- Rebuilding features from data cut off at time T gives *identical* features for every row ≤ T.
- Overwriting future values does not change past features.
- Shuffling labels does not change any feature.
- One patient's features do not depend on other patients or on row order.
- `risk_label`, `patient_id` and `timestamp` cannot be feature sources.

## Baseline models and evaluation

Models are scikit-learn pipelines:

- **`logistic_regression`**: median imputation → standardisation → logistic regression (L2, default strength).
- **`hist_gradient_boosting`**: `HistGradientBoostingClassifier`, which handles missing values natively. Early stopping is off for determinism.

Both use `class_weight="balanced"` to handle class imbalance.

`run_baselines` does the following:

1. Splits the feature table **by patient** into 60 / 20 / 20 % train / validation / test.
2. Runs **patient-grouped stratified K-fold CV** (`StratifiedGroupKFold`) on the training split. Every fold clones a fresh pipeline, so imputation and scaling are fit on that fold's training patients only.
3. Fits each model on the full training split.
4. Selects the decision threshold on the **validation split only**, by maximum F1, Youden's J, or the highest threshold meeting a target recall. A fixed threshold can be given instead.
5. Reports on validation and test:
   - accuracy, precision, recall, F1, specificity
   - AUROC, AUPRC, Brier score
   - confusion matrix
   - test metrics at a 0.5 threshold for reference
   - **calibration**: a reliability table plus expected and maximum calibration error (ECE / MCE)

The results JSON has five top-level sections:

- `metadata`: disclaimer, seed, configs, timestamp
- `data`: split sizes, prevalence, feature list
- `leakage_checks`: patient-overlap counts, whether the label is among the features, where preprocessing and thresholds were fit
- `models`: per model, `cross_validation`, `threshold`, `validation`, `test`, `test_at_default_threshold` and `calibration_test`
- `warnings`: small-sample problems, such as a test split with only one class, or CV folds that were skipped or had undefined AUROC

If the validation split has only one class and no fixed threshold is given, `run_baselines` raises an error instead of quietly falling back to 0.5. F1 is reported as 0 when positives exist but none are detected.

### Phase 2 baseline comparison (synthetic data only)

These are the actual results of the `demo` command above (300 patients, 24–48 h stays, labs every 6 h plus 5 % extra draws, 5 % MCAR missingness, seed 42):

- 10,623 rows and 164 features
- train: 180 patients, prevalence 22.6 %
- validation: 60 patients, prevalence 17.8 %
- test: 60 patients, prevalence 21.6 %

| Model | CV AUROC (mean ± sd) | Threshold (val-selected) | Test AUROC | Test AUPRC | Precision | Recall | F1 | Specificity | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.843 ± 0.022 | 0.731 | 0.835 | 0.746 | 0.755 | 0.591 | 0.663 | 0.947 | 0.141 | 0.157 |
| Hist gradient boosting | 0.863 ± 0.029 | 0.794 | 0.862 | 0.789 | 0.986 | 0.587 | 0.736 | 0.998 | 0.091 | 0.062 |

How to read these numbers:

- Gradient boosting does somewhat better than logistic regression on this simulated data, and its probabilities are better calibrated.
- Logistic regression with balanced class weights overestimates risk: mean predicted probability is 0.37 against an observed rate of 0.22.
- Both models miss about 40 % of positive test rows (190 and 192 false negatives).
- About 62 % of those misses fall in the 6-hour window *before* simulated onset. On those pre-onset rows, recall is only 0.00–0.01. After onset it is 0.79.
- So the baselines detect deterioration once it is visible in the signals. They give essentially no *early* warning, because the generator puts no signal into the pre-onset window.

These figures reflect the simple generator rules, **not** any real clinical signal, and say nothing about how a model would perform on real patients.

## Phase 3: model comparison protocol

`run_experiment(config)` (CLI: `experiment`) runs the following steps. Every random step takes the experiment seed.

1. **Data.** Generate a cohort (or accept one) and validate it. Invalid data is rejected. Build causal features. Hidden patient metadata is used *only* for patient-level evaluation.
2. **Split.** A 60/20/20 patient split, **stratified by patient outcome** (whether the patient is ever positive). `split_by_patient(..., stratify=True)`:
   - shuffles each outcome class separately
   - guarantees every non-empty split at least one patient of each class when the class is large enough
   - when a class is too small, gives training priority and issues a `StratificationWarning` (or raises with `on_infeasible="raise"`)
   - has zero patient overlap, which is checked
   `split_summary` reports patients, rows, row prevalence and patient event rate per split.
3. **Per algorithm, on the training split only:**
   - **Tuning**: `GridSearchCV` (quick budget) or `RandomizedSearchCV` (extended budget) over `StratifiedGroupKFold` folds by patient, scored by average precision. Preprocessing sits inside the pipeline, so each fold refits its own imputer and scaler.
   - **Calibration**: grouped out-of-fold probabilities of the tuned model, using a *different* fold assignment from the search. Fit `none`, `sigmoid` (Platt, on the logit) and `isotonic` on them. Isotonic is used only with ≥ 1000 rows and ≥ 50 positive rows.
   - **Refit** on the whole training split.
4. **Validation split:**
   - pick the calibration method with the lowest validation Brier score
   - pick the threshold: the highest threshold with validation recall ≥ `target_recall` (0.8), computed on calibrated probabilities
   - compute all metrics and patient-level early-warning metrics
5. **Selection (validation only).** Highest validation AUPRC (uncalibrated scores). Models within 0.005 of the best are compared on validation precision at their recall ≥ 0.8 threshold, and the highest wins. AUPRC is used because positives are a minority. The recall constraint reflects that missing deterioration costs more than an extra alert.
6. **Test, once.** Only the selected model, with its calibrator and threshold, is applied to the untouched test split. The report records `test_evaluations: 1`. A test checks that changing test labels leaves selection, thresholds, calibration and hyperparameters unchanged.

**Algorithms** (`sepsis_synth.algorithms`):

| Algorithm | Preprocessing | Imbalance handling | Quick grid |
|---|---|---|---|
| Logistic regression | median impute + standardise | `class_weight="balanced"` | `alpha` (= 1/C) ∈ {1, 20} |
| Decision tree | none (native NaN support) | `class_weight="balanced"` | `max_depth` × `min_samples_leaf` |
| Random forest | none (native NaN support) | `class_weight="balanced_subsample"` | `max_depth` × `min_samples_leaf` |
| K-nearest neighbours | median impute + standardise | none possible; distance weighting in grid | `n_neighbors` × `weights` |
| SVM (RBF) | median impute + standardise | `class_weight="balanced"` | `C` ∈ {0.3, 1, 3} |
| Hist gradient boosting | none (native NaN) | `class_weight="balanced"` | `learning_rate` × `max_leaf_nodes` |
| XGBoost | none (native NaN) | balanced sample weights computed per fit (per CV fold) | `learning_rate` × `max_depth` |

Notes on these choices:

- Trees are not scaled. They are invariant to monotone transforms.
- No resampling (SMOTE or undersampling) is used, so validation and test data are never altered.
- SVM scores are the sigmoid of the decision function. This is monotone, avoids SVC's internal non-grouped Platt CV, and is calibrated afterwards like the other models.
- The extended budget uses wider random-search distributions (`EXTENDED_DISTRIBUTIONS`).

**Presets.**

- `quick`: 240 patients, 24–48 h stays, 3 folds, ≤ 4 candidates per model.
- `extended`: 600 patients, 36–72 h stays, 5 folds, 20 random candidates.

Both use `pre_onset_signal=0.15`, `effect_variability=0.35`, `baseline_sd_scale=1.2`, `confounder_fraction=0.25`, `state_dependent_lab_prob=0.25`, labs every 6 h, `min_onset_hour=12`, a 6 h alert cooldown, and early windows of 3/6/12 h.

**Report** (`report.json`, schema 3.0) contains:

- every configuration and seed, library versions, split summary and leakage checks
- for each model: best hyperparameters, CV mean and sd, the candidate table, a calibration comparison (Brier and ECE per method), threshold rule, validation metrics, patient-level metrics, and train/predict timings
- the selection ranking and rationale
- the single test evaluation, warnings, limitations and a synthetic-data disclaimer

`model_comparison.csv` holds the comparison table. `figures/` holds validation ROC and PR curves, validation calibration curves for every model, a model-comparison small-multiples chart, and for the selected model the test confusion matrix, test calibration curve (before and after calibration) and a test lead-time histogram.

### Patient-level early-warning metrics

`generate_alerts` and `evaluate_early_warning` in `sepsis_synth.early_warning`. M is the largest early window (12 h).

| Term | Definition |
|---|---|
| Alert | row probability ≥ threshold, issued only if ≥ `cooldown_hours` since that patient's previous *issued* alert (clock time) |
| Event patient | deteriorating, with onset inside the observed stay. Onset = first timestamp + `onset_hour`, so the frame must start at admission |
| Pre-onset detection | ≥ 1 alert in `[onset − M, onset)` |
| Detection within W h | ≥ 1 alert in `[onset − W, onset)`, for W = 3, 6, 12 |
| Patient detection | ≥ 1 alert in `[onset − M, end of stay]` |
| Lead time | onset − first pre-onset alert (h) |
| Post-onset delay | first alert at/after onset − onset, for patients detected only after onset |
| Missed event | event patient with no alert in `[onset − M, end of stay]` |
| False alert | any alert in a non-event patient, or an alert > M h before onset |
| False alerts per patient-day | false alerts ÷ exposure (full stay of non-event patients + time before `onset − M` for event patients). None if exposure is 0 |
| Short lookback | event patients whose onset is < W h after admission (W-window truncated) |

Rates with a zero denominator are `None`. A too-early alert's cooldown can suppress later alerts inside the early window. This is deliberate and tested.

### Model persistence and its security risks

`save_artifact` writes `model.joblib` (the fitted pipeline, calibrator, threshold, feature schema and risk bands) and `metadata.json`. The metadata holds the SHA-256 of the model file, library versions, the feature configuration, calibration details and a security note. `load_artifact`:

- refuses a model whose hash does not match (`ArtifactIntegrityError`)
- warns when library versions differ

Predictions check the feature schema: a missing or non-numeric column raises `FeatureSchemaError`, and extra columns or a different column order are fine. Each prediction also gets a risk category: `low` below threshold/2, `moderate` below the threshold, `high` at or above it. These bands are configurable.

> **Security.** joblib and pickle files can execute arbitrary code when loaded. **Only load artifacts you created yourself or obtained from a source you fully trust.** The SHA-256 check detects accidental corruption or edits to `model.joblib` made *without* updating `metadata.json`. It is **not** a security boundary: anyone who can write both files can forge both. Use signed storage or an access-controlled registry for anything beyond local experiments.

### Phase 3 results (synthetic data only)

These are the actual outputs of `sepsis-synth experiment --config quick` with seed 42, run on WSL2 with Python 3.12, scikit-learn 1.10.0 and xgboost 3.4.1. Wall time was 119 s and peak RSS 289 MB.

- Train: 144 patients (47 event patients, 5,053 rows).
- Validation: 48 patients (15 event patients).
- Test: 48 patients (15 event patients).
- Patient event rate 0.31–0.33 in every split. 164 features.

**Validation comparison:**

| Model | CV AUPRC (mean ± sd) | Val AUPRC | Val AUROC | Precision @ recall ≥ 0.8 | Balanced acc. | Brier (cal.) | Calibration | Pre-onset detection | False alerts / patient-day | Predict ms / 1k rows |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.801 ± 0.013 | **0.810** | **0.893** | **0.550** | **0.826** | 0.076 | isotonic | 0.60 | 1.12 | 13.5 |
| Decision tree | 0.739 ± 0.028 | 0.645 | 0.800 | 0.262 | 0.630 | 0.106 | sigmoid | 0.87 | 2.69 | 1.4 |
| Random forest | 0.844 ± 0.016 | 0.772 | 0.863 | 0.414 | 0.762 | 0.084 | sigmoid | 0.67 | 1.57 | 42.0 |
| K-nearest neighbours | 0.784 ± 0.006 | 0.776 | 0.856 | 0.381 | 0.742 | 0.080 | isotonic | 0.73 | 2.09 | 44.5 |
| SVM (RBF) | 0.810 ± 0.030 | 0.775 | 0.864 | 0.472 | 0.794 | 0.084 | isotonic | 0.73 | 1.50 | 277.3 |
| Hist gradient boosting | 0.843 ± 0.021 | 0.778 | 0.870 | 0.411 | 0.760 | 0.084 | sigmoid | 0.67 | 1.70 | 4.8 |
| XGBoost | 0.844 ± 0.026 | 0.791 | 0.883 | 0.446 | 0.785 | 0.080 | isotonic | 0.67 | 1.50 | 7.6 |

**Selected:** logistic regression, which had the highest validation AUPRC. Its threshold was 0.25 on calibrated probability.

**Untouched test split (evaluated once):**

- AUPRC 0.726, AUROC 0.889
- precision 0.528, recall 0.736, F1 0.615
- specificity 0.858, balanced accuracy 0.797, accuracy 0.836
- confusion matrix TN 1238 / FP 205 / FN 82 / TP 229
- Brier 0.088 calibrated, against 0.117 uncalibrated; ECE 0.024 against 0.107

**Patient level on test** (15 event and 33 non-event patients, 6 h cooldown):

- All 15 events detected, none missed. 10 of 15 (0.67) detected before onset.
- Within 3 h / 6 h / 12 h before onset: 0.33 / 0.53 / 0.67.
- Median lead time 6.5 h (range 2–10). Median post-onset delay 3 h.
- 55 false alerts, 0.98 per patient-day. 76 % of non-event patients had at least one false alert.

**Multi-seed study** (`seed-study`, seeds 11, 22 and 33, all seven models, 310 s):

| Model | Val AUPRC mean ± sd | Val AUROC mean ± sd | Times selected |
|---|---|---|---|
| XGBoost | 0.848 ± 0.025 | 0.928 ± 0.005 | 3 |
| Hist gradient boosting | 0.847 ± 0.025 | 0.927 ± 0.007 | 0 |
| Random forest | 0.834 ± 0.043 | 0.918 ± 0.016 | 0 |
| Logistic regression | 0.822 ± 0.011 | 0.908 ± 0.012 | 0 |
| K-nearest neighbours | 0.782 ± 0.049 | 0.882 ± 0.032 | 0 |
| SVM (RBF) | 0.766 ± 0.062 | 0.901 ± 0.014 | 0 |
| Decision tree | 0.713 ± 0.019 | 0.848 ± 0.015 | 0 |

The selected model's test results, as mean ± sd over 3 seeds:

- AUPRC 0.831 ± 0.049, AUROC 0.922 ± 0.021
- recall 0.770 ± 0.088, precision 0.694 ± 0.072
- pre-onset detection 0.50 ± 0.21
- false alerts per patient-day 0.59 ± 0.22

The seed-42 run picked logistic regression, but on these three seeds the boosted trees lead. The gaps between the top four models are about the size of the between-seed spread, so the ranking is **not stable**.

**Pre-onset signal study** (`signal-study`; LR, HGB and XGBoost; seeds 11 and 22; 344 s). Values are the selected model's test results, mean of 2 seeds:

| Pre-onset signal | Test AUPRC | Test AUROC | Precision | Recall | Pre-onset detection | False alerts / patient-day |
|---|---|---|---|---|---|---|
| absent (0.0) | 0.712 | 0.839 | 0.440 | 0.728 | 0.63 | 1.49 |
| weak (0.15) | 0.796 | 0.907 | 0.728 | 0.708 | 0.36 | 0.48 |
| strong (0.4) | 0.935 | 0.975 | 0.922 | 0.792 | 0.55 | 0.12 |

As the signal gets stronger, discrimination improves and alert burden falls sharply. Pre-onset detection does not rise in step with it. With no signal, the 0.8 row-recall target forces a low threshold, and the resulting flood of alerts lands in the 12 h window partly by chance (1.49 false alerts per patient-day). **Always read pre-onset detection together with the false-alert rate.**

**Extended preset.** This was not run at full size. A reduced run (`--config extended --n-patients 150 --models logistic_regression xgboost --n-iter 6`) took 150 s, of which logistic regression search was 87 s. The full preset has 4× the patients, longer stays, 20 candidates × 5 folds and all seven models (SVM scales super-linearly), so by extrapolation it would take hours. Run it on a larger machine, or limit it with `--models` and `--n-iter`.

New-cohort check: the saved quick model was applied to a fresh 50-patient cohort (seed 777) with `predict` and `evaluate-model`. AUPRC was 0.837, AUROC 0.893, pre-onset detection 0.58 and false alerts per patient-day 0.69. Single-patient predictions matched batch predictions exactly.

These figures describe the generator's own rules. They are **not** evidence about real patients.

## Phase 4: unsupervised learning, clustering and anomaly detection

> Clusters here are statistical groupings of **simulated** measurements. They are
> labelled `C0`, `C1`, … and are **not** established disease phenotypes. Anomalies are
> unusual synthetic readings, **not** sepsis predictions. Nothing in this section is
> clinical evidence.

### Concepts

- **Unsupervised learning** looks for structure without using an outcome.
  - *Clustering* groups similar rows.
  - *Dimensionality reduction* (PCA) summarises many correlated features in a few directions.
  - *Anomaly detection* scores how unusual each row is.
- **No labels are used for fitting or selection.** The simulated outcome, onset, confounder type and artifact flags live in a separate `meta` frame. They are used only afterwards, to describe the results retrospectively: ARI, NMI, event prevalence per cluster, and anomaly precision and recall.
- **Leakage rules carry over from Phases 2 and 3:**
  - Patients are split into train and test (70/30). The split is not stratified, because stratifying would use labels.
  - Imputer, scaler, PCA, K selection, clustering models and anomaly thresholds are fitted on training patients or rows only. Test data is only transformed or scored.
  - Inputs never contain future observations (see below).

### Data preparation (`unsupervised_data.py`)

| Level | One row per | Inputs | Leakage control |
|---|---|---|---|
| Patient | patient | For each of the 9 signals over the **admission window** (first `window_hours`, default 12): mean, min, max, std, last observed value, missing fraction. 54 features | Later observations are never read (tested by overwriting them) |
| Observation | patient-hour | Current measured value, causal rolling mean/std over `window_hours` (default 6), change since the previous value, missing flag. 45 features | Built from the causal Phase 2 features (tested by truncating the future) |

- Columns can be chosen with `include`/`exclude` glob patterns. Sampling (`max_rows`) is reproducible from `seed`.
- `UnsupervisedData` refuses forbidden inputs such as `risk_label`, `patient_id`, `onset_hour` and `is_artifact`.
- `UnsupervisedPreprocessor` (median imputation plus standardisation) is fitted on training rows only.

**Retained anomaly ground truth.** `generate_dataset(...).artifacts` lists every injected isolated abnormal reading that is still observed, as `(patient_id, timestamp, signal, value)`. The generator only records masks it already draws, so generated observations are byte-identical to before; a test pins this with hashes. The CLI writes the list with `generate --artifacts-output`.

### Algorithms

| Algorithm | Key settings (defaults) | Deterministic | Assigns unseen rows? |
|---|---|---|---|
| K-Means | `n_clusters` = selected K, `n_init=10` | yes (seeded) | **yes**: nearest centroid |
| Agglomerative | Ward linkage, `n_clusters` = selected K | yes | **no**: a hierarchy exists only for the rows it was built on |
| DBSCAN | `min_samples=5`, `eps="auto"` (90th percentile of the 5th-nearest-neighbour distance) | yes | **no**: no prediction rule is invented. Noise points are labelled `-1` |
| Gaussian mixture | `n_components` = selected K, diagonal covariance, `n_init=3` | yes (seeded) | **yes**: most probable component |

`predict_clusters` raises `PredictionNotSupportedError` for agglomerative clustering and DBSCAN. In the experiment, test patients are left unassigned for those two.

Clustering runs on the first 10 PCA components of the standardised training matrix. This reduces noise, makes distance-based methods more meaningful, and keeps the GMM well-conditioned.

### Evaluation methodology

- **Internal metrics** are computed on non-noise rows:
  - silhouette (−1 to 1, higher is better)
  - Davies–Bouldin (≥ 0, lower is better)
  - Calinski–Harabasz (higher is better)
  - cluster sizes, noise percentage and fit time
  All are `None` when fewer than 2 clusters remain.
- **K selection for K-Means:** inertia (elbow) and mean silhouette for K = 2…8 on training patients.
  - The chosen K is the one with the highest silhouette.
  - The elbow K (the point furthest from the chord between the first and last points) is reported alongside it.
  - Agglomerative clustering and the GMM use the same K.
- **Stability:** each algorithm is refitted on seeded 80 % subsamples (5 seeds), and the mean pairwise ARI is computed on shared rows. It is `None` when a run finds fewer than 2 clusters, because ARI between single-cluster partitions says nothing.
- **DBSCAN eps sweep:** results are reported for the k-distance quantiles 0.5–0.95. The sweep is label-free.
- **Retrospective only:** ARI and NMI against the simulated outcome (ever positive), plus per-cluster event prevalence. They are reported separately and never used for selection.

**Cluster profiles.** For each cluster:
- patient count and share
- mean of window means in raw units
- missing fraction per signal
- retrospective event prevalence and confounder-episode fraction
- the five most distinguishing features: standardised mean difference against the other clusters, in training-SD units

### PCA (`dimensionality.py`)

- `fit_pca(X_train, names, n_components)` accepts an integer or a variance fraction.
- It provides per-component and cumulative explained variance, loadings, and per-component feature contributions (squared loadings).
- Test or unseen data is transformed with the training fit, never refitted.

### Anomaly detection (`anomaly.py`)

The module keeps three kinds of "unusual" data separate:

1. **Invalid data.** Values outside the valid ranges are removed and counted by `split_invalid_rows` *before* analysis. They are a data-quality problem, not an anomaly.
2. **Anomalous observations.** Valid but unusual rows are scored by:
   - **Isolation Forest** (200 trees) on the standardised observation matrix
   - **Local Outlier Factor** (35 neighbours, `novelty=True`); training rows use the in-sample LOF
   - **IQR rule** on the current raw values: the score is how many IQRs the furthest signal lies outside the training Q1/Q3
   Higher scores mean more unusual. Isolation Forest and LOF flag scores above the training-score quantile `1 − contamination` (default 2 %) or a fixed `threshold`. The IQR rule flags scores above `iqr_k` (default 3).
3. **Simulated sepsis labels.** Flag rates among `risk_label = 1` and `risk_label = 0` rows, excluding artifact rows, are reported as context only.

The flags are evaluated against the retained injected artifacts: precision, recall, F1, AUROC and AUPRC. Without artifact information this evaluation is `None` ("not evaluated"); it is never reported as 0.

### Running it

```bash
# Full comparison (quick: 240 patients, ~9 s; extended: 600 patients, ~11 s on this laptop)
uv run sepsis-synth unsupervised --config quick -o outputs/phase4_quick --verbose
#   --seed 7  --n-patients 400  --algorithms kmeans gmm  --no-plots  --config extended

# Individual tools on any observation CSV (artifacts/patients CSVs are optional, evaluation only)
uv run sepsis-synth generate -o obs.csv --patients-output patients.csv --artifacts-output artifacts.csv \
    --n-patients 120 --hours 36 --min-hours 24 --lab-interval 6 --seed 9
uv run sepsis-synth cluster --input obs.csv --patients patients.csv -o out/cluster   # K by silhouette
uv run sepsis-synth cluster --input obs.csv --level observation --max-rows 1500 --algorithms kmeans dbscan --k 3 -o out/obs
uv run sepsis-synth reduce --input obs.csv --n-components 5 -o out/pca
uv run sepsis-synth detect-anomalies --input obs.csv --artifacts artifacts.csv -o out/anom   # fit on 70 % of patients, evaluate on held-out 30 %
```

Notes on these commands:

- `cluster` and `reduce` describe the cohort they are given (fitted on all input rows), and say so in their JSON.
- `detect-anomalies` holds out `--score-fraction` of patients by default.
- Every command removes invalid rows first and reports how many it removed.

**Outputs** (schema 4.0, built for a future dashboard):

- `report.json`
- tables: `clustering_comparison.csv`, `cluster_profiles.csv`, `patient_clusters.csv`, `pca_explained_variance.csv`, `pca_loadings.csv`, `anomaly_comparison.csv`
- figures in `figures/`:
  - `kmeans_elbow_silhouette.png`: elbow and silhouette curves in separate panels
  - `kmeans_silhouette.png`: per-patient silhouette diagram
  - `pca_explained_variance.png`
  - `pca_clusters.png`: PC1 against PC2, one panel per algorithm
  - `dendrogram.png`: truncated, with the K cut marked
  - `cluster_sizes.png`
  - `kmeans_profile_heatmap.png`: diverging blue–grey–red, 0 = cohort mean
  - `anomaly_scores.png`: injected-artifact rows against other rows, with the threshold
  - `anomaly_timelines.png`: flags by method, true artifacts and the label period, along three test patients' stays

Cluster colours use the fixed categorical palette slots. DBSCAN noise is always grey.

### Phase 4 results (synthetic data only)

These are the actual outputs of `sepsis-synth unsupervised --config quick` with seed 42: 240 patients, 8,576 rows, train/test 168/72 patients. Wall time was 9.3 s and peak RSS 252 MB.

**PCA.** Fitted on 168 training patients × 54 features.

- 10 components explain 66.6 % of the variance; PC1 12.2 %, PC2 8.6 %.
- PC1 is driven by blood pressure: MAP mean, last, max and min, with loadings of 0.28–0.37.
- PC2 is driven by WBC aggregates (about 0.28 each).
- Variance is spread across many directions, which signals weak low-dimensional structure.

**K selection.** The silhouette was highest at **K = 2** (0.107). The elbow rule gives K = 4. The silhouette curve is nearly flat between 0.084 and 0.107 for K = 2–8.

**Clustering comparison** (training patients, 10-D PCA space):

| Algorithm | Clusters | Sizes | Noise | Silhouette | Davies–Bouldin | Calinski–Harabasz | Stability (ARI) | Fit | Test silhouette | Retro. ARI vs outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| K-Means | 2 | 88 / 80 | 0 % | 0.107 | 2.64 | 22.3 | 0.578 | 16 ms | 0.144 | 0.003 |
| Agglomerative (Ward) | 2 | 119 / 49 | 0 % | 0.094 | 2.89 | 15.4 | 0.089 | 29 ms | n/a (no prediction) | −0.018 |
| DBSCAN (eps 6.37) | 1 | 165 | 1.8 % | undefined | undefined | undefined | undefined | 5 ms | n/a (no prediction) | −0.001 |
| Gaussian mixture | 2 | 43 / 125 | 0 % | 0.129 | 3.35 | 11.9 | 0.372 | 36 ms | 0.156 | −0.003 |

How to read these numbers:

- **Cluster structure is weak.** Silhouettes are around 0.1, and agglomerative clustering and the GMM are unstable under resampling.
- The DBSCAN eps sweep (quantiles 0.5–0.95) **always found a single dense group**, with noise falling from 21 % to 2 %. Density-based clustering finds no separated phenotypes here.
- The K-Means split is a **blood-pressure axis**. `C0` (n = 88) has mean MAP 84 and DBP 69. `C1` (n = 80) has mean MAP 96 and DBP 81. The top distinguishing features are MAP and DBP means (±1.5 and ±1.4 SD).
- Retrospective event prevalence is 0.40 against 0.29 and NMI is 0.01. **The clusters say essentially nothing about the simulated outcome.** This is expected: the generator gives each patient a random baseline, and onset comes after the admission window for most patients.
- Three further seeds (11, 22, 33) also picked K = 2 (the elbow gives 5). K-Means silhouette was 0.124–0.130, K-Means stability 0.79–0.90, GMM stability 0.16–0.65, and DBSCAN found one cluster every time. The 600-patient `extended` preset (10.8 s) also gave K = 2: K-Means silhouette 0.111 and stability 0.776, DBSCAN one cluster.

**Anomaly detection** (test patients: 2,595 rows, of which 164 (6.3 %) contain an injected artifact):

| Method | Test flagged | Precision | Recall | F1 | AUROC | AUPRC | Flag rate, label 1 (non-artifact) | Flag rate, label 0 (non-artifact) | Fit |
|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | 1.8 % | 0.087 | 0.024 | 0.038 | 0.791 | 0.167 | 10.9 % | 0.0 % | 0.63 s |
| Local Outlier Factor | 2.9 % | 0.316 | 0.146 | 0.200 | 0.807 | 0.215 | 2.6 % | 2.1 % | 0.22 s |
| IQR rule (k = 3) | 4.0 % | 0.510 | 0.323 | 0.396 | **0.918** | **0.441** | 12.5 % | 0.1 % | 0.01 s |

How to read these numbers:

- The simple per-signal **IQR rule detects isolated single-signal artifacts best**. Every one of Isolation Forest's 46 test flags fell on a `risk_label = 1` row, where several signals shift together during simulated deterioration: 10.9 % of label-1 non-artifact rows against 0.0 % of label-0 rows. Its alerts are unusual multi-signal states, not artifacts and not "sepsis detections".
- LOF also flags rows for several hours *after* an artifact. Its rolling-window features carry the spike forward, which the timeline figure shows.
- Over seeds 11/22/33, artifact AUROC was IQR 0.87–0.91, LOF 0.80–0.83 and Isolation Forest 0.80–0.81.
- **Recall has a ceiling below 1.** 47 of the 82 injected SpO₂ artifacts in this cohort lie in the generator's "high" band of 99–100 %, and 18.7 % of ordinary rows also read ≥ 99 %. A few DBP artifacts are pulled back into the normal range by the pulse-pressure rule. No detector can find these.

### Phase 4 limitations

- The structure found reflects the generator's hand-chosen rules: independent per-patient baselines plus a deterioration trend. The weak clusters are a property of this simulation, not a finding about patients.
- Admission-window phenotypes use only the first 12 h. A whole-stay summary (a large `window_hours`) would look "better" only because it absorbs post-onset deterioration, which is a form of outcome leakage, so it is not the default.
- Internal metrics are computed in the 10-D PCA space (66.6 % of variance), not the raw feature space.
- The artifact ground truth covers injected isolated readings only. MCAR gaps, confounder episodes and deterioration are other kinds of unusual data, and some injected values are physiologically ordinary (see above).
- The Isolation Forest and LOF thresholds assume a 2 % contamination rate. The real artifact rate here is about 6 %, so recall at the default threshold understates what AUROC shows.
- Agglomerative clustering and DBSCAN cannot score unseen patients, and Ward linkage is O(n²) in memory. Use `max_rows` for large observation-level runs.

## Phase 5: NLP on synthetic clinical-style notes

> **All text in this module is synthetic.** Notes are generated from hand-written,
> original templates. No real clinical notes were used, downloaded or imitated, and no
> pretrained models or external corpora are used. **The intended PhysioNet structured
> dataset contains no corresponding clinical notes**, so nothing here can be applied to
> that dataset as-is. Labels are *note categories* for a teaching task, **not sepsis
> diagnoses**, and every metric describes this simulation only.

### NLP fundamentals used here

- A **document** (one note) becomes a sequence of **tokens** after preprocessing.
- **Bag of Words (BoW)** represents a document by how often each vocabulary term occurs.
  Word order is lost, apart from what **bigrams** (adjacent word pairs) keep.
- **TF-IDF** reweights those counts: terms common across all documents (`patient`) get
  low weight, rare and distinctive terms get high weight. `sublinear_tf` uses `1 + log(tf)`.
- The resulting matrices are **sparse**: about 95–97 % of entries are zero.
- **Negation** matters for clinical text. "no fever" and "fever" share the word `fever`,
  so negation words must survive preprocessing and bigrams such as `no fever` help.

### Synthetic note generator (`text_generator.py`)

**Standalone labelled notes** (`generate_text_dataset`, default 3000 notes, seeded):

| Category | Share | Example (generated) |
|---|---|---|
| `routine` | 50 % | "Reviewed on ward round, settled, bloods incl Hb sent. No confusion, no pyrexia." |
| `infection_concern` | 30 % | "Concern re line site source: febrile, shortness of breath. IV antibiotics as per guidance." |
| `non_infectious_concern` | 20 % | "Drowsy likely dehydration; no fever. Hold antihypertensives." |

- **27 template families**, 9 per category. They cover routine and stable notes, fever and
  suspected infection, respiratory, cardiovascular deterioration, changes in consciousness,
  non-infectious deterioration (bleeding, dehydration, transfusion reaction, medication),
  negated findings, and historical mentions.
- **One ambiguous family per category** (R6, I6, N6). I6 and N6 share an identical
  template and the full synonym pool, so their notes are genuinely indistinguishable.
- **Each family draws a seeded 70 % subset of every synonym pool**, so a held-out family
  also brings unseen wording.
- **Deliberate overlap between classes:**
  - "no fever" appears in routine and non-infectious notes
  - fever appears in a transfusion-reaction (non-infectious) family
  - tachycardia appears in both concern classes
  - `cross_class_prob = 0.2` swaps plan and context phrases for shared or opposing
    wording, such as "continue oral antibiotics" in a routine note
- **Configurable:** vocabulary overrides, class weights, ambiguity, abbreviation
  probability, misspelling probability (`temprature`, `infecton`), number of extra
  sentences (note length), family vocabulary fraction, and the template families to use.
- **Gold annotations per note:** concept mentions with status, plus flags for negation,
  history, ambiguity, abbreviations and misspellings. These are used for error analysis
  and to score the extractor.

**Time-aligned patient notes** (`generate_patient_notes`):

- **Schedule:** a note opportunity every 8 h from a random per-patient offset, and 75 %
  of opportunities produce a note. The rest are missing.
- **Content:** each note describes the latest value of six signals in the previous 6 h
  only. Supported findings are omitted 25 % of the time, normal signals are sometimes
  written as negated, and a subjective "looks a bit unwell" is sometimes added.
- **No future or hidden information.** The function receives only the vital-sign
  columns. It never sees `risk_label`, onset times or patient metadata, and tests show that
  flipping every label leaves the notes unchanged.
- **Prefix-stable:** randomness is drawn per patient in a fixed number of draws per
  opportunity, so changing or truncating data after time *t* never changes a note at or
  before *t*. This holds even with irregular rows (tested).
- **Alignment:** `align_notes` attaches, to each feature row, the latest note at or before
  that row (backward `merge_asof`, max age 8 h). It works for any index and can return
  each attached note's timestamp, so "no future notes" is checked directly.

### Preprocessing (`text_preprocessing.py`)

Stages: missing and empty input → Unicode NFKC normalisation → lowercase →
whitespace → tokenisation (words, decimals, slash abbreviations, clause boundaries) →
configurable abbreviation expansion → stop-word removal → unigrams and bigrams.
Negation words (`no`, `not`, `without`, `denies`, …) and history cues (`history`, `had`,
`known`, …) are **never** removed, even with a custom stop-word list. Bigrams never cross a
clause boundary. `None`, NaN, `""` and non-strings become an empty token list.

Example (`sepsis-synth preprocess-text --text ...`):

| Stage | Output |
|---|---|
| raw | `Pt c/o SOB since AM; denies chest pain. Temp 38.6, HR 112. Hx of pneumonia.` |
| normalized | `pt c/o sob since am; denies chest pain. temp 38.6, hr 112. hx of pneumonia.` |
| tokens | `pt` `c/o` `sob` `since` `am` `.` `denies` `chest` `pain` `.` `temp` `38.6` … |
| expanded | `patient` `complains` `of` `shortness` `of` `breath` … `history` `of` `pneumonia` |
| final | `patient complains shortness breath since am denies chest pain temperature 38.6 heart rate 112 history pneumonia` |
| bigrams | `shortness breath`, `denies chest`, `chest pain`, `heart rate`, `history pneumonia`, … (no `am denies`) |

### Representations and classifiers (`nlp_models.py`)

- **Representations:**

  | Name | Vectorizer | N-grams |
  |---|---|---|
  | `bow_unigram` | `CountVectorizer` | unigrams |
  | `bow_bigram` | `CountVectorizer` | unigrams + bigrams |
  | `tfidf_unigram` | `TfidfVectorizer` | unigrams |
  | `tfidf_bigram` | `TfidfVectorizer` | unigrams + bigrams |

  All use the project analyzer with `min_df=2`, `max_df=0.95` and at most 5000 features (all
  configurable).
- **The vectorizer is a pipeline step**, so it is fitted only on whatever the pipeline is
  fitted on: training notes, or the training folds inside CV.
- **Classifiers and imbalance handling:**

  | Classifier | Imbalance handling |
  |---|---|
  | Multinomial NB | `fit_prior=False` (uniform prior) |
  | Complement NB | designed for imbalanced text |
  | Logistic regression | `class_weight="balanced"` |
  | Linear SVM (`LinearSVC`) | `class_weight="balanced"` |

- `influential_features` lists the most class-indicative n-grams: coefficients for linear
  models, centred log-probabilities for NB.
- `save_text_model` / `load_text_model` write `text_model.joblib` and `metadata.json` with a
  SHA-256, library versions, the classes and the pickle security note. **Only load
  trusted files.**

### Evaluation methodology (`nlp_experiment.py`)

1. **Template-family split.** Within each category, 5 families go to train, 2 to
   validation and 2 to test. The ambiguous families share one template across classes, so
   they are **linked**: always in the same split, and one group in grouped CV. No sentence
   structure seen in training appears in validation or test.
2. **For each of the 16 representation × classifier combinations:**
   - grouped CV on the training families (`StratifiedGroupKFold`, families held out)
   - ordinary stratified CV on the same notes (families shared)
   - training on all training notes and scoring on validation
3. **Selection:** highest validation macro-F1, with ties within 0.005 broken by
   grouped-CV macro-F1.
4. **Test:** the selected pipeline is evaluated **once** on the untouched test families.
5. **Template-held-out evaluation.** Half of the test-family notes (the probe) are scored
   by the selected model and by the same configuration retrained with the other half
   added. Same notes, only template familiarity differs.
6. **Reporting:**
   - accuracy, macro precision/recall/F1, weighted F1, per-class metrics, confusion
     matrices, fit time and prediction time
   - error analysis on negated, historical, ambiguous, unseen-vocabulary (relative to
     training notes), abbreviated and misspelt notes
   - exploratory statistics: frequencies, n-grams, lengths, class distribution, vocabulary
     overlap
   - leakage checks: family overlap and exact-note overlap between all split pairs, and
     the number of test evaluations

### Rule-based concept extraction (`concepts.py`)

**What it does:**
- **Concepts:** fever, infection concern, respiratory, cardiovascular, altered mental
  status and general deterioration. These are **mentions in text, not diagnoses**.
- **Matching:** a fixed lexicon, longest match first, case-insensitive.
- **Statuses:** **affirmed**, **negated** and **historical**, decided NegEx-style:
  - negation cues up to 5 tokens before the mention (`no`, `denies`, `without`, `non`, …),
    or post-cues (`absent`)
  - negation beats history, so "no history of fever" is negated
  - history cues (`history of`, `hx`, `previous`, `known`) before the mention, or
    post-cues (`last week`, `now resolved`, `on last admission`) after it
  - pseudo-negations ("not quite right", "no new concerns") are ignored
- **Scope:** a cue's scope ends at `.`, `;`, `!`, `?`, `but` and commas.

**Known failure cases (tested or documented):**
- misspellings outside the lexicon (`fevre`)
- comma lists that share one cue: "denies fever, chest pain" negates only fever
- hedging ("query fever", "to exclude") is treated as affirmed
- no uncertainty status, double negation, long-distance negation

**Caveat on the scores below:** the lexicon and the generator were written together,
so the scores mostly test the scope logic, not vocabulary coverage.

### Optional multimodal experiment (`multimodal.py`)

**Read this caveat first.** The synthetic notes are written **from the same synthetic
vital signs** as the structured features, with omissions and missing notes added. They are
a degraded, partly redundant view, **not independent evidence**. The experiment does not
assume text helps, and no conclusion here transfers to real notes.

**Protocol:**
- **Views:** structured only (164 causal features), text only (TF-IDF of the aligned note),
  and combined (both, plus a `has_note` indicator). All three use balanced logistic
  regression with a fixed `C=0.5`.
- **Shared split:** one outcome-stratified patient split (`split_by_patient`) is used by
  every view.
- **Fitting:** imputer, scaler, vectorizer and classifier are fitted on training patients
  only.
- **Missing notes:** rows without a note get empty text.
- **`has_note`:** note presence tracks time since admission, so the text-only view does
  **not** get the indicator. Its AUROC alone is reported as a reference.
- **Checks reported:** patient overlap, notes from the future (compared with each
  attached note's own timestamp), and note coverage per split.

### Running it

```bash
# Notes: standalone labelled examples, or time-aligned notes for observations
uv run sepsis-synth generate-notes --output notes.csv --n-notes 3000 --seed 42 \
    [--ambiguous-fraction 0.12 --abbreviation-prob 0.3 --misspelling-prob 0.04 --cross-class-prob 0.2]
uv run sepsis-synth generate-notes --kind patient --input observations.csv --output patient_notes.csv

# Preprocessing stages for one text, or vocabulary statistics for a CSV
uv run sepsis-synth preprocess-text --text "Pt c/o SOB; denies CP. Hx of UTI w/o fever."
uv run sepsis-synth preprocess-text --input notes.csv --output vocab.json [--no-abbreviations --keep-stopwords]

# Full comparison (quick ~20 s, extended 12 000 notes ~62 s), with report, CSV, plots and model
uv run sepsis-synth nlp-compare --preset quick --output-dir outputs/phase5_quick [--seed 7 --n-notes 5000]

# One configuration, saved; then classify text with it
uv run sepsis-synth train-nlp --input notes.csv --algorithm linear_svm --representation tfidf_unigram --output-dir out/
uv run sepsis-synth classify-text --model-dir out/text_model --text "Febrile with rigors, cultures sent"
uv run sepsis-synth classify-text --model-dir out/text_model --input notes.csv --output predictions.csv

# Concept mentions with status
uv run sepsis-synth extract-concepts --text "No fever. Hx of pneumonia. New confusion today."
uv run sepsis-synth extract-concepts --input notes.csv --output concepts.csv

# Structured vs text vs combined on one patient split (~8 s)
uv run sepsis-synth multimodal --output-dir outputs/phase5_multimodal [--seed 7 --n-patients 400]
```

**Outputs:**
- `nlp_report.json` (schema `5.0`)
- `nlp_model_comparison.csv`
- `synthetic_notes.csv`
- `text_model/` (model and metadata)
- `figures/`:
  - model comparison and template-gap dot plots
  - test and familiar-template confusion matrices
  - class distribution
  - word frequency per class
  - influential n-grams
- `multimodal_report.json`, `patient_notes.csv`, `figures/multimodal_auprc.png` and `multimodal_auroc.png`

### Phase 5 results (synthetic data only)

**Quick preset, seed 42.** 3000 notes in total. 1709 train / 651 validation / 640 test notes
from 15 / 6 / 6 families. Corpus statistics:
- 37 559 tokens after preprocessing
- 264 unigram types and 844 bigram types
- median 12 tokens per note
- 31 % of notes contain negation, 24 % history, 36 % abbreviations, 2 % misspellings
- vocabulary Jaccard overlap between classes: 0.44–0.58

Training-set representations:

| Representation | Vocabulary | Bigrams | Sparsity | Non-zeros / note |
|---|---|---|---|---|
| BoW and TF-IDF 1-gram | 251 | 0 | 95.4 % | 11.6 |
| BoW and TF-IDF 1-2-gram | 680 | 429 | 97.2 % | 18.8 |

Validation macro-F1 for each combination (best per row in bold). Grouped CV = training-family
CV with families held out.

| Classifier | BoW 1-gram | BoW 1-2 | TF-IDF 1-gram | TF-IDF 1-2 | Grouped CV (best) | Random CV (best) |
|---|---|---|---|---|---|---|
| Multinomial NB | 0.894 | 0.898 | 0.899 | **0.902** | 0.797 | 0.896 |
| Complement NB | 0.883 | 0.881 | 0.905 | **0.914** | 0.818 | 0.898 |
| Logistic regression | 0.908 | 0.931 | 0.926 | **0.939** | 0.713 | 0.929 |
| Linear SVM | 0.934 | 0.935 | **0.957** | 0.956 | 0.674 | 0.933 |

**Selected:** Linear SVM + TF-IDF unigrams (validation macro-F1 0.957).

**Test (once):**
- accuracy 0.995
- macro-F1 0.994; macro precision 0.992, macro recall 0.997; weighted F1 0.995
- the only errors were 3 routine notes (family R4) predicted as non-infectious. All
  contained the cross-class phrase "bloods incl Hb sent"
- fit 0.06 s, prediction ≈ 31 ms per 1000 notes

**Template gap on the 319 probe notes:** held-out 0.992 vs familiar 1.000.

**Five seeds (42, 11, 22, 33, 44)** show how much depends on which families are held out:

| Seed | Selected | Ambiguous families in | Best val macro-F1 | Test macro-F1 | Probe held-out / familiar | Gap |
|---|---|---|---|---|---|---|
| 42 | Linear SVM · TF-IDF 1-gram | train | 0.957 | 0.994 | 0.992 / 1.000 | 0.008 |
| 11 | Multinomial NB · TF-IDF 1-2 | validation | 0.575 | 0.915 | 0.906 / 1.000 | 0.094 |
| 22 | Logistic regression · TF-IDF 1-gram | train | 0.992 | 0.894 | 0.913 / 1.000 | 0.087 |
| 33 | Complement NB · TF-IDF 1-2 | train | 0.931 | 0.888 | 0.892 / 0.974 | 0.082 |
| 44 | Complement NB · TF-IDF 1-gram | validation | 0.625 | 0.928 | 0.923 / 1.000 | 0.077 |

What the seed study shows:
- Test macro-F1 ranges from **0.888 to 0.994**. Seed 42 is the most favourable split.
- Familiar templates are always easier: the gap is 0.008–0.094.
- Which classifier wins is not stable. When the ambiguous families land in validation,
  validation macro-F1 collapses (0.58–0.63) and selection is close to arbitrary.
- Grouped CV inside training is lower still (0.57–0.82 for seed 42), because each fold
  learns from only about 3–4 families per class.

**Error analysis (seed 42 test):**

| Note subset | Notes | Accuracy |
|---|---|---|
| negated | 384 | 0.992 |
| historical | 218 | 1.000 |
| with tokens unseen in training | 257 (40 % of test) | 0.988 |
| with abbreviations | 225 | 1.000 |
| misspelt | 20 | 1.000 |

This test split contains no ambiguous notes. Most indicative n-grams:
- infection concern: `pyrexial`, `febrile`, `deteriorating`, `lethargic`
- non-infectious concern: `fluid`, `likely`, `balance`, `legs`
- routine: `history`, `previous`, `routine`

`looks` and `deteriorating` come from the ambiguous I6 family, which is a spurious cue.

**Extended preset** (12 000 notes, seed 42; same family split, so the test families are
identical):
- selected Linear SVM · TF-IDF unigrams
- test macro-F1 0.983, accuracy 0.985
- probe 0.986 held out vs 1.000 familiar (1292 notes)
- all 38 errors were routine notes predicted as non-infectious
- runtime 62 s

**Concept extraction** (all 3000 notes, seed 42):
- micro precision 1.000, recall 0.991, F1 0.995 over 4541 gold mentions
- F1 by status: affirmed 0.997, negated 0.994, historical 0.992
- no status confusions
- the misses are misspelt terms (`fevre`, `temprature`, `infecton`)

The independent review found that a negation cue's scope crossed commas, so "not quite
right, deteriorating" was scored as a negated finding. This is now fixed and
regression-tested.

**Multimodal (seed 42; 240 patients, 8576 rows, 892 notes, test coverage 64 %, test
prevalence 0.197):**

| View | Test AUPRC | Test AUROC | AUPRC, rows with a note | AUROC, rows without a note |
|---|---|---|---|---|
| Structured | 0.753 | 0.876 | 0.765 | 0.882 |
| Text only | 0.408 | 0.652 | 0.501 | 0.500 |
| Combined | 0.754 | 0.874 | 0.770 | 0.881 |

`has_note` alone has test AUROC 0.524.

Over seeds 42, 11, 22 and 33:
- structured test AUPRC 0.753 / 0.821 / 0.845 / 0.912
- text only 0.408 / 0.562 / 0.442 / 0.576
- combined 0.754 / 0.827 / 0.847 / 0.913

The combined gain over structured is +0.001 to +0.006 AUPRC. That is within seed noise
and expected, because the notes are derived from the same vitals.

### Phase 5 limitations

- **The text is template-generated:** 27 families, a 264-word vocabulary and 12-token
  notes. Real notes are longer, far more varied, and full of copy-forward text. High
  macro-F1 here says nothing about real notes.
- **Validation and test each hold two families per category**, so results depend heavily
  on which families are held out (see the seed table). Treat a single run as one draw.
- **Class-indicative slots are only partly mixed** (`cross_class_prob = 0.2`). Plan phrases
  remain strong shortcuts, so the models partly learn the generator.
- **The concept lexicon and the generator share vocabulary**, so the extraction scores
  mainly test scope handling. See the failure cases above.
- **Multimodal notes are derived from the structured data.** They cannot add independent
  information, and they are not a model of real nursing or medical documentation.
- **No transformers, embeddings or pretrained models** are used, by design: there are no
  downloads.

## Phase 6: explainable AI

> Everything in this section explains how models **trained on synthetic data** use their
> inputs. A large contribution means "this model's output moved with this input", not
> "this input causes deterioration", and no explanation here is clinical evidence or a
> diagnosis.

### Fundamentals

- **Global vs local.** A *global* explanation summarises which inputs a model relies on
  across many rows (for example mean |SHAP| or permutation importance). A *local*
  explanation decomposes one prediction for one patient at one time.
- **Feature importance comes in several kinds, and they answer different questions.**
  - *Built-in importance* is read from the fitted model: logistic-regression coefficients
    per SD, impurity decrease for trees and forests, XGBoost gain/weight/cover. It is
    computed on training data. Impurity importance favours continuous, high-cardinality
    features and splits credit arbitrarily between correlated ones.
  - *Permutation importance* is the drop in held-out AUPRC when one column (or one group of
    columns) is shuffled. Here it is computed on the **validation** split, repeated
    (5 times in quick, 10 in extended) and reported with its SD. When features are
    correlated, shuffling one leaves its partners intact, so individual importances
    understate the information the group carries. That is why group permutation (shuffle
    all members of a group with the same permutation) is reported alongside.
  - *SHAP* values split one prediction into additive contributions:
    `base value + sum(contributions) = model output`. The base value is the expected model
    output over a background sample (or, for path-dependent tree SHAP, the training data
    the trees saw).
- **Association, not causation.** Every method above describes the model. Correlated
  features share or swap credit, shortcuts can look important (see the ablation), and an
  intervention on a feature would not necessarily change outcomes.

### SHAP methodology (`explain_shap.py`)

| Algorithm | Explainer | Explained output (uncalibrated) | Additivity checked against |
|---|---|---|---|
| logistic_regression | `LinearExplainer` (after the pipeline's imputer + scaler) | log-odds | `decision_function` |
| xgboost | `TreeExplainer`, interventional, training background | log-odds (margin) | booster `output_margin=True` |
| hist_gradient_boosting | `TreeExplainer`, tree-path-dependent | log-odds | `decision_function` |
| random_forest | `TreeExplainer`, tree-path-dependent | probability | `predict_proba` |
| decision_tree | `TreeExplainer`, tree-path-dependent | probability | `predict_proba` |
| svm | `PermutationExplainer` on the whole pipeline | SVM decision score | `decision_function` |
| knn | `PermutationExplainer` on the whole pipeline | probability | `predict_proba` |

- **Every explanation checks additivity** against a model output computed without SHAP,
  and fails loudly if the error exceeds `1e-6` (relative). Measured maximum errors are in
  the results below.
- **Why path-dependent for scikit-learn trees.** With SHAP 0.54.1 the interventional
  algorithm was *not* exact here (measured): HGB failed SHAP's own additivity check when
  missing values are routed, and random forests deviated by up to 3.6e-3. Path-dependent
  SHAP is exact for these models and uses only the training node counts stored in the trees,
  so it is training-only by construction.
- **Backgrounds.** Backgrounds are drawn only from **training** rows (default 200, seeded,
  without replacement). The permutation explainer uses 50 for cost. The experiment records
  that zero background patients appear in validation or test. SHAP silently subsamples a
  bare background array to 100 rows, so backgrounds are always wrapped in a masker that keeps
  every row (regression-tested).
- **Raw scores, logits, uncalibrated and calibrated probabilities.** SHAP explains the
  *uncalibrated* model output in the space in the table. The deployed risk is a calibrated
  probability (Platt scaling, `p_cal = expit(a·logit(p) + b)`). For log-odds and
  decision-score models this is linear in the explained output, so contributions scaled by
  `a` explain the **calibrated log-odds** exactly: `a·base + b + a·Σφ`. This is verified per
  row, and reported as not exact for rows where the calibrator clips `p` to `[1e-6, 1-1e-6]`.
  For probability-space models (trees, forests, KNN) and for isotonic calibration the
  mapping is non-linear, and the response says so (`calibrated_output.exact = false`).
  No method here additively explains the calibrated *probability*.
- **Unsupported models** (anything other than the seven pipelines) raise
  `UnsupportedModelError`, which the CLI turns into exit code 2 with a message.

### Individual explanations (`explain_local.py`)

`PredictionExplainer(artifact, background).explain_features(rows)` and
`.explain_observations(observations, patient_id, timestamp)` return a
`prediction_explanation` dictionary (`schema_version` 6.0) with:

- `patient_id`, `timestamp`
- `prediction`: calibrated and uncalibrated probability, the model score and its space,
  threshold, alert flag, risk category (the artifact's configurable bands)
- `explanation`: method, explained output, base value, sum of contributions, model output,
  additivity error, and the `calibrated_output` block described above
- `top_contributions`, `positive_contributions`, `negative_contributions`: each with
  feature, group, observed value (or `null`), `is_missing`, contribution, direction and a
  one-line description
- `group_contributions`, `missing_indicators`, `missing_features`
- a plain-language `summary`, model and version information, and a `disclaimer`

The wording is deliberately non-diagnostic: "raised the model log-odds by 0.65 relative to
the training-background average".

### Temporal interpretation

`PredictionExplainer.trajectory(observations, patient_id)` returns a `risk_trajectory`
with one point per observation time. Each point has the calibrated risk, whether it is
above the threshold, whether an alert fired (same `AlertPolicy` and cooldown as Phase 3),
the top three contributions, the largest change in contribution since the previous point,
and the missing signals. Also included are a feature × time contribution matrix (the
features with the highest mean |SHAP| for that patient) and a group × time matrix.

- **No dependence on the future.** Features are causal, the contributions for a row depend
  only on that row and the fixed training background, and alerts are generated forwards in
  time. A trajectory computed from observations truncated at *t* is identical to the full
  trajectory up to *t*. This is tested for three models, recorded in every experiment report,
  and tested again by overwriting all observations after *t* with extreme values.
- **Onset only in retrospect.** The simulated onset is attached only under
  `retrospective` (when a patient metadata CSV is supplied). It is never an input to the
  model or the explainer.
- Example patients (stable, detected deterioration, false-positive alert, missed
  deterioration) are picked from the test split *by retrospective outcome*, for
  illustration only.

### Feature groups

| Group | Members |
|---|---|
| Admission timing | `hours_since_admission` |
| Static | `age` |
| Missingness & measurement frequency | `*_missing`, `*_count`, `*_hours_since` |
| Temporal trends & variability | `*_delta`, `*_trend_6h`, `*_std_*h` |
| Cardiovascular levels | HR, SBP, DBP, MAP (`_last`, window mean/min/max) |
| Respiratory levels | respiratory rate, SpO2 |
| Temperature levels | temperature |
| Laboratory levels | lactate, WBC |

A row's group contribution is the **sum** of its members' SHAP values, so it is still
additive. Global group importance is `mean(|group sum|)`. That is not the sum of the members'
mean |SHAP|, because members of opposite sign cancel inside a group.

### Ablation methodology (`explain_ablation.py`)

Phase 3 identified `hours_since_admission` and the nine cumulative `*_count` features as a
possible time prior. The ablation compares four feature sets:

- all 164 features
- without `hours_since_admission` (163)
- without the nine count features (155)
- without both (154)

Within a seed, every set uses **the same patient split**. LR, HGB and XGBoost are fitted
with project defaults, the algorithm with the best **validation** AUPRC is selected, and its
test AUPRC/AUROC is reported. This is repeated over seeds (quick: 3), each with its own
cohort. The default pipeline is not changed.

### NLP explainability (`explain_text.py`)

All four text classifiers are linear in the vectorised note, so each class score is an
**exact** sum of n-gram terms (value × weight) plus the class intercept or prior. Additivity
is checked against `decision_function` or `predict_joint_log_proba`. The most informative
view is the contribution to the margin between the predicted class and the runner-up.

- The response also reports out-of-vocabulary tokens and the preprocessing stages.
- **Extracted concepts** (affirmed / negated / historical, from the Phase 5 rule-based
  extractor) are shown **separately** and labelled as annotations, not classifier features.
- **Multimodal:** the combined logistic regression is decomposed exactly into structured,
  text and note-presence blocks, relative to the training mean of the transformed inputs.

### Robustness checks (`explain_robustness.py`)

- **Repeatability:** same seed, then different seeds.
- **Background sensitivity:** backgrounds of 25, 100 and 400 rows, compared with a
  1000-row reference.
- **Seed stability:** retrained models.
- **Correlation:** within-group correlation, single-feature vs group permutation.
- **Edited inputs:** lactate masked for 12 h, and unusual but valid heart rate and
  temperature.
- **Model disagreement:** LR vs XGBoost on rows with similar risk.
- **Explainer cost.**

### Running it

```bash
# Full experiment: 7 models, report, CSVs, example JSON responses and ~35 figures
uv run sepsis-synth explain --output-dir outputs/phase6_quick            # quick preset
uv run sepsis-synth explain -o out --algorithms logistic_regression xgboost \
    --skip robustness nlp --no-plots                                     # faster subset

# Saved models (from `train-model`): the background must be TRAINING patients' observations
uv run sepsis-synth explain-global     --model models/xgb --input test_obs.csv \
    --background train_obs.csv -o out/global
uv run sepsis-synth explain-prediction --model models/xgb --input test_obs.csv \
    --background train_obs.csv --patient-id SYN-00043 --timestamp "2025-01-01 11:00" \
    -o pred.json --plot waterfall.png
uv run sepsis-synth explain-trajectory --model models/rf --input test_obs.csv \
    --patient-id SYN-00043 --patients patients.csv -o traj.json --plot-dir plots
uv run sepsis-synth explain-text --model-dir nlp_model --text "Febrile, no cough. Hx of UTI."
uv run sepsis-synth feature-ablation -o out/ablation --seeds 42 11 22
```

The CLI validates input CSVs with the Phase 1 validator, verifies the artifact hash, and
refuses a background that contains an explained patient.

### Dashboard schemas

The future FastAPI/React dashboard can consume these outputs directly:

- `prediction_explanation` and `risk_trajectory` (see above)
- `text_explanation`
- `global_explanation`
- the experiment report (`report_type: sepsis_synth_explainability`)

All carry `schema_version: "6.0"`. `explanation_schema.json` (JSON Schema 2020-12) is written
by the experiment, and `validate_response()` checks responses on the Python side.
Computation (`explain_*`) is separate from presentation (`explain_plots.py`).

### Phase 6 results (synthetic data only)

These come from `sepsis-synth explain --preset quick` (240 patients, seed 42), and the
outputs are in `outputs/phase6_quick/`. Other experiment settings:

- Split: 5910 training, 1388 validation and 1278 test rows.
- Explanations cover 300 stratified test rows (half positive, 36 patients); KNN and SVM
  use a stratified subset of 20 rows (16 patients).
- Every model uses a 200-row training background, except KNN and SVM (50).
- Runtime: 391 s wall time, 405 MB peak memory, on a WSL2 laptop CPU.

**SHAP additivity and calibration** (max |base + Σφ − model output| over the explained rows):

| Model | Explainer | Space | Max additivity error | Calibrated log-odds exact | ms / row |
|---|---|---|---|---|---|
| logistic_regression | linear | log-odds | 2.1e-14 | 288/300 rows (12 clipped) | 0.03 |
| decision_tree | path-dependent | probability | 1.5e-14 | no (probability space) | 0.01 |
| random_forest | path-dependent | probability | 1.6e-15 | no (probability space) | 5.8 |
| hist_gradient_boosting | path-dependent | log-odds | 1.1e-14 | yes (1.4e-13) | 0.6 |
| xgboost | interventional | log-odds | 6.2e-6 (float32) | yes (3.5e-6) | 13.2 |
| knn | permutation | probability | 7.8e-16 | no (probability space) | 631 |
| svm | permutation | decision score | 2.2e-15 | yes (2.5e-14) | 6314 |

**Global importance (top features by mean |SHAP|):**

- **XGBoost:** `lactate_last`, `temperature_last`, `oxygen_saturation_count`,
  `hours_since_admission`, `systolic_bp_max_12h`.
- **HGB:** `lactate_last`, `temperature_last`, `oxygen_saturation_count`,
  `lactate_max_12h`, `temperature_min_3h`.
- **Random forest:** lactate window features first.
- **Logistic regression:** `systolic_bp_min_12h`, `lactate_max_12h`,
  `wbc_count_max_12h`, `lactate_last`.

By group, laboratory levels lead for every tree model, followed by temperature. The
methods disagree in instructive ways:

- **LR's coefficients are large and of opposite sign on correlated features.**
  `systolic_bp_min_12h` is −3.79 per SD, while `systolic_bp_max_12h` is +2.71. Permuting
  `systolic_bp_min_12h` alone drops validation AUPRC by 0.46 ± 0.02, from a baseline of
  0.81. This reflects how LR uses collinear features, not a physiological effect.
- **For the tree ensembles, single-feature permutation importances are tiny.** XGBoost's
  largest is 0.010 AUPRC, and 52 of 164 features have a negative mean. Group permutation
  is much larger: laboratory 0.104 ± 0.012, missingness/frequency 0.046. Correlated
  features cover for each other.
- **Temperature is the clearest case.** Median within-group |r| is 0.83, and the XGBoost
  single-feature importances sum to −0.034, while shuffling the whole group costs 0.022.
- **Impurity importance (DT) and gain (XGBoost)** broadly agree with SHAP on the leaders
  (`lactate_last`, `temperature_last`).

**Individual explanations:**

- The highest-risk positive example (calibrated risk 0.98) is driven by
  `temperature_last = 38.6` (+1.52 log-odds) and `lactate_last = 3.6` (+1.08).
- The lowest-risk negative example is the first hour of a stay. It is driven by
  `oxygen_saturation_count = 1` (−0.83), *missing* `lactate_last` (−0.74) and
  `hours_since_admission = 0` (−0.44). Missingness and timing carry signal.

**Temporal trajectories (XGBoost, test patients, picked retrospectively):**

| Example | Patient | Points | Peak risk | Alerts | Simulated onset |
|---|---|---|---|---|---|
| stable, no alert | SYN-00022 | 39 | 0.06 | 0 | none |
| alert at/before onset | SYN-00043 | 24 | 0.92 | first at hour 8 | hour 17 |
| alert, no deterioration | SYN-00012 | 46 | 0.47 | first at hour 12 | none |
| no alert at/before onset | SYN-00093 | 36 | 0.98 | first at hour 16 | hour 12 |

The truncation check (patient SYN-00022, cut at the 20th point) reproduced every
probability, top-feature list, alert and missing-signal flag. In the false-positive
patient, the age and missingness groups push risk up for most of the stay.

**Feature ablation (3 seeds, same split per seed, selection on validation AUPRC):**

| Feature set | Features | Test AUPRC mean ± SD | Change vs all (per seed 42 / 11 / 22) |
|---|---|---|---|
| all | 164 | 0.809 ± 0.056 | 0 |
| without `hours_since_admission` | 163 | 0.811 ± 0.058 | −0.001 / +0.003 / +0.002 |
| without the 9 count features | 155 | 0.821 ± 0.050 | +0.025 / −0.000 / +0.011 |
| without both | 154 | 0.807 ± 0.035 | +0.023 / −0.011 / −0.020 |

The shortcuts do **not** measurably matter here. Every change is within ±0.025, far
smaller than the 0.035–0.058 seed SD. They still appear among XGBoost's top SHAP features
(`hours_since_admission` is 4th), which shows that "heavily used" and "needed" are
different questions. When they are removed, correlated features (window statistics,
`_hours_since`) carry the same information.

**NLP** (logistic regression, TF-IDF 1–2-grams, test accuracy 0.989 on held-out template
families):

- Every note decomposition is exact (additivity error 0).
- The most indicative n-grams:
  - infection concern: *pyrexial*, *source*, *deteriorating*, *cultures*
  - non-infectious concern: *transfusion*, *fluid*, *likely*
  - routine: *history*, *routine*, *observations*, *stable*
- In the probe "Pt febrile with rigors, no chest pain. Hx of pneumonia.", *history*
  (+0.76) outweighs *febrile* (−0.74) towards **routine**. The concept extractor, shown
  separately, marks fever as *affirmed* and the pneumonia mention (infection concern) as *historical*. The history token is
  a generator shortcut, which the explanation exposes.
- **Multimodal:** the mean |block contribution| is 2.77 log-odds for structured features,
  0.29 for text and 0.15 for note presence. The text block exceeds the structured block on
  8.7 % of test rows.

**Robustness:**

- **Repeatability:** linear and tree explainers are bit-identical across runs. The
  permutation explainer is reproducible for a fixed seed, but its mean |difference|
  between two seeds is 0.89× the mean |SHAP|. This is because it uses a single
  (antithetic) permutation at `2p+1` evaluations, so KNN/SVM attributions are additive but
  noisy.
- **Background size** (vs a 1000-row reference):
  - Global rankings barely change (Spearman ≥ 0.995 at 25 rows).
  - With 25 rows, local values move by 20 % of the mean |SHAP| and the base value SD is
    0.66–0.92 log-odds.
  - With 400 rows, local values move by 5 % and the base value SD is 0.04–0.09.
- **Seed stability (retrained models):** mean Spearman of global importance 0.97 (RF),
  1.00 (HGB) and 0.96 (XGBoost). Top-10 Jaccard 0.88, 1.00 and 0.77.
- **Similar predictions, different reasons:** LR and XGBoost gave risks within 0.03 on 130
  of 300 rows. Their top-5 features overlapped by 0.11 (Jaccard) on average, and 28 % of
  those rows shared none. For example, at risk 0.20 vs 0.23, LR relied on respiratory-rate
  windows while XGBoost relied on age, timing and temperature.
- **Edited inputs** (XGBoost, SYN-00043 at hour 11):
  - Masking 12 h of lactate made 15 features missing. Risk fell from 0.113 to 0.037, and
    the lactate contribution went from +0.82 to −1.67 log-odds, because missing lactate is
    associated with low risk in this generator.
  - Setting the last HR and temperature to 170 bpm and 41.5 °C (unusual but valid) raised
    risk to 0.381. The heart-rate and temperature contributions moved from −0.20/−1.18 to
    +0.50/+0.41.

**Saved-model CLI check** (`outputs/phase6_cli/`, XGBoost from `train-model` on 120
patients):

| Command | Time | Peak memory | Notes |
|---|---|---|---|
| `explain-global` (300 rows + 5× permutation) | 25 s | 237 MB | |
| `explain-prediction` | 2.8 s | | |
| `explain-trajectory` (48 points) | 4.3 s | | |
| `explain-text` | 1.7 s | | |
| `feature-ablation` (1 seed) | 23 s | | |

### Phase 6 limitations

- **Explanations describe models fitted to a hand-made generator.** Associations such as
  "missing lactate lowers risk" are properties of the simulation's measurement policy, not
  medicine.
- **SHAP and permutation importance are not causal.** With heavily correlated window
  features, the credit given to an individual feature is unstable. Use the groups.
- **Model-agnostic explanations are expensive and noisy.** They cost about 6 s/row for
  SVM, so KNN/SVM global summaries rest on 20 rows. They also vary with the seed (see
  above). Raising `max_evals` reduces the noise at proportional cost.
- **The calibrated output is explained exactly only in calibrated log-odds**, only for
  logit-space models with Platt scaling, and only for rows not clipped by the calibrator.
  No method here makes the calibrated *probability* additive.
- **Background provenance (resolved in Phase 7 for new artifacts).** Artifacts created
  before Phase 7 do not store split IDs, so for them the CLI can only check that a
  background does not contain the explained patients, and the API reports "provenance
  cannot be verified". Artifacts saved by `train-model`, `run_experiment` or
  `api-bootstrap` now store `split.json` and `background.csv` with hashes, and their
  background is verified to come from the training split (see Phase 7).
- **Mean |SHAP| uses a half-positive sample**, so it describes model use on that mix, not on
  the natural ~20 % row prevalence of this cohort.
- **Trajectory heatmaps choose which features to display over the whole window**
  (labelled as retrospective). Each displayed value is still causal.
- **Example patients are selected by their simulated outcome**, for illustration only.

## Phase 7: local FastAPI backend

An HTTP API over the existing package, for a future local dashboard. It reuses the
library (validation, features, `ModelArtifact`, `AlertPolicy`/`generate_alerts`, the
Phase 6 explainers and schema, concept extraction, the IQR detector); endpoints contain
no modelling logic of their own. **Educational synthetic-data prototype, not clinically
validated, no authentication, localhost only.**

### Stack and layout

FastAPI + Pydantic v2 (strict request models), Uvicorn, standard-library `sqlite3`.

```
src/sepsis_synth/
├── provenance.py          # split/background provenance: save, verify (file + deep), load
└── api/
    ├── bootstrap.py       # `api-bootstrap`: demo cohorts, models, reports, storage
    ├── app.py             # create_app(): lifespan, CORS, middleware, routers, OpenAPI
    ├── config.py          # Settings (env SEPSIS_API_*), limits, loopback/CORS/host checks
    ├── errors.py          # ApiError hierarchy, sanitised error envelope, handlers
    ├── middleware.py      # request IDs, Host allow-list, body limit, security headers, access log
    ├── logging_setup.py   # JSON log lines (no bodies, no query strings)
    ├── schemas.py         # request/response models
    ├── deps.py            # dependency helpers: state, pagination, validated path IDs
    ├── routers.py         # all /api/v1 routes (thin: validate -> service -> response)
    ├── registry.py        # model discovery, integrity, provenance, lazy loading
    ├── storage.py         # SQLite repository (cohorts, sessions, alerts, preferences)
    ├── state.py           # AppState: wires services, startup/shutdown, readiness
    ├── cli.py             # `api-bootstrap`, `serve`, `export-openapi`
    └── services/          # prediction, cohorts, simulation, jobs, explain, nlp,
                           # analytics, anomaly, dashboard, observations
docs/openapi.json          # exported schema (46 paths in 0.8.0; /limits added in Phase 8)
docs/frontend_integration.md
```

### Bootstrap and startup

```bash
uv run sepsis-synth api-bootstrap --data-dir outputs/app            # ~3 min, all demo reports
uv run sepsis-synth api-bootstrap --data-dir outputs/app --reports none   # models only
uv run sepsis-synth serve --data-dir outputs/app                    # 127.0.0.1:8000
uv run sepsis-synth export-openapi --output docs/openapi.json
```

`api-bootstrap` writes, under `--data-dir` (git-ignored via `outputs/`):

| Path | Content |
|---|---|
| `models/{lr,rf,xgb,knn}-demo/` | artifacts with `split.json` + `background.csv`, deep-verified |
| `text_models/`, `reports/nlp-demo/` | Phase 5 quick NLP experiment and its text model |
| `reports/{supervised,unsupervised,multimodal,explain}-demo/` | small reports (schemas 3.0-6.0) |
| `unsupervised/iqr_fences.json` | training-split IQR fences for `/anomaly/score` |
| `app.db` | SQLite: training (160 patients) and monitoring (40 patients) cohorts, preferences |
| `bootstrap.json` | what was built, timings, provenance statuses |

The server **never trains on startup**; it only discovers what is on disk. `--force`
rebuilds; only the directories above are removed. Measured on this machine (Phase 8,
idle, supervised report now comparing all seven algorithms): 172 s total, 2 min 54 s wall
(models 28 s, NLP 17 s, supervised report 81 s, explain report 38 s), peak RSS 319 MB.

Configuration is by environment (`SEPSIS_API_DATA_DIR`, `SEPSIS_API_PORT`,
`SEPSIS_API_CORS_ORIGINS`, `SEPSIS_API_ALLOWED_HOSTS`, `SEPSIS_API_MAX_*`,
`SEPSIS_API_JOB_*`) or CLI flags. A non-loopback `host`, a `*` CORS origin, or a
wildcard allowed host is refused at start-up.

### Conventions

* Routes under `/api/v1`; Swagger UI at `/docs`; schema at `/api/v1/openapi.json`.
* Errors: `{"error": {"code", "message", "details", "request_id"}}`. Validation errors list
  `loc`/`msg`/`type` only (no echo of input). Unhandled errors become a generic 500; paths,
  environment and stack traces are never returned (they are logged server-side).
* Pagination: `limit` (1..`max_page_size`, default 50; larger is 413) and `offset`;
  responses `{total, limit, offset, items}`.
* Every response carries `X-Request-ID` (a well-formed client value is kept).
* Long computations return `202 {"job_id", "status_url"}`.

### Endpoints

| Group | Endpoints |
|---|---|
| System | `GET /health`, `GET /ready` (503 when no usable model or storage), `GET/PUT /preferences`, `POST /admin/refresh` (JSON body `{}`), `GET /disclaimer` |
| Models | `GET /models`, `GET /models/{id}` (`?deep_provenance=true`, cached per artifact) |
| Prediction | `POST /predict` (one observation, flagged `single_observation`), `POST /predict/history` (causal), `POST /predict/batch` (bounded) |
| Cohorts/patients | `POST /cohorts/generate`, `GET /cohorts`, `GET /cohorts/{id}`, `GET /patients`, `GET /patients/{pid}`, `GET /patients/{pid}/observations`, `GET /patients/{pid}/anomalies` |
| Simulation | `POST/GET /simulations`, `GET/DELETE /simulations/{sid}`, `POST /simulations/{sid}/{start,pause,resume,reset,step}`, `PUT /simulations/{sid}/speed`, `GET /simulations/{sid}/patients/{pid}/{observations,risk}`, `POST /simulations/{sid}/patients/{pid}/explain` |
| Alerts | `GET /alerts` (filters: session, patient, risk category, acknowledged), `GET /alerts/{id}`, `POST /alerts/{id}/acknowledge` |
| Explain | `POST /explain/prediction`, `POST /explain/trajectory`, `GET /explain/global/{id}`, `POST /explain/text` |
| Jobs | `GET /jobs`, `GET /jobs/{id}`, `DELETE /jobs/{id}` |
| NLP | `GET /nlp/models`, `POST /nlp/classify`, `POST /nlp/concepts`, `POST /nlp/explain` |
| Unsupervised | `GET /unsupervised/{summary,clustering,cluster_profiles,k_selection,pca,anomaly}`, `GET /anomaly/detector`, `POST /anomaly/score` |
| Analytics | `GET /analytics/reports`, `GET /analytics/reports/{id}/{section}`, `GET /analytics/models/{id}/curves` |
| Dashboard | `GET /dashboard/summary` |

Request and response bodies are in `docs/openapi.json`; curl examples that were run
against the real server are in `docs/frontend_integration.md`.

### Model registry, integrity and provenance

Models are discovered only under `<data-dir>/models/<model_id>/` (IDs
`^[a-z0-9][a-z0-9_-]{0,63}$`; symlinks and paths escaping the root are skipped). There is
no upload endpoint and no request-controlled path. Discovery reads `metadata.json`
(size-limited) and hashes `model.joblib` **without unpickling**. The model is unpickled
lazily on first use, after the hash is re-checked and confirmed equal to the hash seen at
discovery; a failure marks the model `integrity_failed` (503). The version is the first
12 hex digits of the model hash.

**Provenance.** New artifacts store `split.json` (generator config, split parameters,
seed, patient IDs per split, ID fingerprints) and `background.csv` (200 training rows),
with SHA-256 of both in `metadata.provenance`. `verify_provenance` checks:

* the fixed file names (metadata cannot point verification at another file)
* both hashes and the fingerprints, and that the splits are disjoint
* the background columns equal the model's feature schema
* every background patient is in the training split, and none is in validation/test
* (deep) regenerating the cohort from the stored generator, re-splitting and rebuilding
  features reproduces the background values (tolerance 1e-9)

Status is `verified`, `unverifiable` (legacy artifact without a record; still usable for
prediction, but no stored background, global explanation or curves) or `failed`. When
loading, the background and split are parsed from the same bytes that are hashed and
compared with the hashes recorded at discovery, so a file replaced after start-up is
rejected and the model's provenance becomes `failed`.

### Prediction

Inputs are histories of observations in which every signal key is required (use `null`
for "not measured"; nothing is silently defaulted). Rows go through the Phase 1
validator: duplicate timestamps, out-of-range or impossible values, rows with no vitals
and schema mismatches are 422 (`duplicate_timestamps`, `invalid_observations`,
`incompatible_schema`). Features are built causally from the supplied history only.
Responses carry the probability, risk category, threshold, model ID/version and
warnings (single-observation input, missing values with how they are handled). The model
comes from the request, else the `selected_model_id` preference (if it still exists),
else the registry default.

### Monitoring simulation

A session replays one stored cohort. It is created paused with nothing revealed. `step`
reveals `step_hours` at a time; `start` lets the clock run at elapsed seconds x `speed`.
There is no background loop. Since Phase 8.8 **reads never advance the clock**: every GET
(state, observations, risk, dashboard, alerts) is side-effect-free, and the state response
(also embedded in the dashboard) reports `clock.pending_steps` / `clock.sync_required`.
Elapsed steps are applied only by
`POST /simulations/{id}/sync` (and by `step`, `pause`, `resume` and speed changes), capped
at `max_steps_per_request` steps per call; alerts for the newly revealed hours are stored
in the same locked transaction, so concurrent or repeated syncs apply each step once.
The frontend syncs running sessions from Monitoring, the Overview, the Alerts list and
the session source of Risk prediction. A client that only issues GETs sees the clock as of
its last sync. As before Phase 8.8, a backlog larger than `max_steps_per_request` is
applied over several syncs, and `pause` or a speed change discards any elapsed time
beyond the steps applied in that call (the clock restarts from the moment of the change). All views are cut at `current_time` before features are built, so
future observations are never used or returned. Alerts are produced by the shared
`AlertPolicy` (threshold and per-patient cooldown) on the revealed predictions and stored
in SQLite with patient, model, time and score (unique per session/patient/time).
Sessions are isolated (per-session locks, alerts keyed by session); the session count is
enforced atomically; restarts pause running sessions. Alerts are **model risk alerts, not
diagnoses**; nothing is sent anywhere and no treatment advice is given.

### Explanations

Responses use the Phase 6 6.0 schema and pass its validator. The API adds an `api`
block: the output space, a units note (log-odds are **not** percentage points), the
background used and its provenance, and in-sample warnings. Backgrounds come only from
verified provenance. Path-dependent tree explainers (RF) need none; the other models
without a verified background get 503 `background_unverifiable`. KNN/SVM (permutation
SHAP) run as bounded jobs. Global explanations use the regenerated held-out test split,
are cached by artifact hash and configuration in memory and `cache/`, and are cached only
when the job completes.

### Jobs

In-memory and **not durable** (a restart loses them). Statuses are `pending`, `running`,
`completed`, `failed` and `cancelled`. There are `job_workers` daemon threads and at most
`job_queue_size` active jobs (then 429). A per-job time limit marks the job failed and
discards its result. Python threads cannot be killed, so the computation finishes in the
background; the pool size caps its cost. Finished jobs expire after `job_ttl_seconds`.
Shutdown cancels active jobs and does not wait for workers.

### NLP, unsupervised and analytics

* NLP endpoints use discovered, hash-checked text models. Text is length-limited (413)
  and must be non-empty (422 `empty_text`). Every response warns that the model was
  trained on synthetic templates and that its outputs are not diagnoses.
* Unsupervised results are read from saved Phase 4 reports; nothing expensive runs on
  request. Agglomerative and DBSCAN have no `predict`, and none is invented.
  `/anomaly/score` keeps invalid observations (validator failures), statistical
  anomalies (outside the training IQR fences) and, retrospectively for stored cohorts,
  injected measurement artifacts separate.
* Analytics read reports with schema 3.0 (supervised), 4.0 (unsupervised), 5.0
  (NLP/multimodal) and 6.0 (explainability). Each section returns
  `{available, reason, data}`. Data that a report does not contain is
  `available: false` with a reason; it is never zero-filled. For example, the 3.0 report has no curve
  points, so ROC/PR come from `/analytics/models/{id}/curves` (recomputed on the
  provenance-verified held-out split, at most 200 points). Path-like strings are removed.
* `/dashboard/summary` combines registry, session, alert, report and health data. Each
  field comes from stored data or is `null` with a reason.

### Persistence

SQLite (`app.db`) stores cohort definitions (generator config and data fingerprint; the
data is regenerated deterministically and checked against the fingerprint), simulation
sessions, alerts and acknowledgements, and preferences. All queries are parameterised.
Writes use `BEGIN IMMEDIATE` transactions and the schema is created at start-up. Models
and reports stay on disk. Tests use temporary directories and databases.

### Security assumptions

Local, single-user, educational use on a trusted machine:

* binds to loopback only, with no authentication or authorisation
* rejects `Host` headers other than `127.0.0.1`/`localhost`/`::1`, which blocks DNS
  rebinding
* CORS allows only explicit origins, without credentials
* state-changing endpoints require JSON bodies, which forces a CORS preflight
* limits on request body, history, batch, page size, cohort size, sessions, steps,
  text length and job queue
* never executes user code, deserialises untrusted files or accepts file uploads
* loads models (pickles) only from the trusted data directory and verifies hashes
  first. A hash is an integrity check, not a signature: anyone who can write to the data
  directory can replace both, so the directory must be trusted.
* adds `nosniff`, `no-store` and `no-referrer` headers
* logs contain no bodies or query strings

Do not expose this server to a network.

### Measured results (this machine, demo data)

See the final Phase 7 report for the full table. Single and history predictions took
0.13-0.19 s. Global explanations took 0.4-3.2 s (0.02 s when cached), and the KNN
trajectory and global jobs took about 10 s each. 24 simulation steps took 0.18 s.

### Phase 7 limitations

* No authentication, no TLS, single process. Jobs and the prediction caches are in
  memory.
* The simulation clock is driven by requests, so a running session advances only while
  something polls it.
* Cohorts are regenerated from their configuration, which is fast at these sizes (at
  most 200 patients x 96 h); the data is not stored.
* KNN/SVM explanations are slow and noisy (Phase 6), and their time limit cannot stop a
  running computation.
* Legacy artifacts (pre-Phase 7) cannot be provenance-verified, so they get no stored
  background, no global explanation and no curves.
* Starlette's `TestClient` emits a deprecation warning about `httpx` (tests run with it
  suppressed); it does not affect the server.

## Phase 8: React frontend (SepsisGuard AI)

SepsisGuard AI is a local, responsive web interface over the Phase 7 API, in
`frontend/`. It is an **educational research prototype on synthetic data**. The
interface carries a persistent disclaimer and makes no clinical claims.

### Quick start

```bash
# once
uv sync
uv run sepsis-synth api-bootstrap --data-dir outputs/app   # models, cohorts, reports; never at server start
bash frontend/scripts/setup-node.sh                        # Node LTS into frontend/.tools/node (SHA-256 verified)
cd frontend && source scripts/env.sh && npm ci

# every time (from frontend/, after `source scripts/env.sh`)
bash scripts/dev.sh                          # backend 127.0.0.1:8000 + Vite 127.0.0.1:5173
npm run build && bash scripts/dev.sh --preview   # production build on 127.0.0.1:4173
```

`scripts/dev.sh` starts both servers in their own process groups and stops both on
Ctrl+C or exit. `scripts/env.sh` only prepends the project-local Node to `PATH` for the
current shell. A short presenter script is in [`docs/demo_guide.md`](docs/demo_guide.md).

### Stack

| Layer | Choice (installed version) |
|---|---|
| Runtime | Node.js 26.15.1 (project-local, `frontend/.tools/node/`), npm 11.21.3 |
| UI | React 19.3, TypeScript 5.9 (strict), Vite 8.4, Tailwind CSS 4.3, system fonts, Lucide icons |
| Routing / data | React Router 8.5 (data router, lazy routes), TanStack Query 5.108 |
| Charts | Recharts 3.11 |
| API types | `openapi-typescript` 7.13, generated from `docs/openapi.json` into `src/api/schema.d.ts` |
| Tests | Vitest 5.1 + React Testing Library + jsdom; Playwright 1.66 with headless Chromium 161 |
| Lint | ESLint 10 + typescript-eslint + react-hooks |

No CDN, web font, analytics or external request is used. A production Content Security
Policy restricts scripts, styles and connections to the same origin and loopback.

### Structure

```
frontend/
  scripts/        env.sh, setup-node.sh, setup-browser.sh, dev.sh
  src/api/        client.ts (fetch wrapper), endpoints.ts, hooks.ts (TanStack Query), types.ts, schema.d.ts (generated)
  src/components/ layout/ (shell, nav, status), ui/ (primitives, tables, forms, dialogs, states),
                  charts/ (time series, bars, analytics, frame), domain/ (models, explanation, jobs, forms)
  src/lib/        prefs (localStorage, display only), format, risk, signals
  src/pages/      one module per route (lazy-loaded)
  src/test/       setup, mocked-API helpers, fixtures captured from the real API, component tests
  e2e/            Playwright specs against the real backend (pages, workflows, mobile, screenshots)
docs/screenshots/ real screenshots produced by the browser suite
```

### Architecture

* **API client** (`src/api/client.ts`) sends an `X-Request-ID` on every request. It
  omits credentials, applies a timeout (30 s default, 120 s for explanations) and
  supports cancellation through `AbortSignal`. The backend's error envelope becomes a
  typed `ApiError` (status, code, details, request ID). Each status (0, 400, 404, 409,
  413, 422, 429, 500, 503) gets a specific title and hint.
* **Retries**: only queries, only for network, 429, 5xx and 503 errors, at most twice.
  Mutations (predictions, session actions, acknowledgements, cohort generation) are
  never retried automatically.
* **API base**: `/api/v1` through the Vite proxy by default. Settings accepts only a
  same-origin path or a loopback URL; anything else, including protocol-relative
  `//host`, is rejected. The proxy target (`SG_API_TARGET`) must also be loopback.
* **Polling**: the session state is polled only while it is `running`, at the interval
  set in Settings. Polling stops when the tab is hidden. Jobs are polled until they
  reach a terminal state. TanStack Query keys plus `AbortSignal` prevent stale responses
  after a selection changes.
* **Simulation safety**: the backend owns the clock. The UI asks only for data up to
  `current_time` and draws a "now" marker. Retrospective outcomes sit in a separate,
  collapsed section on the patient page and are never shown during monitoring.
* **Security**: all API and user content renders as text. ESLint forbids
  `dangerouslySetInnerHTML` and `eval`. Only display preferences go to `localStorage`
  (theme, polling, chart and simulation defaults, API base), and they are sanitised
  when read back. Servers bind to 127.0.0.1. Backend security settings were not changed.

### Page guide

| Route | Page | Main backend calls |
|---|---|---|
| `/` | Landing: purpose, objective, the six areas, methodology, synthetic-data limitations | none |
| `/app` | Overview: counts, risk distribution, alerts, models with provenance, evaluation summary, experiments, quick links | `/dashboard/summary` |
| `/app/monitoring` | Sessions (create, select, start, pause, resume, step, reset, speed, delete), patient table, risk trend, vitals and labs, alerts with acknowledgement, explain current risk | `/simulations/*`, `/alerts` |
| `/app/alerts` | Filters (severity, state, session, patient) kept in the URL, paginated table, acknowledgement with note | `/alerts` |
| `/app/patients[/:id]` | Cohort generation, search and age filters, pagination; patient detail with missingness, charts, risk history, alert history, collapsed retrospective outcome | `/cohorts`, `/patients/*`, `/predict/history` |
| `/app/predict` | Single, history (JSON rows or loaded from a cohort) and batch prediction; validation from `/limits`; warnings; explain | `/predict*`, `/explain/prediction` |
| `/app/explain` | Global SHAP vs permutation importance and groups (job-backed), individual explanation, risk trajectory and heatmap, ablation | `/explain/*`, `/jobs/*` |
| `/app/models` | Seven-algorithm comparison (sortable, by metric), held-out test metrics, confusion matrix, ROC/PR and calibration, early warning, configuration, served artifacts | `/analytics/*`, `/models` |
| `/app/unsupervised` | Method comparison, cluster sizes, K selection, profiles, PCA variance and loadings; a scatter is refused because no scores are stored | `/unsupervised/*` |
| `/app/anomalies` | IQR, Isolation Forest and LOF comparison against injected artifacts; per-patient screening | `/unsupervised/anomalies`, `/anomaly/score` |
| `/app/nlp` | Note analysis (category decision scores, concepts with status, n-gram contributions), BoW vs TF-IDF results, template robustness, multimodal | `/nlp/*`, `/analytics/reports/nlp-demo/*` |
| `/app/methodology`, `/app/settings`, `/app/about` | Methodology and synthetic-data statement; preferences; version, stack, provenance, limitations | `/health`, `/preferences`, `/limits` |

### Design and accessibility

* Navy navigation, neutral surfaces and a teal accent. Red and amber are used only
  for risk, and always come with an icon and a label. Dark mode has its own selected
  tokens rather than an inverted palette.
* Every chart has a text summary for screen readers, a table view toggle, a legend for
  two or more series, and axis tokens that are never in series colours. Threshold, alert
  and "now" markers are labelled, and missing values are drawn as gaps. Signed
  contributions use a red/blue diverging pair labelled "raises" and "lowers"; log-odds
  are never described as percentage points.
* Keyboard: skip link, visible focus, arrow-key tabs, native `<dialog>` with focus
  return and Escape, labelled form controls with described errors, `aria-live` toasts
  and announcements. Animations are disabled under `prefers-reduced-motion`.
* Layouts were checked at 1920, 1440, 1024, 768 and 390 px with an automated check
  for horizontal overflow.

### Testing (frontend)

```bash
cd frontend && source scripts/env.sh
npm run typecheck        # tsc -b (app, tests, e2e, configs)
npm run lint             # ESLint, zero warnings allowed
npm test                 # Vitest: mocked API, no network
npm run build            # production bundle
bash scripts/setup-browser.sh   # once: Chromium + project-local libnss3/libnspr4/libasound into .tools/
npm run test:e2e         # Playwright: starts a backend on a copy of outputs/app (port 8765) and Vite (5174)
```

* **Mocked tests** (`src/**/*.test.ts(x)`, 64 tests) cover:
  * the API client (request IDs, typed errors for every status, timeouts versus
    cancellation, non-JSON responses, retry policy, base URL validation);
  * preference sanitising and theme;
  * routing and the shell (disclaimer, breadcrumbs, connection state, not found,
    mobile drawer);
  * the dashboard (loading, values, empty and error states);
  * prediction (validation, explicit nulls for missing values, model choice, 422
    details, limited-context label, explanation);
  * monitoring (status, patient selection, actions, step body, no polling when
    paused, no future data);
  * alerts (acknowledgement with a note, filters);
  * explanations (output space, no causal wording);
  * jobs (polling to completion, no fake progress, cancellation and the
    `still_executing` note);
  * NLP (decision scores, text-only rendering, length limit);
  * unavailable report sections, and the PCA scatter refusal;
  * patients and cohorts;
  * accessibility (labelled controls, tab keyboard support, dialog Escape, landmarks);
  * regression tests for the independent review's findings (no stale entity data
    after a selection change, job restart, API base applied before the first request,
    server session cap, cohort-scoped alerts, readiness body, body-read timeout).

  Fixtures are response bodies captured from the real API.
* **Real-browser tests** (`e2e/`, 37 tests across two projects) run headless Chromium
  against the real backend and real Vite.
  * `pages.spec.ts` checks every route for its heading, settled loading states and no
    horizontal overflow.
  * `workflows.spec.ts` covers the §23 flows: landing, readiness, cohort creation,
    patient selection, simulation start, pause and resume, manual step, alert
    generation and acknowledgement, prediction, SHAP, NLP, model comparison, clustering
    and PCA, anomaly, theme persistence, and the backend-unavailable state.
  * `mobile.spec.ts` checks the 390 px drawer and layouts.
  * `screenshots.spec.ts` captures all breakpoints, light and dark.

  Every browser test fails on any console error, page error, failed request or 5xx
  response, unless the test explicitly expects it.

### Measured results (this machine)

Measured on 2026-12-23 on this machine (WSL2, Linux 6.18), demo data from `api-bootstrap`:

| Check | Result |
|---|---|
| `uv run pytest` | 870 passed, 1 third-party deprecation warning; 178.8 s; peak RSS 533 MB |
| `ruff check` / `ruff format --check` | clean / 122 files formatted |
| `npm run typecheck` / `npm run lint` | clean (6.8 s) / clean, zero warnings (7.3 s) |
| `npm test` (Vitest) | 12 files, 64 tests passed; 8.7 s; peak RSS 255 MB |
| `npm run build` | passed; 9.0 s wall; peak RSS 582 MB |
| `npm run test:e2e` (Playwright, Chromium 161 headless) | 37 passed (31 desktop, 6 mobile); 108 s; no console errors or failed requests |
| `api-bootstrap` (idle) | 2 min 54 s wall, peak RSS 319 MB |

Bundle: the entry chunk is 402.8 kB (126.4 kB gzip) and CSS 40.2 kB (8.2 kB gzip). The Recharts
chunk is 403.6 kB (114.4 kB gzip) and is fetched only by chart pages. In the production
preview the landing page makes no API calls, and the dashboard makes one request per
endpoint. While idle with no running session, the monitoring page makes no requests.

Screenshots in `docs/screenshots/` are real captures from these runs: breakpoints 1920,
1440, 1024, 768 and 390 px, dark mode, the monitoring session, prediction with
explanation, NLP, and the backend-unavailable state.

### Phase 8 limitations

* It is a local single-user prototype: no authentication, no multi-user
  synchronisation, and jobs live in backend memory.
* Reports written before Phase 8.8 lack PCA scores and anomaly score distributions; the
  UI says "Not available" for them rather than inventing points.
* The shared chart chunk (426 kB, 120 kB gzip, mostly Recharts) is large. It loads only
  on chart pages.
* Text-token contrast was computed against WCAG AA (4.5:1) for light and dark surfaces;
  light `ink-3` was darkened to `#5b6a7f` to pass. There was no session with real
  screen-reader users.
* Simulated time runs only as fast as the backend computes features and predictions.
  At high speeds the clock can lag wall time.

### Phase 8.8: final audit and research completion

* **Side-effect-free monitoring reads.** GETs no longer advance a running replay;
  `POST /simulations/{id}/sync` does (same bounded arithmetic, per-session lock, one
  transaction for alerts and clock). The frontend polls with `sync` while running. A
  float-rounding defect that could delay a step by one poll was fixed (`_due_steps`).
  Regression tests cover repeated reads, polling vs one catch-up, 8 concurrent syncs and
  duplicate alerts (`tests/test_api_simulation_sync.py`).
* **Stored research evidence, newly displayed.** The unsupervised report now stores
  per-patient PCA coordinates (fitted on training patients; held-out patients projected)
  and per-method histograms of held-out anomaly scores split by injected-artifact truth.
  The supervised `tuning` section exposes candidates, fits, chosen parameters and CV
  scores. Seed and signal-strength studies (5 seeds; absent/weak/strong) are served
  under Model evaluation → Protocol & robustness. New reports were written to new
  directories (`unsupervised-pca-demo`, `seed-study-demo`, `signal-study-demo`); existing
  reports and served models were not modified. The app shows the newest report of each
  kind.
* **Launcher.** `scripts/dev.sh` refuses to start if its ports are taken (so it can
  never attach to someone else's server) and accepts `SG_WEB_PORT`.
* **Reliability.** Malformed patient links and missing patients or sessions get explicit
  states with a way back instead of raw validation errors.
* **Measured (this machine: WSL2, 12 threads, 6 GB RAM).** Backend endpoints 2-9 ms
  median on loopback (`/dashboard/summary` 8.5 ms; `/unsupervised/pca`, 35 kB, 4.6 ms).
  Production build: app shell 129 kB gzip, shared chart chunk 120 kB gzip, each page
  2-12 kB gzip, loaded on demand. The seed/signal studies took 30 min (15 experiments).

## Testing

```bash
uv run pytest                  # full suite
uv run ruff check .            # lint
uv run ruff format --check .   # formatting
```

Frontend checks (type checking, lint, Vitest, build, Playwright) are listed under
[Phase 8 → Testing](#testing-frontend).

The suite covers:

- **Generator:** structure, reproducibility, missingness, abnormal readings, labels, sparse lab and vital schedules, variable lengths, and Phase 1 compatibility.
- **Validation:** every check.
- **Preprocessing:** splitting, imputation, scaling and MAP consistency.
- **Features:** correctness against brute-force windows and known values, temporal leakage, label independence, and patient isolation.
- **Models:** training and prediction, grouped CV, reproducibility, and threshold selection on validation only (flipping test labels does not change the threshold).
- **Evaluation:** metrics checked against scikit-learn, threshold optimality, and calibration.
- **CLI:** every command, exit codes, and `python -m`.
- **Phase 3:**
  - generator options and default compatibility
  - outcome-stratified splits (overlap, balance, infeasible cases, grouped CV)
  - all 7 algorithms (fit and predict with NaNs, preprocessing, imbalance settings, clone and grid keys)
  - tuning (grouped folds, fold-specific preprocessing, reproducibility, isolation)
  - calibration (grouped OOF equivalence, Platt and isotonic correctness)
  - early-warning metrics and cooldown edge cases
  - persistence (round trip, tampering, schema, risk bands)
  - experiment protocol (single test use, invariance to test labels, reproducibility)
  - new CLI commands
  - regression tests for the review findings
- **Phase 4:**
  - artifact recording (output unchanged, pinned hashes, values match observed cells)
  - patient and observation matrices (label exclusion, admission-window and causal temporal leakage tests, aggregates, selection, sampling)
  - training-only preprocessing
  - the four clustering algorithms (blob recovery, determinism, prediction support and refusal, DBSCAN noise, single-cluster and tiny data, invalid parameters)
  - metrics against scikit-learn
  - elbow and silhouette K selection, stability
  - PCA (variance, transform-only on unseen data, contributions)
  - anomaly detectors (planted outliers, thresholds, exact IQR scores, invalid-row separation, evaluation metrics)
  - end-to-end experiment (structure, leakage checks, invariance to scrambled labels and metadata, reproducibility, invalid rows)
  - CLI commands and errors
  - regression tests for the review findings
- **Phase 5:**
  - note generation (reproducibility, sizes, categories and families, phenomena, class weights, noise settings, vocabulary overrides, invalid configs)
  - time-aligned notes (label independence, prefix stability with regular and irregular rows, missing notes)
  - alignment (backward only, tolerance, any index)
  - preprocessing (normalisation, tokens, missing and malformed input, negation and history preservation, abbreviations, clause-bounded bigrams, picklability)
  - Count and TF-IDF settings (vocabulary limits, min/max df)
  - all four classifiers × two representations
  - template isolation, vocabulary leakage and fold-wise vectorizer fitting
  - metrics and persistence (round trip, tampering)
  - concept statuses, scope and documented failure cases
  - end-to-end experiment (selection on validation, single test, reproducibility)
  - multimodal alignment and train-only fitting
  - every NLP CLI command
  - regression tests for the review findings
- **Phase 6:**
  - SHAP additivity for all seven algorithms in their declared output space
  - output-space interpretation against `predict_proba` and the calibrator
  - exact calibrated log-odds for logit-space models, and non-exactness for probability-space, isotonic and clipped rows
  - feature-name alignment (linear closed form, unused tree features)
  - training-only, seeded and not-subsampled backgrounds
  - unsupported models and invalid input
  - feature groups and additive aggregation
  - permutation importance (reproducibility, variability, single-class rejection)
  - built-in importance
  - the 6.0 response schema (content, ordering, missing values, strict JSON, validator, non-diagnostic wording)
  - temporal leakage (truncation and future-corruption invariance, retrospective onset never used, alert cooldown)
  - exact text and multimodal decompositions, and concept/feature separation
  - ablation (feature sets, validation-only selection, one shared split, default unchanged)
  - robustness helpers
  - every Phase 6 CLI command, with error paths
  - regression tests for the review findings
- **Phase 7 (API, temporary data directories and databases):**
  - foundation: settings validation, request IDs, sanitised errors, body and page limits, CORS, Host allow-list, readiness states
  - registry: discovery, lazy loading, tampering, traversal and symlinks, provenance (file and deep), redirected or swapped provenance files, legacy artifacts
  - prediction: single, history and batch; duplicate timestamps, invalid values, missing keys, schema mismatch, limits; agreement with `ModelArtifact`
  - cohorts and patients: pagination, label separation, reproducibility fingerprint
  - simulation: nothing revealed before the first step, no future data, alerts equal `generate_alerts`, isolation, concurrency, atomic session limit, reset and delete
  - alerts and acknowledgement
  - explanations: the 6.0 validator, units note, verified backgrounds only, global cache, jobs (cancel, time limit, queue bound, no caching of discarded results, prompt shutdown)
  - NLP, unsupervised, anomaly scoring, analytics envelopes, dashboard
  - regression tests for the review findings
- **Phase 8 (backend corrections):** job slots held until execution really ends (`still_executing`, 429 for a same-key job still running), `/limits`, patient search and age filters, the 7-algorithm demo report, and the global-explanation cache race (concurrent writes, single computation).

## Limitations

- **The data is not clinically realistic.** The parameters were chosen by hand. Correlations between signals are crude, and there are no comorbidities, treatments or interventions. The confounder episodes and the pre-onset ramp are stylised.
- **Labels are a deterministic function of a hidden onset time**, not Sepsis-3. Once a patient turns positive they stay positive. With `min_onset_hour=12` and a 6 h horizon, no row is positive before hour 6. That gives `hours_since_admission` and the `_count` features a time prior (a shortcut, though not leakage of any individual patient's onset).
- **Informative missingness is deliberate.** With `state_dependent_lab_prob > 0`, how often labs are measured depends on severity, so the missingness and count features carry signal. That is realistic, but the effect size is invented.
- **Small cohorts.** Each split has about 15 event patients, so patient-level rates move in steps of about 0.07, and rankings change between seeds (see the seed study). The quick search grids are deliberately tiny.
- **Row-level thresholding.** Thresholds target 80 % *row* recall. Alert burden and pre-onset detection are reported but not optimised. Isotonic feasibility counts rows, not patients.
- **Early-warning metrics assume the frame starts at admission.** Onset is placed at first timestamp + `onset_hour`. Dropping early rows shifts every timing metric.
- **Persistence uses joblib or pickle.** The hash is an integrity check, not a security boundary (see above).
- **The Phase 3 (supervised) extended preset has not been run at full size** on this machine (see above).
- **Phase 5 NLP uses synthetic template text only** (see *Phase 5 limitations*). The PhysioNet structured dataset has no notes.
- **Phase 6 explanations describe synthetic models.** They establish neither clinical validity nor causation (see *Phase 6 limitations*).
- **The Phase 7 API is a local prototype.** It has no authentication, binds to loopback only, and its jobs are in memory (see *Phase 7 limitations*).
- **The Phase 8 frontend is a local single-user prototype** without authentication (see *Phase 8 limitations*).
- **Phase 2 baselines** (`run_baselines`, `train`, `demo`) are unchanged. Their own limitations, row-level metrics and fixed hyperparameters, still apply to that path.

## Future integration possibilities

- Choosing thresholds on patient-level objectives, for example maximum pre-onset detection subject to a false alerts per patient-day budget.
- Nested CV or bootstrap confidence intervals for patient-level metrics.
- Missing-not-at-random mechanisms and treatment effects in the generator.
- A dashboard that reads `report.json` and `figures/`, and calls `predict` through the same validation layer.
- Safer model formats (for example skops or ONNX) and signed artifacts.
- Unsupervised: trajectory-level representations (for example summaries of whole pre-onset sequences, or time-series clustering) and using anomaly scores or cluster membership as candidate features in the supervised pipeline, with the same leakage controls.

- NLP: richer generators (longer notes, copy-forward text, many authors), uncertainty status in the extractor, a held-out *lexicon* evaluation, and, only with approval and suitable data governance, evaluation on a properly licensed de-identified corpus.

## License

See [LICENSE](LICENSE) for the original application source and the dataset attribution above for PhysioNet.
