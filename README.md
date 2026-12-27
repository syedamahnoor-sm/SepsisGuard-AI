# SepsisGuard AI

Sepsis risk modelling on retrospective ICU data, with an interactive web app for exploring model behaviour on simulated patients.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![React 19](https://img.shields.io/badge/React-19-087EA4)
[![MIT license](https://img.shields.io/badge/License-MIT-2F855A)](LICENSE)

SepsisGuard AI compares seven supervised models on the public PhysioNet/CinC 2019 cohorts and evaluates the selected Random Forest on a patient-disjoint test set. The React dashboard brings the aggregate research results together with a separate synthetic environment for monitoring patients, running predictions, and inspecting explanations.

## What you can explore

- **Patient monitoring and prediction.** Step through synthetic patient trajectories, review vitals and simulated alerts, or enter observations to score with a demo model.
- **Model evaluation and explainability.** Compare validation metrics and held-out curves, inspect the research methodology, and explore feature contributions for individual synthetic predictions and trajectories.
- **Exploratory analysis.** View patient clusters and PCA projections, screen observations for anomalies, and try text classification and concept extraction on synthetic clinical-style notes.

## Dataset and methodology

The public training cohorts A and B of the [PhysioNet/CinC 2019 Challenge](https://physionet.org/content/challenge-2019/1.0.0/) contain **40,336 patients and 1,552,210 hourly observations**. This study split patients into 26,218 for training, 6,051 for validation, and 8,067 for held-out testing, with zero patient overlap.

Features for each hour use observations available at or before that hour. Measurements are carried forward within each patient, missingness indicators preserve which measurements were absent at the current hour, and trailing six-hour means summarize observed vitals. Remaining gaps are handled by a median imputer fitted on training data. Scaling, where used, is also fitted on training data.

All seven models used the same **40,000 sampled training hours** and **20,000 sampled validation hours**. The full held-out partition was reserved for evaluating the selected model.

## Model results

### Validation comparison

| Model | Average precision | AUROC | F1 |
| --- | ---: | ---: | ---: |
| Random Forest | 0.1098 | 0.7839 | 0.1814 |
| Histogram Gradient Boosting | 0.0852 | 0.7840 | 0.1509 |
| Linear SVM | 0.0726 | 0.7437 | 0.1458 |
| Decision Tree | 0.0688 | 0.6785 | 0.1524 |
| XGBoost | 0.0681 | 0.7597 | 0.1434 |
| Logistic Regression | 0.0662 | 0.7415 | 0.1327 |
| K-Nearest Neighbours | 0.0520 | 0.6326 | 0.1016 |

Random Forest had the highest validation average precision. Average precision captures the precision and recall trade-off across thresholds, which matters when positive hours are rare and correct predictions on negative hours dominate accuracy. The decision threshold was chosen by validation F1 and carried forward to testing.

### Held-out Random Forest evaluation

| Metric | Value | Metric | Value |
| --- | ---: | --- | ---: |
| Average precision | 0.0976 | AUROC | 0.8009 |
| Precision | 13.20% | Recall | 23.20% |
| Specificity | 97.22% | Accuracy | 95.89% |
| F1-score | 0.1682 | Balanced accuracy | 0.6021 |

Only 1.79% of the 311,646 held-out observations were positive. At the selected threshold, the model detected 1,294 positive hours, missed 4,284, and flagged 8,511 negative hours. These are hourly predictions. The [aggregate report](reports/physionet_supervised.json) also includes a separate patient-level early-warning analysis.

![Held-out ROC and precision-recall curves for the Random Forest](reports/physionet_test_curves.png)

See the [held-out confusion matrix](reports/physionet_test_confusion.png) and [validation comparison plot](reports/physionet_validation.png).

## Explainability and exploratory analysis

SHAP shows how features contribute to individual synthetic model scores. The PhysioNet report uses validation permutation importance to measure how much the selected model's average precision drops when a feature is shuffled.

The [PhysioNet exploratory analysis](reports/physionet_exploratory.json) clusters early-stay patient profiles and uses PCA to [visualize them in two dimensions](reports/physionet_clusters.png). It also reports anomaly flags on hourly observations. The synthetic experiments can evaluate anomaly detectors against deliberately injected outliers.

The PhysioNet dataset contains structured measurements and no clinical notes. The NLP experiments use generated notes to compare bag-of-words and TF-IDF classifiers and demonstrate rule-based extraction of clinical concepts, including negation and historical mentions. Those results describe performance on synthetic text.

## Stack and architecture

| Layer | Tools |
| --- | --- |
| Frontend | React 19, TypeScript 5.9, Vite 8, Tailwind CSS 4, TanStack Query, Recharts |
| Backend | Python 3.12, FastAPI, Pydantic, Uvicorn, SQLite |
| Research | NumPy, pandas, SciPy, scikit-learn, XGBoost, SHAP, Matplotlib, Jupyter |
| Testing and development | pytest, Vitest, Testing Library, Playwright, Ruff, ESLint, uv, npm |

Vite proxies the frontend's API requests to FastAPI on loopback. The backend loads locally generated synthetic models and cohorts for inference and uses SQLite for simulation state and alerts. The research views read aggregate PhysioNet reports through a separate API endpoint, so they can display retrospective results without access to the raw dataset or fitted research model.

```text
SepsisGuard-AI/
├── frontend/                    React app and browser tests
├── src/sepsis_synth/             Synthetic pipelines, simulation and API
├── src/sepsisguard/              PhysioNet loading, features and splitting
├── scripts/                     Research, notebook and Windows test runners
├── reports/                     Aggregate research results and figures
├── tests/                       Python test suite
├── SepsisGuard_AI_Final.ipynb    Executed research notebook
├── pyproject.toml
└── uv.lock
```

## Getting started on Windows

Install Git, Python 3.12, uv, and Node.js 24 with npm. Run the following in PowerShell.

### First-time setup

```powershell
git clone https://github.com/syedamahnoor-sm/SepsisGuard-AI.git
Set-Location SepsisGuard-AI

$env:UV_PROJECT_ENVIRONMENT = '.venv-windows'
uv sync --locked
npm.cmd --prefix frontend ci

$env:MPLBACKEND = 'Agg'
& .\.venv-windows\Scripts\python.exe -m sepsis_synth api-bootstrap --data-dir outputs/final-demo
```

Bootstrap generates the synthetic models, demo reports, and SQLite database locally. The clone contains the source needed to build them. PhysioNet data is only needed to reproduce the retrospective research.

### Start the app

From the repository root, start the backend in one PowerShell window and the frontend in another. Reuse the generated demo directory on subsequent launches.

```powershell
& .\.venv-windows\Scripts\python.exe -m sepsis_synth serve --data-dir outputs/final-demo
```

```powershell
npm.cmd --prefix frontend run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The backend listens on port 8000, with interactive API documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Reproduce the research

The [executed Jupyter notebook](SepsisGuard_AI_Final.ipynb) includes saved outputs for data checks, preprocessing, model comparison, held-out evaluation, and the exploratory analyses. You can read it on GitHub without downloading the dataset.

To rerun the pipeline, obtain both training sets from the [official PhysioNet release](https://physionet.org/content/challenge-2019/1.0.0/). Place the ZIP containing both sets at `data/restricted/archive.zip`, or point `SEPSIS_PHYSIONET_PATH` at a directory containing both extracted sets. Raw patient records and private serialized research artifacts are excluded from the repository.

After the first-time setup, run these commands from the repository root:

```powershell
$python = '.\.venv-windows\Scripts\python.exe'
$env:SEPSIS_PHYSIONET_PATH = Join-Path (Get-Location) 'data/restricted/archive.zip'
$env:MPLBACKEND = 'Agg'

& $python scripts/audit_physionet.py $env:SEPSIS_PHYSIONET_PATH
& $python scripts/train_physionet.py $env:SEPSIS_PHYSIONET_PATH
& $python scripts/explore_physionet.py $env:SEPSIS_PHYSIONET_PATH
```

With the reports and synthetic demo already generated, install the notebook kernel and rerun the notebook to refresh its saved outputs:

```powershell
uv pip install --python $python ipykernel
& $python scripts/execute_notebook.py SepsisGuard_AI_Final.ipynb
```

## Testing

Run from the repository root after setup. The browser launcher starts its own servers and uses an isolated copy of the bootstrapped demo.

```powershell
$python = '.\.venv-windows\Scripts\python.exe'
$env:PYTHONPATH = 'src;backend'
$env:MPLBACKEND = 'Agg'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& $python -m pytest
npm.cmd --prefix frontend test -- --maxWorkers=2

& $python tools/run_demo_studies.py outputs/final-demo/reports --seeds 42 1
npm.cmd --prefix frontend run build
Push-Location frontend
npx.cmd playwright install chromium
Pop-Location
& $python scripts/test_browser_windows.py
```

The recorded verification passed 907 backend tests, 168 frontend unit tests, and 86 browser tests across the full run and targeted reruns.

## Limitations and intended use

SepsisGuard AI is research and educational software. The model has no established clinical effectiveness and is unsuitable for clinical decision-making. The real-data evaluation is retrospective, early-warning analysis uses a challenge-derived onset proxy, and interactive monitoring uses synthetic patients. The low held-out precision and recall warrant further research.

## License and attribution

The original application source is available under the [MIT License](LICENSE). Third-party dependencies and assets retain their respective licenses. The PhysioNet dataset is separately licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Reyna, M., Josef, C., Jeter, R., Shashikumar, S., Moody, B., Westover, M. B., Sharma, A., Nemati, S., & Clifford, G. D. (2019). *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019* (v1.0.0). PhysioNet. [DOI 10.13026/v64v-d857](https://doi.org/10.13026/v64v-d857). See also the [challenge paper](https://doi.org/10.1097/CCM.0000000000004145) and the [PhysioNet platform citation](https://doi.org/10.1038/s44360-026-00096-z).

## Author

Syeda Mahnoor · [GitHub](https://github.com/syedamahnoor-sm)
