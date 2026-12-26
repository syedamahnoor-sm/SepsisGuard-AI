# Implementation Roadmap

Status legend: ✅ done · ⏳ in progress / blocked · ☐ planned

## Phase 1: Foundation ✅ (completed 2026-12-19)
Workspace audit, architecture, directory layout, dependency spec, docs, leakage-safe split
utility, smoke tests.
**Acceptance:** structure + docs present; `.gitignore` covers data/secrets/artifacts; smoke
tests pass; Python 3.12 venv created from `pyproject.toml` with a lockfile; no real data in
the repo.

## Phase 2: Data layer and synthetic data ☐
Synthetic hourly ICU generator (vitals, labs, demographics, missingness, rare outcome, onset
time); schema validation; restricted-data loader (no real data used until approved);
file-based run tracking.
**Acceptance:** deterministic generator (same seed → identical data); schema tests; loader
rejects missing patient/time/label columns; a run directory records config, seed, versions and
split hashes.

## Phase 3: EDA and preprocessing ☐
Missingness, distributions, class balance and per-hour prevalence plots; causal feature
engineering; imputation and scaling inside pipelines.
**Acceptance:** EDA notebook + figures regenerate from code; temporal-leakage unit test
(future truncation does not change past features); pipelines fit on training folds only.

## Phase 4: Supervised comparison ☐
LR, KNN, DT, SVM, RF, XGBoost, LightGBM with grouped stratified CV and modest,
documented hyperparameter search; threshold selection on validation; final test evaluation.
**Acceptance:** one comparison table (PR-AUC, ROC-AUC, recall, precision, F1, specificity,
with bootstrap CIs); confusion matrices; PR/ROC curves; lead time; model selection justified
from the actual results.

## Phase 5: Unsupervised learning and explainability ☐
PCA (variance explained, 2-D projection), K-Means (elbow/silhouette), DBSCAN (k-distance
eps choice); cluster profiling vs. outcome. SHAP global importance and local explanations
for the selected model.
**Acceptance:** unsupervised outputs are fitted on training data only; SHAP plots generated
for the selected model; interpretations are stated cautiously (association, not causation).

## Phase 6: NLP experimental module ☐
Template-based synthetic clinical notes, clearly labelled; preprocessing, TF-IDF, linear
classifier; separate evaluation.
**Acceptance:** module and results are isolated from the structured pipeline; documentation
states the notes are synthetic and that the results say nothing about real clinical text.

## Phase 7: Backend API ☐
FastAPI endpoints: `/health`, `/predict` (validated hourly records), `/explain`, `/runs`.
**Acceptance:** pydantic validation; API tests via TestClient; disclaimer in every response;
loads only from `artifacts/models`.

## Phase 8: Frontend dashboard ☐
React + TS + Vite: patient timeline, risk score, alerts, SHAP panel, model comparison.
Requires Node.js LTS in WSL (approval needed).
**Acceptance:** runs against the local API with synthetic data; type-checks; disclaimer
visible on every view.

## Phase 9: Report and reproducibility audit ☐
Final report, figures from run IDs, a fresh-clone reproduction of the main results,
limitations section.
**Acceptance:** `uv sync` + documented commands reproduce the headline table within
tolerance; every number traces to a run.
