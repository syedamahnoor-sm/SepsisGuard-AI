# Evaluation Protocol and Leakage Safeguards

This protocol is binding for every reported result. Deviations must be documented in the run
record and the report.

## 1. Patient-level leakage
- Split by **patient**, never by row. All hourly rows of a patient go to one partition
  (`sepsisguard.evaluation.patient_level_split`, enforced by `assert_disjoint_patients`).
- Stratify by the **patient-level** outcome (ever septic).
- Cross-validation on the training partition uses grouped folds (`StratifiedGroupKFold`
  with `groups=patient_id`).
- Every run records a hash of each partition's patient-ID set, so leakage across runs is
  auditable.
- If the data comes from multiple hospitals, a hospital-held-out test is reported as an
  additional generalisation check.

## 2. Temporal leakage
- A prediction at hour *t* may use only data recorded at hours ≤ *t*.
- Imputation: forward-fill **within a patient only**, then training-set statistics.
  No backward fill, no interpolation using future values, no whole-stay aggregates.
- Rolling or trend features use trailing windows only.
- Unit test (Phase 3): truncating a patient's future rows must not change their past features.
- The label definition (including any label shift used in the source dataset) is documented
  per run. For PhysioNet 2019 it is to be **verified against the official documentation**
  before use.

## 3. Training-only preprocessing
- Scalers, imputers, encoders, feature selectors, PCA and resamplers are fitted **inside
  sklearn Pipelines** on training folds only, then applied to validation and test.
- Oversampling (if used at all) happens only inside training folds, never before splitting.

## 4. Class imbalance
- Report row-level and patient-level prevalence for every partition.
- Primary handling: class weights / `scale_pos_weight`, computed from training data.
- Accuracy is **never** a headline metric. The PR-AUC baseline (= prevalence) is reported
  alongside PR-AUC.

## 5. Metrics (reported on the held-out test set, once)
| Metric | Level | Note |
|---|---|---|
| PR-AUC (average precision) | row | Primary metric; robust under imbalance |
| ROC-AUC | row | Reported, but can look optimistic under imbalance |
| Recall (sensitivity), precision, F1, specificity | row and patient | At the chosen threshold |
| Confusion matrix | row and patient | Raw counts + normalised |
| Prediction lead time | patient | Hours between the first alarm and onset, for detected septic patients; median + IQR |
| False alarms per patient-day | patient | Alarm burden |
| PhysioNet 2019 normalised utility | row/patient | Only on PhysioNet data, using the official scoring definition/code |

- 95% confidence intervals via patient-level bootstrap (resample patients, not rows).
- Calibration curve and Brier score for the selected model.

## 6. Threshold and model selection
- Decision thresholds are chosen on the **validation** partition (default: max F1; a
  fixed-recall operating point is also reported).
- Model selection uses cross-validated PR-AUC on training data plus validation results. The
  **test set is used once**, for the final comparison table, after all choices are frozen.
- The "best model" is whatever the evidence shows. There is no preferred model, and ties
  within CI overlap are reported as ties. Simpler models are preferred when performance is
  statistically indistinguishable.

## 7. Honest reporting
- No fabricated or hand-edited numbers: every figure and table cell traces to a run ID.
- Synthetic-data results are labelled as such and never presented as clinical performance.
- The NLP module's results are reported separately, on synthetic notes only.
- Limitations (single dataset, retrospective, label definition, no prospective validation)
  are stated explicitly.
