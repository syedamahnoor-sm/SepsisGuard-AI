"""Run the private PhysioNet comparison. Reports contain aggregate results only."""

import argparse
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from sepsis_synth.evaluation import calibration_summary, classification_metrics, select_threshold
from sepsisguard.data.physionet import CAUSAL_FEATURE_COLUMNS, causal_features, iter_patients
from sepsisguard.evaluation.splits import patient_level_split
from sepsisguard.features.physionet import make_physionet_preprocessor

SEED = 42
TRAIN_ROWS = 40_000
VALIDATION_ROWS = 20_000


def model_configurations():
    return {
        "Logistic Regression": (
            True,
            [LogisticRegression(C=c, max_iter=500, random_state=SEED) for c in (0.1, 1)],
        ),
        "Decision Tree": (
            False,
            [
                DecisionTreeClassifier(max_depth=d, min_samples_leaf=40, random_state=SEED)
                for d in (5, 10)
            ],
        ),
        "Random Forest": (
            False,
            [
                RandomForestClassifier(
                    n_estimators=100, max_depth=d, min_samples_leaf=8, n_jobs=4, random_state=SEED
                )
                for d in (8, 16)
            ],
        ),
        "K-Nearest Neighbours": (
            True,
            [KNeighborsClassifier(n_neighbors=k, n_jobs=4) for k in (25, 75)],
        ),
        "Support Vector Machine": (True, [LinearSVC(C=c, random_state=SEED) for c in (0.01, 0.1)]),
        "Histogram Gradient Boosting": (
            False,
            [
                HistGradientBoostingClassifier(
                    max_leaf_nodes=n, max_iter=100, early_stopping=False, random_state=SEED
                )
                for n in (15, 31)
            ],
        ),
    }


def sampled_cohorts(dataset, assignment, sizes):
    rng = np.random.default_rng(SEED)
    sampled = {
        name: rng.choice(sizes[name], min(sizes[name], cap), replace=False, shuffle=False)
        for name, cap in (("train", TRAIN_ROWS), ("validation", VALIDATION_ROWS))
    }
    sampled = {name: set(indices) for name, indices in sampled.items()}
    offsets = Counter()
    features = {name: [] for name in sampled}
    labels = {name: [] for name in sampled}
    groups = {name: [] for name in sampled}
    for patient in iter_patients(dataset):
        name = assignment[patient.patient_id]
        if name not in sampled:
            continue
        start = offsets[name]
        offsets[name] += len(patient.labels)
        indices = {i for i in range(len(patient.labels)) if start + i in sampled[name]}
        if indices:
            for index, row in enumerate(causal_features(patient)):
                if index in indices:
                    features[name].append(row)
                    labels[name].append(patient.labels[index])
                    groups[name].append(patient.patient_id)
    return {
        name: (np.asarray(features[name], dtype=np.float32), np.asarray(labels[name]), groups[name])
        for name in sampled
    }


def compare(training, validation):
    configs = model_configurations()
    results = {}
    try:
        from xgboost import XGBClassifier
    except (ImportError, OSError) as exc:
        results["XGBoost"] = {"status": "blocked", "reason": str(exc)}
    else:
        configs["XGBoost"] = (
            False,
            [
                XGBClassifier(
                    max_depth=d, n_estimators=120, tree_method="hist", n_jobs=4, random_state=SEED
                )
                for d in (3, 6)
            ],
        )

    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(*training))
    trained = {}
    best_probabilities = {}
    for name, (scale, candidates) in configs.items():
        started = perf_counter()
        trials = []
        best_score = -1.0
        for index, estimator in enumerate(candidates):
            pipeline = make_pipeline(make_physionet_preprocessor(scale=scale), estimator)
            if isinstance(estimator, LinearSVC):
                pipeline = CalibratedClassifierCV(pipeline, cv=folds)
            pipeline.fit(*training[:2])
            probabilities = pipeline.predict_proba(validation[0])[:, 1]
            threshold = select_threshold(validation[1], probabilities)
            metrics = classification_metrics(validation[1], probabilities, threshold)
            trials.append({"candidate": index, "threshold": threshold, "metrics": metrics})
            if metrics["auprc"] > best_score:
                best_score = metrics["auprc"]
                trained[name] = pipeline
                best = trials[-1]
                best_probabilities[name] = probabilities
        results[name] = {
            "status": "evaluated",
            "best": best,
            "trials": trials,
            "elapsed_seconds": round(perf_counter() - started, 2),
        }
        print(f"{name}: validation AP {best_score:.4f}", flush=True)
    return results, trained, best_probabilities


def plot_curves(labels, predictions, output, title):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for name, probabilities in predictions.items():
        fpr, tpr, _ = roc_curve(labels, probabilities)
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        observed, predicted = calibration_curve(
            labels, probabilities, n_bins=8, strategy="quantile"
        )
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision)
        axes[2].plot(predicted, observed, marker=".")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    axes[2].set(xlabel="Mean predicted probability", ylabel="Observed rate", title="Calibration")
    axes[2].axline((0, 0), slope=1, linestyle="--", color="grey")
    axes[0].legend(fontsize=7)
    figure.suptitle(title)
    figure.savefig(output, dpi=140)
    plt.close(figure)


def explain_shap(model, training, validation, private_output):
    try:
        import shap
    except (ImportError, OSError) as exc:
        return {"status": "blocked", "reason": str(exc)}
    rng = np.random.default_rng(SEED)
    background = training[0][rng.choice(len(training[0]), 24, replace=False)]
    sample = validation[0][rng.choice(len(validation[0]), 8, replace=False)]

    def probability(rows):
        return model.predict_proba(rows)[:, 1]

    explainer = shap.PermutationExplainer(
        probability, background, feature_names=list(CAUSAL_FEATURE_COLUMNS), seed=SEED
    )
    result = explainer(sample, max_evals=2 * len(CAUSAL_FEATURE_COLUMNS) + 1)
    scores = probability(sample)
    residuals = result.base_values + result.values.sum(axis=1) - scores
    np.testing.assert_allclose(residuals, 0, atol=1e-6)

    def explanation_row(row):
        contributions = {
            name: float(value)
            for name, value in zip(CAUSAL_FEATURE_COLUMNS, result.values[row], strict=True)
        }
        strongest = sorted(contributions.items(), key=lambda entry: -abs(entry[1]))[:10]
        return {
            "probability": float(scores[row]),
            "baseline_probability": float(result.base_values[row]),
            "signed_contributions": dict(strongest),
            "other_contribution": float(
                sum(contributions.values()) - sum(dict(strongest).values())
            ),
        }

    private_output.write_text(
        json.dumps([explanation_row(i) for i in range(len(sample))], indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "status": "evaluated",
        "sampled_hours": len(sample),
        "output_space": "model probability",
        "max_absolute_additivity_error": float(np.abs(residuals).max()),
        "mean_absolute_contributions": {
            name: float(value)
            for name, value in zip(
                CAUSAL_FEATURE_COLUMNS, np.abs(result.values).mean(axis=0), strict=True
            )
        },
    }


def explain_validation(model, validation):
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(validation[1]), 3000, replace=False)
    result = permutation_importance(
        model,
        validation[0][indices],
        validation[1][indices],
        scoring="average_precision",
        n_repeats=3,
        random_state=SEED,
    )
    ordered = np.argsort(result.importances_mean)[::-1][:10]
    return [
        {
            "feature": CAUSAL_FEATURE_COLUMNS[i],
            "mean_ap_decrease": float(result.importances_mean[i]),
            "standard_deviation": float(result.importances_std[i]),
        }
        for i in ordered
    ]


def held_out(dataset, assignment, pipeline, threshold, *, curve_path=None, confusion_path=None):
    labels, probabilities = [], []
    lead_hours = []
    positive_patients = negative_patients = false_alarm_patients = 0
    observed_transitions = 0
    positive_patients_with_alarm = 0
    batch = []

    def score_batch():
        nonlocal positive_patients, negative_patients, false_alarm_patients, observed_transitions
        nonlocal positive_patients_with_alarm
        rows = [row for patient in batch for row in causal_features(patient)]
        scores = pipeline.predict_proba(np.asarray(rows, dtype=np.float32))[:, 1]
        cursor = 0
        for patient in batch:
            count = len(patient.labels)
            risk = scores[cursor : cursor + count]
            cursor += count
            labels.extend(patient.labels)
            probabilities.extend(risk)
            alarms = np.flatnonzero(risk >= threshold)
            if patient.septic:
                positive_patients += 1
                positive_patients_with_alarm += bool(len(alarms))
                transition = patient.labels.index(1)
                if transition:
                    observed_transitions += 1
                    if len(alarms):
                        onset_proxy = patient.features[transition][-1] + 6
                        lead_hours.append(onset_proxy - patient.features[int(alarms[0])][-1])
            else:
                negative_patients += 1
                false_alarm_patients += bool(len(alarms))
        batch.clear()

    for patient in iter_patients(dataset):
        if assignment[patient.patient_id] == "test":
            batch.append(patient)
            if len(batch) == 64:
                score_batch()
    if batch:
        score_batch()

    metrics = classification_metrics(labels, probabilities, threshold)
    metrics["calibration"] = calibration_summary(labels, probabilities)
    if curve_path:
        plot_curves(
            labels, {"Selected model": probabilities}, curve_path, "PhysioNet held-out test"
        )
    if confusion_path:
        from sklearn.metrics import ConfusionMatrixDisplay

        cm = metrics["confusion_matrix"]
        matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        display = ConfusionMatrixDisplay(matrix, display_labels=["Negative", "Positive"]).plot()
        display.ax_.set_title("PhysioNet held-out test at the validation threshold")
        display.figure_.savefig(confusion_path, dpi=140, bbox_inches="tight")
        plt.close(display.figure_)
    return metrics, {
        "positive_patients": positive_patients,
        "positive_patients_with_any_alarm": positive_patients_with_alarm,
        "first_alarm_in_6_to_12_hour_window_before_onset_proxy": sum(
            6 <= h <= 12 for h in lead_hours
        ),
        "left_censored_label_transitions": positive_patients - observed_transitions,
        "observed_label_transitions": observed_transitions,
        "first_alarm_at_least_six_hours_before_onset_proxy": sum(h >= 6 for h in lead_hours),
        "median_first_alarm_lead_hours_when_alarm_exists": (
            float(np.median(lead_hours)) if lead_hours else None
        ),
        "negative_patients": negative_patients,
        "negative_patients_with_any_alarm": false_alarm_patients,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    patients = {
        patient.patient_id: (int(patient.septic), len(patient.labels))
        for patient in iter_patients(args.dataset)
    }
    split = patient_level_split({pid: info[0] for pid, info in patients.items()})
    assignment = split.assignment()
    sizes = Counter()
    for pid, (_, count) in patients.items():
        sizes[assignment[pid]] += count
    cohorts = sampled_cohorts(args.dataset, assignment, sizes)
    with threadpool_limits(limits=4):
        results, trained, predictions = compare(cohorts["train"], cohorts["validation"])
        plot_curves(
            cohorts["validation"][1],
            predictions,
            Path("reports/physionet_validation.png"),
            "PhysioNet validation sample",
        )
        artifact_dir = Path("artifacts/physionet")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "source": "PhysioNet/CinC 2019 training cohorts A and B",
            "seed": SEED,
            "versions": {
                name: version(name)
                for name in ("numpy", "pandas", "scikit-learn", "xgboost-cpu", "shap")
            },
            "model_selection_metric": "validation average precision",
            "threshold_selection_metric": "validation F1",
            "sampled_hours": {name: len(values[1]) for name, values in cohorts.items()},
            "sampled_positive_hours": {
                name: int(values[1].sum()) for name, values in cohorts.items()
            },
            "validation": results,
        }
        validation_leader = max(trained, key=lambda name: results[name]["best"]["metrics"]["auprc"])
        report["validation_leader_explanation"] = {
            "model": validation_leader,
            "method": "validation permutation importance",
            "sampled_hours": 3000,
            "importance": explain_validation(trained[validation_leader], cohorts["validation"]),
            "shap": explain_shap(
                trained[validation_leader],
                cohorts["train"],
                cohorts["validation"],
                artifact_dir / "individual_explanations.json",
            ),
        }
        if all(entry["status"] == "evaluated" for entry in results.values()):
            best = validation_leader
            threshold = results[best]["best"]["threshold"]
            report["selected_model"] = best
            report["test"], report["early_warning"] = held_out(
                args.dataset,
                assignment,
                trained[best],
                threshold,
                curve_path=Path("reports/physionet_test_curves.png"),
                confusion_path=Path("reports/physionet_test_confusion.png"),
            )
            joblib.dump(
                {
                    "pipeline": trained[best],
                    "feature_columns": CAUSAL_FEATURE_COLUMNS,
                    "threshold": threshold,
                    "source": "physionet-2019",
                    "model_name": best,
                    "versions": report["versions"],
                },
                artifact_dir / "model.joblib",
            )
    report["elapsed_seconds"] = round(perf_counter() - started, 2)
    output = Path("reports/physionet_supervised.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
