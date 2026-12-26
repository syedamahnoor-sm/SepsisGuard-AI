"""Synthetic patient data for educational early-sepsis prediction experiments.

EDUCATIONAL USE ONLY. All data is fictional and the generative model, value ranges and
risk labels are illustrative; nothing here is clinically validated or suitable for
patient care.
"""

from sepsis_synth.algorithms import ALGORITHMS, make_estimator
from sepsis_synth.anomaly import ANOMALY_METHODS, AnomalyConfig, fit_detector
from sepsis_synth.clustering import (
    CLUSTERING_ALGORITHMS,
    PredictionNotSupportedError,
    cluster_metrics,
    fit_clustering,
    predict_clusters,
)
from sepsis_synth.concepts import extract_concepts
from sepsis_synth.config import (
    DEFAULT_VALID_RANGES,
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    SIGNAL_STRENGTHS,
    GeneratorConfig,
)
from sepsis_synth.dimensionality import fit_pca
from sepsis_synth.early_warning import AlertPolicy, evaluate_early_warning, generate_alerts
from sepsis_synth.evaluation import (
    calibration_summary,
    classification_metrics,
    select_threshold,
)
from sepsis_synth.explain_ablation import run_ablation
from sepsis_synth.explain_experiment import ExplainConfig, run_explain
from sepsis_synth.explain_global import feature_groups
from sepsis_synth.explain_local import PredictionExplainer, validate_response
from sepsis_synth.explain_shap import ShapExplanation, UnsupportedModelError
from sepsis_synth.explain_text import explain_note
from sepsis_synth.export import read_csv, write_csv, write_json
from sepsis_synth.features import FeatureConfig, build_features, get_feature_columns
from sepsis_synth.generator import (
    SyntheticDataset,
    compute_map,
    generate_dataset,
    generate_patient_data,
)
from sepsis_synth.models import MODEL_NAMES, BaselineResults, make_model, run_baselines
from sepsis_synth.multimodal import MultimodalConfig, run_multimodal
from sepsis_synth.nlp_models import (
    NLP_ALGORITHMS,
    load_text_model,
    make_text_pipeline,
    save_text_model,
)
from sepsis_synth.persistence import ModelArtifact, load_artifact, save_artifact
from sepsis_synth.preprocessing import (
    DataSplits,
    MissingValueImputer,
    NotFittedError,
    PreprocessingPipeline,
    StandardScaler,
    StratificationWarning,
    check_no_patient_overlap,
    missing_rate_by_patient,
    missing_value_summary,
    patient_outcomes,
    preprocess_splits,
    split_by_patient,
    split_features_labels,
    split_summary,
)
from sepsis_synth.text_generator import (
    PatientNoteConfig,
    TextGeneratorConfig,
    generate_patient_notes,
    generate_text_dataset,
)
from sepsis_synth.text_preprocessing import TextPreprocessConfig, TextPreprocessor
from sepsis_synth.unsupervised_data import (
    UnsupervisedDataConfig,
    observation_matrix,
    patient_matrix,
)
from sepsis_synth.validation import (
    DataValidationError,
    ValidationIssue,
    ValidationReport,
    assert_valid,
    validate_dataframe,
)

__version__ = "0.8.0"

__all__ = [
    "ALGORITHMS",
    "ANOMALY_METHODS",
    "CLUSTERING_ALGORITHMS",
    "DEFAULT_VALID_RANGES",
    "FEATURE_COLUMNS",
    "MODEL_NAMES",
    "NLP_ALGORITHMS",
    "REQUIRED_COLUMNS",
    "SIGNAL_STRENGTHS",
    "AlertPolicy",
    "AnomalyConfig",
    "BaselineResults",
    "DataSplits",
    "DataValidationError",
    "ExplainConfig",
    "FeatureConfig",
    "GeneratorConfig",
    "MissingValueImputer",
    "ModelArtifact",
    "MultimodalConfig",
    "NotFittedError",
    "PatientNoteConfig",
    "PredictionExplainer",
    "PredictionNotSupportedError",
    "PreprocessingPipeline",
    "ShapExplanation",
    "StandardScaler",
    "StratificationWarning",
    "SyntheticDataset",
    "TextGeneratorConfig",
    "TextPreprocessConfig",
    "TextPreprocessor",
    "UnsupervisedDataConfig",
    "UnsupportedModelError",
    "ValidationIssue",
    "ValidationReport",
    "__version__",
    "assert_valid",
    "build_features",
    "calibration_summary",
    "check_no_patient_overlap",
    "classification_metrics",
    "cluster_metrics",
    "compute_map",
    "evaluate_early_warning",
    "explain_note",
    "extract_concepts",
    "feature_groups",
    "fit_clustering",
    "fit_detector",
    "fit_pca",
    "generate_alerts",
    "generate_dataset",
    "generate_patient_data",
    "generate_patient_notes",
    "generate_text_dataset",
    "get_feature_columns",
    "load_artifact",
    "load_text_model",
    "make_estimator",
    "make_model",
    "make_text_pipeline",
    "missing_rate_by_patient",
    "missing_value_summary",
    "observation_matrix",
    "patient_matrix",
    "patient_outcomes",
    "predict_clusters",
    "preprocess_splits",
    "read_csv",
    "run_ablation",
    "run_baselines",
    "run_explain",
    "run_multimodal",
    "save_artifact",
    "save_text_model",
    "select_threshold",
    "split_by_patient",
    "split_features_labels",
    "split_summary",
    "validate_dataframe",
    "validate_response",
    "write_csv",
    "write_json",
]
