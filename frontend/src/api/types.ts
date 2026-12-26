/**
 * Response types. Models that the backend declares in OpenAPI come from the generated
 * schema (src/api/schema.d.ts, `npm run gen:api`). Endpoints that the OpenAPI document
 * types as a free-form `object` are described here from the backend services and real
 * responses; optional fields are optional because the backend omits them in some states.
 */
import type { components } from "./schema";

type S = components["schemas"];

export type Health = S["Health"];
export type Readiness = S["Readiness"];
export type ModelRef = S["ModelRef"];
export type PredictionPoint = S["PredictionPoint"];
export type PatientPrediction = S["PatientPrediction"];
export type PredictionResponse = S["PredictionResponse"];
export type SimulationState = S["SimulationState"];
export type Alert = S["Alert"];
export type Job = S["Job"];
export type JobAccepted = S["JobAccepted"];
export type Cohort = S["Cohort"];
export type Envelope = S["Envelope"];
export type Observation = S["Observation"];
export type ValidationIssue = S["Issue"];

export type CohortGenerateRequest = S["CohortGenerateRequest"];
export type SimulationCreate = S["SimulationCreate"];
export type PredictRequest = S["PredictRequest"];
export type HistoryPredictRequest = S["HistoryPredictRequest"];
export type BatchPredictRequest = S["BatchPredictRequest"];
export type ExplainPredictionRequest = S["ExplainPredictionRequest"];
export type ExplainTrajectoryRequest = S["ExplainTrajectoryRequest"];
export type TextRequest = S["TextRequest"];
export type PreferencesBody = S["Preferences"];

export type Page<T> = { total: number; limit: number; offset: number; items: T[] };

export type RiskCategory = "low" | "moderate" | "high" | string;
export type RiskBand = { category: RiskCategory; upper: number | null };
export type Calibration = { method: string; a?: number; b?: number } | null;

export type ModelSummary = {
  model_id: string;
  status: "available" | "invalid" | "integrity_failed" | string;
  status_reason: string | null;
  algorithm: string | null;
  version: string;
  artifact_sha256: string | null;
  artifact_schema_version: string | null;
  created_at: string | null;
  threshold: number | null;
  calibration: Calibration;
  risk_bands: RiskBand[];
  n_features: number | null;
  provenance_status: "verified" | "unverifiable" | "failed" | string;
  loaded: boolean;
};

export type ModelList = Page<ModelSummary> & {
  default_model_id: string | null;
  selected_model_id: string | null;
};

export type ProvenanceReport = {
  status: string;
  checks: Record<string, boolean>;
  reasons: string[];
  deep: boolean;
  summary?: Record<string, unknown>;
};

export type ModelDetail = ModelSummary & {
  feature_schema?: { feature_columns: string[]; feature_config?: Record<string, unknown> };
  training?: {
    experiment?: string | null;
    trained_on?: string | null;
    threshold_rule?: string | null;
    hyperparameters?: Record<string, unknown>;
  };
  training_seed?: number | null;
  evaluation_summary?: { validation_metrics?: Record<string, number | null>; note?: string };
  library_versions?: Record<string, string>;
  provenance: ProvenanceReport;
  security_note?: string;
};

export type Preferences = {
  selected_model_id?: string | null;
  default_cohort_id?: string | null;
  page_size?: number | null;
};

export type Limits = { limits: Record<string, number>; valid_ranges: Record<string, [number, number]> };

export type PatientSummary = {
  patient_id: string;
  age: number;
  n_observations: number;
  first_timestamp: string;
  last_timestamp: string;
};

export type PatientDetail = PatientSummary & {
  cohort_id: string;
  missing_fraction: Record<string, number>;
  retrospective: {
    deteriorates: boolean;
    onset_hour: number | null;
    confounder_type: string | null;
    n_positive_label_rows: number;
    n_injected_artifacts: number;
    note: string;
  };
};

export type ObservationRow = Observation & { patient_id?: string };

export type PatientObservations = Page<ObservationRow> & {
  cohort_id: string;
  patient_id: string;
  retrospective?: { labels?: { timestamp: string; risk_label: number }[]; note?: string };
};

export type AnomalyRow = {
  timestamp: string;
  status: "within_fences" | "statistical_anomaly" | "invalid_observation" | string;
  score: number | null;
  invalid_signals: string[];
  flagged_signals: string[];
  retrospective_injected_artifact_signals?: string[];
};

export type AnomalyResult = {
  cohort_id?: string;
  patient_id: string;
  method: { name: string; k: number; score: string; fit_on: Record<string, unknown> };
  counts: Record<string, number>;
  rows: AnomalyRow[];
  note: string;
  retrospective_note?: string;
  total?: number;
};

export type AnomalyDetector = {
  available: boolean;
  method?: string;
  iqr_k?: number;
  fit_on?: Record<string, unknown>;
  note?: string;
  reason?: string;
};

export type SessionSummary = {
  session_id: string;
  cohort_id: string;
  model_id: string;
  status: string;
  created_at: string;
  updated_at: string;
  n_patients: number;
};

export type RiskSeries = {
  session_id: string;
  patient_id: string;
  current_time: string | null;
  threshold: number;
  points: PredictionPoint[];
  /** Simulated times of this patient's alerts (all at or before current_time). */
  alert_times?: string[];
};

export type SessionObservations = Page<ObservationRow> & { current_time: string | null };

export type AlertCounts = { total: number; unacknowledged: number; by_risk_category: Record<string, number> };

export type BatchResponse = { model: ModelRef; results: PatientPrediction[]; disclaimer: string };

/* ---- explanations (schema 6.0 + api block) ---- */

export type Contribution = {
  feature: string;
  group: string;
  value: number | null;
  is_missing: boolean;
  contribution: number;
  direction: "increases" | "decreases" | string;
  description: string;
};

export type ApiExplainBlock = {
  model_id: string;
  model_version: string;
  provenance_status: string;
  background: { used: boolean; source: string; rows?: number; patients?: number; sha256?: string | null; reason?: string };
  units_note: string;
  warnings: string[];
};

export type CalibratedOutput = {
  exact: boolean;
  space?: string;
  reason?: string;
  scale?: number;
  base_value?: number;
  note?: string;
  max_error?: number;
  n_clipped?: number;
};

export type PredictionExplanation = {
  schema_version: string;
  type: "prediction_explanation";
  patient_id: string;
  timestamp: string;
  prediction: {
    calibrated_probability: number;
    uncalibrated_probability: number;
    model_score: number;
    model_score_space: string;
    threshold: number;
    alert: boolean;
    risk_category: RiskCategory;
  };
  explanation: {
    method: string;
    algorithm: string;
    explained_output: string;
    base_value: number;
    contributions_sum: number;
    model_output: number;
    additivity_error: number;
    calibrated_output: CalibratedOutput;
  };
  top_contributions: Contribution[];
  positive_contributions: Contribution[];
  negative_contributions: Contribution[];
  group_contributions: Record<string, number>;
  group_labels: Record<string, string>;
  missing_indicators: Record<string, boolean>;
  missing_features: string[];
  summary: string;
  model: Record<string, unknown> & { explanation_method?: string; background_size?: number | null };
  versions: Record<string, string>;
  disclaimer: string;
  api?: ApiExplainBlock;
};

export type TrajectoryPoint = {
  timestamp: string;
  hours_since_admission: number;
  probability: number;
  uncalibrated_probability: number;
  model_score: number;
  above_threshold: boolean;
  alert_event: boolean;
  risk_category: RiskCategory;
  top_features: { feature: string; contribution: number; group: string }[];
  largest_contribution_change: { feature: string; change: number } | null;
  missing_signals: string[];
};

export type Trajectory = {
  schema_version: string;
  type: "risk_trajectory";
  patient_id: string;
  threshold: number;
  alert_policy: { threshold: number; cooldown_hours: number };
  explained_output: string;
  base_value: number;
  points: TrajectoryPoint[];
  alert_events: { timestamp: string; probability: number }[];
  contribution_matrix: { features: string[]; timestamps: string[]; values: number[][]; feature_selection: string };
  group_matrix: { groups: string[]; values: number[][] };
  disclaimer?: string;
  api?: ApiExplainBlock;
};

export type GlobalExplanation = {
  schema_version: string;
  type: "global_explanation";
  model: { name: string; explainer: string; output_space: string; calibration: Calibration };
  n_rows_explained: number;
  background_size: number;
  additivity_max_error: number;
  calibrated_output: CalibratedOutput;
  mean_abs_shap: Record<string, number>;
  group_mean_abs: Record<string, number>;
  builtin?: { available: boolean; kind?: string; table?: Record<string, number | string>[]; caveat?: string; reason?: string };
  data: { rows_from: string; n_rows: number; n_patients: number; sampling: string; config: Record<string, unknown> };
  api?: ApiExplainBlock;
  cache_key?: string;
  disclaimer?: string;
};

/** Endpoints that may run as a background job answer 202 with this body. */
export type Accepted = { job_id: string; status_url: string; status?: string; reason?: string };
export type MaybeJob<T> = { kind: "result"; data: T } | { kind: "job"; job: Accepted };

/* ---- NLP ---- */

export type TextModel = {
  model_id: string;
  status: string;
  status_reason: string | null;
  configuration: string;
  classes: string[];
  artifact_sha256: string;
  created_at: string;
  test_macro_f1: number | null;
  trained_on: string;
  schema_version: string;
  disclaimer: string;
};

export type Classification = {
  model_id: string;
  predicted_category: string;
  scores: Record<string, number> | null;
  score_kind: string | null;
  classes: string[];
  n_terms_in_vocabulary: number;
  warnings: string[];
  note: string;
};

export type ConceptMention = {
  concept: string;
  status: "affirmed" | "negated" | "historical" | string;
  text: string;
  start: number;
  end: number;
};

export type ConceptResult = {
  mentions: ConceptMention[];
  n_mentions: number;
  method: string;
  warnings: string[];
  note: string;
};

export type TextExplanation = {
  type: "text_explanation";
  text: string;
  predicted_category: string;
  runner_up_category: string | null;
  score_name: string;
  class_scores: Record<string, number>;
  intercepts: Record<string, number>;
  margin: number | null;
  additivity_error: number;
  influential_terms: {
    term: string;
    value: number;
    contribution_to_predicted: number;
    contribution_to_margin: number | null;
    direction: "supports" | "opposes" | string;
  }[];
  n_terms_in_vocabulary: number;
  out_of_vocabulary_terms: string[];
  preprocessing: { normalized: string; final: string[]; bigrams: string[] };
  extracted_concepts: ConceptMention[];
  note: string;
  api?: { model_id: string; warnings: string[] };
};

/* ---- analytics ---- */

export type ReportInfo = {
  report_id: string;
  report_type: string;
  schema_version: string;
  kind: "supervised" | "unsupervised" | "nlp" | "multimodal" | "explainability" | string;
  created_at: string | null;
  sections: string[];
};

export type ReportList = { items: ReportInfo[]; total: number; supported_schema_versions: string[] };

export type Section<T> = {
  report_id?: string;
  report_type?: string;
  schema_version?: string;
  created_at?: string | null;
  section: string;
  available: boolean;
  reason: string | null;
  data: T | null;
  notes: string[];
  disclaimer?: string;
};

export type Dashboard = {
  health: Readiness;
  patients: {
    n_cohorts: number;
    default_cohort: { cohort_id: string; name: string; n_patients: number; n_observations: number } | null;
    n_patients_in_session: number | null;
    reason?: string;
  };
  risk_distribution: { source: string; counts: Record<string, number>; n_patients: number } | null;
  risk_distribution_reason: string | null;
  alerts: AlertCounts | null;
  alerts_all_sessions: AlertCounts;
  models: ModelSummary[];
  selected_model_id: string | null;
  session: {
    session_id: string;
    status: string;
    current_time: string | null;
    progress: number;
    alert_policy: { threshold: number; cooldown_hours: number };
  } | null;
  n_sessions: number;
  recent_observations: ObservationRow[] | null;
  recent_observations_reason?: string | null;
  performance: {
    model_id: string;
    algorithm: string | null;
    validation_metrics: Record<string, number | null> | null;
    source: string;
  }[];
  experiments: Record<string, string[]>;
  disclaimer: string;
};
