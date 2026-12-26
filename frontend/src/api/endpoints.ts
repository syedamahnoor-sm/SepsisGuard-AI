/** Typed wrappers for every backend endpoint the UI uses (paths relative to /api/v1). */
import { api, type ApiClient } from "./client";
import type {
  Accepted,
  Alert,
  AnomalyDetector,
  AnomalyResult,
  Observation,
  BatchPredictRequest,
  BatchResponse,
  Classification,
  Cohort,
  CohortGenerateRequest,
  ConceptResult,
  Dashboard,
  Envelope,
  ExplainPredictionRequest,
  ExplainTrajectoryRequest,
  GlobalExplanation,
  Health,
  HistoryPredictRequest,
  Job,
  Limits,
  MaybeJob,
  ModelDetail,
  ModelList,
  Page,
  PatientDetail,
  PatientObservations,
  PatientSummary,
  PredictionExplanation,
  PredictionResponse,
  PredictRequest,
  Preferences,
  Readiness,
  ReportList,
  RiskSeries,
  Section,
  SessionObservations,
  SessionSummary,
  SimulationCreate,
  SimulationState,
  TextExplanation,
  TextModel,
  TextRequest,
  Trajectory,
} from "./types";

type Sig = { signal?: AbortSignal };
const enc = encodeURIComponent;

async function maybeJob<T>(p: Promise<{ status: number; data: unknown }>): Promise<MaybeJob<T>> {
  const r = await p;
  return r.status === 202 ? { kind: "job", job: r.data as Accepted } : { kind: "result", data: r.data as T };
}

export const endpoints = (c: ApiClient = api) => ({
  /* system */
  health: (o?: Sig) => c.get<Health>("/health", { ...o, timeoutMs: 5_000 }),
  /** Readiness answers 503 with a body when not ready; return it instead of throwing. */
  ready: async (o?: Sig): Promise<Readiness> => {
    // 503 carries the readiness body (which component is missing): return it, don't throw.
    const r = await c.raw<Readiness>("GET", "/ready", { ...o, timeoutMs: 5_000, okStatuses: [503] });
    return r.data;
  },
  limits: (o?: Sig) => c.get<Limits>("/limits", o),
  preferences: (o?: Sig) => c.get<Preferences>("/preferences", o),
  setPreferences: (body: Preferences) => c.put<Preferences>("/preferences", body),
  refresh: () => c.post<Readiness>("/admin/refresh", {}),
  disclaimer: (o?: Sig) => c.get<{ disclaimer: string }>("/disclaimer", o),

  /* models */
  models: (o?: Sig) => c.get<ModelList>("/models", o),
  model: (id: string, deep = false, o?: Sig) =>
    c.get<ModelDetail>(`/models/${enc(id)}`, { ...o, query: { deep_provenance: deep || undefined }, timeoutMs: 120_000 }),

  /* prediction */
  predict: (body: PredictRequest, o?: Sig) => c.post<PredictionResponse>("/predict", body, o),
  predictHistory: (body: HistoryPredictRequest, o?: Sig) =>
    c.post<PredictionResponse>("/predict/history", body, o),
  predictBatch: (body: BatchPredictRequest, o?: Sig) => c.post<BatchResponse>("/predict/batch", body, o),

  /* cohorts & patients */
  cohorts: (q: { limit?: number; offset?: number } = {}, o?: Sig) =>
    c.get<Page<Cohort>>("/cohorts", { ...o, query: q }),
  generateCohort: (body: CohortGenerateRequest) => c.post<Cohort>("/cohorts/generate", body, { timeoutMs: 120_000 }),
  patients: (
    q: { cohort_id?: string; limit?: number; offset?: number; q?: string; min_age?: number; max_age?: number },
    o?: Sig,
  ) => c.get<Page<PatientSummary> & { cohort_id: string }>("/patients", { ...o, query: q }),
  patient: (pid: string, cohortId?: string, o?: Sig) =>
    c.get<PatientDetail>(`/patients/${enc(pid)}`, { ...o, query: { cohort_id: cohortId } }),
  patientObservations: (
    pid: string,
    q: { cohort_id?: string; limit?: number; offset?: number; include_labels?: boolean },
    o?: Sig,
  ) => c.get<PatientObservations>(`/patients/${enc(pid)}/observations`, { ...o, query: q }),
  patientAnomalies: (pid: string, q: { cohort_id?: string }, o?: Sig) =>
    c.get<AnomalyResult>(`/patients/${enc(pid)}/anomalies`, { ...o, query: q }),

  /* simulation */
  simulations: (q: { limit?: number; offset?: number } = {}, o?: Sig) =>
    c.get<Page<SessionSummary>>("/simulations", { ...o, query: q }),
  createSimulation: (body: SimulationCreate) => c.post<SimulationState>("/simulations", body),
  simulation: (sid: string, o?: Sig) => c.get<SimulationState>(`/simulations/${enc(sid)}`, o),
  deleteSimulation: (sid: string) => c.delete<unknown>(`/simulations/${enc(sid)}`),
  simulationAction: (sid: string, action: "start" | "pause" | "resume" | "reset") =>
    c.post<SimulationState>(`/simulations/${enc(sid)}/${action}`),
  /** Apply elapsed wall-clock steps of a running session (reads never advance the clock). */
  syncSimulation: (sid: string, o?: Sig) => c.post<SimulationState>(`/simulations/${enc(sid)}/sync`, undefined, o),
  step: (sid: string, steps: number) => c.post<SimulationState>(`/simulations/${enc(sid)}/step`, { steps }),
  speed: (sid: string, speed: number) => c.put<SimulationState>(`/simulations/${enc(sid)}/speed`, { speed }),
  sessionObservations: (sid: string, pid: string, q: { limit?: number; offset?: number } = {}, o?: Sig) =>
    c.get<SessionObservations>(`/simulations/${enc(sid)}/patients/${enc(pid)}/observations`, { ...o, query: q }),
  sessionRisk: (sid: string, pid: string, o?: Sig) =>
    c.get<RiskSeries>(`/simulations/${enc(sid)}/patients/${enc(pid)}/risk`, o),
  sessionExplain: (sid: string, pid: string) =>
    c.post<PredictionExplanation>(`/simulations/${enc(sid)}/patients/${enc(pid)}/explain`, undefined, {
      timeoutMs: 120_000,
    }),

  /* alerts */
  alerts: (
    q: {
      session_id?: string;
      patient_id?: string;
      risk_category?: string;
      acknowledged?: boolean;
      limit?: number;
      offset?: number;
    },
    o?: Sig,
  ) => c.get<Page<Alert>>("/alerts", { ...o, query: q }),
  acknowledge: (id: number, note?: string) =>
    c.post<Alert>(`/alerts/${id}/acknowledge`, note ? { note } : {}),

  /* explanations */
  explainPrediction: (body: ExplainPredictionRequest) =>
    c.post<PredictionExplanation>("/explain/prediction", body, { timeoutMs: 120_000 }),
  explainTrajectory: (body: ExplainTrajectoryRequest) =>
    maybeJob<Trajectory>(c.raw("POST", "/explain/trajectory", { body, timeoutMs: 120_000 })),
  explainGlobal: (modelId: string, o?: Sig) =>
    maybeJob<GlobalExplanation>(c.raw("GET", `/explain/global/${enc(modelId)}`, { ...o, timeoutMs: 120_000 })),
  explainText: (body: TextRequest) => c.post<TextExplanation>("/explain/text", body),

  /* jobs */
  jobs: (o?: Sig) => c.get<{ items: Job[]; total: number; note: string }>("/jobs", o),
  job: (id: string, o?: Sig) => c.get<Job>(`/jobs/${enc(id)}`, o),
  cancelJob: (id: string) => c.delete<Job>(`/jobs/${enc(id)}`),

  /* NLP */
  textModels: (o?: Sig) => c.get<Page<TextModel>>("/nlp/models", o),
  classify: (body: TextRequest) => c.post<Classification>("/nlp/classify", body),
  concepts: (body: TextRequest) => c.post<ConceptResult>("/nlp/concepts", body),
  nlpExplain: (body: TextRequest) => c.post<TextExplanation>("/nlp/explain", body),

  /* unsupervised / anomaly */
  unsupervised: <T>(section: string, o?: Sig) => c.get<Section<T>>(`/unsupervised/${enc(section)}`, o),
  anomalyDetector: (o?: Sig) => c.get<AnomalyDetector>("/anomaly/detector", o),
  /** Screens caller-supplied observations with the served IQR detector (nothing is stored). */
  anomalyScore: (body: { patient_id: string; observations: Observation[] }) => c.post<AnomalyResult>("/anomaly/score", body),

  /* analytics */
  reports: (o?: Sig) => c.get<ReportList>("/analytics/reports", o),
  reportSection: <T>(reportId: string, section: string, o?: Sig) =>
    c.get<Section<T>>(`/analytics/reports/${enc(reportId)}/${enc(section)}`, o),
  curves: <T>(modelId: string, o?: Sig) =>
    c.get<Section<T>>(`/analytics/models/${enc(modelId)}/curves`, { ...o, timeoutMs: 120_000 }),

  /* dashboard */
  dashboard: (q: { session_id?: string; model_id?: string } = {}, o?: Sig) =>
    c.get<Dashboard>("/dashboard/summary", { ...o, query: q }),
});

export type Endpoints = ReturnType<typeof endpoints>;
export const ep = endpoints();
export type { Envelope };
