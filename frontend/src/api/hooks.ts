/**
 * Server state lives in TanStack Query only (no copies in component state).
 *
 * - Query keys include every input (cohort, patient, model, session), so a response for
 *   an old selection can never be shown for a new one, and superseded requests are
 *   cancelled through the AbortSignal TanStack passes in.
 * - Polling: health/readiness every 15 s; a simulation only while it is running; jobs only
 *   while pending/running. Polling pauses automatically when the tab is hidden
 *   (refetchIntervalInBackground is false).
 * - Mutations are never retried automatically (they are not idempotent), and invalidate
 *   exactly the queries whose data they change.
 */
import { useIsMutating, useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";

import { usePrefs } from "../lib/prefs";
import { ep } from "./endpoints";
import type {
  Accepted,
  CohortGenerateRequest,
  ExplainPredictionRequest,
  ExplainTrajectoryRequest,
  GlobalExplanation,
  Job,
  MaybeJob,
  Preferences,
  SimulationCreate,
  Dashboard,
  SimulationState,
  TextRequest,
  Trajectory,
} from "./types";

export const qk = {
  health: ["health"] as const,
  ready: ["ready"] as const,
  limits: ["limits"] as const,
  prefs: ["preferences"] as const,
  models: ["models"] as const,
  model: (id: string, deep: boolean) => ["model", id, deep] as const,
  cohorts: ["cohorts"] as const,
  patients: (p: object) => ["patients", p] as const,
  patient: (pid: string, cohort?: string) => ["patient", pid, cohort ?? null] as const,
  patientObs: (pid: string, p: object) => ["patientObs", pid, p] as const,
  patientAnom: (pid: string, cohort?: string) => ["patientAnom", pid, cohort ?? null] as const,
  sessions: ["simulations"] as const,
  session: (sid: string) => ["simulation", sid] as const,
  sessionObs: (sid: string, pid: string) => ["sessionObs", sid, pid] as const,
  sessionRisk: (sid: string, pid: string) => ["sessionRisk", sid, pid] as const,
  alerts: (p: object) => ["alerts", p] as const,
  jobs: ["jobs"] as const,
  job: (id: string) => ["job", id] as const,
  global: (id: string) => ["explainGlobal", id] as const,
  textModels: ["textModels"] as const,
  unsupervised: (s: string) => ["unsupervised", s] as const,
  anomalyDetector: ["anomalyDetector"] as const,
  reports: ["reports"] as const,
  section: (r: string, s: string) => ["reportSection", r, s] as const,
  curves: (m: string) => ["curves", m] as const,
  dashboard: (p: object) => ["dashboard", p] as const,
};

const STATUS_POLL_MS = 15_000;

/* ---------------- system ---------------- */

export const useHealth = () =>
  useQuery({
    queryKey: qk.health,
    queryFn: ({ signal }) => ep.health({ signal }),
    refetchInterval: STATUS_POLL_MS,
    retry: false,
  });

export const useReady = () =>
  useQuery({
    queryKey: qk.ready,
    queryFn: ({ signal }) => ep.ready({ signal }),
    refetchInterval: STATUS_POLL_MS,
    retry: false,
  });

export const useLimits = () =>
  useQuery({ queryKey: qk.limits, queryFn: ({ signal }) => ep.limits({ signal }), staleTime: Infinity });

export const usePreferences = () =>
  useQuery({ queryKey: qk.prefs, queryFn: ({ signal }) => ep.preferences({ signal }) });

export function useSetPreferences() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: Preferences) => ep.setPreferences(body),
    onSuccess: (data) => {
      qc.setQueryData(qk.prefs, data);
      void qc.invalidateQueries({ queryKey: qk.models });
      void qc.invalidateQueries({ queryKey: ["dashboard"] });
      void qc.invalidateQueries({ queryKey: ["patients"] });
    },
  });
}

export function useRefreshServer() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => ep.refresh(),
    onSuccess: () => void qc.invalidateQueries(),
  });
}

/* ---------------- models ---------------- */

export const useModels = () =>
  useQuery({ queryKey: qk.models, queryFn: ({ signal }) => ep.models({ signal }), staleTime: 30_000 });

export const useModel = (id: string | null, deep = false) =>
  useQuery({
    queryKey: qk.model(id ?? "", deep),
    queryFn: ({ signal }) => ep.model(id as string, deep, { signal }),
    enabled: !!id,
    staleTime: deep ? Infinity : 30_000,
  });

/** The model the UI should use: explicit choice, else the server preference, else default. */
export function useActiveModelId(explicit?: string | null): string | null {
  const { data } = useModels();
  if (explicit) return explicit;
  if (!data) return null;
  const available = new Set(data.items.filter((m) => m.status === "available").map((m) => m.model_id));
  if (data.selected_model_id && available.has(data.selected_model_id)) return data.selected_model_id;
  return data.default_model_id;
}

/* ---------------- cohorts & patients ---------------- */

export const useCohorts = () =>
  useQuery({ queryKey: qk.cohorts, queryFn: ({ signal }) => ep.cohorts({ limit: 50 }, { signal }) });

export function useGenerateCohort() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: CohortGenerateRequest) => ep.generateCohort(body),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: qk.cohorts });
      void qc.invalidateQueries({ queryKey: ["dashboard"] });
    },
  });
}

export type PatientQuery = {
  cohort_id?: string;
  limit: number;
  offset: number;
  q?: string;
  min_age?: number;
  max_age?: number;
};

/**
 * Like `keepPreviousData`, but only while the selection is unchanged: the previous data
 * is kept only if `same(previousKey)` holds (same cohort, same patient, ...). A new
 * selection shows a loading state, never the previous entity's data.
 */
function keepWhen(same: (prevKey: readonly unknown[]) => boolean) {
  return <T,>(prev: T | undefined, prevQuery?: { queryKey: readonly unknown[] }): T | undefined =>
    prevQuery && same(prevQuery.queryKey) ? prev : undefined;
}
const withoutOffset = (o: unknown) => JSON.stringify({ ...(o as object), offset: undefined });

export const usePatients = (p: PatientQuery, enabled = true) =>
  useQuery({
    queryKey: qk.patients(p),
    queryFn: ({ signal }) => ep.patients(p, { signal }),
    // Keep rows while paging within one cohort and filter set; never across cohorts.
    placeholderData: keepWhen((k) => k[0] === "patients" && withoutOffset(k[1]) === withoutOffset(p)),
    enabled,
  });

export const usePatient = (pid: string | null, cohortId?: string) =>
  useQuery({
    queryKey: qk.patient(pid ?? "", cohortId),
    queryFn: ({ signal }) => ep.patient(pid as string, cohortId, { signal }),
    enabled: !!pid,
  });

export const usePatientObservations = (
  pid: string | null,
  p: { cohort_id?: string; limit: number; offset: number; include_labels?: boolean },
) =>
  useQuery({
    queryKey: qk.patientObs(pid ?? "", p),
    queryFn: ({ signal }) => ep.patientObservations(pid as string, p, { signal }),
    enabled: !!pid,
    placeholderData: keepWhen((k) => k[0] === "patientObs" && k[1] === pid && withoutOffset(k[2]) === withoutOffset(p)),
  });

export const usePatientAnomalies = (pid: string | null, cohortId?: string) =>
  useQuery({
    queryKey: qk.patientAnom(pid ?? "", cohortId),
    queryFn: ({ signal }) => ep.patientAnomalies(pid as string, { cohort_id: cohortId }, { signal }),
    enabled: !!pid,
  });

/* ---------------- simulation ---------------- */

export const useSimulations = (enabled = true) =>
  useQuery({ queryKey: qk.sessions, queryFn: ({ signal }) => ep.simulations({ limit: 50 }, { signal }), enabled });

/** Polls only while the session is running. Reads never move the replay clock (Phase 8.8):
 *  while running, each poll asks the server to apply the elapsed wall-clock steps (sync),
 *  which returns the same state a read would, plus any alerts those steps produced. */
export function useSimulation(sid: string | null) {
  const { prefs } = usePrefs();
  const qc = useQueryClient();
  return useQuery({
    queryKey: qk.session(sid ?? ""),
    queryFn: async ({ signal }) => {
      const id = sid as string;
      if (qc.getQueryData<SimulationState>(qk.session(id))?.status === "running") return ep.syncSimulation(id, { signal });
      const s = await ep.simulation(id, { signal });
      return s.status === "running" && s.clock?.sync_required ? ep.syncSimulation(id, { signal }) : s;
    },
    enabled: !!sid,
    refetchInterval: (q) => (q.state.data?.status === "running" ? prefs.pollIntervalMs : false),
  });
}

const OBS_PAGE = 200; // the API's maximum page size

/** Revealed observations and risk series for one patient; refetched whenever the
 *  simulation clock moves (the key includes current_time), never ahead of it. */
export function useSessionPatient(sid: string | null, pid: string | null, currentTime: string | null | undefined) {
  const enabled = !!sid && !!pid && !!currentTime;
  const obs = useQuery({
    queryKey: [...qk.sessionObs(sid ?? "", pid ?? ""), currentTime ?? null],
    // The endpoint pages oldest-first and a record can be 240 h long: when more than one page
    // has been revealed, fetch the newest page so the recent windows are never empty.
    queryFn: async ({ signal }) => {
      const first = await ep.sessionObservations(sid as string, pid as string, { limit: OBS_PAGE }, { signal });
      if (first.items.length < OBS_PAGE || first.total <= first.items.length) return first; // everything fit in one page
      return ep.sessionObservations(sid as string, pid as string, { limit: OBS_PAGE, offset: Math.max(0, first.total - OBS_PAGE) }, { signal });
    },
    enabled,
    // Across clock ticks for the same patient only; switching patient never shows the old one.
    placeholderData: keepWhen((k) => k[0] === "sessionObs" && k[1] === sid && k[2] === pid),
  });
  const risk = useQuery({
    queryKey: [...qk.sessionRisk(sid ?? "", pid ?? ""), currentTime ?? null],
    queryFn: ({ signal }) => ep.sessionRisk(sid as string, pid as string, { signal }),
    enabled,
    placeholderData: keepWhen((k) => k[0] === "sessionRisk" && k[1] === sid && k[2] === pid),
  });
  return { obs, risk };
}

const sessionControlKey = (sid: string) => ["session-control", sid] as const;
/** True while any control action (start, pause, step, speed, reset, delete) on the session is in flight. */
export const useSessionBusy = (sid: string) => useIsMutating({ mutationKey: sessionControlKey(sid) }) > 0;

/** Control actions on a session. A poll of the same session that is still in flight when
 *  the action starts (or resolves) could land after it and overwrite the new state with an
 *  older one (e.g. "running" after Pause), so those reads are cancelled first. */
function useSessionMutation<V>(fn: (v: V) => Promise<SimulationState>, sid?: string) {
  const qc = useQueryClient();
  return useMutation({
    // Shared by every control of this session (session panel, sticky replay bar), so any
    // one of them can see that another action is still in flight.
    mutationKey: sid ? sessionControlKey(sid) : undefined,
    mutationFn: fn,
    onMutate: sid ? () => qc.cancelQueries({ queryKey: qk.session(sid), exact: true }) : undefined,
    onSuccess: async (state) => {
      await qc.cancelQueries({ queryKey: qk.session(state.session_id), exact: true });
      qc.setQueryData(qk.session(state.session_id), state);
      void qc.invalidateQueries({ queryKey: qk.sessions });
      void qc.invalidateQueries({ queryKey: ["alerts"] });
      void qc.invalidateQueries({ queryKey: ["dashboard"] });
    },
  });
}

export const useCreateSimulation = () => useSessionMutation((body: SimulationCreate) => ep.createSimulation(body));
export const useSimulationAction = (sid: string) =>
  useSessionMutation((action: "start" | "pause" | "resume" | "reset") => ep.simulationAction(sid, action), sid);
export const useStep = (sid: string) => useSessionMutation((steps: number) => ep.step(sid, steps), sid);
export const useSpeed = (sid: string) => useSessionMutation((speed: number) => ep.speed(sid, speed), sid);

export function useDeleteSimulation(forSid?: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationKey: forSid ? sessionControlKey(forSid) : undefined,
    mutationFn: (sid: string) => ep.deleteSimulation(sid),
    onSuccess: (_d, sid) => {
      // Drop it from the cached list at once, so nothing falls back to the deleted session
      // (and flashes a "not found") before the list refetch lands.
      qc.setQueryData<{ items: { session_id: string }[]; total: number }>(qk.sessions, (old) =>
        old ? { ...old, items: old.items.filter((x) => x.session_id !== sid), total: Math.max(0, old.total - 1) } : old,
      );
      qc.removeQueries({ queryKey: qk.session(sid) });
      void qc.invalidateQueries({ queryKey: qk.sessions });
      void qc.invalidateQueries({ queryKey: ["alerts"] });
      void qc.invalidateQueries({ queryKey: ["dashboard"] });
    },
  });
}

/* ---------------- alerts ---------------- */

export type AlertQuery = {
  session_id?: string;
  patient_id?: string;
  risk_category?: string;
  acknowledged?: boolean;
  limit: number;
  offset: number;
};

/**
 * Alerts list. `poll` refetches while something runs. Pass the running session ids as
 * `syncIds` when no other hook on the page syncs them: reads never advance the replay
 * clock, so each poll first applies those sessions' elapsed steps (best effort).
 */
export const useAlerts = (p: AlertQuery, poll = false, syncIds: string[] = []) => {
  const { prefs } = usePrefs();
  return useQuery({
    queryKey: qk.alerts(p),
    queryFn: async ({ signal }) => {
      if (poll && syncIds.length) await Promise.all(syncIds.map((id) => ep.syncSimulation(id, { signal }).catch(() => undefined)));
      return ep.alerts(p, { signal });
    },
    placeholderData: keepWhen((k) => k[0] === "alerts" && withoutOffset(k[1]) === withoutOffset(p)),
    refetchInterval: poll ? Math.max(prefs.pollIntervalMs, 2_000) : false,
  });
};

export function useAcknowledge() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (v: { id: number; note?: string }) => ep.acknowledge(v.id, v.note),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["alerts"] });
      void qc.invalidateQueries({ queryKey: ["simulation"] });
      void qc.invalidateQueries({ queryKey: ["dashboard"] });
    },
  });
}

/* ---------------- jobs & explanations ---------------- */

const TERMINAL = new Set(["completed", "failed", "cancelled"]);
export const isTerminal = (j?: Pick<Job, "status"> | null) => !!j && TERMINAL.has(j.status);

export const useJob = (jobId: string | null) =>
  useQuery({
    queryKey: qk.job(jobId ?? ""),
    queryFn: ({ signal }) => ep.job(jobId as string, { signal }),
    enabled: !!jobId,
    // A timed-out or cancelled job may still be executing (and holding its slot): keep
    // polling until `still_executing` clears so the UI does not show a stale note.
    refetchInterval: (q) => (isTerminal(q.state.data) && !q.state.data?.still_executing ? false : 1_500),
    retry: false,
  });

export function useCancelJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => ep.cancelJob(id),
    onSuccess: (job) => {
      qc.setQueryData(qk.job(job.job_id), job);
      void qc.invalidateQueries({ queryKey: qk.jobs });
    },
  });
}

export const useJobs = () =>
  useQuery({
    queryKey: qk.jobs,
    queryFn: ({ signal }) => ep.jobs({ signal }),
    refetchInterval: (q) => (q.state.data?.items.some((j) => !isTerminal(j)) ? 2_000 : false),
  });

/** Global explanation: a cached result, or a job to poll (KNN/SVM). */
export const useGlobalExplanation = (modelId: string | null) =>
  useQuery<MaybeJob<GlobalExplanation>>({
    queryKey: qk.global(modelId ?? ""),
    queryFn: ({ signal }) => ep.explainGlobal(modelId as string, { signal }),
    enabled: !!modelId,
    staleTime: Infinity,
    retry: false,
  });

export const useExplainPrediction = () =>
  useMutation({ mutationFn: (b: ExplainPredictionRequest) => ep.explainPrediction(b) });

export const useExplainTrajectory = () =>
  useMutation<MaybeJob<Trajectory>, Error, ExplainTrajectoryRequest>({ mutationFn: (b) => ep.explainTrajectory(b) });

export const useSessionExplain = () =>
  useMutation({ mutationFn: (v: { sid: string; pid: string }) => ep.sessionExplain(v.sid, v.pid) });

/* ---------------- NLP ---------------- */

export const useTextModels = () =>
  useQuery({ queryKey: qk.textModels, queryFn: ({ signal }) => ep.textModels({ signal }) });
export const useClassify = () => useMutation({ mutationFn: (b: TextRequest) => ep.classify(b) });
export const useConcepts = () => useMutation({ mutationFn: (b: TextRequest) => ep.concepts(b) });
export const useNlpExplain = () => useMutation({ mutationFn: (b: TextRequest) => ep.nlpExplain(b) });

/* ---------------- unsupervised & analytics ---------------- */

export const useUnsupervised = <T>(section: string) =>
  useQuery({
    queryKey: qk.unsupervised(section),
    queryFn: ({ signal }) => ep.unsupervised<T>(section, { signal }),
    staleTime: 5 * 60_000,
  });

export const useAnomalyDetector = () =>
  useQuery({ queryKey: qk.anomalyDetector, queryFn: ({ signal }) => ep.anomalyDetector({ signal }) });

export const useReports = () =>
  useQuery({ queryKey: qk.reports, queryFn: ({ signal }) => ep.reports({ signal }), staleTime: 60_000 });

export const useReportSection = <T>(reportId: string | null | undefined, section: string) =>
  useQuery({
    queryKey: qk.section(reportId ?? "", section),
    queryFn: ({ signal }) => ep.reportSection<T>(reportId as string, section, { signal }),
    enabled: !!reportId,
    staleTime: 5 * 60_000,
  });

export const useCurves = <T>(modelId: string | null) =>
  useQuery({
    queryKey: qk.curves(modelId ?? ""),
    queryFn: ({ signal }) => ep.curves<T>(modelId as string, { signal }),
    enabled: !!modelId,
    staleTime: Infinity,
  });

/** Curves for several served models (same cache entries as useCurves). */
export const useCurvesFor = <T>(modelIds: string[]) =>
  useQueries({
    queries: modelIds.map((id) => ({
      queryKey: qk.curves(id),
      queryFn: ({ signal }: { signal: AbortSignal }) => ep.curves<T>(id, { signal }),
      staleTime: Infinity,
    })),
  });

/** Detail records for several served models (same cache entries as useModel). */
export const useModelDetails = (modelIds: string[]) =>
  useQueries({
    queries: modelIds.map((id) => ({
      queryKey: qk.model(id, false),
      queryFn: ({ signal }: { signal: AbortSignal }) => ep.model(id, false, { signal }),
      staleTime: 30_000,
    })),
  });

/** Refreshes every 10 s, and at the poll interval while the shown session is running. */
export function useDashboard(p: { session_id?: string }) {
  const { prefs } = usePrefs();
  const qc = useQueryClient();
  return useQuery({
    queryKey: qk.dashboard(p),
    queryFn: async ({ signal }) => {
      // Reads never move the replay clock: while the shown session runs, apply its elapsed
      // steps first so the summary keeps pace (a failed sync just leaves the stored state).
      const shown = qc.getQueryData<Dashboard>(qk.dashboard(p))?.session;
      if (shown?.status === "running") await ep.syncSimulation(shown.session_id, { signal }).catch(() => undefined);
      return ep.dashboard(p, { signal });
    },
    // Keep the page in place while another session is selected (no full-page skeleton flash).
    placeholderData: keepWhen((k) => k[0] === "dashboard"),
    refetchInterval: (q) => (q.state.data?.session?.status === "running" ? Math.max(prefs.pollIntervalMs, 2_000) : 10_000),
  });
}

export const useCohortGenerateDefaults = (): CohortGenerateRequest => ({
  name: "classroom cohort",
  n_patients: 30,
  hours: 48,
  seed: 7,
  deterioration_fraction: 0.3,
  missing_rate: 0.05,
  abnormal_rate: 0.01,
  pre_onset_signal: 0.15,
});

export type { Accepted };
