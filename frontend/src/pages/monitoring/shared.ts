/** Types and pure helpers shared by the monitoring workspace. Everything here reads the
 *  backend's session state as given: risk categories come from the model's own bands
 *  (latest_prediction.risk_category); nothing is re-thresholded or re-classified here. */
import type { PredictionPoint, SimulationState } from "../../api/types";
import { toMs } from "../../components/charts/TimeSeries";

export type SimPatient = {
  patient_id: string;
  /** not_started | active | record_ended (the patient's stored record finished before now). */
  status: string;
  n_revealed_observations: number;
  latest_observation: Record<string, number | string | null> | null;
  latest_prediction: PredictionPoint | null;
  n_alerts: number;
  n_unacknowledged_alerts: number;
  last_alert_time: string | null;
};

export type AlertCounts = {
  total?: number;
  unacknowledged?: number;
  by_risk_category?: Record<string, number>;
};

export const patientsOf = (s: SimulationState) => s.patients as unknown as SimPatient[];
export const alertCountsOf = (s: SimulationState) => (s.alerts ?? {}) as AlertCounts;
export const thresholdOf = (s: SimulationState) => s.alert_policy.threshold as number;
export const cooldownOf = (s: SimulationState) => s.alert_policy.cooldown_hours as number;

/** Filter key for patients without a model prediction yet (no revealed observation). */
export const NOT_SCORED = "not_scored";
export type RiskFilter = "all" | "high" | "moderate" | "low" | typeof NOT_SCORED;

export const categoryOf = (p: SimPatient): string => p.latest_prediction?.risk_category ?? NOT_SCORED;

/** Counts per backend risk category, plus patients not yet scored. Unknown categories (a
 *  model with other bands) are counted under their own name rather than folded in. */
export function riskCounts(patients: SimPatient[]): Record<string, number> {
  const out: Record<string, number> = {
    high: 0,
    moderate: 0,
    low: 0,
    [NOT_SCORED]: 0,
  };
  for (const p of patients) {
    const c = categoryOf(p);
    out[c] = (out[c] ?? 0) + 1;
  }
  return out;
}

export function filterPatients(patients: SimPatient[], query: string, risk: RiskFilter): SimPatient[] {
  const q = query.trim().toLowerCase();
  return patients.filter((p) => (risk === "all" || categoryOf(p) === risk) && (!q || p.patient_id.toLowerCase().includes(q)));
}

export const RANGES = [
  { value: "12", label: "12 h" },
  { value: "24", label: "24 h" },
  { value: "all", label: "All" },
] as const;
export type RangeKey = (typeof RANGES)[number]["value"];

/** The simulated-time window every chart of a patient shares: it ends at the simulated clock
 *  and starts at the range limit or the session start, whichever is later. */
export function timeWindow(start: string, now: string, range: RangeKey): [number, number] {
  const end = toMs(now);
  const begin = toMs(start);
  return [range === "all" ? begin : Math.max(begin, end - Number(range) * 3_600_000), end];
}

export const PATIENT_STATUS: Record<string, string> = {
  not_started: "No observation revealed yet",
  active: "Record ongoing",
  record_ended: "Stored record ended",
};

export type DetailTab = "risk" | "vitals" | "labs" | "alerts";
