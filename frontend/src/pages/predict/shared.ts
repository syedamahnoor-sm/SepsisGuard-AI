/**
 * Prediction workspace: the request a run sends, and the signature that ties a displayed
 * result to the inputs that produced it. A result whose signature differs from the current
 * inputs is stale and is labelled as such; explanations always reuse the exact rows sent.
 */
import { ApiError } from "../../api/client";
import type { BatchResponse, ModelSummary, Observation, PredictionResponse } from "../../api/types";
import { algorithmLabel } from "../../lib/format";
import { SIGNALS } from "../../lib/signals";

export type Source = "patient" | "session" | "custom" | "batch";

export const SOURCES: { value: Source; label: string; short: string; description: string }[] = [
  { value: "patient", label: "Synthetic patient", short: "Patient", description: "A stored synthetic patient's record, cut off at the row you choose. Later rows are never sent." },
  { value: "session", label: "Monitoring session", short: "Session", description: "The observations a monitoring session has revealed up to its simulated clock." },
  { value: "custom", label: "Custom observation", short: "Custom", description: "One observation that you enter, scored without any history." },
  { value: "batch", label: "Batch", short: "Batch", description: "Several stored synthetic patients at once, each cut at the first N rows of their record and scored at the last of them." },
];

/** What produced a displayed result, in words (shown next to the result). */
export type Provenance =
  | { kind: "patient"; patientId: string; cohortName: string; edited: boolean }
  | { kind: "session"; patientId: string; sessionId: string; clock: string | null; sessionModelId: string; sessionThreshold: number | null }
  | { kind: "custom" }
  | { kind: "batch"; cohortName: string; patients: number; hours: number };

/** A single or history run: the exact rows sent are kept for the explanation. */
export type ScoredRun = {
  sig: string;
  kind: "single" | "history";
  provenance: Provenance;
  patientId: string | null;
  rows: Observation[];
  response: PredictionResponse;
};
export type BatchRun = { sig: string; kind: "batch"; provenance: Provenance; response: BatchResponse };
export type Run = ScoredRun | BatchRun;

/** A job is built from the current inputs when Predict is pressed; `sig` identifies them. */
export type Job = { sig: string; provenance: Provenance; execute: () => Promise<Run>; /** Set at submit time: the model the request names. */ modelLabel?: string };

export const signature = (v: unknown) => JSON.stringify(v);

/** Human-readable model name; the artifact ID stays available as secondary text. */
export const modelName = (m: Pick<ModelSummary, "algorithm" | "model_id"> | null | undefined) =>
  m ? (m.algorithm ? algorithmLabel(m.algorithm) : m.model_id) : "—";

export type Failure = "unreachable" | "model" | "invalid" | "failed";

/** Classify an error for the result panel; the backend's own message is always shown too. */
export function failureKind(e: unknown): Failure {
  if (!(e instanceof ApiError)) return "failed";
  if (e.isUnreachable) return "unreachable";
  if (e.code === "model_unavailable" || e.code === "model_not_found" || e.code === "invalid_model_id" || e.status === 503) return "model";
  if (e.status === 422 || e.status === 400 || e.status === 413) return "invalid";
  return "failed";
}

export const FAILURE_TITLE: Record<Failure, string> = {
  unreachable: "Backend unavailable",
  model: "Model unavailable",
  invalid: "The backend rejected the input",
  failed: "Prediction failed",
};

/** Strip any non-Observation fields (patient_id, labels) from a stored or revealed row. */
export function toObservation(r: Record<string, unknown>): Observation {
  const o: Record<string, unknown> = { timestamp: r.timestamp, age: r.age };
  for (const s of SIGNALS) o[s.key] = r[s.key] ?? null;
  return o as Observation;
}

/** Placeholder ID the explanation endpoint needs for a custom (patient-less) observation. */
export const CUSTOM_PATIENT_ID = "SYN-90000";
