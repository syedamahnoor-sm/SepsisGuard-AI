/**
 * Observation sources. Each hook owns its inputs (kept while switching sources), renders
 * them, and turns them into a Job only when they are complete. Nothing is sent until the
 * user presses Predict; rows after the chosen row or the session clock are never sent.
 */
import { useQuery } from "@tanstack/react-query";
import { FlaskConical, RotateCcw } from "lucide-react";
import { useState, type ReactNode } from "react";

import { ep } from "../../api/endpoints";
import { useCohorts, useLimits, usePatients, useSimulation, useSimulations } from "../../api/hooks";
import type { Observation } from "../../api/types";
import { toMs } from "../../components/charts/TimeSeries";
import { draftToObservation, EMPTY_DRAFT, EXAMPLE_DRAFT, measuredCount, ObservationForm, useRanges, validateDraft, type ObsDraft } from "../../components/domain/ObservationForm";
import { Checkbox, Field, Input, Select, Textarea } from "../../components/ui/forms";
import { Button, Skeleton } from "../../components/ui/primitives";
import { ErrorState } from "../../components/ui/states";
import { int, simTimeLong } from "../../lib/format";
import { SIGNALS, signalLabel } from "../../lib/signals";
import { patientsOf, thresholdOf } from "../monitoring/shared";
import { signature, toObservation, type Job, type Run } from "./shared";

/** What the ready panel says will be sent. */
export type Ready = { title: string; lines: string[]; missing?: string[] };

export type SourceState = {
  ui: ReactNode;
  /** The job for the current inputs, or null when they are incomplete. */
  job: Job | null;
  /** Why there is no job (shown in the result panel and next to the Predict button). */
  blocked: string | null;
  /** "missing" when the inputs are valid but contain no measurements to score. */
  tone?: "missing" | "invalid";
  ready: Ready | null;
  /** Called when Predict is pressed while blocked (e.g. reveal field errors). */
  onBlockedSubmit?: () => void;
  reset: () => void;
  /** Session sources: the session clock now, to detect a result the replay has moved past. */
  liveClock?: string | null;
};

const PID = /^SYN-\d{5}$/;
const missingIn = (o: Observation | undefined) => (o ? SIGNALS.filter((s) => o[s.key] == null).map((s) => s.label) : []);

export async function allPages<P extends { total: number; items: unknown[] }>(fetch: (offset: number) => Promise<P>): Promise<{ first: P; items: P["items"] }> {
  const first = await fetch(0);
  const items: P["items"] = [...first.items];
  while (items.length < first.total) {
    const next = await fetch(items.length);
    if (!next.items.length) break;
    items.push(...next.items);
  }
  return { first, items };
}

function CohortSelect({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const cohorts = useCohorts();
  return (
    <Field label="Cohort" error={cohorts.error ? "Could not load cohorts" : null}>
      {({ id, describedBy, invalid }) => (
        <Select id={id} aria-describedby={describedBy} aria-invalid={invalid} value={value} onChange={(e) => onChange(e.target.value)} disabled={!cohorts.data?.items.length}>
          {cohorts.isPending && <option value="">Loading cohorts…</option>}
          {(cohorts.data?.items ?? []).map((c) => (
            <option key={c.cohort_id} value={c.cohort_id}>
              {c.name}
            </option>
          ))}
        </Select>
      )}
    </Field>
  );
}

/* ---------------- stored synthetic patient ---------------- */

export function usePatientSource(modelId: string | null, active: boolean): SourceState {
  const cohorts = useCohorts();
  const limits = useLimits();
  const maxRows = limits.data?.limits.max_history_rows ?? 500;
  const [cohortId, setCohortId] = useState("");
  const cid = cohortId || cohorts.data?.items[0]?.cohort_id || "";
  const cohortName = cohorts.data?.items.find((c) => c.cohort_id === cid)?.name ?? cid;
  const list = usePatients({ cohort_id: cid, limit: 200, offset: 0 }, !!cid && active);
  const [patientId, setPatientId] = useState("");
  const pid = patientId || list.data?.items[0]?.patient_id || "";
  const [hour, setHour] = useState("");
  const [edit, setEdit] = useState(false);
  const [text, setText] = useState("");

  const rows = useQuery({
    queryKey: ["predictRows", cid, pid],
    queryFn: async ({ signal }) =>
      (await allPages((offset) => ep.patientObservations(pid, { cohort_id: cid, limit: 200, offset }, { signal }))).items.map((r) => toObservation(r as Record<string, unknown>)),
    enabled: active && !!cid && PID.test(pid),
    staleTime: Infinity,
  });
  const all = rows.data ?? [];
  const n = all.length;
  const hourNum = hour.trim() === "" ? n - 1 : Number(hour);
  const hourErr = hour.trim() === "" || (Number.isInteger(hourNum) && hourNum >= 0 && hourNum < n) ? null : n ? `Row numbers 0–${n - 1}` : "No observations";
  const selected = hourErr ? [] : all.slice(0, hourNum + 1);

  let edited: { rows?: Observation[]; error?: string } = {};
  if (edit) {
    try {
      const v: unknown = JSON.parse(text);
      edited = Array.isArray(v) && v.length ? { rows: v as Observation[] } : { error: "Expected a non-empty JSON array of observation objects." };
    } catch (e) {
      edited = { error: `Invalid JSON: ${(e as Error).message}` };
    }
  }
  const sending = edit ? edited.rows : selected;
  const tooMany = (sending?.length ?? 0) > maxRows;

  let blocked: string | null = null;
  if (!cid) blocked = cohorts.isPending ? "Loading cohorts…" : "No synthetic cohort is available.";
  else if (!pid) blocked = list.isPending ? "Loading patients…" : "This cohort has no patients.";
  else if (rows.isPending) blocked = "Loading the patient's observations…";
  else if (rows.error) blocked = "The patient's observations could not be loaded.";
  else if (!n) blocked = "This patient has no stored observations.";
  else if (hourErr && !edit) blocked = `Choose a row between 0 and ${n - 1}.`;
  else if (edit && edited.error) blocked = edited.error;
  else if (tooMany) blocked = `At most ${maxRows} rows can be sent.`;

  // In edit mode the JSON text alone decides the rows sent, so the row cut-off is not part of it.
  const sig = signature({ s: "patient", modelId, cid, pid, hour: edit || hourErr ? null : hourNum, edit: edit ? text : null });
  const job: Job | null =
    blocked || !sending
      ? null
      : {
          sig,
          provenance: { kind: "patient", patientId: pid, cohortName, edited: edit },
          execute: async (): Promise<Run> => ({
            sig,
            kind: "history",
            provenance: { kind: "patient", patientId: pid, cohortName, edited: edit },
            patientId: pid,
            rows: sending,
            response: await ep.predictHistory({ patient_id: pid, model_id: modelId, observations: sending, output: "all" }),
          }),
        };

  const last = selected.at(-1);
  const ready: Ready | null = job
    ? edit
      ? { title: `${pid} · ${int(sending!.length)} edited rows`, lines: ["Rows from the JSON editor, sent as written."] }
      : {
          title: `${pid} · first ${int(selected.length)} of ${int(n)} rows`,
          lines: [`Observations ${simTimeLong(selected[0]?.timestamp)} → ${simTimeLong(last?.timestamp)}`, "Scored at the last of these rows; later rows are not sent."],
          missing: missingIn(last),
        }
    : null;

  const ui = (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-3 @md:grid-cols-2 @2xl:grid-cols-3">
        <div className="@md:col-span-2 @2xl:col-span-1">
          <CohortSelect value={cid} onChange={(v) => (setCohortId(v), setPatientId(""), setHour(""), setEdit(false))} />
        </div>
        <Field label="Patient" error={list.error ? "Could not load patients" : null}>
          {({ id, describedBy, invalid }) => (
            <Select id={id} aria-describedby={describedBy} aria-invalid={invalid} value={pid} onChange={(e) => (setPatientId(e.target.value), setHour(""), setEdit(false))} disabled={!list.data?.items.length} data-testid="predict-patient">
              {list.isPending && <option value="">Loading patients…</option>}
              {(list.data?.items ?? []).map((p) => (
                <option key={p.patient_id} value={p.patient_id}>
                  {p.patient_id} · age {p.age} · {p.n_observations} h
                </option>
              ))}
            </Select>
          )}
        </Field>
        <Field
          label="Use observations up to row"
          error={hourErr}
          hint={n ? (hour.trim() === "" ? `Blank = all ${n} rows, to ${simTimeLong(all[n - 1]?.timestamp)}` : `Row ${hourNum} of ${n - 1} is ${simTimeLong(last?.timestamp)}`) : undefined}
        >
          {({ id, describedBy, invalid }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              aria-invalid={invalid}
              type="number"
              inputMode="numeric"
              min={0}
              max={Math.max(0, n - 1)}
              placeholder={n ? `${n - 1}` : ""}
              value={hour}
              onChange={(e) => setHour(e.target.value)}
              disabled={edit}
              title={edit ? "The rows come from the JSON editor while it is on" : undefined}
              data-testid="predict-hour"
            />
          )}
        </Field>
      </div>
      {rows.isPending && PID.test(pid) && <Skeleton className="h-4 w-64" />}
      {rows.error && <ErrorState error={rows.error} compact onRetry={() => void rows.refetch()} />}
      <div className="rounded-md bg-surface-2/60 p-3">
        <Checkbox
          label="Edit the rows as JSON before predicting"
          hint="Advanced: change or remove values in the selected rows. null means not measured."
          checked={edit}
          disabled={!n}
          onChange={(v) => {
            setEdit(v);
            if (v) setText(JSON.stringify(selected, null, 1));
          }}
        />
        {edit && (
          <Field label="Rows (JSON)" className="mt-3" hint={`${edited.rows?.length ?? 0} rows · maximum ${maxRows}`} error={edited.error ?? (tooMany ? `More than ${maxRows} rows` : null)}>
            {({ id, describedBy, invalid }) => (
              <Textarea id={id} aria-describedby={describedBy} aria-invalid={invalid} rows={8} spellCheck={false} className="font-mono text-[11.5px]" value={text} onChange={(e) => setText(e.target.value)} data-testid="predict-json" />
            )}
          </Field>
        )}
      </div>
    </div>
  );
  return { ui, job, blocked, tone: (hourErr && !edit) || edited.error ? "invalid" : undefined, ready, reset: () => (setHour(""), setEdit(false), setText("")) };
}

/* ---------------- monitoring session (revealed observations) ---------------- */

export function useSessionSource(modelId: string | null, active: boolean): SourceState {
  // Only while this source is shown: polling a running session syncs (advances) its clock.
  const sessions = useSimulations(active);
  const [sessionId, setSessionId] = useState("");
  const sid = sessionId || sessions.data?.items[0]?.session_id || "";
  const session = useSimulation(active && sid ? sid : null);
  const s = session.data?.session_id === sid ? session.data : undefined;
  const patients = s ? patientsOf(s) : [];
  const [patientId, setPatientId] = useState("");
  const pid = patients.some((p) => p.patient_id === patientId) ? patientId : (patients.find((p) => p.n_revealed_observations > 0)?.patient_id ?? patients[0]?.patient_id ?? "");
  const p = patients.find((x) => x.patient_id === pid);
  const clock = s?.current_time ?? null;

  let blocked: string | null = null;
  let tone: SourceState["tone"];
  if (sessions.isPending) blocked = "Loading monitoring sessions…";
  else if (sessions.error) blocked = "Monitoring sessions could not be loaded.";
  else if (!sid) blocked = "There is no monitoring session. Create one on the Patient monitoring page.";
  else if (!s) blocked = session.error ? "The session could not be loaded." : "Loading the session…";
  else if (!p) blocked = "This session has no patients.";
  else if (!clock || p.n_revealed_observations === 0) {
    blocked = `No observations of ${pid} have been revealed at the session clock yet. Start or step the replay first.`;
    tone = "missing";
  }

  const sig = signature({ s: "session", modelId, sid, pid });
  const prov = { kind: "session" as const, patientId: pid, sessionId: sid, clock, sessionModelId: s ? String(s.model.model_id) : "", sessionThreshold: s ? thresholdOf(s) : null };
  const job: Job | null =
    blocked || !s
      ? null
      : {
          sig,
          provenance: prov,
          execute: async (): Promise<Run> => {
            const { first, items } = await allPages((offset) => ep.sessionObservations(sid, pid, { limit: 200, offset }));
            // Only rows at or before the clock the server reported with these rows.
            const now = first.current_time;
            const rows = items.filter((r) => now != null && toMs(r.timestamp) <= toMs(now)).map((r) => toObservation(r as Record<string, unknown>));
            if (!rows.length) throw new Error(`No observations of ${pid} are revealed at the session clock.`);
            return {
              sig,
              kind: "history",
              provenance: { ...prov, clock: now },
              patientId: pid,
              rows,
              response: await ep.predictHistory({ patient_id: pid, model_id: modelId, observations: rows, output: "all" }),
            };
          },
        };

  const ready: Ready | null = job && p
    ? {
        title: `${pid} · ${int(p.n_revealed_observations)} revealed observations`,
        lines: [`Up to the session clock, simulated ${simTimeLong(clock)}${s?.status === "running" ? " (replay running: the latest revealed rows are read when you press Predict)" : ""}`],
        missing: p.latest_observation ? SIGNALS.filter((x) => p.latest_observation?.[x.key] == null).map((x) => x.label) : undefined,
      }
    : null;

  const ui = (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-3 @md:grid-cols-2">
        <Field label="Monitoring session" error={sessions.error ? "Could not load sessions" : null}>
          {({ id, describedBy, invalid }) => (
            <Select id={id} aria-describedby={describedBy} aria-invalid={invalid} value={sid} onChange={(e) => (setSessionId(e.target.value), setPatientId(""))} disabled={!sessions.data?.items.length} data-testid="predict-session">
              {sessions.isPending && <option value="">Loading sessions…</option>}
              {!sessions.isPending && !sessions.data?.items.length && <option value="">No sessions</option>}
              {(sessions.data?.items ?? []).map((x) => (
                <option key={x.session_id} value={x.session_id}>
                  {x.session_id} · {x.n_patients} patients · {x.status}
                </option>
              ))}
            </Select>
          )}
        </Field>
        <Field label="Patient" hint={p ? `${int(p.n_revealed_observations)} observations revealed` : undefined}>
          {({ id, describedBy }) => (
            <Select id={id} aria-describedby={describedBy} value={pid} onChange={(e) => setPatientId(e.target.value)} disabled={!patients.length} data-testid="predict-session-patient">
              {patients.map((x) => (
                <option key={x.patient_id} value={x.patient_id}>
                  {x.patient_id} · {x.n_revealed_observations} revealed
                </option>
              ))}
            </Select>
          )}
        </Field>
      </div>
      {s && (
        <p className="text-[12.5px] text-ink-2" data-testid="predict-session-clock">
          Session clock: <span className="font-medium text-ink tabular">{clock ? `simulated ${simTimeLong(clock)}` : "not started"}</span> · {s.status} · monitors with{" "}
          <span className="font-mono text-[12px]">{String(s.model.model_id)}</span>. Only observations revealed by this clock are sent.
        </p>
      )}
      {session.error && <ErrorState error={session.error} compact onRetry={() => void session.refetch()} />}
    </div>
  );
  return { ui, job, blocked, tone, ready, reset: () => setPatientId(""), liveClock: clock };
}

/* ---------------- custom observation ---------------- */

export function useCustomSource(modelId: string | null): SourceState {
  const ranges = useRanges();
  const [draft, setDraft] = useState<ObsDraft>(EMPTY_DRAFT);
  const [touched, setTouched] = useState(false);
  const errors = validateDraft(draft, ranges);
  const nErr = Object.keys(errors).length;
  const measured = measuredCount(draft);
  const sig = signature({ s: "custom", modelId, draft });
  const job: Job | null = nErr
    ? null
    : {
        sig,
        provenance: { kind: "custom" },
        execute: async (): Promise<Run> => {
          const o = draftToObservation(draft);
          return { sig, kind: "single", provenance: { kind: "custom" }, patientId: null, rows: [o], response: await ep.predict({ model_id: modelId, observation: o }) };
        },
      };
  const obs = nErr ? undefined : draftToObservation(draft);
  const ready: Ready | null = job
    ? {
        title: `Custom observation · ${measured} of ${SIGNALS.length} measurements`,
        lines: [`Simulated time ${simTimeLong(obs?.timestamp)} · age ${draft.age}`, "Scored without history: trend features describe this one row."],
        missing: missingIn(obs),
      }
    : null;

  const ui = (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <Button type="button" size="sm" variant="secondary" icon={<FlaskConical className="size-3.5" aria-hidden />} onClick={() => setDraft(EXAMPLE_DRAFT)}>
          Fill synthetic example
        </Button>
        <Button type="button" size="sm" variant="ghost" icon={<RotateCcw className="size-3.5" aria-hidden />} onClick={() => (setDraft(EMPTY_DRAFT), setTouched(false))}>
          Clear form
        </Button>
        <span className="text-[12px] text-ink-3" data-testid="measured-count" aria-live="polite">
          {measured} of {SIGNALS.length} measurements entered
        </span>
      </div>
      <p className="text-[12px] text-ink-2">Leave a measurement blank if it was not taken. Blank values are sent as missing, never as zero, and the model handles them as it did in training.</p>
      <ObservationForm value={draft} onChange={setDraft} errors={touched ? errors : {}} />
      {touched && nErr > 0 && (
        <p role="alert" className="text-[12.5px] font-medium text-risk-high" data-testid="form-errors">
          Fix {nErr} field{nErr > 1 ? "s" : ""} before predicting: {Object.keys(errors).map((k) => (k === "timestamp" ? "observation time" : k === "age" ? "age" : signalLabel(k))).join(", ")}.
        </p>
      )}
    </div>
  );
  return {
    ui,
    job,
    blocked: nErr ? `${nErr} field${nErr > 1 ? "s need" : " needs"} attention.` : null,
    tone: nErr ? "invalid" : measured === 0 ? "missing" : undefined,
    ready,
    onBlockedSubmit: () => {
      setTouched(true);
      requestAnimationFrame(() => document.querySelector<HTMLElement>('[data-source-panel] [aria-invalid="true"]')?.focus());
    },
    reset: () => (setDraft(EMPTY_DRAFT), setTouched(false)),
  };
}

/* ---------------- batch ---------------- */

export function useBatchSource(modelId: string | null): SourceState {
  const cohorts = useCohorts();
  const limits = useLimits();
  const maxPatients = limits.data?.limits.max_batch_patients ?? 50;
  const maxRows = limits.data?.limits.max_batch_rows ?? 5000;
  const [cohortId, setCohortId] = useState("");
  const cid = cohortId || cohorts.data?.items[0]?.cohort_id || "";
  const cohortName = cohorts.data?.items.find((c) => c.cohort_id === cid)?.name ?? cid;
  const [n, setN] = useState("10");
  const [hours, setHours] = useState("24");
  const nNum = Number(n);
  const hNum = Number(hours);
  const nErr = Number.isInteger(nNum) && nNum >= 1 && nNum <= maxPatients ? null : `Whole number 1–${maxPatients}`;
  const hErr = Number.isInteger(hNum) && hNum >= 1 && hNum <= 96 ? (nNum * hNum > maxRows ? `At most ${maxRows} rows in total` : null) : "Whole number 1–96";
  const blocked = !cid ? (cohorts.isPending ? "Loading cohorts…" : "No synthetic cohort is available.") : nErr || hErr ? "Fix the batch settings." : null;
  const sig = signature({ s: "batch", modelId, cid, n: nNum, hours: hNum });
  const prov = { kind: "batch" as const, cohortName, patients: nNum, hours: hNum };
  const job: Job | null = blocked
    ? null
    : {
        sig,
        provenance: prov,
        execute: async (): Promise<Run> => {
          const list = await ep.patients({ cohort_id: cid, limit: nNum, offset: 0 });
          const patients = [];
          for (const p of list.items) {
            const page = await ep.patientObservations(p.patient_id, { cohort_id: cid, limit: 200, offset: 0 });
            patients.push({ patient_id: p.patient_id, observations: page.items.slice(0, hNum).map((r) => toObservation(r as Record<string, unknown>)) });
          }
          return { sig, kind: "batch", provenance: prov, response: await ep.predictBatch({ model_id: modelId, patients, output: "last" }) };
        },
      };
  const ui = (
    <div className="grid grid-cols-1 gap-3 @md:grid-cols-3">
      <CohortSelect value={cid} onChange={setCohortId} />
      <Field label="Patients" error={nErr} hint={`First patients of the cohort, up to ${maxPatients}`}>
        {({ id, describedBy, invalid }) => <Input id={id} aria-describedby={describedBy} aria-invalid={invalid} type="number" inputMode="numeric" min={1} max={maxPatients} value={n} onChange={(e) => setN(e.target.value)} />}
      </Field>
      <Field label="Rows of history each" error={hErr} hint="Each patient is scored at the last of these rows (hourly in the demo cohorts)">
        {({ id, describedBy, invalid }) => <Input id={id} aria-describedby={describedBy} aria-invalid={invalid} type="number" inputMode="numeric" min={1} max={96} value={hours} onChange={(e) => setHours(e.target.value)} />}
      </Field>
    </div>
  );
  return {
    ui,
    job,
    blocked,
    tone: nErr || hErr ? "invalid" : undefined,
    ready: job ? { title: `${nNum} patients · first ${hNum} rows each`, lines: [`Cohort: ${cohortName}`, "Each patient is scored at their last included row."] } : null,
    reset: () => (setN("10"), setHours("24")),
  };
}

