/**
 * Observation entry. Blank = not measured: the request carries an explicit null and the
 * UI never substitutes a value. Ranges come from the backend (/limits), with the local
 * table as a fallback while it loads.
 */
import type { ReactNode } from "react";

import { useLimits } from "../../api/hooks";
import type { Observation } from "../../api/types";
import { SIGNAL_BY_KEY, SIGNALS, type SignalKey } from "../../lib/signals";
import { Field, Input } from "../ui/forms";

export type ObsDraft = { timestamp: string; age: string } & Record<SignalKey, string>;

export const EMPTY_DRAFT: ObsDraft = {
  timestamp: "2025-01-01T06:00",
  age: "64",
  heart_rate: "",
  respiratory_rate: "",
  temperature: "",
  oxygen_saturation: "",
  systolic_bp: "",
  diastolic_bp: "",
  mean_arterial_pressure: "",
  wbc_count: "",
  lactate: "",
};

/** A plausible synthetic example (typed in by the user on request; never auto-applied). */
export const EXAMPLE_DRAFT: ObsDraft = {
  timestamp: "2025-01-01T06:00",
  age: "71",
  heart_rate: "112",
  respiratory_rate: "24",
  temperature: "38.6",
  oxygen_saturation: "93",
  systolic_bp: "98",
  diastolic_bp: "58",
  mean_arterial_pressure: "71",
  wbc_count: "",
  lactate: "2.6",
};

export function useRanges(): Record<string, [number, number]> {
  const limits = useLimits();
  const local = Object.fromEntries(SIGNALS.map((s) => [s.key, [s.min, s.max] as [number, number]]));
  return { age: [0, 120], ...local, ...(limits.data?.valid_ranges ?? {}) };
}

export function validateDraft(d: ObsDraft, ranges: Record<string, [number, number]>): Partial<Record<keyof ObsDraft, string>> {
  const errs: Partial<Record<keyof ObsDraft, string>> = {};
  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$/.test(d.timestamp) || Number.isNaN(Date.parse(`${d.timestamp}Z`))) errs.timestamp = "Use YYYY-MM-DDTHH:MM";
  const check = (k: keyof ObsDraft, required: boolean) => {
    const raw = d[k].trim();
    if (raw === "") {
      if (required) errs[k] = "Required";
      return;
    }
    const v = Number(raw);
    const r = ranges[k];
    // Plain decimals only: Number() would also accept "0x10", "1e2" or "Infinity".
    if (!/^-?\d+(\.\d+)?$/.test(raw) || !Number.isFinite(v)) errs[k] = "Must be a number";
    else if (r && (v < r[0] || v > r[1])) errs[k] = `Accepted range ${r[0]}–${r[1]}`;
  };
  check("age", true);
  for (const s of SIGNALS) check(s.key, false);
  return errs;
}

export function draftToObservation(d: ObsDraft): Observation {
  const val = (k: SignalKey) => (d[k].trim() === "" ? null : Number(d[k]));
  return {
    timestamp: d.timestamp.length === 16 ? `${d.timestamp}:00` : d.timestamp,
    age: Number(d.age),
    heart_rate: val("heart_rate"),
    oxygen_saturation: val("oxygen_saturation"),
    temperature: val("temperature"),
    systolic_bp: val("systolic_bp"),
    diastolic_bp: val("diastolic_bp"),
    respiratory_rate: val("respiratory_rate"),
    wbc_count: val("wbc_count"),
    lactate: val("lactate"),
    mean_arterial_pressure: val("mean_arterial_pressure"),
  };
}

/** Groups for entry; every supported model input appears exactly once. */
export const SIGNAL_GROUPS: { title: string; keys: SignalKey[] }[] = [
  { title: "Cardiovascular", keys: ["heart_rate", "systolic_bp", "diastolic_bp", "mean_arterial_pressure"] },
  { title: "Respiratory", keys: ["respiratory_rate"] },
  { title: "Temperature and oxygen saturation", keys: ["temperature", "oxygen_saturation"] },
  { title: "Laboratory", keys: ["wbc_count", "lactate"] },
];

export const measuredCount = (d: ObsDraft) => SIGNALS.filter((s) => d[s.key].trim() !== "").length;

function GroupTitle({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <legend className="mb-2 flex w-full items-baseline justify-between gap-2 border-b border-line pb-1.5 text-[12px] font-semibold tracking-wide text-ink-2 uppercase">
      <span>{children}</span>
      {aside}
    </legend>
  );
}

export function ObservationForm({ value, onChange, errors }: { value: ObsDraft; onChange: (d: ObsDraft) => void; errors: Partial<Record<keyof ObsDraft, string>> }) {
  const ranges = useRanges();
  const set = (k: keyof ObsDraft, v: string) => onChange({ ...value, [k]: v });
  return (
    <div className="space-y-4">
      <fieldset className="min-w-0">
        <GroupTitle>Patient and observation</GroupTitle>
        <div className="grid grid-cols-1 gap-3 @md:grid-cols-2">
          <Field label="Observation time (simulated)" required error={errors.timestamp ?? null} hint="Synthetic clock, no time zone">
            {({ id, describedBy, invalid }) => (
              <Input id={id} aria-describedby={describedBy} aria-invalid={invalid} aria-required type="datetime-local" step={60} value={value.timestamp} onChange={(e) => set("timestamp", e.target.value)} />
            )}
          </Field>
          <Field label="Age (years)" required error={errors.age ?? null} hint={`Accepted ${ranges.age?.[0] ?? 0}–${ranges.age?.[1] ?? 120}`}>
            {({ id, describedBy, invalid }) => (
              <Input id={id} aria-describedby={describedBy} aria-invalid={invalid} aria-required type="number" inputMode="numeric" min={0} max={120} value={value.age} onChange={(e) => set("age", e.target.value)} />
            )}
          </Field>
        </div>
      </fieldset>
      {SIGNAL_GROUPS.map((g) => {
        const measured = g.keys.filter((k) => value[k].trim() !== "").length;
        return (
          <fieldset key={g.title} className="min-w-0">
            <GroupTitle aside={<span className="font-normal tracking-normal normal-case text-ink-3">{measured} of {g.keys.length} measured</span>}>{g.title}</GroupTitle>
            <div className="grid grid-cols-1 gap-3 @md:grid-cols-2 @2xl:grid-cols-3">
              {g.keys.map((k) => {
                const sig = SIGNAL_BY_KEY[k];
                const r = ranges[k];
                const blank = value[k].trim() === "";
                return (
                  <Field
                    key={k}
                    label={`${sig.label} (${sig.unit})`}
                    optional
                    error={errors[k] ?? null}
                    hint={
                      <>
                        {r ? `Accepted ${r[0]}–${r[1]}` : null}
                        {blank && <span className="ml-1.5 rounded bg-surface-2 px-1 py-px text-[10.5px] font-medium text-ink-2 ring-1 ring-inset ring-line">not measured</span>}
                      </>
                    }
                  >
                    {({ id, describedBy, invalid }) => (
                      <Input
                        id={id}
                        name={k}
                        aria-describedby={describedBy}
                        aria-invalid={invalid}
                        inputMode="decimal"
                        placeholder="Not measured"
                        value={value[k]}
                        onChange={(e) => set(k, e.target.value)}
                      />
                    )}
                  </Field>
                );
              })}
            </div>
          </fieldset>
        );
      })}
    </div>
  );
}
