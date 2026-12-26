import { Database, Search, Sparkles } from "lucide-react";
import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router";

import { useCohortGenerateDefaults, useCohorts, useGenerateCohort, useLimits, usePatients, usePreferences } from "../api/hooks";
import type { CohortGenerateRequest } from "../api/types";
import { DataTable, Pagination } from "../components/ui/DataTable";
import { Field, Input, Select } from "../components/ui/forms";
import { useToast } from "../components/ui/overlay";
import { Badge, Button, Card, Mono, Notice, PageHeader, Skeleton } from "../components/ui/primitives";
import { EmptyState, ErrorState } from "../components/ui/states";
import { int, num, pct, shortHash, simTimeLong, wallTime } from "../lib/format";

const PAGE = 20;

type Draft = Record<keyof CohortGenerateRequest, string>;

function GenerateCohort({ onDone }: { onDone: (cohortId: string) => void }) {
  const defaults = useCohortGenerateDefaults();
  const limits = useLimits();
  const maxPatients = limits.data?.limits.max_cohort_patients ?? 500;
  const maxHours = Math.min(limits.data?.limits.max_cohort_hours ?? 240, 240);
  const [d, setD] = useState<Draft>(() => Object.fromEntries(Object.entries(defaults).map(([k, v]) => [k, String(v)])) as Draft);
  const gen = useGenerateCohort();
  const { notify } = useToast();

  const n = (k: keyof Draft) => Number(d[k]);
  const intIn = (k: keyof Draft, lo: number, hi: number) => (Number.isInteger(n(k)) && n(k) >= lo && n(k) <= hi && d[k].trim() !== "" ? null : `Whole number ${lo}–${hi}`);
  const fracIn = (k: keyof Draft, hi: number) => (d[k].trim() !== "" && Number.isFinite(n(k)) && n(k) >= 0 && n(k) <= hi ? null : `0–${hi}`);
  const errors: Partial<Record<keyof Draft, string | null>> = {
    name: /^[A-Za-z0-9 _.-]{1,64}$/.test(d.name) ? null : "1–64 letters, digits, spaces, _ . -",
    n_patients: intIn("n_patients", 1, maxPatients),
    hours: intIn("hours", 6, maxHours),
    seed: intIn("seed", 0, 2 ** 31 - 1),
    deterioration_fraction: fracIn("deterioration_fraction", 1),
    missing_rate: fracIn("missing_rate", 0.5),
    abnormal_rate: fracIn("abnormal_rate", 0.1),
    pre_onset_signal: fracIn("pre_onset_signal", 1),
  };
  const invalid = Object.values(errors).some(Boolean);

  const field = (k: keyof Draft, label: string, hint?: string, props: React.InputHTMLAttributes<HTMLInputElement> = {}) => (
    <Field label={label} hint={hint} error={errors[k] ?? null}>
      {({ id, describedBy, invalid: inv }) => (
        <Input id={id} aria-describedby={describedBy} aria-invalid={inv} value={d[k]} onChange={(e) => setD({ ...d, [k]: e.target.value })} {...props} />
      )}
    </Field>
  );

  return (
    <form
      noValidate
      aria-label="Generate synthetic cohort"
      className="space-y-3"
      onSubmit={(e) => {
        e.preventDefault();
        if (invalid) return;
        const body = {
          name: d.name.trim(),
          n_patients: n("n_patients"),
          hours: n("hours"),
          seed: n("seed"),
          deterioration_fraction: n("deterioration_fraction"),
          missing_rate: n("missing_rate"),
          abnormal_rate: n("abnormal_rate"),
          pre_onset_signal: n("pre_onset_signal"),
        } satisfies CohortGenerateRequest;
        gen.mutate(body, {
          onSuccess: (c) => {
            notify({ tone: "ok", title: "Cohort generated", body: `${c.n_patients} synthetic patients · ${int(c.n_observations)} observations` });
            onDone(c.cohort_id);
          },
        });
      }}
    >
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {field("name", "Name", undefined, { maxLength: 64 })}
        {field("n_patients", "Patients", `1–${maxPatients}`, { type: "number", min: 1, max: maxPatients })}
        {field("hours", "Hours per patient", `6–${maxHours}`, { type: "number", min: 6, max: maxHours })}
        {field("seed", "Random seed", "Same seed → same cohort", { type: "number", min: 0 })}
        {field("deterioration_fraction", "Deteriorating fraction", "Share of patients with a simulated onset", { inputMode: "decimal" })}
        {field("missing_rate", "Missing rate", "Extra missingness (0–0.5)", { inputMode: "decimal" })}
        {field("abnormal_rate", "Artifact rate", "Injected measurement artifacts (0–0.1)", { inputMode: "decimal" })}
        {field("pre_onset_signal", "Pre-onset signal", "Strength of early drift (0–1)", { inputMode: "decimal" })}
      </div>
      {gen.error && <ErrorState error={gen.error} compact />}
      <div className="flex flex-wrap items-center gap-3">
        <Button type="submit" disabled={invalid} loading={gen.isPending} icon={<Sparkles className="size-4" aria-hidden />} data-testid="generate-cohort">
          Generate cohort
        </Button>
        <span className="text-[12px] text-ink-3">Generated locally from the random simulator. Real records cannot be uploaded.</span>
      </div>
    </form>
  );
}

export default function Patients() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const cohorts = useCohorts();
  const prefs = usePreferences();
  const [showGen, setShowGen] = useState(false);
  const cohortItems = cohorts.data?.items ?? [];
  const cohortId = params.get("cohort") ?? prefs.data?.default_cohort_id ?? cohortItems[0]?.cohort_id ?? "";
  const cohort = cohortItems.find((c) => c.cohort_id === cohortId);

  const q = params.get("q") ?? "";
  const minAge = params.get("min_age") ?? "";
  const maxAge = params.get("max_age") ?? "";
  const offset = Math.max(0, Number(params.get("offset") ?? 0) || 0);
  const [draft, setDraft] = useState({ q, minAge, maxAge });

  const qOk = q === "" || /^[A-Za-z0-9-]{1,16}$/.test(q);
  const ageOk = (v: string) => v === "" || (Number.isInteger(Number(v)) && Number(v) >= 0 && Number(v) <= 120);
  const rangeOk = minAge === "" || maxAge === "" || Number(minAge) <= Number(maxAge);
  const filtersOk = qOk && ageOk(minAge) && ageOk(maxAge) && rangeOk;

  const patients = usePatients(
    {
      cohort_id: cohortId || undefined,
      limit: PAGE,
      offset,
      q: q || undefined,
      min_age: minAge === "" ? undefined : Number(minAge),
      max_age: maxAge === "" ? undefined : Number(maxAge),
    },
    !!cohortId && filtersOk,
  );

  const set = (next: Record<string, string>) => {
    const p = new URLSearchParams(params);
    for (const [k, v] of Object.entries(next)) {
      if (v) p.set(k, v);
      else p.delete(k);
    }
    if (!("offset" in next)) p.delete("offset");
    setParams(p, { replace: true });
  };

  const draftErr = {
    q: draft.q === "" || /^[A-Za-z0-9-]{1,16}$/.test(draft.q) ? null : "Letters, digits and - only (max 16)",
    min: ageOk(draft.minAge) ? null : "0–120",
    max: ageOk(draft.maxAge) ? (draft.minAge !== "" && draft.maxAge !== "" && Number(draft.minAge) > Number(draft.maxAge) ? "Must be ≥ minimum age" : null) : "0–120",
  };

  return (
    <div className="space-y-5">
      <PageHeader
        title="Synthetic patients"
        description="Browse generated cohorts. Monitoring views show only what was observed; simulated outcomes are kept on the patient page in a separate, collapsed retrospective section."
        actions={
          <Button variant={showGen ? "secondary" : "primary"} onClick={() => setShowGen((v) => !v)} icon={<Sparkles className="size-4" aria-hidden />} data-testid="open-generate">
            {showGen ? "Close" : "Generate cohort"}
          </Button>
        }
      />

      {(showGen || (cohorts.data && cohorts.data.total === 0)) && (
        <Card title="Generate a synthetic cohort" description="Parameters of the hand-parameterised simulator; validated by the backend.">
          <GenerateCohort
            onDone={(id) => {
              setShowGen(false);
              set({ cohort: id, q: "", min_age: "", max_age: "" });
            }}
          />
        </Card>
      )}

      {cohorts.error && <ErrorState error={cohorts.error} onRetry={() => void cohorts.refetch()} />}
      {cohorts.isPending && <Skeleton className="h-28" />}

      {cohortItems.length > 0 && (
        <Card title="Cohort">
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,320px)_minmax(0,1fr)]">
            <Field label="Selected cohort">
              {({ id }) => (
                <Select id={id} value={cohortId} onChange={(e) => set({ cohort: e.target.value })} data-testid="cohort-filter">
                  {cohortItems.map((c) => (
                    <option key={c.cohort_id} value={c.cohort_id}>
                      {c.name} · {c.n_patients} patients
                    </option>
                  ))}
                </Select>
              )}
            </Field>
            {cohort && (
              <dl className="grid grid-cols-2 gap-x-6 gap-y-1.5 text-[12.5px] sm:grid-cols-4">
                <div>
                  <dt className="text-ink-3">Patients</dt>
                  <dd className="font-medium text-ink tabular">{int(cohort.n_patients)}</dd>
                </div>
                <div>
                  <dt className="text-ink-3">Observations</dt>
                  <dd className="font-medium text-ink tabular">{int(cohort.n_observations)}</dd>
                </div>
                <div>
                  <dt className="text-ink-3">Created</dt>
                  <dd className="text-ink">{wallTime(cohort.created_at)}</dd>
                </div>
                <div>
                  <dt className="text-ink-3">Fingerprint</dt>
                  <dd>
                    <Mono>{shortHash(cohort.fingerprint)}</Mono>
                  </dd>
                </div>
                <div className="col-span-2 sm:col-span-4">
                  <dt className="text-ink-3">Generator</dt>
                  <dd className="text-ink-2">
                    seed {String(cohort.generator.seed ?? "—")} · deteriorating {pct(cohort.generator.deterioration_fraction as number, 0)} · missing {num(cohort.generator.missing_rate as number, 2)} · artifacts{" "}
                    {num(cohort.generator.abnormal_rate as number, 2)}
                  </dd>
                </div>
              </dl>
            )}
          </div>
          {cohort?.training_overlap && cohort.training_overlap.length > 0 && (
            <Notice tone="warn" className="mt-3">
              This cohort overlaps the data used to train: {cohort.training_overlap.join(", ")}. Model scores on it are in-sample and optimistic.
            </Notice>
          )}
        </Card>
      )}

      {cohortId && (
        <Card title="Patients">
          <form
            className="grid-cols-1 mb-4 grid gap-3 sm:grid-cols-[minmax(0,1fr)_120px_120px_auto]"
            aria-label="Patient filters"
            onSubmit={(e) => {
              e.preventDefault();
              if (draftErr.q || draftErr.min || draftErr.max) return;
              set({ q: draft.q.trim(), min_age: draft.minAge, max_age: draft.maxAge });
            }}
          >
            <Field label="Search patient ID" error={draftErr.q}>
              {({ id, describedBy, invalid }) => (
                <Input id={id} aria-describedby={describedBy} aria-invalid={invalid} value={draft.q} placeholder="e.g. 00012" onChange={(e) => setDraft({ ...draft, q: e.target.value })} data-testid="patient-search" />
              )}
            </Field>
            <Field label="Min age" error={draftErr.min}>
              {({ id, describedBy, invalid }) => (
                <Input id={id} aria-describedby={describedBy} aria-invalid={invalid} type="number" min={0} max={120} value={draft.minAge} onChange={(e) => setDraft({ ...draft, minAge: e.target.value })} />
              )}
            </Field>
            <Field label="Max age" error={draftErr.max}>
              {({ id, describedBy, invalid }) => (
                <Input id={id} aria-describedby={describedBy} aria-invalid={invalid} type="number" min={0} max={120} value={draft.maxAge} onChange={(e) => setDraft({ ...draft, maxAge: e.target.value })} />
              )}
            </Field>
            <div className="flex items-end gap-2">
              <Button type="submit" icon={<Search className="size-4" aria-hidden />}>
                Apply
              </Button>
              <Button
                type="button"
                variant="ghost"
                onClick={() => {
                  setDraft({ q: "", minAge: "", maxAge: "" });
                  set({ q: "", min_age: "", max_age: "" });
                }}
              >
                Clear
              </Button>
            </div>
          </form>
          {patients.error ? (
            <ErrorState error={patients.error} onRetry={() => void patients.refetch()} />
          ) : patients.data && patients.data.total === 0 ? (
            <EmptyState title="No patients match" icon={<Database className="size-5" />}>
              Adjust the search or age range.
            </EmptyState>
          ) : (
            <>
              <DataTable
                caption="Synthetic patients"
                rows={patients.data?.items ?? []}
                rowKey={(p) => p.patient_id}
                onRowClick={(p) => navigate(`/app/patients/${p.patient_id}?cohort=${cohortId}`)}
                rowLabel={(p) => `Open ${p.patient_id}`}
                empty={patients.isPending ? "Loading…" : undefined}
                columns={[
                  { key: "id", header: "Patient", cell: (p) => <span className="font-mono text-[12px] text-accent">{p.patient_id}</span>, sort: (p) => p.patient_id },
                  { key: "age", header: "Age", align: "right", cell: (p) => num(p.age, 0), sort: (p) => p.age },
                  { key: "n", header: "Observations", align: "right", cell: (p) => int(p.n_observations), sort: (p) => p.n_observations },
                  { key: "f", header: "First", cell: (p) => simTimeLong(p.first_timestamp), sort: (p) => p.first_timestamp },
                  { key: "l", header: "Last", cell: (p) => simTimeLong(p.last_timestamp), sort: (p) => p.last_timestamp },
                ]}
              />
              {patients.data && <Pagination total={patients.data.total} limit={PAGE} offset={offset} onChange={(o) => set({ offset: String(o) })} label="patients" />}
            </>
          )}
          <p className="mt-2 text-[12px] text-ink-3">
            <Badge>synthetic</Badge> Patients are fictional. Outcome labels are not listed here and cannot be used as a filter.
          </p>
        </Card>
      )}
    </div>
  );
}
