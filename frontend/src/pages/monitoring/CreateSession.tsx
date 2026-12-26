/** Form that creates a monitoring session (paused at the start of the cohort's records). */
import { Plus } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";

import { useActiveModelId, useCohorts, useCreateSimulation, useLimits } from "../../api/hooks";
import { ModelSelect } from "../../components/domain/models";
import { Field, Input, Select } from "../../components/ui/forms";
import { useToast } from "../../components/ui/overlay";
import { Button, Skeleton } from "../../components/ui/primitives";
import { EmptyState, ErrorState } from "../../components/ui/states";
import { usePrefs } from "../../lib/prefs";

export const SPEEDS = [0.25, 0.5, 1, 2, 5, 10];

export function CreateSession({ onCreated }: { onCreated: (sid: string) => void }) {
  const { prefs } = usePrefs();
  const cohorts = useCohorts();
  const [cohortId, setCohortId] = useState("");
  const [modelId, setModelId] = useState<string | null>(null);
  const active = useActiveModelId(modelId);
  const [n, setN] = useState(String(prefs.simPatients));
  const limits = useLimits();
  const [step, setStep] = useState(String(prefs.simStepHours));
  const [speed, setSpeed] = useState(String(prefs.simSpeed));
  const [cooldown, setCooldown] = useState(String(prefs.simCooldownHours));
  const [threshold, setThreshold] = useState("");
  const create = useCreateSimulation();
  const { notify } = useToast();

  const items = cohorts.data?.items ?? [];
  const cid = cohortId || items[0]?.cohort_id || "";
  const nNum = Number(n);
  const maxPatients = limits.data?.limits.max_session_patients ?? 20;
  const thrNum = threshold.trim() === "" ? null : Number(threshold);
  const errors = {
    n: !Number.isInteger(nNum) || nNum < 1 || nNum > maxPatients ? `1–${maxPatients} patients` : null,
    threshold: thrNum !== null && (!Number.isFinite(thrNum) || thrNum <= 0 || thrNum >= 1) ? "Between 0 and 1, or blank for the model threshold" : null,
    cooldown: !(Number(cooldown) >= 0 && Number(cooldown) <= 48) ? "0–48 hours" : null,
  };
  const invalid = Object.values(errors).some(Boolean) || !cid || !active;

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    if (invalid) return;
    create.mutate(
      {
        cohort_id: cid,
        model_id: active,
        n_patients: nNum,
        step_hours: Number(step),
        speed: Number(speed),
        cooldown_hours: Number(cooldown),
        threshold: thrNum,
      },
      {
        onSuccess: (s) => {
          notify({
            tone: "ok",
            title: "Monitoring session created",
            body: `${s.patients.length} synthetic patients · paused at start`,
          });
          onCreated(s.session_id);
        },
      },
    );
  };

  if (cohorts.isPending) return <Skeleton className="h-40" />;
  if (cohorts.error) return <ErrorState error={cohorts.error} onRetry={() => void cohorts.refetch()} compact />;
  if (items.length === 0)
    return (
      <EmptyState
        title="No synthetic cohort yet"
        action={
          <Link to="/app/patients" className="rounded-md bg-accent px-3 py-2 text-[13px] font-medium text-on-accent">
            Generate a cohort
          </Link>
        }
      >
        A session replays a stored cohort. Generate one on the patients page or run the bootstrap.
      </EmptyState>
    );

  return (
    <form onSubmit={submit} className="space-y-3" aria-label="Create monitoring session" noValidate>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Field label="Cohort">
          {({ id }) => (
            <Select id={id} value={cid} onChange={(e) => setCohortId(e.target.value)} data-testid="cohort-select">
              {items.map((c) => (
                <option key={c.cohort_id} value={c.cohort_id}>
                  {c.name} · {c.n_patients} patients
                </option>
              ))}
            </Select>
          )}
        </Field>
        <ModelSelect value={active} onChange={setModelId} />
        <Field label="Patients" hint="First N patients of the cohort" error={errors.n}>
          {({ id, describedBy, invalid: inv }) => (
            <Input id={id} aria-describedby={describedBy} aria-invalid={inv} type="number" min={1} max={maxPatients} value={n} onChange={(e) => setN(e.target.value)} />
          )}
        </Field>
        <Field label="Hours per step">
          {({ id }) => (
            <Select id={id} value={step} onChange={(e) => setStep(e.target.value)}>
              {[1, 2, 3, 6].map((h) => (
                <option key={h} value={h}>
                  {h} h
                </option>
              ))}
            </Select>
          )}
        </Field>
        <Field label="Speed" hint="Simulated hours per real second while running">
          {({ id, describedBy }) => (
            <Select id={id} aria-describedby={describedBy} value={speed} onChange={(e) => setSpeed(e.target.value)}>
              {SPEEDS.map((s) => (
                <option key={s} value={s}>
                  {s} h/s
                </option>
              ))}
            </Select>
          )}
        </Field>
        <Field label="Alert cooldown (hours)" error={errors.cooldown}>
          {({ id, describedBy, invalid: inv }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              aria-invalid={inv}
              type="number"
              min={0}
              max={48}
              step={1}
              value={cooldown}
              onChange={(e) => setCooldown(e.target.value)}
            />
          )}
        </Field>
        <Field label="Alert threshold" optional hint="Blank uses the model's validation-derived threshold" error={errors.threshold} className="sm:col-span-2">
          {({ id, describedBy, invalid: inv }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              aria-invalid={inv}
              inputMode="decimal"
              placeholder="e.g. 0.20"
              value={threshold}
              onChange={(e) => setThreshold(e.target.value)}
            />
          )}
        </Field>
      </div>
      {create.error && <ErrorState error={create.error} compact />}
      <Button type="submit" disabled={invalid} loading={create.isPending} icon={<Plus className="size-4" aria-hidden />} data-testid="create-session">
        Create session
      </Button>
    </form>
  );
}
