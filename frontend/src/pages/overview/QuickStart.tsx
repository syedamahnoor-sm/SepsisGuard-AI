/** Create a monitoring session from the Overview. It uses the same mutation and backend
 *  defaults as Patient monitoring; nothing is created until the user submits. */
import { Plus } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";

import { useActiveModelId, useCohorts, useCreateSimulation, useLimits } from "../../api/hooks";
import { ModelSelect } from "../../components/domain/models";
import { Field, Input, Select } from "../../components/ui/forms";
import { useToast } from "../../components/ui/overlay";
import { Button, buttonClass, Skeleton } from "../../components/ui/primitives";
import { ErrorState } from "../../components/ui/states";
import { usePrefs } from "../../lib/prefs";

export function QuickStart({ onCreated }: { onCreated: (sid: string) => void }) {
  const { prefs } = usePrefs();
  const cohorts = useCohorts();
  const limits = useLimits();
  const create = useCreateSimulation();
  const { notify } = useToast();
  const [cohortId, setCohortId] = useState("");
  const [modelId, setModelId] = useState<string | null>(null);
  const model = useActiveModelId(modelId);
  const [n, setN] = useState(String(prefs.simPatients));

  const items = cohorts.data?.items ?? [];
  const cid = cohortId || items[0]?.cohort_id || "";
  const maxPatients = limits.data?.limits.max_session_patients ?? 20;
  const nNum = Number(n);
  const nError = !Number.isInteger(nNum) || nNum < 1 || nNum > maxPatients ? `Between 1 and ${maxPatients} patients` : null;
  const invalid = !!nError || !cid || !model;

  if (cohorts.isPending) return <Skeleton className="h-48" label="Loading cohorts" />;
  if (cohorts.error) return <ErrorState error={cohorts.error} onRetry={() => void cohorts.refetch()} compact />;
  if (items.length === 0)
    return (
      <div className="text-[13.5px] text-ink-2">
        <p className="font-semibold text-ink">No synthetic cohort yet</p>
        <p className="mt-1">A session replays a stored cohort. Generate one first, or run the bootstrap.</p>
        <Link to="/app/patients" className={buttonClass("primary", "md", "mt-4")}>
          Generate a cohort
        </Link>
      </div>
    );

  return (
    <form
      aria-label="Start a monitoring session"
      noValidate
      onSubmit={(e) => {
        e.preventDefault();
        if (invalid) return;
        create.mutate(
          {
            cohort_id: cid,
            model_id: model,
            n_patients: nNum,
            step_hours: prefs.simStepHours,
            speed: prefs.simSpeed,
            cooldown_hours: prefs.simCooldownHours,
            threshold: null,
          },
          {
            onSuccess: (s) => {
              notify({ tone: "ok", title: "Monitoring session created", body: `${s.patients.length} synthetic patients · paused at the start` });
              onCreated(s.session_id);
            },
          },
        );
      }}
      // Container query: the form adapts to the width it is given (onboarding column,
      // full-width panel or phone), not to the viewport.
      className="@container"
    >
      <div className="grid grid-cols-1 gap-4 @md:grid-cols-[minmax(0,1fr)_7.5rem]">
        <Field label="Synthetic cohort" className="@md:col-span-2">
          {({ id }) => {
            const sel = items.find((c) => c.cohort_id === cid);
            return (
              <Select id={id} value={cid} onChange={(e) => setCohortId(e.target.value)} data-testid="qs-cohort" title={sel ? `${sel.name} · ${sel.n_patients} patients` : undefined}>
                {items.map((c) => (
                  <option key={c.cohort_id} value={c.cohort_id}>
                    {c.n_patients} patients · {c.name}
                  </option>
                ))}
              </Select>
            );
          }}
        </Field>
        <ModelSelect value={model} onChange={setModelId} />
        <Field label="Patients" hint={`Up to ${maxPatients}`} error={nError}>
          {({ id, describedBy, invalid: inv }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              aria-invalid={inv}
              type="number"
              inputMode="numeric"
              min={1}
              max={maxPatients}
              value={n}
              onChange={(e) => setN(e.target.value)}
              data-testid="qs-patients"
            />
          )}
        </Field>
      </div>
      {create.error && <ErrorState error={create.error} compact className="mt-4" />}
      <Button
        type="submit"
        variant="primary"
        disabled={invalid}
        loading={create.isPending}
        icon={<Plus className="size-4" aria-hidden />}
        className="mt-5 h-10 w-full px-4 @md:w-auto"
        data-testid="qs-create"
      >
        Create monitoring session
      </Button>
      <p className="mt-4 text-[12.5px] leading-relaxed text-ink-3">
        Sessions start paused before the first hour; nothing is revealed until you start or step. Alerts use the model's own validation
        threshold, a {prefs.simCooldownHours} h cooldown and {prefs.simStepHours} h per step. Every option is in{" "}
        <Link to="/app/monitoring" className="font-medium text-accent underline-offset-4 hover:underline">
          Patient monitoring
        </Link>
        .
      </p>
    </form>
  );
}
