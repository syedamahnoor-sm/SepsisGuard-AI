import { useQueryClient } from "@tanstack/react-query";
import { RefreshCw, RotateCcw, Save } from "lucide-react";
import { useState } from "react";

import { validateApiBase } from "../api/client";
import { useCohorts, useHealth, useLimits, usePreferences, useRefreshServer, useSetPreferences } from "../api/hooks";
import { ModelSelect } from "../components/domain/models";
import { Checkbox, Field, Input, Segmented, Select } from "../components/ui/forms";
import { useToast } from "../components/ui/overlay";
import { Badge, Button, Card, KeyValues, Notice, PageHeader, Skeleton } from "../components/ui/primitives";
import { ErrorState } from "../components/ui/states";
import { humanize, int } from "../lib/format";
import { PREFS_KEY, usePrefs, type ThemePref } from "../lib/prefs";

function ServerPreferences() {
  const prefs = usePreferences();
  const cohorts = useCohorts();
  const set = useSetPreferences();
  const { notify } = useToast();
  if (prefs.isPending) return <Skeleton className="h-28" />;
  if (prefs.error) return <ErrorState error={prefs.error} compact />;
  const save = (patch: Parameters<typeof set.mutate>[0]) =>
    set.mutate({ ...prefs.data, ...patch }, { onSuccess: () => notify({ tone: "ok", title: "Backend preference saved" }) });
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
      <ModelSelect label="Selected model (used when a request names no model)" value={prefs.data.selected_model_id ?? null} onChange={(id) => save({ selected_model_id: id })} />
      <Field label="Default cohort">
        {({ id }) => (
          <Select id={id} value={prefs.data.default_cohort_id ?? ""} onChange={(e) => save({ default_cohort_id: e.target.value || null })}>
            <option value="">Most recent</option>
            {(cohorts.data?.items ?? []).map((c) => (
              <option key={c.cohort_id} value={c.cohort_id}>
                {c.name} ({c.cohort_id})
              </option>
            ))}
          </Select>
        )}
      </Field>
      {set.error && <ErrorState error={set.error} compact className="sm:col-span-2" />}
    </div>
  );
}

export default function Settings() {
  const { prefs, setPrefs, resetPrefs } = usePrefs();
  const qc = useQueryClient();
  const health = useHealth();
  const limits = useLimits();
  const refresh = useRefreshServer();
  const { notify } = useToast();
  const [base, setBase] = useState(prefs.apiBase);
  const baseOk = validateApiBase(base);

  const num = (k: "pollIntervalMs" | "simPatients" | "simSpeed" | "simStepHours" | "simCooldownHours", v: string) => {
    const n = Number(v);
    if (Number.isFinite(n)) setPrefs({ [k]: n });
  };

  return (
    <div className="space-y-5">
      <PageHeader title="Settings" description="Display preferences are stored only in this browser (localStorage). Backend preferences are stored in the local backend database." />

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Appearance">
          <div className="space-y-4">
            <Segmented<ThemePref>
              label="Theme"
              value={prefs.theme}
              onChange={(t) => setPrefs({ theme: t })}
              options={[
                { value: "light", label: "Light" },
                { value: "dark", label: "Dark" },
                { value: "system", label: "System" },
              ]}
            />
            <Checkbox label="Show chart grid lines" checked={prefs.chartGrid} onChange={(v) => setPrefs({ chartGrid: v })} />
            <Checkbox label="Animate charts" hint="Animations are always off when your system asks for reduced motion." checked={prefs.chartAnimation} onChange={(v) => setPrefs({ chartAnimation: v })} />
          </div>
        </Card>
        <Card title="Backend preferences">
          <ServerPreferences />
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Simulation defaults" description="Pre-filled when you create a monitoring session">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <Field label="Patients per session" hint="1–20">
              {({ id, describedBy }) => <Input id={id} aria-describedby={describedBy} type="number" min={1} max={20} value={prefs.simPatients} onChange={(e) => num("simPatients", e.target.value)} />}
            </Field>
            <Field label="Speed (simulated h per second)">
              {({ id }) => (
                <Select id={id} value={String(prefs.simSpeed)} onChange={(e) => num("simSpeed", e.target.value)}>
                  {[0.25, 0.5, 1, 2, 5, 10].map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </Select>
              )}
            </Field>
            <Field label="Hours per step">
              {({ id }) => (
                <Select id={id} value={String(prefs.simStepHours)} onChange={(e) => num("simStepHours", e.target.value)}>
                  {[1, 2, 3, 6].map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </Select>
              )}
            </Field>
            <Field label="Alert cooldown (hours)" hint="0–48">
              {({ id, describedBy }) => <Input id={id} aria-describedby={describedBy} type="number" min={0} max={48} value={prefs.simCooldownHours} onChange={(e) => num("simCooldownHours", e.target.value)} />}
            </Field>
            <Field label="Polling interval while running" hint="How often the page asks the backend for the simulation state">
              {({ id, describedBy }) => (
                <Select id={id} aria-describedby={describedBy} value={String(prefs.pollIntervalMs)} onChange={(e) => num("pollIntervalMs", e.target.value)}>
                  {[1000, 2000, 3000, 5000, 10000].map((s) => (
                    <option key={s} value={s}>
                      {s / 1000} s
                    </option>
                  ))}
                </Select>
              )}
            </Field>
          </div>
          <Notice tone="neutral" className="mt-3">
            Alert thresholds are set per session when it is created; leaving it blank uses the model's validation-derived threshold. The backend has no global threshold setting.
          </Notice>
        </Card>

        <Card title="Connection" id="connection">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-[13px]">
              <span className="text-ink-2">Status:</span>
              {health.error ? <Badge tone="danger">Unreachable</Badge> : health.data ? <Badge tone="ok">{humanize(health.data.status)}</Badge> : <Badge>Checking…</Badge>}
              {health.data && <span className="text-ink-3">backend version {health.data.version} · base {prefs.apiBase}</span>}
            </div>
            <form
              className="flex flex-wrap items-end gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                if (!baseOk) return;
                setPrefs({ apiBase: baseOk });
                window.setTimeout(() => void qc.invalidateQueries(), 0);
                notify({ tone: "info", title: "API address updated", body: baseOk });
              }}
            >
              <Field label="API base" className="min-w-[240px] flex-1" hint="Use the default /api/v1 (proxied by the dev and preview servers). A direct loopback URL such as http://127.0.0.1:8000/api/v1 also works, but only if this page's origin is in the backend's SEPSIS_API_CORS_ORIGINS (by default only the :5173 dev origins are)." error={baseOk ? null : "Only same-origin paths or localhost / 127.0.0.1 / [::1] URLs are allowed"}>
                {({ id, describedBy, invalid }) => <Input id={id} aria-describedby={describedBy} aria-invalid={invalid} value={base} onChange={(e) => setBase(e.target.value)} data-testid="api-base" />}
              </Field>
              <Button type="submit" disabled={!baseOk} icon={<Save className="size-4" aria-hidden />} data-testid="api-base-save">
                Apply
              </Button>
              <Button
                type="button"
                variant="ghost"
                onClick={() => {
                  setBase("/api/v1");
                  setPrefs({ apiBase: "/api/v1" });
                  window.setTimeout(() => void qc.invalidateQueries(), 0);
                }}
              >
                Default
              </Button>
            </form>
            <div className="flex flex-wrap gap-2">
              <Button
                variant="secondary"
                loading={refresh.isPending}
                icon={<RefreshCw className="size-4" aria-hidden />}
                onClick={() => refresh.mutate(undefined, { onSuccess: () => notify({ tone: "ok", title: "Backend registries reloaded" }) })}
              >
                Reload models and reports
              </Button>
            </div>
            {refresh.error && <ErrorState error={refresh.error} compact />}
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Backend limits" description="Enforced by the backend; forms use them for validation">
          {limits.error ? (
            <ErrorState error={limits.error} compact />
          ) : limits.data ? (
            <KeyValues items={Object.entries(limits.data.limits).map(([k, v]) => [humanize(k), int(v)])} />
          ) : (
            <Skeleton className="h-40" />
          )}
        </Card>
        <Card title="Local data">
          <p className="text-[13px] text-ink-2">
            This browser stores one entry, <code className="font-mono text-[12px]">{PREFS_KEY}</code>, holding only the display and simulation preferences above. No patient data, credentials or history are stored in the browser.
          </p>
          <Button
            className="mt-3"
            variant="secondary"
            icon={<RotateCcw className="size-4" aria-hidden />}
            onClick={() => {
              resetPrefs();
              setBase("/api/v1");
              notify({ tone: "info", title: "Local preferences reset" });
            }}
          >
            Reset local preferences
          </Button>
        </Card>
      </div>
    </div>
  );
}
