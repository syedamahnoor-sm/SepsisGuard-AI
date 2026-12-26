import { ChevronDown, EyeOff } from "lucide-react";
import { useState } from "react";
import { Link, useParams, useSearchParams } from "react-router";

import { ApiError } from "../api/client";
import { useActiveModelId, useAlerts, useCohorts, usePatient, usePatientAnomalies, usePatientObservations, useSimulations } from "../api/hooks";
import { RiskTrendChart, VitalsChart } from "../components/charts/TimeSeries";
import { DataTable, Pagination } from "../components/ui/DataTable";
import { Tabs } from "../components/ui/overlay";
import { Badge, Card, KeyValues, Notice, PageHeader, Skeleton, Stat } from "../components/ui/primitives";
import { RiskBadge } from "../components/ui/RiskBadge";
import { EmptyState, ErrorState } from "../components/ui/states";
import { humanize, int, num, pct, simTimeLong } from "../lib/format";
import { SIGNALS, SIGNAL_BY_KEY } from "../lib/signals";
import { useQuery } from "@tanstack/react-query";
import { ep } from "../api/endpoints";

const PAGE = 24;

/** Risk history computed by the backend over the patient's full stored record. */
function RiskHistory({ pid, cohortId }: { pid: string; cohortId?: string }) {
  const modelId = useActiveModelId();
  const obsAll = usePatientObservations(pid, { cohort_id: cohortId, limit: 200, offset: 0 });
  const rows = obsAll.data?.items ?? [];
  const pred = useQuery({
    queryKey: ["patient-risk", pid, cohortId ?? "", modelId ?? "", rows.length],
    queryFn: () =>
      ep.predictHistory({
        patient_id: pid,
        model_id: modelId,
        output: "all",
        observations: rows.map(({ patient_id: _p, ...o }) => o),
      }),
    enabled: !!modelId && rows.length > 0,
    staleTime: Infinity,
    retry: false,
  });
  if (!modelId) return <EmptyState title="No model available">Run the bootstrap to train a model.</EmptyState>;
  if (obsAll.isPending || pred.isPending) return <Skeleton className="h-56" />;
  if (obsAll.error || pred.error) return <ErrorState error={obsAll.error ?? pred.error} compact />;
  const res = pred.data!.result;
  return (
    <div className="space-y-2">
      <RiskTrendChart title={`Model risk over the stored record (${modelId})`} points={res.predictions} threshold={pred.data!.model.threshold} brush />
      <p className="text-[12px] text-ink-3">
        Each point uses only observations up to that hour (causal features). Model {pred.data!.model.model_id} · version {pred.data!.model.version}.
        {res.warnings.length > 0 && ` ${res.warnings.join(" ")}`}
      </p>
    </div>
  );
}

export default function PatientDetail() {
  const { patientId = "" } = useParams();
  const [params] = useSearchParams();
  const cohortId = params.get("cohort") ?? undefined;
  // Malformed links never reach the API (it would reject them with a validation error).
  const valid = /^SYN-\d{5}$/.test(patientId) && (cohortId === undefined || /^coh-[0-9a-f]{12}$/.test(cohortId));
  const patient = usePatient(valid ? patientId : null, cohortId);
  const [offset, setOffset] = useState(0);
  const obs = usePatientObservations(valid ? patientId : null, { cohort_id: cohortId, limit: PAGE, offset });
  const allObs = usePatientObservations(valid ? patientId : null, { cohort_id: cohortId, limit: 200, offset: 0 });
  const anomalies = usePatientAnomalies(valid ? patientId : null, cohortId);
  const alertsQ = useAlerts({ patient_id: valid ? patientId : undefined, limit: 200, offset: 0 });
  // Synthetic IDs repeat across cohorts: keep only alerts from sessions over this patient's cohort.
  const sessions = useSimulations();
  const cohorts = useCohorts();
  const [tab, setTab] = useState<"vitals" | "table" | "anomalies">("vitals");
  const [showRetro, setShowRetro] = useState(false);
  const retroLabels = usePatientObservations(showRetro && valid ? patientId : null, { cohort_id: cohortId, limit: 200, offset: 0, include_labels: true });

  const back = (
    <Link to="/app/patients" className="inline-flex h-9 items-center rounded-md border border-line bg-surface px-3 text-[13px] font-medium text-ink hover:bg-surface-2">
      Browse synthetic patients
    </Link>
  );
  if (!valid)
    return (
      <>
        <PageHeader title="Patient link not valid" />
        <EmptyState title="This link does not name a synthetic patient" action={back}>
          Patient IDs look like SYN-00001, and the optional cohort parameter looks like coh- followed by 12 hexadecimal characters. Open a patient from the list instead.
        </EmptyState>
      </>
    );
  if (patient.error instanceof ApiError && patient.error.status === 404)
    return (
      <>
        <PageHeader title={patientId} />
        <EmptyState title="Patient not found" action={back}>
          {cohortId ? `No patient ${patientId} exists in cohort ${cohortId}. The cohort may have been deleted.` : `No patient ${patientId} exists in the default cohort.`}
        </EmptyState>
      </>
    );
  if (patient.error)
    return (
      <>
        <PageHeader title={patientId} />
        <ErrorState error={patient.error} onRetry={() => void patient.refetch()} />
      </>
    );
  if (!patient.data) return <Skeleton className="h-64" />;
  const p = patient.data;
  const sessionCohort = new Map((sessions.data?.items ?? []).map((x) => [x.session_id, x.cohort_id]));
  const alertItems = sessions.data ? (alertsQ.data?.items ?? []).filter((a) => sessionCohort.get(a.session_id) === p.cohort_id) : [];
  const alerts = { error: alertsQ.error ?? sessions.error, data: alertsQ.data && sessions.data ? { items: alertItems } : undefined };
  const horizon = (cohorts.data?.items.find((c) => c.cohort_id === p.cohort_id)?.generator as { prediction_horizon_hours?: number } | undefined)?.prediction_horizon_hours;
  const rows = allObs.data?.items ?? [];
  const latest = rows[rows.length - 1];

  return (
    <div className="space-y-5">
      <PageHeader
        title={p.patient_id}
        eyebrow={
          <Link to={`/app/patients?cohort=${p.cohort_id}`} className="hover:underline">
            ← Cohort {p.cohort_id}
          </Link>
        }
        description="Synthetic patient record. The sections above the retrospective panel use only observed data."
      />
      <section aria-label="Demographics" className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Age" value={num(p.age, 0)} hint="years (synthetic)" />
        <Stat label="Observations" value={int(p.n_observations)} hint="hourly rows" />
        <Stat label="Record start" value={<span className="text-[15px]">{simTimeLong(p.first_timestamp)}</span>} />
        <Stat label="Record end" value={<span className="text-[15px]">{simTimeLong(p.last_timestamp)}</span>} />
      </section>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,340px)]">
        <Card title="Latest observation">
          {latest ? (
            <KeyValues items={SIGNALS.map((s) => [`${s.label}`, latest[s.key] == null ? <span key={s.key} className="text-ink-3">not measured</span> : `${num(latest[s.key] as number, s.step < 1 ? 1 : 0)} ${s.unit}`])} />
          ) : (
            <Skeleton className="h-40" />
          )}
          {latest && <p className="mt-2 text-[12px] text-ink-3">At {simTimeLong(latest.timestamp)}</p>}
        </Card>
        <Card title="Missing data">
          <ul className="space-y-1.5 text-[12.5px]">
            {Object.entries(p.missing_fraction).map(([k, v]) => (
              <li key={k} className="flex items-center gap-2">
                <span className="w-36 truncate text-ink-2">{SIGNAL_BY_KEY[k as keyof typeof SIGNAL_BY_KEY]?.label ?? humanize(k)}</span>
                <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-surface-2" aria-hidden>
                  <span className="block h-full rounded-full bg-ink-3" style={{ width: `${Math.round(v * 100)}%` }} />
                </span>
                <span className="w-12 text-right text-ink tabular">{pct(v, 0)}</span>
              </li>
            ))}
          </ul>
        </Card>
      </div>

      <Card title="Observations">
        <Tabs
          label="Observation views"
          value={tab}
          onChange={setTab}
          tabs={[
            { value: "vitals", label: "Charts" },
            { value: "table", label: "Table" },
            { value: "anomalies", label: "Anomaly flags" },
          ]}
        >
          {tab === "vitals" &&
            (allObs.isPending ? (
              <Skeleton className="h-64" />
            ) : (
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                {[
                  [["heart_rate", "respiratory_rate"], "Heart and respiratory rate"],
                  [["systolic_bp", "diastolic_bp", "mean_arterial_pressure"], "Blood pressure"],
                  [["temperature"], "Temperature"],
                  [["oxygen_saturation"], "Oxygen saturation"],
                  [["lactate"], "Lactate (lab)"],
                  [["wbc_count"], "White cell count (lab)"],
                ].map(([keys, title]) => (
                  <VitalsChart
                    key={title as string}
                    title={title as string}
                    rows={rows}
                    height={180}
                    brush
                    series={(keys as string[]).map((k) => ({ key: k, label: SIGNAL_BY_KEY[k as keyof typeof SIGNAL_BY_KEY].label, unit: SIGNAL_BY_KEY[k as keyof typeof SIGNAL_BY_KEY].unit }))}
                    alertTimes={[]}
                  />
                ))}
              </div>
            ))}
          {tab === "table" && (
            <>
              <DataTable
                caption="Observation history"
                dense
                rows={obs.data?.items ?? []}
                rowKey={(r) => r.timestamp}
                columns={[
                  { key: "t", header: "Time", cell: (r) => simTimeLong(r.timestamp) },
                  ...SIGNALS.map((s) => ({
                    key: s.key,
                    header: <abbr title={`${s.label} (${s.unit})`}>{s.short}</abbr>,
                    align: "right" as const,
                    cell: (r: Record<string, unknown>) => (r[s.key] == null ? <span className="text-ink-3">—</span> : num(r[s.key] as number, s.step < 1 ? 1 : 0)),
                  })),
                ]}
              />
              {obs.data && <Pagination total={obs.data.total} limit={PAGE} offset={offset} onChange={setOffset} label="observations" />}
            </>
          )}
          {tab === "anomalies" &&
            (anomalies.error ? (
              <ErrorState error={anomalies.error} compact />
            ) : !anomalies.data ? (
              <Skeleton className="h-40" />
            ) : (
              <div className="space-y-3">
                <div className="flex flex-wrap gap-2 text-[12.5px]">
                  {Object.entries(anomalies.data.counts).map(([k, v]) => (
                    <Badge key={k} tone={k === "invalid_observation" ? "danger" : k === "statistical_anomaly" ? "warn" : "neutral"}>
                      {humanize(k)}: {v}
                    </Badge>
                  ))}
                </div>
                <DataTable
                  caption="Anomaly flags"
                  dense
                  rows={anomalies.data.rows.filter((r) => r.status !== "within_fences")}
                  rowKey={(r) => r.timestamp}
                  empty="Every observation is within the IQR fences fitted on training patients."
                  columns={[
                    { key: "t", header: "Time", cell: (r) => simTimeLong(r.timestamp), sort: (r) => r.timestamp },
                    { key: "s", header: "Flag", cell: (r) => <Badge tone={r.status === "invalid_observation" ? "danger" : "warn"}>{humanize(r.status)}</Badge> },
                    { key: "sc", header: "Score", align: "right", cell: (r) => num(r.score, 2), sort: (r) => r.score },
                    { key: "f", header: "Signals", cell: (r) => [...r.invalid_signals, ...r.flagged_signals].map((s) => SIGNAL_BY_KEY[s as keyof typeof SIGNAL_BY_KEY]?.short ?? s).join(", ") },
                  ]}
                />
                <p className="text-[12px] text-ink-3">{anomalies.data.note}</p>
              </div>
            ))}
        </Tabs>
      </Card>

      <Card title="Risk history">
        <RiskHistory pid={p.patient_id} cohortId={cohortId} />
      </Card>

      <Card title="Alert history" description="Alerts raised for this patient in monitoring sessions over its cohort">
        {alerts.error ? (
          <ErrorState error={alerts.error} compact />
        ) : (alerts.data?.items.length ?? 0) === 0 ? (
          <EmptyState title="No alerts for this patient">Alerts appear after a monitoring session includes this patient.</EmptyState>
        ) : (
          <DataTable
            caption="Patient alerts"
            dense
            rows={alerts.data!.items}
            rowKey={(a) => String(a.alert_id)}
            columns={[
              { key: "t", header: "Simulated time", cell: (a) => simTimeLong(a.observation_time), sort: (a) => a.observation_time },
              { key: "p", header: "Probability", align: "right", cell: (a) => pct(a.probability), sort: (a) => a.probability },
              { key: "c", header: "Category", cell: (a) => <RiskBadge category={a.risk_category} /> },
              { key: "s", header: "Session", cell: (a) => <span className="font-mono text-[11.5px]">{a.session_id}</span> },
              { key: "a", header: "Status", cell: (a) => (a.acknowledged_at ? <Badge tone="ok">Acknowledged</Badge> : <Badge tone="warn">Open</Badge>) },
            ]}
          />
        )}
      </Card>

      <section aria-labelledby="retro-h" className="rounded-lg border border-dashed border-line-strong bg-surface">
        <button
          type="button"
          className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left"
          aria-expanded={showRetro}
          aria-controls="retro-body"
          onClick={() => setShowRetro((v) => !v)}
          data-testid="retro-toggle"
        >
          <span>
            <span id="retro-h" className="flex items-center gap-2 text-[14px] font-semibold text-ink">
              <EyeOff className="size-4 text-ink-3" aria-hidden /> Retrospective simulation outcome
            </span>
            <span className="mt-0.5 block text-[12.5px] text-ink-3">
              Hidden by default. Simulator ground truth, never available to the model or to monitoring at prediction time.
            </span>
          </span>
          <ChevronDown className={`size-4 shrink-0 text-ink-3 transition-transform ${showRetro ? "rotate-180" : ""}`} aria-hidden />
        </button>
        {showRetro && (
          <div id="retro-body" className="space-y-3 border-t border-line px-4 py-3">
            <KeyValues
              items={[
                ["Simulated deterioration", p.retrospective.deteriorates ? "yes" : "no"],
                ["Simulated onset hour", p.retrospective.onset_hour == null ? "—" : String(p.retrospective.onset_hour)],
                ["Confounder type", p.retrospective.confounder_type ? humanize(p.retrospective.confounder_type) : "none"],
                [`Rows labelled positive (onset within ${horizon ?? "the prediction horizon"}${horizon ? " h" : ""})`, int(p.retrospective.n_positive_label_rows)],
                ["Injected measurement artifacts", int(p.retrospective.n_injected_artifacts)],
              ]}
            />
            {retroLabels.data?.retrospective?.labels && (
              <p className="text-[12.5px] text-ink-2">
                First positive label:{" "}
                {simTimeLong(retroLabels.data.retrospective.labels.find((l) => l.risk_label === 1)?.timestamp ?? null)}
              </p>
            )}
            <Notice tone="neutral">{p.retrospective.note}</Notice>
          </div>
        )}
      </section>
    </div>
  );
}
