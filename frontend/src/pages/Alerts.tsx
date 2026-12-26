import { BellRing } from "lucide-react";
import { useState } from "react";
import { Link, useSearchParams } from "react-router";

import { useAlerts, useSimulations, type AlertQuery } from "../api/hooks";
import type { Alert } from "../api/types";
import { AckDialog } from "../components/domain/AckDialog";
import { DataTable, Pagination } from "../components/ui/DataTable";
import { Field, Input, Select } from "../components/ui/forms";
import { Badge, Button, Card, Notice, PageHeader } from "../components/ui/primitives";
import { RiskBadge } from "../components/ui/RiskBadge";
import { EmptyState, ErrorState, RefreshHint } from "../components/ui/states";
import { pct, simTimeLong, wallTime } from "../lib/format";
import { usePrefs } from "../lib/prefs";

const PAGE = 25;
const PID = /^SYN-\d{5}$/;

export default function Alerts() {
  const [params, setParams] = useSearchParams();
  const sessions = useSimulations();
  const { prefs } = usePrefs();
  const [ack, setAck] = useState<Alert | null>(null);
  const [pidDraft, setPidDraft] = useState(params.get("patient") ?? "");

  const session = params.get("session") ?? "";
  const patient = params.get("patient") ?? "";
  const severity = params.get("severity") ?? "";
  const state = params.get("state") ?? "";
  const offset = Math.max(0, Number(params.get("offset") ?? 0) || 0);

  const q: AlertQuery = {
    session_id: session || undefined,
    patient_id: PID.test(patient) ? patient : undefined,
    risk_category: severity || undefined,
    acknowledged: state === "" ? undefined : state === "acknowledged",
    limit: PAGE,
    offset,
  };
  // Only sessions this list can show: the filtered one, or every running session.
  const runningIds = (sessions.data?.items ?? []).filter((s) => s.status === "running" && (!session || s.session_id === session)).map((s) => s.session_id);
  const anyRunning = runningIds.length > 0;
  const alerts = useAlerts(q, anyRunning, runningIds);

  const set = (k: string, v: string) => {
    const p = new URLSearchParams(params);
    if (v) p.set(k, v);
    else p.delete(k);
    if (k !== "offset") p.delete("offset");
    setParams(p, { replace: true });
  };
  const pidError = pidDraft && !PID.test(pidDraft) ? "Format SYN-00001" : null;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Alerts"
        description="Model risk alerts raised by monitoring sessions. An alert means a calibrated probability reached the session's threshold outside the cooldown window."
        actions={<RefreshHint fetching={alerts.isFetching} />}
      />
      <Card>
        <form
          className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5"
          aria-label="Alert filters"
          onSubmit={(e) => {
            e.preventDefault();
            if (!pidError) set("patient", pidDraft.trim());
          }}
        >
          <Field label="Session">
            {({ id }) => (
              <Select id={id} value={session} onChange={(e) => set("session", e.target.value)}>
                <option value="">All sessions</option>
                {sessions.data?.items.map((s) => (
                  <option key={s.session_id} value={s.session_id}>
                    {s.session_id}
                  </option>
                ))}
              </Select>
            )}
          </Field>
          <Field label="Patient ID" error={pidError}>
            {({ id, describedBy, invalid }) => (
              <Input
                id={id}
                aria-describedby={describedBy}
                aria-invalid={invalid}
                value={pidDraft}
                placeholder="SYN-00001"
                onChange={(e) => setPidDraft(e.target.value.toUpperCase())}
                onBlur={() => !pidError && set("patient", pidDraft.trim())}
              />
            )}
          </Field>
          <Field label="Severity">
            {({ id }) => (
              <Select id={id} value={severity} onChange={(e) => set("severity", e.target.value)} data-testid="severity-filter">
                <option value="">Any</option>
                <option value="high">High</option>
                <option value="moderate">Moderate</option>
                <option value="low">Low</option>
              </Select>
            )}
          </Field>
          <Field label="Status">
            {({ id }) => (
              <Select id={id} value={state} onChange={(e) => set("state", e.target.value)} data-testid="state-filter">
                <option value="">Any</option>
                <option value="open">Open</option>
                <option value="acknowledged">Acknowledged</option>
              </Select>
            )}
          </Field>
          <div className="flex items-end">
            <Button
              type="button"
              variant="ghost"
              onClick={() => {
                setPidDraft("");
                setParams({}, { replace: true });
              }}
            >
              Clear filters
            </Button>
          </div>
        </form>
      </Card>

      <Card
        title="Alert log"
        description={alerts.data ? `${alerts.data.total} matching alert${alerts.data.total === 1 ? "" : "s"}${anyRunning ? ` · refreshing every ${Math.max(prefs.pollIntervalMs, 2000) / 1000} s while a session runs` : ""}` : undefined}
      >
        {alerts.error ? (
          <ErrorState error={alerts.error} onRetry={() => void alerts.refetch()} />
        ) : alerts.data && alerts.data.total === 0 ? (
          <EmptyState
            title="No alerts match"
            icon={<BellRing className="size-5" />}
            action={
              <Link to="/app/monitoring" className="rounded-md bg-accent px-3 py-2 text-[13px] font-medium text-on-accent">
                Go to monitoring
              </Link>
            }
          >
            Alerts are created when a monitoring session advances and a patient's model risk crosses the threshold.
          </EmptyState>
        ) : (
          <>
            <DataTable
              caption="Model risk alerts"
              rows={alerts.data?.items ?? []}
              rowKey={(a) => String(a.alert_id)}
              empty={alerts.isPending ? "Loading…" : undefined}
              columns={[
                { key: "id", header: "#", cell: (a) => <span className="tabular text-ink-3">{a.alert_id}</span>, sort: (a) => a.alert_id },
                { key: "sev", header: "Severity", cell: (a) => <RiskBadge category={a.risk_category} />, sort: (a) => a.probability },
                {
                  key: "p",
                  header: "Patient",
                  cell: (a) => (
                    <Link to={`/app/monitoring?session=${a.session_id}&patient=${a.patient_id}`} className="font-mono text-[12px] text-accent hover:underline">
                      {a.patient_id}
                    </Link>
                  ),
                  sort: (a) => a.patient_id,
                },
                { key: "t", header: "Simulated time", cell: (a) => simTimeLong(a.observation_time), sort: (a) => a.observation_time },
                { key: "pr", header: "Probability", align: "right", cell: (a) => pct(a.probability), sort: (a) => a.probability },
                { key: "th", header: "Threshold", align: "right", cell: (a) => pct(a.threshold), sort: (a) => a.threshold },
                { key: "m", header: "Model / version", cell: (a) => <span className="font-mono text-[11.5px] text-ink-2">{a.model_id} · {a.model_version}</span> },
                { key: "s", header: "Session", cell: (a) => <span className="font-mono text-[11.5px] text-ink-3">{a.session_id}</span> },
                { key: "c", header: "Raised (wall clock)", cell: (a) => wallTime(a.created_at), sort: (a) => a.created_at },
                {
                  key: "ack",
                  header: "Status",
                  cell: (a) =>
                    a.acknowledged_at ? (
                      <span className="flex flex-col">
                        <Badge tone="ok">Acknowledged</Badge>
                        <span className="mt-0.5 text-[11px] text-ink-3">{wallTime(a.acknowledged_at)}</span>
                        {a.acknowledged_note && <span className="mt-0.5 max-w-[220px] truncate text-[11px] text-ink-2" title={a.acknowledged_note}>“{a.acknowledged_note}”</span>}
                      </span>
                    ) : (
                      <Button size="sm" variant="secondary" onClick={() => setAck(a)} data-testid="ack-button">
                        Acknowledge
                      </Button>
                    ),
                  sort: (a) => (a.acknowledged_at ? 1 : 0),
                },
              ]}
            />
            {alerts.data && <Pagination total={alerts.data.total} limit={PAGE} offset={offset} onChange={(o) => set("offset", String(o))} label="alerts" />}
          </>
        )}
      </Card>
      <Notice tone="neutral">Simulated model risk alerts from synthetic data. No real notifications are sent and nothing here is medical advice.</Notice>
      <AckDialog alert={ack} onClose={() => setAck(null)} />
    </div>
  );
}
