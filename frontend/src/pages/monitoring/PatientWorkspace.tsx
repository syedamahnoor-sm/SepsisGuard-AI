/**
 * Selected patient: what the model says now, how much has been revealed, and tabbed views
 * of the risk trend, vitals, laboratory values and this patient's alerts. All series are
 * fetched for the current simulated clock and filtered again here so nothing after it can
 * be drawn; every chart shares one simulated-time window that ends at the clock.
 */
import { BellRing, BrainCircuit } from "lucide-react";
import { forwardRef, useMemo, useState, type ReactNode } from "react";

import { useAlerts, useSessionExplain, useSessionPatient } from "../../api/hooks";
import type { Alert, SimulationState } from "../../api/types";
import { RiskTrendChart, toMs, VitalsChart, type TimeWindow } from "../../components/charts/TimeSeries";
import { ExplanationView } from "../../components/domain/Explanation";
import { DataTable } from "../../components/ui/DataTable";
import { Segmented } from "../../components/ui/forms";
import { Dialog, Tabs } from "../../components/ui/overlay";
import { Badge, Button, Skeleton } from "../../components/ui/primitives";
import { RiskBadge } from "../../components/ui/RiskBadge";
import { EmptyState, ErrorState } from "../../components/ui/states";
import { int, pct, simTime, simTimeLong, wallTime } from "../../lib/format";
import { SIGNAL_BY_KEY, type SignalKey } from "../../lib/signals";
import { PATIENT_STATUS, RANGES, thresholdOf, timeWindow, type DetailTab, type RangeKey, type SimPatient } from "./shared";

const VITALS: {
  keys: SignalKey[];
  title: string;
  domain?: [number, number];
}[] = [
  { keys: ["heart_rate"], title: "Heart rate" },
  { keys: ["respiratory_rate"], title: "Respiratory rate" },
  {
    keys: ["systolic_bp", "diastolic_bp", "mean_arterial_pressure"],
    title: "Blood pressure",
  },
  { keys: ["temperature"], title: "Temperature" },
  { keys: ["oxygen_saturation"], title: "Oxygen saturation" },
];
const LABS: { keys: SignalKey[]; title: string }[] = [
  { keys: ["lactate"], title: "Lactate" },
  { keys: ["wbc_count"], title: "White cell count" },
];
const CHART_H = 180;

type Props = {
  s: SimulationState;
  patient: SimPatient;
  tab: DetailTab;
  onTab: (t: DetailTab) => void;
  range: RangeKey;
  onRange: (r: RangeKey) => void;
  onAck: (a: Alert) => void;
};

export const PatientWorkspace = forwardRef<HTMLHeadingElement, Props>(function PatientWorkspace(
  { s, patient, tab, onTab, range, onRange, onAck },
  headingRef,
) {
  const pid = patient.patient_id;
  const now = s.current_time;
  const running = s.status === "running";
  const { obs, risk } = useSessionPatient(s.session_id, pid, now);
  const alerts = useAlerts({ session_id: s.session_id, patient_id: pid, limit: 200, offset: 0 }, running);
  const explain = useSessionExplain();
  const [showExplain, setShowExplain] = useState(false);
  const latest = patient.latest_prediction;
  const threshold = risk.data?.threshold ?? thresholdOf(s);

  const win: TimeWindow | undefined = useMemo(() => (now ? timeWindow(s.start_time, now, range) : undefined), [now, s.start_time, range]);
  // Required, not merely defensive: while the replay runs, each patient read advances the
  // server clock, so a response can run slightly ahead of the clock shown on screen.
  const notFuture = (t: string) => !now || t <= now;
  const inWin = (t: string) => !win || (toMs(t) >= win[0] && toMs(t) <= win[1]);
  const rows = (obs.data?.items ?? []).filter((r) => notFuture(r.timestamp) && inWin(r.timestamp));
  const points = (risk.data?.points ?? []).filter((p) => notFuture(p.timestamp) && inWin(p.timestamp));
  const myAlerts = (alerts.data?.items ?? []).filter((a) => a.patient_id === pid && notFuture(a.observation_time));
  const alertTimes = (risk.data?.alert_times ?? myAlerts.map((a) => a.observation_time)).filter((t) => notFuture(t) && inWin(t));
  const open = patient.n_unacknowledged_alerts;

  const tabs: { value: DetailTab; label: ReactNode }[] = [
    { value: "risk", label: "Risk trend" },
    { value: "vitals", label: "Vitals" },
    { value: "labs", label: "Laboratory" },
    {
      value: "alerts",
      label: (
        <span className="inline-flex items-center gap-1.5">
          Alerts
          {open > 0 && <span className="sr-only">, </span>}
          {open > 0 && (
            <span className="rounded-full bg-risk-high-soft px-1.5 text-[11px] font-semibold text-risk-high tabular">
              {open}
              <span className="sr-only"> open</span>
            </span>
          )}
        </span>
      ),
    },
  ];

  const windowBar = win && (
    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
      <Segmented label="Time window" size="sm" value={range} options={RANGES.map((r) => ({ value: r.value, label: r.label }))} onChange={onRange} />
      <p className="text-[12px] text-ink-3 tabular" data-testid="time-window">
        Simulated {simTime(new Date(win[0]).toISOString())} → {simTime(now)}
      </p>
    </div>
  );

  const body = () => {
    if (!now) return <EmptyState title="Replay not started">Start the replay or step it to reveal the first hour of observations.</EmptyState>;
    if (tab === "alerts") return <PatientAlerts alerts={alerts} rows={myAlerts} onAck={onAck} />;
    if (obs.error) return <ErrorState error={obs.error} onRetry={() => void obs.refetch()} />;
    if (risk.error) return <ErrorState error={risk.error} onRetry={() => void risk.refetch()} />;
    if (obs.isPending || risk.isPending) return <Skeleton className="h-72" label="Loading revealed data" />;
    const truncated = (obs.data?.total ?? 0) > (obs.data?.items.length ?? 0);
    const chart = (keys: SignalKey[], title: string, domain?: [number, number]) => (
      <VitalsChart
        key={title}
        title={title}
        rows={rows}
        series={keys.map((k) => ({
          key: k,
          label: SIGNAL_BY_KEY[k].label,
          unit: SIGNAL_BY_KEY[k].unit,
        }))}
        alertTimes={alertTimes}
        now={now}
        window={win}
        height={CHART_H}
        domain={domain}
        showLatest
      />
    );
    return (
      <>
        {windowBar}
        {tab === "risk" && (
          <>
            <RiskTrendChart
              points={points}
              threshold={threshold}
              alertTimes={alertTimes}
              now={now}
              window={win}
              height={260}
              title="Model risk over simulated time"
              emptyText={
                patient.n_revealed_observations === 0
                  ? "No model prediction yet: no observation has been revealed for this patient."
                  : "No model prediction in this time window. This patient's stored record ended earlier; choose All to see it."
              }
            />
            <p className="mt-2 text-[12px] text-ink-3">
              Calibrated probability from <span className="font-mono">{String(s.model.model_id)}</span>, scored only on observations revealed up to the simulated clock. The dashed
              line is this session&apos;s alert threshold ({pct(threshold)}); red dots mark alerts.
            </p>
          </>
        )}
        {tab === "vitals" && <div className="grid grid-cols-1 gap-x-6 gap-y-5 @3xl:grid-cols-2">{VITALS.map((v) => chart(v.keys, v.title, v.domain))}</div>}
        {tab === "labs" && <div className="grid grid-cols-1 gap-x-6 gap-y-5 @3xl:grid-cols-2">{LABS.map((v) => chart(v.keys, v.title))}</div>}
        {tab !== "risk" && (
          <p className="mt-3 text-[12px] text-ink-3">
            {tab === "labs" ? "Laboratory values are measured intermittently. " : ""}
            Gaps mean the value was not measured at that hour; they are never interpolated. Dashed red lines mark alerts; times are simulated (DD/MM HH:mm).
          </p>
        )}
        {truncated && (
          <p className="mt-2 text-[12px] text-ink-3">
            Showing the latest {int(obs.data?.items.length)} of {int(obs.data?.total)} revealed observations.
          </p>
        )}
      </>
    );
  };

  return (
    <section aria-labelledby="patient-title" className="@container min-w-0 scroll-mt-32 rounded-lg border border-line bg-surface shadow-xs" data-testid="patient-panel" data-patient={pid}>
      <div className="px-4 pt-4 sm:px-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="text-[11.5px] font-semibold tracking-[0.06em] text-ink-3 uppercase">Selected synthetic patient</p>
            <h2 id="patient-title" ref={headingRef} tabIndex={-1} className="mt-0.5 inline-block font-mono text-[18px] font-bold text-ink focus-visible:outline-offset-4">
              {pid}
            </h2>
            <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[13px]" data-testid="patient-risk">
              {latest ? (
                <>
                  <RiskBadge category={latest.risk_category} className="text-[12.5px]" />
                  <span className="font-display text-[20px] leading-none font-bold text-ink tabular">{pct(latest.probability)}</span>
                  <span className="text-ink-3">model risk</span>
                </>
              ) : (
                <span className="text-ink-3">Not yet scored: no observation revealed.</span>
              )}
            </div>
          </div>
          <Button
            variant="secondary"
            icon={<BrainCircuit className="size-4" aria-hidden />}
            loading={explain.isPending}
            onClick={() => explain.mutate({ sid: s.session_id, pid }, { onSuccess: () => setShowExplain(true) })}
            disabled={!latest || !now}
            title={!latest ? "Available once an observation has been revealed" : undefined}
            data-testid="sim-explain"
          >
            Explain current risk
          </Button>
        </div>
        <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-2.5 border-t border-line pt-3 text-[12.5px] @xl:grid-cols-4" data-testid="patient-meta">
          <div className="min-w-0">
            <dt className="text-ink-3">Latest observation</dt>
            <dd className="font-semibold text-ink tabular">{patient.latest_observation ? simTimeLong(String(patient.latest_observation.timestamp)) : "None yet"}</dd>
          </div>
          <div className="min-w-0">
            <dt className="text-ink-3">Revealed hours</dt>
            <dd className="font-semibold text-ink tabular">{int(patient.n_revealed_observations)}</dd>
          </div>
          <div className="min-w-0">
            <dt className="text-ink-3">Record</dt>
            <dd className="font-semibold text-ink">{PATIENT_STATUS[patient.status] ?? patient.status}</dd>
          </div>
          <div className="min-w-0">
            <dt className="text-ink-3">Alerts</dt>
            <dd className="font-semibold text-ink tabular">
              {open} open <span className="font-normal text-ink-3">of {patient.n_alerts}</span>
            </dd>
          </div>
        </dl>
        {patient.status === "record_ended" && latest && (
          <p className="mt-2 text-[12px] text-ink-3">This patient&apos;s stored record ended before the simulated clock, so the risk shown is from the last stored observation.</p>
        )}
        {explain.error && (
          <div className="mt-3">
            <ErrorState error={explain.error} compact />
          </div>
        )}
      </div>
      <div className="px-4 pt-4 pb-4 sm:px-5">
        <Tabs label={`Views for ${pid}`} tabs={tabs} value={tab} onChange={onTab}>
          {body()}
        </Tabs>
      </div>
      <Dialog
        open={showExplain && !!explain.data}
        onClose={() => setShowExplain(false)}
        // The server explains the latest revealed observation; its own timestamp is shown, so
        // the title stays right even if the replay moved while the request was in flight.
        title={`Explanation · ${pid} at ${simTimeLong(explain.data?.timestamp)} (simulated)`}
        wide
      >
        {explain.data && <ExplanationView e={explain.data} compact />}
      </Dialog>
    </section>
  );
});

function PatientAlerts({ alerts, rows, onAck }: { alerts: ReturnType<typeof useAlerts>; rows: Alert[]; onAck: (a: Alert) => void }) {
  if (alerts.error) return <ErrorState error={alerts.error} onRetry={() => void alerts.refetch()} compact />;
  if (alerts.isPending) return <Skeleton className="h-32" label="Loading alerts" />;
  return (
    <div data-testid="patient-alerts">
      <p className="mb-3 text-[12.5px] text-ink-3">
        An alert is raised when the model&apos;s probability reaches the threshold, then suppressed for the cooldown. Acknowledging records that the alert was reviewed; it does not
        change the model&apos;s risk or the patient&apos;s condition.
      </p>
      <DataTable
        caption="Alerts for this patient"
        dense
        rows={rows}
        rowKey={(a) => String(a.alert_id)}
        initialSort={{ key: "t", dir: "desc" }}
        empty={<EmptyState title="No alerts for this patient">The model&apos;s risk has not reached the threshold at any revealed hour.</EmptyState>}
        columns={[
          {
            key: "t",
            header: "Simulated time",
            cell: (a) => <span className="tabular">{simTimeLong(a.observation_time)}</span>,
            sort: (a) => a.observation_time,
          },
          {
            key: "pr",
            header: "Risk at alert",
            cell: (a) => <RiskBadge category={a.risk_category} suffix={pct(a.probability)} />,
            sort: (a) => a.probability,
          },
          {
            key: "s",
            header: "Status",
            cell: (a) =>
              a.acknowledged_at ? (
                <Badge tone="ok" title={a.acknowledged_note ? `Note: ${a.acknowledged_note}` : undefined}>
                  Acknowledged {wallTime(a.acknowledged_at)}
                  <span className="sr-only">
                    {" "}
                    (real time)
                    {a.acknowledged_note ? `, note: ${a.acknowledged_note}` : ""}
                  </span>
                </Badge>
              ) : (
                <Badge tone="warn">Open</Badge>
              ),
          },
          {
            key: "x",
            header: <span className="sr-only">Action</span>,
            cell: (a) =>
              a.acknowledged_at ? null : (
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => onAck(a)}
                  icon={<BellRing className="size-3.5 text-risk-high" aria-hidden />}
                  aria-label={`Acknowledge alert at ${simTimeLong(a.observation_time)}`}
                  data-testid="patient-ack-button"
                >
                  Acknowledge
                </Button>
              ),
          },
        ]}
      />
    </div>
  );
}
