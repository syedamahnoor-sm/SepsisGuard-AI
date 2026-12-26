/** Session-wide alerts: counts from the session state, the most recent alerts, and a way to
 *  expand to every alert. A patient ID opens that patient's alert view. Acknowledging only
 *  records a review; it does not change model risk or anyone's condition. */
import { ArrowRight } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";

import type { useAlerts } from "../../api/hooks";
import type { Alert } from "../../api/types";
import { DataTable } from "../../components/ui/DataTable";
import { Badge, Button, Skeleton } from "../../components/ui/primitives";
import { RiskBadge } from "../../components/ui/RiskBadge";
import { EmptyState, ErrorState } from "../../components/ui/states";
import { humanize, int, pct, simTimeLong, wallTime } from "../../lib/format";
import type { AlertCounts } from "./shared";

const COMPACT = 5;

export function SessionAlerts({
  sid,
  now,
  counts,
  alerts,
  onAck,
  onOpenPatient,
}: {
  sid: string;
  /** Simulated clock shown on the page. Alerts after it are held back: patient reads advance
   *  the server clock while the replay runs, so the alert store can briefly be ahead. */
  now: string | null;
  counts: AlertCounts;
  alerts: ReturnType<typeof useAlerts>;
  onAck: (a: Alert) => void;
  onOpenPatient: (pid: string) => void;
}) {
  const [all, setAll] = useState(false);
  const items = [...(alerts.data?.items ?? [])].filter((a) => !now || a.observation_time <= now).sort((a, b) =>
    a.observation_time < b.observation_time ? 1 : a.observation_time > b.observation_time ? -1 : b.alert_id - a.alert_id,
  );
  const shown = all ? items : items.slice(0, COMPACT);
  const total = counts.total ?? 0;
  const open = counts.unacknowledged ?? 0;
  const byCat = Object.entries(counts.by_risk_category ?? {}).filter(([, v]) => v > 0);

  return (
    <section aria-labelledby="session-alerts-title" className="min-w-0 rounded-lg border border-line bg-surface shadow-xs" data-testid="session-alerts">
      <header className="flex flex-wrap items-start justify-between gap-2 px-4 pt-4 sm:px-5">
        <div className="min-w-0">
          <h2 id="session-alerts-title" className="font-display text-[15px] font-bold tracking-[-0.01em] text-ink">
            Session alerts
          </h2>
          <p className="mt-0.5 text-[12.5px] text-ink-3" data-testid="session-alert-counts">
            {int(total)} raised · <strong className="font-semibold text-ink-2">{int(open)} open</strong> · {int(total - open)} acknowledged
            {byCat.length > 0 && <> · {byCat.map(([k, v]) => `${humanize(k)} ${v}`).join(", ")}</>}
          </p>
        </div>
        <Link to={`/app/alerts?session=${sid}`} className="inline-flex items-center gap-1 text-[12.5px] font-medium text-accent hover:underline">
          Alerts page <ArrowRight className="size-3.5" aria-hidden />
        </Link>
      </header>
      <div className="p-4 pt-3 sm:px-5">
        {alerts.error ? (
          <ErrorState error={alerts.error} onRetry={() => void alerts.refetch()} compact />
        ) : alerts.isPending ? (
          <Skeleton className="h-32" label="Loading alerts" />
        ) : items.length === 0 ? (
          <EmptyState title="No alerts yet">An alert is raised when a patient&apos;s calibrated probability reaches the threshold, then suppressed for the cooldown.</EmptyState>
        ) : (
          <>
            <DataTable
              caption={all ? "All session alerts" : "Most recent session alerts"}
              dense
              rows={shown}
              rowKey={(a) => String(a.alert_id)}
              columns={[
                {
                  key: "t",
                  header: "Simulated time",
                  cell: (a) => <span className="tabular">{simTimeLong(a.observation_time)}</span>,
                  sort: all ? (a) => a.observation_time : undefined, // compact mode is newest-first only
                },
                {
                  key: "p",
                  header: "Patient",
                  sort: all ? (a) => a.patient_id : undefined,
                  cell: (a) => (
                    <button
                      type="button"
                      onClick={() => onOpenPatient(a.patient_id)}
                      className="inline-flex min-h-6 items-center rounded font-mono text-[12.5px] font-medium whitespace-nowrap text-accent hover:underline"
                      aria-label={`Open ${a.patient_id}'s alerts`}
                      data-testid="alert-open-patient"
                    >
                      {a.patient_id}
                    </button>
                  ),
                },
                {
                  key: "pr",
                  header: "Risk at alert",
                  cell: (a) => <RiskBadge category={a.risk_category} suffix={pct(a.probability)} />,
                  sort: all ? (a) => a.probability : undefined,
                },
                {
                  key: "s",
                  header: "Status",
                  cell: (a) =>
                    a.acknowledged_at ? (
                      <Badge tone="ok" title={a.acknowledged_note ? `Note: ${a.acknowledged_note}` : undefined}>
                        Acknowledged {wallTime(a.acknowledged_at)}
                        <span className="sr-only"> (real time)</span>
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
                        aria-label={`Acknowledge ${a.patient_id} alert at ${simTimeLong(a.observation_time)}`}
                        data-testid="ack-button"
                      >
                        Acknowledge
                      </Button>
                    ),
                },
              ]}
            />
            {items.length > COMPACT && (
              <Button size="sm" variant="ghost" className="mt-2" onClick={() => setAll((v) => !v)} aria-expanded={all} data-testid="alerts-toggle">
                {all ? "Show the most recent only" : `Show all ${items.length} alerts`}
              </Button>
            )}
            {(alerts.data?.total ?? 0) > items.length && (
              <p className="mt-2 text-[12px] text-ink-3">
                Showing the latest {int(items.length)} of {int(alerts.data?.total)}; the alerts page lists every one.
              </p>
            )}
          </>
        )}
      </div>
    </section>
  );
}
