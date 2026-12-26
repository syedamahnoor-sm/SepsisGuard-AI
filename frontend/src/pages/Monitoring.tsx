/**
 * Simulated monitoring workspace. The backend owns the clock: while a session runs, each
 * read advances it by elapsed wall time x speed, and only observations at or before
 * current_time are returned. The page polls only while the session is running and the tab
 * is visible, and never requests or draws anything after current_time.
 *
 * Workflow: choose a session -> control the replay -> find patients by risk -> inspect one
 * -> explain its risk -> review alerts. Layout follows the workspace's own width (container
 * queries), not the viewport: a roster beside the patient when there is room, otherwise a
 * roster view and a patient view with "Back to patients". Session, patient and view live in
 * the URL, so they survive navigation and reloads.
 */
import { Activity, Plus } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router";

import { useAlerts, useSimulation, useSimulations } from "../api/hooks";
import type { Alert } from "../api/types";
import { AckDialog } from "../components/domain/AckDialog";
import { Button, Card, Notice, PageHeader, Skeleton, cx } from "../components/ui/primitives";
import { EmptyState, ErrorState } from "../components/ui/states";
import { humanize, simTime } from "../lib/format";
import { CreateSession } from "./monitoring/CreateSession";
import { PatientWorkspace } from "./monitoring/PatientWorkspace";
import { Roster } from "./monitoring/Roster";
import { SessionAlerts } from "./monitoring/SessionAlerts";
import { ReplayBar, RiskSummary, SessionPanel } from "./monitoring/SessionPanel";
import { alertCountsOf, patientsOf, riskCounts, type DetailTab, type RangeKey, type RiskFilter } from "./monitoring/shared";

/** History state marking a patient view opened from the roster (so Back can pop it). */
type PaneState = { monitoringPane?: true } | null;

export default function Monitoring() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const location = useLocation();
  const sessions = useSimulations();
  const sid = params.get("session") ?? sessions.data?.items[0]?.session_id ?? null;
  const sim = useSimulation(sid);
  const s = sim.data && sim.data.session_id === sid ? sim.data : undefined;
  const running = s?.status === "running";
  const alerts = useAlerts({ session_id: sid ?? undefined, limit: 200, offset: 0 }, running);
  const [ack, setAck] = useState<Alert | null>(null);
  const [creating, setCreating] = useState(false);
  const [tab, setTab] = useState<DetailTab>("risk");
  const [range, setRange] = useState<RangeKey>("24");
  const [query, setQuery] = useState("");
  const [risk, setRisk] = useState<RiskFilter>("all");

  const patients = s ? patientsOf(s) : [];
  const counts = riskCounts(patients);
  const alertCounts = s ? alertCountsOf(s) : {};
  const pidParam = params.get("patient");
  const pid = pidParam && patients.some((p) => p.patient_id === pidParam) ? pidParam : null;
  const patient = patients.find((p) => p.patient_id === pid) ?? null;
  const pane = params.get("pane") === "patient" && patient ? "patient" : "roster";

  // Probe whose CSS display says whether the workspace is in single-pane mode (it is hidden
  // once the container is wide enough for the split), so behaviour follows the layout.
  const probe = useRef<HTMLSpanElement>(null);
  const singlePane = () => !probe.current || getComputedStyle(probe.current).display !== "none";
  const heading = useRef<HTMLHeadingElement>(null);
  const rosterRef = useRef<HTMLDivElement>(null);

  const select = (next: Record<string, string | null>, opts: { push?: boolean; state?: PaneState } = {}) => {
    const p = new URLSearchParams(params);
    for (const [k, v] of Object.entries(next)) {
      if (v === null) p.delete(k);
      else p.set(k, v);
    }
    setParams(p, { replace: !opts.push, state: opts.state ?? null });
  };

  // First arrival without a patient: select the highest-risk patient once and record it in
  // the URL, so the selection never drifts as the clock moves or the roster is re-sorted.
  const firstPick = patients.length ? [...patients].sort((a, b) => (b.latest_prediction?.probability ?? -1) - (a.latest_prediction?.probability ?? -1))[0]!.patient_id : null;
  // The default session is recorded the same way, so a newer session created elsewhere
  // never replaces the one being watched.
  const sessionParam = params.get("session");
  useEffect(() => {
    if (!s) return;
    const next: Record<string, string> = {};
    if (!sessionParam) next.session = s.session_id;
    if (!pid && firstPick) next.patient = firstPick;
    if (Object.keys(next).length) select(next);
  }, [s?.session_id, sessionParam, pid, firstPick]); // eslint-disable-line react-hooks/exhaustive-deps

  const openPatient = (id: string, then?: DetailTab) => {
    if (then) setTab(then);
    if (singlePane()) {
      // Record the new selection on the roster entry first, then push the patient view, so
      // Back (or the device back button) returns to the roster with this patient selected.
      const rosterParams = new URLSearchParams(params);
      rosterParams.set("patient", id);
      rosterParams.delete("pane");
      const detailParams = new URLSearchParams(rosterParams);
      detailParams.set("pane", "patient");
      void navigate({ search: `?${rosterParams}` }, { replace: true });
      void navigate({ search: `?${detailParams}` }, { state: { monitoringPane: true } satisfies PaneState });
    } else select({ patient: id, pane: null });
  };
  const backToRoster = () => {
    if ((location.state as PaneState)?.monitoringPane) void navigate(-1);
    else select({ pane: null });
  };

  // Focus follows the view switch in single-pane mode: the patient heading on entry, the
  // selected roster row on return.
  const prevPane = useRef(pane);
  useEffect(() => {
    if (prevPane.current === pane) return;
    prevPane.current = pane;
    if (!singlePane()) return;
    if (pane === "patient") {
      heading.current?.focus({ preventScroll: true });
      heading.current?.closest("section")?.scrollIntoView?.({ block: "start" });
    } else {
      rosterRef.current?.querySelector<HTMLElement>('tr[aria-current="true"]')?.focus();
    }
  }, [pane]);

  const openFromAlert = (id: string) => {
    openPatient(id, "alerts");
    if (!singlePane()) {
      requestAnimationFrame(() => {
        heading.current?.closest("section")?.scrollIntoView?.({ block: "start" });
        heading.current?.focus({ preventScroll: true });
      });
    }
  };

  // Polite announcements: new alerts and replay status changes only, never every clock tick.
  const total = alertCounts.total ?? 0;
  const status = s?.status ?? null;
  const [seen, setSeen] = useState<{
    sid: string | null;
    total: number;
    status: string | null;
    msg: string;
  }>({ sid: null, total: 0, status: null, msg: "" });
  if (seen.sid !== sid || seen.total !== total || seen.status !== status) {
    const same = seen.sid === sid;
    const added = same ? total - seen.total : 0;
    const msg =
      added > 0
        ? // The simulated time keeps repeated messages distinct, so each batch is announced.
          `${added} new model risk alert${added > 1 ? "s" : ""} at ${simTime(s?.current_time)}`
        : same && seen.status && status && seen.status !== status
          ? `Replay ${humanize(status).toLowerCase()}`
          : seen.msg;
    setSeen({ sid, total, status, msg });
  }

  // Container queries are named (/ws) so nested containers (roster, patient) never answer them.
  const hideInPatientPane = pane === "patient" ? "hidden @4xl/ws:block" : "";

  return (
    <div className="space-y-5">
      <PageHeader
        title="Patient monitoring"
        eyebrow={
          <span className="inline-flex items-center gap-1.5">
            <Activity className="size-3.5" aria-hidden /> Simulated replay · not real-time hospital monitoring
          </span>
        }
        description="Replay a synthetic cohort hour by hour. The model scores only observations revealed up to the simulated clock; future values are never requested or shown."
        actions={
          <Button
            variant={creating ? "secondary" : "primary"}
            onClick={() => setCreating((v) => !v)}
            icon={<Plus className="size-4" aria-hidden />}
            aria-expanded={creating}
            data-testid="new-session"
          >
            {creating ? "Close" : "New session"}
          </Button>
        }
      />
      <p className="sr-only" aria-live="polite" data-testid="monitoring-announcer">
        {seen.msg}
      </p>

      {(creating || (sessions.data && sessions.data.total === 0)) && (
        <Card
          title={sessions.data?.total === 0 ? "Start your first monitoring session" : "New monitoring session"}
          description="Sessions start paused at the beginning of the cohort's records. Nothing is created until you press the button."
        >
          <CreateSession
            onCreated={(id) => {
              setCreating(false);
              setQuery("");
              setRisk("all");
              select({ session: id, patient: null, pane: null });
            }}
          />
        </Card>
      )}

      {sessions.error && <ErrorState error={sessions.error} onRetry={() => void sessions.refetch()} />}
      {sessions.isPending && <Skeleton className="h-40" label="Loading sessions" />}
      {sessions.data?.total === 0 && !creating && (
        <EmptyState title="No monitoring session yet">
          {sessionParam && <span className="block" data-testid="missing-session">The linked session {sessionParam} does not exist (it may have been deleted). </span>}
          Create one above to replay a synthetic cohort. The roster, charts and alerts appear here once a session exists.
        </EmptyState>
      )}

      {sessions.data &&
        sessions.data.total > 0 &&
        (sim.error ? (
          <div className="space-y-3">
            <ErrorState error={sim.error} onRetry={() => void sim.refetch()} />
            {params.get("session") && (
              <Button variant="ghost" onClick={() => select({ session: null, patient: null, pane: null })}>
                Show the most recent session instead
              </Button>
            )}
          </div>
        ) : !s ? (
          <Skeleton className="h-48" label="Loading session" />
        ) : (
          <SessionPanel
            s={s}
            sessions={sessions.data.items}
            onSelectSession={(id) => {
              setQuery("");
              setRisk("all");
              select({ session: id, patient: null, pane: null });
            }}
            onDeleted={() => setParams({})}
          />
        ))}

      {s && (
        <div className="@container/ws space-y-4" data-testid="workspace" data-pane={pane}>
          <span ref={probe} aria-hidden className="@4xl/ws:hidden" />
          {pane === "patient" && <ReplayBar s={s} onBack={backToRoster} className="@4xl/ws:hidden" />}
          <div className={hideInPatientPane}>
            <RiskSummary counts={counts} total={patients.length} openAlerts={alertCounts.unacknowledged ?? 0} alertTotal={total} />
          </div>
          <div className="grid grid-cols-1 items-start gap-4 @4xl/ws:grid-cols-[minmax(19rem,23rem)_minmax(0,1fr)] @7xl/ws:grid-cols-[minmax(21rem,26rem)_minmax(0,1fr)]">
            <div ref={rosterRef} className={cx("min-w-0", hideInPatientPane)}>
              <Roster patients={patients} counts={counts} selected={pid} onSelect={(id) => openPatient(id)} query={query} onQuery={setQuery} risk={risk} onRisk={setRisk} />
            </div>
            <div className={cx("min-w-0", pane === "roster" && "hidden @4xl/ws:block")}>
              {patient ? (
                <PatientWorkspace
                  key={`${s.session_id}:${patient.patient_id}`}
                  ref={heading}
                  s={s}
                  patient={patient}
                  tab={tab}
                  onTab={setTab}
                  range={range}
                  onRange={setRange}
                  onAck={setAck}
                />
              ) : (
                <EmptyState title="No patient selected">Choose a patient from the roster to see their revealed data.</EmptyState>
              )}
            </div>
          </div>
          <div className={hideInPatientPane}>
            <SessionAlerts sid={s.session_id} now={s.current_time} counts={alertCounts} alerts={alerts} onAck={setAck} onOpenPatient={openFromAlert} />
          </div>
        </div>
      )}

      <Notice tone="neutral">
        Alerts are model risk flags computed from synthetic data. They are not diagnoses, no notifications are sent, and nothing here is a treatment recommendation.
      </Notice>
      <AckDialog alert={ack} onClose={() => setAck(null)} />
    </div>
  );
}
