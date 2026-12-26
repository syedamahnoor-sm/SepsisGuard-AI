import { PhysioNetLink } from "../components/research/PhysioNet";

/** Overview: two designed states.
 *  - First launch (no monitoring session): onboarding with a working quick start,
 *    model readiness and the research tools.
 *  - Active session: session status and controls, risk distribution, recent alerts,
 *    latest revealed observations and model readiness.
 *  All figures come from GET /dashboard/summary (plus the session list and alerts). */
import { Activity, Plus, X } from "lucide-react";
import { useState } from "react";
import { useSearchParams } from "react-router";

import { useDashboard, useSimulations } from "../api/hooks";
import type { Dashboard as DashboardData } from "../api/types";
import { Button, MetricStrip, PageHeader, Skeleton } from "../components/ui/primitives";
import { ErrorState, RefreshHint } from "../components/ui/states";
import { int } from "../lib/format";
import { QuickStart } from "./overview/QuickStart";
import { LatestObservations, ModelReadiness, RecentAlerts, ResearchTools, RiskDistribution, SessionPanel } from "./overview/parts";

function Metrics({ d }: { d: DashboardData }) {
  const available = d.models.filter((m) => m.status === "available").length;
  const a = d.alerts_all_sessions;
  const reports = new Set(Object.values(d.experiments).flat()).size;
  const cohort = d.patients.default_cohort;
  return (
    <MetricStrip
      label="Key figures"
      items={[
        {
          label: "Synthetic patients",
          value: cohort ? int(cohort.n_patients) : "—",
          hint: cohort ? `${cohort.name} · ${int(d.patients.n_cohorts)} cohort${d.patients.n_cohorts === 1 ? "" : "s"}` : "No cohort stored yet",
          testId: "metric-patients",
        },
        {
          label: "Model artifacts available",
          value: `${available}/${d.models.length}`,
          hint: "trained artifacts in the registry",
          testId: "metric-models",
        },
        {
          label: "Open alerts, all sessions",
          value: int(a.unacknowledged),
          hint: d.n_sessions === 0 ? "no monitoring sessions yet" : `${int(a.total - a.unacknowledged)} acknowledged · ${int(d.n_sessions)} session${d.n_sessions === 1 ? "" : "s"}`,
          testId: "metric-alerts",
        },
        { label: "Research reports", value: int(reports), hint: "saved experiment reports", testId: "metric-reports" },
      ]}
    />
  );
}

function Onboarding({ d, onCreated }: { d: DashboardData; onCreated: (sid: string) => void }) {
  return (
    // Stacked (intro above, form below) until there is room for two real columns at 2xl;
    // with the sidebar open, 1024–1535 px left the form too narrow for its labels.
    <section
      aria-labelledby="start-title"
      className="grid grid-cols-1 overflow-hidden rounded-lg border border-line bg-surface shadow-sm 2xl:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]"
      data-testid="onboarding"
    >
      <div className="relative bg-navy p-5 text-navy-ink sm:p-7 2xl:p-8">
        <p className="text-[12px] font-semibold tracking-[0.12em] text-mint uppercase">Get started</p>
        <h2 id="start-title" className="mt-2 font-display text-[22px] leading-tight font-extrabold tracking-[-0.02em] sm:text-[26px] 2xl:mt-3 2xl:text-[28px]">
          Replay a synthetic ward, hour by hour.
        </h2>
        <p className="mt-2 max-w-xl text-[14px] leading-relaxed text-navy-ink-2 2xl:mt-3">
          A monitoring session replays stored synthetic patients. The model scores only what has been revealed up to the simulated clock.
        </p>
        <ol className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-3 sm:gap-5 2xl:mt-6 2xl:grid-cols-1">
          {[
            ["Choose a cohort and model", "From the cohorts and trained models in this workspace."],
            ["Reveal observations", "Step the clock or let it run. Future values stay hidden."],
            ["Review alerts", "Alerts fire when model risk crosses the threshold; open a patient to see why."],
          ].map(([t, x], i) => (
            <li key={t} className="flex gap-3">
              <span className="flex size-7 shrink-0 items-center justify-center rounded-full border border-mint/40 font-display text-[13px] font-bold text-mint tabular" aria-hidden>
                {i + 1}
              </span>
              <span>
                <span className="block text-[14px] font-semibold text-navy-ink">{t}</span>
                <span className="mt-0.5 block text-[13px] leading-relaxed text-navy-ink-2">{x}</span>
              </span>
            </li>
          ))}
        </ol>
        <p className="mt-5 hidden text-[12.5px] text-navy-ink-2 2xl:block">
          {d.patients.default_cohort ? `${int(d.patients.n_cohorts)} stored cohort${d.patients.n_cohorts === 1 ? "" : "s"} ready to replay.` : "No cohort stored yet."}
        </p>
      </div>
      <div className="scroll-mt-20 p-5 sm:p-7 2xl:p-8" id="quick-start">
        <h3 className="font-display text-[17px] font-bold text-ink">Start a monitoring session</h3>
        <p className="mt-1 mb-4 text-[13px] text-ink-3">Nothing is created until you press the button.</p>
        <QuickStart onCreated={onCreated} />
      </div>
    </section>
  );
}

function LoadingOverview() {
  return (
    <div aria-busy="true" aria-label="Loading overview" className="space-y-6">
      <div className="space-y-2">
        <Skeleton className="h-3 w-24" />
        <Skeleton className="h-8 w-56" />
        <Skeleton className="h-4 w-full max-w-xl" />
      </div>
      <Skeleton className="h-[104px]" />
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
        <Skeleton className="h-80" />
        <Skeleton className="h-80" />
      </div>
    </div>
  );
}

export default function Dashboard() {
  const [params, setParams] = useSearchParams();
  const requested = params.get("session") ?? undefined;
  const dash = useDashboard(requested ? { session_id: requested } : {});
  const sessions = useSimulations();
  const [creating, setCreating] = useState(false);

  const select = (sid: string | null) => {
    const p = new URLSearchParams(params);
    if (sid) p.set("session", sid);
    else p.delete("session");
    setParams(p, { replace: true });
  };
  const onCreated = (sid: string) => {
    setCreating(false);
    select(sid);
  };

  const header = (d?: DashboardData) => (
    <PageHeader
      eyebrow={
        // The polling hint sits beside the eyebrow so it never takes a row or shifts the actions.
        <span className="inline-flex items-center gap-3">
          Workspace
          <span className="font-medium tracking-normal normal-case">
            <RefreshHint fetching={dash.isFetching && !dash.isPending} />
          </span>
        </span>
      }
      title="Overview"
      description="A live summary of this local research workspace: synthetic cohorts, trained models, monitoring sessions and saved reports."
      actions={
        d && !d.session ? (
          // Keeps "create" one click away even when the form is below the fold (1024×900).
          <Button
            variant="primary"
            icon={<Plus className="size-4" aria-hidden />}
            onClick={() => {
              const target = document.getElementById("quick-start");
              target?.scrollIntoView({ block: "start" });
              target?.querySelector<HTMLElement>("select, input")?.focus({ preventScroll: true });
            }}
            data-testid="ov-start-session"
          >
            Start a session
          </Button>
        ) : (
          d?.session && (
          <>
            <Button
              variant={creating ? "secondary" : "primary"}
              onClick={() => setCreating((v) => !v)}
              icon={creating ? <X className="size-4" aria-hidden /> : <Plus className="size-4" aria-hidden />}
              aria-expanded={creating}
              aria-controls="new-session-panel"
              data-testid="ov-new-session"
            >
              {creating ? "Close" : "New simulation"}
            </Button>
          </>
          )
        )
      }
    />
  );

  if (dash.isPending)
    return (
      <div className="space-y-6">
        {header()}
        <LoadingOverview />
      </div>
    );
  if (dash.error)
    return (
      <div className="space-y-6">
        {header()}
        <div>
          <ErrorState error={dash.error} onRetry={() => void dash.refetch()} />
          {requested && (
            <Button variant="ghost" className="mt-3" onClick={() => select(null)}>
              Show the most recent session instead
            </Button>
          )}
        </div>
      </div>
    );

  const d = dash.data;
  const list = sessions.data?.items ?? [];

  if (!d.session)
    return (
      <div className="space-y-6 lg:space-y-8">
        {header(d)}
        <Metrics d={d} />
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1.65fr)_minmax(0,1fr)] xl:items-start">
          <Onboarding d={d} onCreated={onCreated} />
          <ModelReadiness d={d} />
        </div>
        <PhysioNetLink />
        <ResearchTools d={d} />
      </div>
    );

  const s = d.session;
  return (
    // While a newly selected session loads, the previous one stays visible but marked as updating.
    <div className="space-y-6 motion-safe:transition-opacity lg:space-y-8" aria-busy={dash.isPlaceholderData || undefined} style={{ opacity: dash.isPlaceholderData ? 0.6 : 1 }}>
      {header(d)}
      {creating && (
        <section id="new-session-panel" aria-labelledby="new-session-title" className="rounded-lg border border-line bg-surface p-6 shadow-sm sm:p-8">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,0.8fr)_minmax(0,1.2fr)]">
            <div>
              <h2 id="new-session-title" className="flex items-center gap-2 font-display text-[18px] font-bold text-ink">
                <Activity className="size-5 text-accent" aria-hidden /> New monitoring session
              </h2>
              <p className="mt-2 text-[13.5px] leading-relaxed text-ink-2">
                The new session starts paused and becomes the one shown here. Existing sessions are kept and can be selected from the session menu.
              </p>
            </div>
            <QuickStart onCreated={onCreated} />
          </div>
        </section>
      )}
      <Metrics d={d} />
      <SessionPanel s={s} summary={list.find((x) => x.session_id === s.session_id)} sessions={list} onSelect={select} alerts={d.alerts} />
      {/* Below xl the two columns dissolve (display: contents) so alerts follow the distribution. */}
      <div className="flex flex-col gap-6 xl:grid xl:grid-cols-[minmax(0,1.55fr)_minmax(0,1fr)] xl:items-start">
        <div className="contents xl:block xl:min-w-0 xl:space-y-6">
          <div className="order-1 min-w-0">
            <RiskDistribution d={d} />
          </div>
          <div className="order-3 min-w-0">
            <LatestObservations d={d} />
          </div>
        </div>
        <div className="contents xl:block xl:min-w-0 xl:space-y-6">
          <div className="order-2 min-w-0">
            <RecentAlerts sid={s.session_id} counts={d.alerts} running={s.status === "running"} />
          </div>
          <div className="order-4 min-w-0">
            <ModelReadiness d={d} />
          </div>
        </div>
      </div>
      <ResearchTools d={d} />
    </div>
  );
}
