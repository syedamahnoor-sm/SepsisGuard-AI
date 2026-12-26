/** Overview building blocks. Every value comes from the backend's dashboard summary,
 *  session list or alerts endpoints; nothing is estimated or filled in. */
import { ArrowRight, BarChart3, Boxes, BrainCircuit, FileText, Gauge, Pause, Play, RotateCcw, ScanSearch, SkipForward, type LucideIcon } from "lucide-react";
import { Link } from "react-router";

import { useAlerts, useSimulationAction, useStep } from "../../api/hooks";
import type { Dashboard, SessionSummary } from "../../api/types";
import { ProvenanceBadge } from "../../components/domain/models";
import { DataTable } from "../../components/ui/DataTable";
import { Select } from "../../components/ui/forms";
import { Button, buttonClass, cx, Notice, SectionHeading, Skeleton, StatusDot } from "../../components/ui/primitives";
import { RiskBadge } from "../../components/ui/RiskBadge";
import { ErrorState } from "../../components/ui/states";
import { algorithmLabel, humanize, int, num, pct, simTime, simTimeLong } from "../../lib/format";
import { riskStyle } from "../../lib/risk";

type Session = NonNullable<Dashboard["session"]>;

const panel = "rounded-lg border border-line bg-surface p-5 shadow-xs sm:p-6";
const textLink = "inline-flex items-center gap-1 text-[13.5px] font-semibold text-accent underline-offset-4 hover:underline";

/* ---------------- session ---------------- */

function sessionStatus(s: Session): { label: string; tone: "accent" | "ok" | "neutral"; pulse: boolean } {
  if (s.status === "running") return { label: "Running", tone: "accent", pulse: true };
  if (s.status === "completed") return { label: "Completed", tone: "ok", pulse: false };
  if (s.current_time === null) return { label: "Ready to start", tone: "neutral", pulse: false };
  return { label: humanize(s.status), tone: "neutral", pulse: false };
}

export function SessionPanel({
  s,
  summary,
  sessions,
  onSelect,
  alerts,
}: {
  s: Session;
  summary: SessionSummary | undefined;
  sessions: SessionSummary[];
  onSelect: (sid: string) => void;
  alerts: Dashboard["alerts"];
}) {
  const action = useSimulationAction(s.session_id);
  const step = useStep(s.session_id);
  const busy = action.isPending || step.isPending;
  const err = action.error ?? step.error;
  const clear = () => [action, step].forEach((m) => m.reset());
  const st = sessionStatus(s);
  const done = s.status === "completed";
  const started = s.current_time !== null;
  const progress = Math.round(s.progress * 100);

  return (
    <section aria-labelledby="session-title" className={cx(panel, "relative overflow-hidden")} data-testid="session-panel" data-status={s.status}>
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_auto] xl:items-end">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <h2 id="session-title" className="text-[12px] font-semibold tracking-[0.08em] text-ink-3 uppercase">
              Monitoring session
            </h2>
            <StatusDot tone={st.tone} pulse={st.pulse} className="text-[13px] font-semibold text-ink">
              {st.label}
            </StatusDot>
            {sessions.length > 1 ? (
              <>
                <label htmlFor="overview-session" className="sr-only">
                  Session shown on the overview
                </label>
                <Select
                  id="overview-session"
                  value={s.session_id}
                  onChange={(e) => onSelect(e.target.value)}
                  className="h-8 w-auto max-w-full min-w-0 font-mono text-[12px]"
                  data-testid="overview-session-select"
                >
                  {sessions.map((x) => (
                    <option key={x.session_id} value={x.session_id}>
                      {x.session_id} · {x.n_patients} pts · {humanize(x.status)}
                    </option>
                  ))}
                </Select>
              </>
            ) : (
              <span className="font-mono text-[12px] text-ink-3">{s.session_id}</span>
            )}
          </div>
          <p className="mt-3 font-display text-[26px] leading-tight font-extrabold tracking-[-0.02em] text-ink tabular sm:text-[30px]" data-testid="session-clock">
            {started ? simTimeLong(s.current_time) : "Not started"}
          </p>
          <p className="mt-1 text-[13px] text-ink-3">
            {started ? "Simulated clock · only observations up to this time are revealed" : "No observations have been revealed yet"}
          </p>
          <div className="mt-4 max-w-2xl">
            <div className="mb-1.5 flex justify-between text-[12.5px] text-ink-3">
              <span>Replay progress</span>
              <span className="tabular">{progress}%</span>
            </div>
            <div
              className="h-1.5 overflow-hidden rounded-full bg-line"
              role="progressbar"
              aria-label="Replay progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={progress}
            >
              <div className="h-full rounded-full bg-brand motion-safe:transition-[width] motion-safe:duration-300" style={{ width: `${progress}%` }} />
            </div>
          </div>
          <dl className="mt-4 flex flex-wrap gap-x-6 gap-y-1 text-[13px]">
            {[
              ["Model", summary ? <span className="font-mono text-[12.5px]">{summary.model_id}</span> : "—"],
              ["Patients", summary ? int(summary.n_patients) : "—"],
              ["Alert threshold", pct(s.alert_policy.threshold)],
              ["Cooldown", `${num(s.alert_policy.cooldown_hours, 0)} h`],
              ["Session alerts", alerts ? `${int(alerts.total)} (${int(alerts.unacknowledged)} open)` : "—"],
            ].map(([k, v]) => (
              <div key={String(k)} className="flex gap-1.5">
                <dt className="text-ink-3">{k}</dt>
                <dd className="font-medium text-ink">{v}</dd>
              </div>
            ))}
          </dl>
        </div>
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Simulation controls">
          {done ? (
            <>
              <p className="mr-1 text-[13px] text-ink-2" data-testid="ov-finished">
                Replay finished: every stored hour has been revealed.
              </p>
              <Button onClick={() => (clear(), action.mutate("reset"))} loading={action.isPending} icon={<RotateCcw className="size-4" aria-hidden />} data-testid="ov-reset">
                Replay again
              </Button>
            </>
          ) : (
            <>
              {s.status === "running" ? (
                <Button onClick={() => (clear(), action.mutate("pause"))} disabled={busy} loading={action.isPending} icon={<Pause className="size-4" aria-hidden />} data-testid="ov-pause">
                  Pause
                </Button>
              ) : (
                <Button
                  onClick={() => (clear(), action.mutate(started ? "resume" : "start"))}
                  disabled={busy}
                  loading={action.isPending}
                  icon={<Play className="size-4" aria-hidden />}
                  data-testid={started ? "ov-resume" : "ov-start"}
                >
                  {started ? "Resume" : "Start replay"}
                </Button>
              )}
              <Button
                onClick={() => (clear(), step.mutate(1))}
                disabled={busy || s.status === "running"}
                loading={step.isPending}
                icon={<SkipForward className="size-4" aria-hidden />}
                title={s.status === "running" ? "Pause the session to step manually" : undefined}
                data-testid="ov-step"
              >
                Reveal next step
              </Button>
            </>
          )}
          <Link to={`/app/monitoring?session=${s.session_id}`} className={buttonClass("primary")} data-testid="ov-open-monitoring">
            Open monitoring <ArrowRight className="size-4" aria-hidden />
          </Link>
        </div>
      </div>
      {err && <ErrorState error={err} compact className="mt-4" />}
    </section>
  );
}

/* ---------------- risk distribution ---------------- */

const NOT_SCORED = "not_yet_observed";
const ORDER = ["high", "moderate", "low", NOT_SCORED];

function categoryLabel(k: string) {
  return k === NOT_SCORED ? "Not yet scored" : riskStyle(k).label;
}

function categoryFill(k: string) {
  if (k === NOT_SCORED) return "sg-hatch bg-surface-2";
  return riskStyle(k).dot;
}

export function RiskDistribution({ d }: { d: Dashboard }) {
  const r = d.risk_distribution;
  return (
    <section aria-labelledby="risk-title" className={panel}>
      <SectionHeading id="risk-title" title="Current risk distribution" description="Model risk category per patient at the simulated clock" />
      {!r ? (
        <p className="text-[13.5px] text-ink-3">{d.risk_distribution_reason ?? "The backend did not provide a distribution."}</p>
      ) : (
        <>
          {(() => {
            const keys = [...ORDER.filter((k) => k in r.counts), ...Object.keys(r.counts).filter((k) => !ORDER.includes(k))];
            const total = r.n_patients || 1;
            return (
              <>
                <div className="flex h-3 w-full gap-[2px] overflow-hidden rounded-full" aria-hidden data-testid="risk-bar">
                  {keys.map((k) =>
                    r.counts[k] ? <span key={k} className={cx("h-full first:rounded-l-full last:rounded-r-full", categoryFill(k))} style={{ width: `${(r.counts[k]! / total) * 100}%` }} /> : null,
                  )}
                </div>
                <ul className="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-4" aria-label="Patients by model risk category">
                  {keys.map((k) => (
                    <li key={k} className="min-w-0" data-testid={`risk-count-${k}`}>
                      <span className="flex items-center gap-2 text-[12.5px] text-ink-2">
                        <span className={cx("size-2.5 shrink-0 rounded-sm", categoryFill(k))} aria-hidden />
                        {categoryLabel(k)}
                      </span>
                      <span className="mt-0.5 block font-display text-[22px] font-extrabold text-ink tabular">
                        <span data-testid={`risk-value-${k}`}>{int(r.counts[k] ?? 0)}</span>
                        <span className="ml-1.5 font-sans text-[12.5px] font-medium text-ink-3">{pct((r.counts[k] ?? 0) / total, 0)}</span>
                      </span>
                    </li>
                  ))}
                </ul>
              </>
            );
          })()}
          <p className="mt-4 text-[12.5px] leading-relaxed text-ink-3">
            {int(r.n_patients)} patients in the session. Categories are model outputs, not diagnoses.
            {NOT_SCORED in r.counts && " Patients with no revealed observations are not scored, which is not the same as low risk."}
          </p>
        </>
      )}
    </section>
  );
}

/* ---------------- alerts ---------------- */

export function RecentAlerts({ sid, counts, running = false }: { sid: string; counts: Dashboard["alerts"]; running?: boolean }) {
  const q = useAlerts({ session_id: sid, limit: 5, offset: 0 }, running);
  return (
    <section aria-labelledby="alerts-title" className={panel}>
      <SectionHeading
        id="alerts-title"
        title="Recent alerts"
        description={counts ? `${int(counts.total)} in this session · ${int(counts.unacknowledged)} awaiting acknowledgement` : "This session"}
        actions={
          <Link to={`/app/alerts?session=${sid}`} className={textLink}>
            Review alerts <ArrowRight className="size-3.5" aria-hidden />
          </Link>
        }
      />
      {q.isPending ? (
        <Skeleton className="h-40" label="Loading alerts" />
      ) : q.error ? (
        <ErrorState error={q.error} compact onRetry={() => void q.refetch()} />
      ) : q.data.items.length === 0 ? (
        <p className="rounded-md bg-surface-2/70 px-4 py-5 text-[13.5px] text-ink-2" data-testid="no-alerts">
          <span className="font-semibold text-ink">No alerts in this session yet.</span> An alert is raised when a patient's model risk crosses
          the session threshold at the simulated clock.
        </p>
      ) : (
        <ul className="-mx-1 divide-y divide-line" data-testid="recent-alerts">
          {q.data.items.map((a) => (
            <li key={a.alert_id} className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-x-3 px-1 py-2.5 text-[13px]">
              <RiskBadge category={a.risk_category} />
              <span className="min-w-0">
                {/* Monitoring view of the patient: bounded by the session clock (never the full stored record). */}
                <Link
                  to={`/app/monitoring?session=${sid}&patient=${a.patient_id}`}
                  className="block font-mono text-[12.5px] whitespace-nowrap text-accent underline-offset-4 hover:underline"
                >
                  {a.patient_id}
                </Link>
                <span className="block text-[12.5px] text-ink-3 tabular">{simTimeLong(a.observation_time)}</span>
              </span>
              <span className="text-right">
                <span className="block font-semibold text-ink tabular" title="Model probability at the alert">
                  {pct(a.probability)}
                </span>
                <StatusDot tone={a.acknowledged_at ? "ok" : "warn"} className="text-[12px] text-ink-2">
                  {a.acknowledged_at ? "Acknowledged" : "Open"}
                </StatusDot>
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

/* ---------------- observations ---------------- */

export function LatestObservations({ d }: { d: Dashboard }) {
  const rows = d.recent_observations ?? [];
  return (
    <section aria-labelledby="obs-title" className={panel}>
      <SectionHeading
        id="obs-title"
        title="Latest observations"
        description="Most recent revealed reading per patient (up to 10). Future values are never shown."
        actions={
          d.session && (
            <Link to={`/app/monitoring?session=${d.session.session_id}`} className={textLink}>
              All patients <ArrowRight className="size-3.5" aria-hidden />
            </Link>
          )
        }
      />
      {rows.length === 0 ? (
        <p className="rounded-md bg-surface-2/70 px-4 py-5 text-[13.5px] text-ink-2" data-testid="no-observations">
          <span className="font-semibold text-ink">No observations revealed yet.</span>{" "}
          {d.recent_observations_reason ?? "Start the replay or reveal a step to show the first readings."}
        </p>
      ) : (
        <DataTable
          caption="Latest revealed observations"
          dense
          rows={rows}
          rowKey={(r) => `${r.patient_id}-${r.timestamp}`}
          columns={[
            {
              key: "p",
              header: "Patient",
              cell: (r) => (
                <Link
                  className="font-mono text-[12.5px] whitespace-nowrap text-accent underline-offset-4 hover:underline"
                  to={`/app/monitoring?session=${d.session?.session_id ?? ""}&patient=${r.patient_id}`}
                >
                  {r.patient_id}
                </Link>
              ),
              sort: (r) => r.patient_id ?? "",
            },
            { key: "t", header: "Time", cell: (r) => <span className="whitespace-nowrap tabular">{simTime(r.timestamp)}</span>, sort: (r) => r.timestamp },
            { key: "hr", header: "HR", align: "right", cell: (r) => num(r.heart_rate, 0), sort: (r) => r.heart_rate },
            { key: "rr", header: "RR", align: "right", cell: (r) => num(r.respiratory_rate, 0), sort: (r) => r.respiratory_rate },
            { key: "tp", header: "Temp", align: "right", cell: (r) => num(r.temperature, 1), sort: (r) => r.temperature },
            { key: "s", header: "SpO₂", align: "right", cell: (r) => num(r.oxygen_saturation, 0), sort: (r) => r.oxygen_saturation },
            { key: "bp", header: "SBP", align: "right", cell: (r) => num(r.systolic_bp, 0), sort: (r) => r.systolic_bp },
          ]}
        />
      )}
      {rows.length > 0 && <p className="mt-2 text-[12px] text-ink-3">— means not recorded at that hour (missing values stay missing).</p>}
    </section>
  );
}

/* ---------------- models ---------------- */

export function ModelReadiness({ d }: { d: Dashboard }) {
  const sel = d.models.find((m) => m.model_id === d.selected_model_id);
  const perf = (id: string) => d.performance.find((p) => p.model_id === id)?.validation_metrics ?? null;
  const sp = sel ? perf(sel.model_id) : null;
  const available = d.models.filter((m) => m.status === "available").length;
  return (
    <section aria-labelledby="models-title" className={panel} data-testid="model-readiness">
      <SectionHeading
        id="models-title"
        title="Model readiness"
        description={`${available} of ${d.models.length} trained models available`}
        actions={
          <Link to="/app/models" className={textLink}>
            Compare <ArrowRight className="size-3.5" aria-hidden />
          </Link>
        }
      />
      {d.health.status !== "ready" && (
        <Notice tone="warn" title={`Backend ${humanize(d.health.status)}`} className="mb-4">
          Some components are not ready. See <Link className="font-medium text-accent hover:underline" to="/app/settings#connection">Settings</Link> for details.
        </Notice>
      )}
      {sel ? (
        <div className="rounded-md bg-surface-2/70 p-4">
          <p className="text-[12px] font-semibold tracking-[0.06em] text-ink-3 uppercase">Selected model</p>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <span className="font-mono text-[15px] font-semibold text-ink" data-testid="selected-model">
              {sel.model_id}
            </span>
            <span className="text-[13px] text-ink-2">{algorithmLabel(sel.algorithm)}</span>
            <ProvenanceBadge status={sel.provenance_status} compact />
          </div>
          {sp ? (
            <dl className="mt-3 grid grid-cols-3 gap-3 text-[12.5px]">
              {(
                [
                  ["AUROC", sp.auroc, 3],
                  ["AUPRC", sp.auprc, 3],
                  ["Brier", sp.brier, 3],
                ] as const
              ).map(([k, v, dg]) => (
                <div key={k}>
                  <dt className="text-ink-3">{k}</dt>
                  <dd className="font-display text-[17px] font-bold text-ink tabular">{num(v ?? null, dg)}</dd>
                </div>
              ))}
            </dl>
          ) : (
            <p className="mt-2 text-[12.5px] text-ink-3">No validation metrics stored with this artifact.</p>
          )}
          {sp && <p className="mt-2 text-[12px] text-ink-3">Validation split, recorded at training.</p>}
        </div>
      ) : (
        <p className="text-[13.5px] text-ink-3">No model is selected. Choose one in Settings.</p>
      )}
      <ul className="mt-3 divide-y divide-line">
        {d.models
          .filter((m) => m.model_id !== d.selected_model_id)
          .map((m) => (
            <li key={m.model_id} className="flex flex-wrap items-center gap-x-3 gap-y-0.5 py-2 text-[13px]">
              {/* The model name never shrinks; the algorithm label truncates (full text in its title). */}
              <StatusDot tone={m.status === "available" ? "ok" : "danger"} className="min-w-0 flex-1">
                <span className="shrink-0 font-mono text-[12.5px] whitespace-nowrap text-ink">{m.model_id}</span>
                <span className="min-w-0 truncate text-ink-3" title={algorithmLabel(m.algorithm)}>
                  {algorithmLabel(m.algorithm)}
                </span>
                <span className="sr-only">{m.status === "available" ? "available" : `unavailable: ${m.status_reason ?? m.status}`}</span>
              </StatusDot>
              <span className="ml-auto text-[12.5px] whitespace-nowrap text-ink-3 tabular">AUROC {num(perf(m.model_id)?.auroc ?? null, 3)}</span>
            </li>
          ))}
      </ul>
    </section>
  );
}

/* ---------------- research tools ---------------- */

const TOOLS: { to: string; label: string; text: string; icon: LucideIcon; report?: string }[] = [
  { to: "/app/predict", label: "Risk prediction", text: "Score a reading, a history or a batch with any trained model.", icon: Gauge },
  { to: "/app/explain", label: "Explainability", text: "SHAP explanations for single predictions and whole models.", icon: BrainCircuit, report: "explainability" },
  { to: "/app/models", label: "Model evaluation", text: "Seven algorithms compared on the same patient splits.", icon: BarChart3, report: "supervised" },
  { to: "/app/nlp", label: "Clinical NLP", text: "Classify synthetic notes and see negated findings.", icon: FileText, report: "nlp" },
  { to: "/app/unsupervised", label: "Clustering & PCA", text: "Patient groupings and projections from four methods.", icon: Boxes, report: "unsupervised" },
  { to: "/app/anomalies", label: "Anomaly detection", text: "Unusual observations flagged by three detectors.", icon: ScanSearch },
];

export function ResearchTools({ d }: { d: Dashboard }) {
  return (
    <section aria-labelledby="tools-title">
      <SectionHeading id="tools-title" title="Research tools" description="Every tool runs against the local backend on synthetic data." />
      {/* 1px gaps over a line-coloured ground draw the hairlines between tiles. */}
      <ul className="grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-line bg-line shadow-xs sm:grid-cols-2 xl:grid-cols-3">
        {TOOLS.map((t) => {
          const n = t.report ? (d.experiments[t.report]?.length ?? 0) : null;
          return (
            <li key={t.to} className="bg-surface">
              <Link to={t.to} className="group flex h-full gap-3.5 p-4 transition-colors hover:bg-hover sm:p-5">
                <span className="flex size-9 shrink-0 items-center justify-center rounded-md bg-accent-soft text-accent" aria-hidden>
                  <t.icon className="size-[18px]" />
                </span>
                <span className="min-w-0">
                  <span className="flex items-center gap-1.5 font-display text-[15px] font-bold text-ink">
                    {t.label}
                    <ArrowRight className="size-3.5 text-ink-3 transition-transform group-hover:translate-x-0.5 group-hover:text-accent motion-reduce:transition-none" aria-hidden />
                  </span>
                  <span className="mt-0.5 block text-[13px] leading-relaxed text-ink-2">{t.text}</span>
                  {n !== null && (
                    <span className="mt-1.5 block text-[12px] text-ink-3">{n > 0 ? `${n} saved report${n > 1 ? "s" : ""}` : "No saved report yet"}</span>
                  )}
                </span>
              </Link>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
