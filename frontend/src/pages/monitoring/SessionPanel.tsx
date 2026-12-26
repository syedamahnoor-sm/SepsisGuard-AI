/**
 * Session control panel: which session, where its simulated clock is, the alert policy it
 * was created with, and the replay controls. Playback controls and destructive session
 * actions are separate groups. While any request is in flight every control is disabled
 * (no overlapping actions) and only the pending one shows a spinner.
 */
import { ArrowLeft, Clock3, Pause, Play, RotateCcw, SkipForward, Trash2 } from "lucide-react";
import { useState } from "react";

import { useDeleteSimulation, useLimits, useSessionBusy, useSimulationAction, useSpeed, useStep } from "../../api/hooks";
import type { SimulationState } from "../../api/types";
import { Field, Input, Select } from "../../components/ui/forms";
import { Dialog, useToast } from "../../components/ui/overlay";
import { Badge, Button, cx } from "../../components/ui/primitives";
import { ErrorState } from "../../components/ui/states";
import { humanize, num, pct, simTime, simTimeLong } from "../../lib/format";
import { SPEEDS } from "./CreateSession";
import { alertCountsOf, cooldownOf, thresholdOf } from "./shared";

type SessionSummary = {
  session_id: string;
  model_id: string;
  n_patients: number;
  status: string;
};

export function SessionPanel({
  s,
  sessions,
  onSelectSession,
  onDeleted,
}: {
  s: SimulationState;
  sessions: SessionSummary[];
  onSelectSession: (sid: string) => void;
  onDeleted: () => void;
}) {
  const running = s.status === "running";
  const p = Math.round(s.progress * 100);
  return (
    <section aria-labelledby="session-panel-title" className="@container rounded-lg border border-line bg-surface shadow-xs" data-testid="monitoring-session">
      <div className="flex flex-wrap items-end justify-between gap-3 px-4 pt-4 sm:px-5">
        <h2 id="session-panel-title" className="sr-only">
          Replay session
        </h2>
        <Field label="Session" className="w-full min-w-0 @xl:w-auto @xl:min-w-[22rem]">
          {({ id }) => (
            <Select id={id} value={s.session_id} onChange={(e) => onSelectSession(e.target.value)} className="w-full min-w-0" data-testid="session-select">
              {sessions.map((x) => (
                <option key={x.session_id} value={x.session_id}>
                  {x.session_id} · {x.model_id} · {x.n_patients} pts · {humanize(x.status)}
                </option>
              ))}
            </Select>
          )}
        </Field>
        <div className="flex items-center gap-2 text-[12.5px]" data-testid="sim-status" data-status={s.status}>
          <span className="text-ink-3">Replay</span>
          <Badge tone={running ? "accent" : s.status === "completed" ? "ok" : "neutral"} className="text-[12px]">
            {running && <span className="size-1.5 rounded-full bg-current motion-safe:animate-pulse" aria-hidden />}
            {humanize(s.status)}
          </Badge>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-x-8 gap-y-4 px-4 pt-4 sm:px-5 @3xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div className="min-w-0">
          <p className="flex items-center gap-1.5 text-[11.5px] font-semibold tracking-[0.06em] text-ink-3 uppercase">
            <Clock3 className="size-3.5" aria-hidden /> Simulated clock
          </p>
          <p className="mt-0.5 font-display text-[22px] leading-tight font-bold text-ink tabular" data-testid="sim-time">
            {s.current_time ? simTimeLong(s.current_time) : "not started"}
          </p>
          <p className="text-[12px] text-ink-3">Replay time of the synthetic records, not the real time.</p>
          <div
            className="mt-2.5 h-1.5 overflow-hidden rounded-full bg-line"
            role="progressbar"
            aria-label="Replay progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={p}
          >
            <div className="h-full rounded-full bg-brand transition-[width] duration-500 motion-reduce:transition-none" style={{ width: `${p}%` }} />
          </div>
          <p className="mt-1 flex flex-wrap justify-between gap-x-3 text-[12px] text-ink-3 tabular">
            <span>
              {simTimeLong(s.start_time)} → {simTimeLong(s.end_time)}
            </span>
            <span>{p}% replayed</span>
          </p>
        </div>
        <dl className="grid grid-cols-2 content-start gap-x-4 gap-y-2.5 text-[12.5px] @md:grid-cols-4 @3xl:grid-cols-2" data-testid="session-policy">
          {(
            [
              ["Model", <span className="font-mono">{String(s.model.model_id)}</span>],
              ["Alert threshold", pct(thresholdOf(s))],
              ["Alert cooldown", `${num(cooldownOf(s), 0)}\u00a0h`],
              ["Step size", `${s.step_hours}\u00a0h per step`],
            ] as const
          ).map(([k, v]) => (
            <div key={k} className="min-w-0">
              <dt className="text-ink-3">{k}</dt>
              <dd className="truncate font-semibold text-ink tabular">{v}</dd>
            </div>
          ))}
        </dl>
      </div>

      <Controls s={s} onDeleted={onDeleted} />

      {s.notes.length > 0 && (
        <details className="group border-t border-line px-4 py-2.5 text-[12.5px] sm:px-5">
          <summary className="cursor-pointer font-medium text-ink-2 hover:text-ink">How the replay works</summary>
          <ul className="mt-2 list-disc space-y-0.5 pl-5 text-[12px] text-ink-3">
            {s.notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}

function Controls({ s, onDeleted }: { s: SimulationState; onDeleted: () => void }) {
  const action = useSimulationAction(s.session_id);
  const stepM = useStep(s.session_id);
  const speedM = useSpeed(s.session_id);
  const del = useDeleteSimulation(s.session_id);
  const [steps, setSteps] = useState("1");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [confirmReset, setConfirmReset] = useState(false);
  const counts = alertCountsOf(s);
  const nAlerts = counts.total ?? 0;
  const nOpen = counts.unacknowledged ?? 0;
  const { notify } = useToast();
  // Busy if any control of this session is in flight, including the sticky replay bar.
  const busy = useSessionBusy(s.session_id);
  // Show only the error of the most recent action: starting any action clears the others.
  const clearErrors = () => [action, stepM, speedM, del].forEach((m) => m.reset());
  const err = action.error ?? stepM.error ?? speedM.error ?? del.error;
  const done = s.status === "completed";
  const running = s.status === "running";
  const started = s.current_time !== null;
  const maxSteps = useLimits().data?.limits.max_steps_per_request ?? 24;
  const stepsNum = Number(steps);
  const stepsValid = Number.isInteger(stepsNum) && stepsNum >= 1 && stepsNum <= maxSteps;
  const pending = (a: string) => action.isPending && action.variables === a;

  return (
    <div className="mt-4 border-t border-line px-4 py-3 sm:px-5">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Playback controls">
          {running ? (
            <Button
              variant="primary"
              onClick={() => (clearErrors(), action.mutate("pause"))}
              disabled={busy}
              loading={pending("pause")}
              icon={<Pause className="size-4" aria-hidden />}
              data-testid="sim-pause"
            >
              Pause
            </Button>
          ) : (
            <Button
              variant="primary"
              onClick={() => (clearErrors(), action.mutate(started ? "resume" : "start"))}
              disabled={busy || done}
              loading={pending("resume") || pending("start")}
              icon={<Play className="size-4" aria-hidden />}
              data-testid={started ? "sim-resume" : "sim-start"}
            >
              {started ? "Resume" : "Start"}
            </Button>
          )}
          {/* Widths come from wrappers: the controls' base classes already set w-full and
              rounded-md, and cx() does not resolve conflicting utilities. */}
          <div className="flex items-center gap-1">
            <label htmlFor="step-n" className="sr-only">
              Steps to advance
            </label>
            <div className="w-14">
              <Input
                id="step-n"
                type="number"
                inputMode="numeric"
                min={1}
                max={maxSteps}
                value={steps}
                onChange={(e) => setSteps(e.target.value)}
                className="text-center"
                aria-invalid={!stepsValid}
                title={`1–${maxSteps} steps of ${s.step_hours} h`}
              />
            </div>
            <Button
              variant="secondary"
              onClick={() => (clearErrors(), stepM.mutate(stepsNum))}
              disabled={busy || done || running || !stepsValid}
              loading={stepM.isPending}
              icon={<SkipForward className="size-4" aria-hidden />}
              title={running ? "Pause the replay to step manually" : `Advance the clock by ${stepsValid ? stepsNum * s.step_hours : "?"} h`}
              data-testid="sim-step"
            >
              Step
            </Button>
          </div>
          <div className="flex items-center gap-1.5">
            <label htmlFor="speed" className="text-[12.5px] text-ink-2">
              Speed
            </label>
            <div className="w-[6.5rem]">
              <Select
                id="speed"
                value={String(s.speed)}
                onChange={(e) => (clearErrors(), speedM.mutate(Number(e.target.value)))}
                disabled={busy}
                title="Simulated hours per real second while running"
                data-testid="sim-speed"
              >
                {[...new Set([...SPEEDS, s.speed])]
                  .sort((a, b) => a - b)
                  .map((v) => (
                    <option key={v} value={v}>
                      {v} h/s
                    </option>
                  ))}
              </Select>
            </div>
          </div>
        </div>

        {/* Destructive actions sit apart from playback, with a divider on wide panels. */}
        <div className="flex items-center gap-2 @2xl:ml-auto @2xl:border-l @2xl:border-line @2xl:pl-4" role="group" aria-label="Session actions">
          <Button
            variant="ghost"
            onClick={() => setConfirmReset(true)}
            disabled={busy || !started}
            loading={pending("reset")}
            icon={<RotateCcw className="size-4" aria-hidden />}
            title="Return the clock to the start; this session's alerts are cleared"
            data-testid="sim-reset"
          >
            Reset
          </Button>
          <Button variant="danger" disabled={busy} onClick={() => setConfirmDelete(true)} icon={<Trash2 className="size-4" aria-hidden />} data-testid="sim-delete">
            Delete
          </Button>
        </div>
      </div>
      {err && (
        <div className="mt-3">
          <ErrorState error={err} compact />
        </div>
      )}
      <Dialog
        open={confirmReset}
        onClose={() => setConfirmReset(false)}
        title="Reset this session?"
        description="The replay returns to before its first observation and is paused."
        footer={
          <>
            <Button variant="ghost" onClick={() => setConfirmReset(false)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              loading={pending("reset")}
              disabled={busy}
              data-testid="sim-reset-confirm"
              onClick={() => (
                clearErrors(),
                action.mutate("reset", {
                  onSuccess: () => {
                    setConfirmReset(false);
                    notify({ tone: "info", title: "Session reset", body: "Clock returned to the start; this session's alerts were deleted." });
                  },
                  onError: () => setConfirmReset(false),
                })
              )}
            >
              Reset session
            </Button>
          </>
        }
      >
        <ul className="list-disc space-y-1 pl-4 text-[13px] text-ink-2" data-testid="reset-consequences">
          <li>
            {nAlerts > 0 ? (
              <>
                <strong className="text-ink">
                  All {nAlerts} alert{nAlerts === 1 ? "" : "s"} raised in this session
                </strong>{" "}
                ({nOpen} open, {nAlerts - nOpen} acknowledged) and their acknowledgement records are permanently deleted.
              </>
            ) : (
              "This session has no alerts yet; any raised later start again from the beginning."
            )}
          </li>
          <li>Revealed observations and risk scores are hidden again until the clock moves forward.</li>
          <li>The cohort, model, alert threshold, cooldown and speed are kept. Nothing about the synthetic patients changes.</li>
        </ul>
      </Dialog>
      <Dialog
        open={confirmDelete}
        onClose={() => setConfirmDelete(false)}
        title="Delete this session?"
        description="The session and its alerts are removed from the local database. The cohort is kept."
        footer={
          <>
            <Button variant="ghost" onClick={() => setConfirmDelete(false)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              loading={del.isPending}
              data-testid="sim-delete-confirm"
              onClick={() =>
                del.mutate(s.session_id, {
                  onSuccess: () => {
                    setConfirmDelete(false);
                    onDeleted();
                    notify({ tone: "info", title: "Session deleted" });
                  },
                })
              }
            >
              Delete session
            </Button>
          </>
        }
      >
        <p className="text-[13px] text-ink-2">
          Session <span className="font-mono">{s.session_id}</span>
        </p>
      </Dialog>
    </div>
  );
}

/** Compact strip of the current risk picture, derived only from the session state. */
export function RiskSummary({ counts, total, openAlerts, alertTotal }: { counts: Record<string, number>; total: number; openAlerts: number; alertTotal: number }) {
  const items: {
    key: string;
    label: string;
    value: number;
    hint?: string;
    tone?: string;
  }[] = [
    { key: "total", label: "Patients", value: total },
    {
      key: "high",
      label: "High risk",
      value: counts.high ?? 0,
      tone: "bg-risk-high",
    },
    {
      key: "moderate",
      label: "Moderate risk",
      value: counts.moderate ?? 0,
      tone: "bg-risk-moderate",
    },
    {
      key: "low",
      label: "Low risk",
      value: counts.low ?? 0,
      tone: "bg-risk-low",
    },
    {
      key: "not_scored",
      label: "Not yet scored",
      value: counts.not_scored ?? 0,
      hint: "no observation revealed",
    },
    {
      key: "alerts",
      label: "Open alerts",
      value: openAlerts,
      hint: `of ${alertTotal} in this session`,
    },
  ];
  const extra = Object.entries(counts).filter(([k, v]) => !["high", "moderate", "low", "not_scored"].includes(k) && v > 0);
  return (
    <section aria-label="Session risk summary at the simulated clock" className="@container" data-testid="risk-summary">
      <dl className="grid grid-cols-3 overflow-hidden rounded-lg border border-line bg-line gap-px @3xl:grid-cols-6">
        {items.map((i) => (
          <div key={i.key} className="min-w-0 bg-surface px-3 py-2.5 sm:px-4" data-testid={`summary-${i.key}`}>
            <dt className="flex items-center gap-1.5 text-[12px] leading-tight text-ink-2">
              {i.tone && <span className={cx("size-2 shrink-0 rounded-full", i.tone)} aria-hidden />}
              <span className="truncate">{i.label}</span>
            </dt>
            <dd className="mt-0.5 font-display text-[20px] leading-tight font-bold text-ink tabular">
              {i.value}
              {i.hint && <span className="sr-only">, {i.hint}</span>}
            </dd>
          </div>
        ))}
      </dl>
      {extra.length > 0 && <p className="mt-1.5 text-[12px] text-ink-3">Other model categories: {extra.map(([k, v]) => `${humanize(k)} ${v}`).join(", ")}</p>}
    </section>
  );
}

/**
 * Slim replay bar for the single-pane patient view on narrow screens: it stays under the
 * top bar while the patient's charts scroll, so going back and the main playback actions
 * never need a long scroll. It shares the session's busy state with the full panel.
 */
export function ReplayBar({ s, onBack, className }: { s: SimulationState; onBack: () => void; className?: string }) {
  const action = useSimulationAction(s.session_id);
  const stepM = useStep(s.session_id);
  const busy = useSessionBusy(s.session_id);
  const running = s.status === "running";
  const started = s.current_time !== null;
  const done = s.status === "completed";
  return (
    <div
      className={cx("sticky top-16 z-20 -mx-1 flex items-center gap-2 rounded-lg border border-line bg-surface/95 px-2 py-1.5 shadow-sm backdrop-blur", className)}
      role="group"
      aria-label="Replay bar"
      data-testid="replay-bar"
    >
      <Button variant="ghost" size="sm" onClick={onBack} icon={<ArrowLeft className="size-4" aria-hidden />} className="shrink-0" data-testid="back-to-patients">
        Patients
        <span className="sr-only"> (back to the roster)</span>
      </Button>
      <p className="min-w-0 flex-1 truncate text-center text-[12.5px] text-ink-2 tabular">
        <span className="sr-only">Simulated time </span>
        <Clock3 className="mr-1 inline size-3.5 align-[-2px] text-ink-3" aria-hidden />
        {s.current_time ? simTime(s.current_time) : "not started"}
      </p>
      {running ? (
        <Button size="sm" variant="secondary" onClick={() => action.mutate("pause")} disabled={busy} loading={action.isPending} aria-label="Pause replay" icon={<Pause className="size-4" aria-hidden />} data-testid="bar-pause" />
      ) : (
        <Button
          size="sm"
          variant="secondary"
          onClick={() => action.mutate(started ? "resume" : "start")}
          disabled={busy || done}
          loading={action.isPending}
          aria-label={started ? "Resume replay" : "Start replay"}
          icon={<Play className="size-4" aria-hidden />}
          data-testid="bar-play"
        />
      )}
      <Button
        size="sm"
        variant="secondary"
        onClick={() => stepM.mutate(1)}
        disabled={busy || done || running}
        loading={stepM.isPending}
        aria-label={`Step ${s.step_hours} h`}
        title={running ? "Pause the replay to step manually" : undefined}
        icon={<SkipForward className="size-4" aria-hidden />}
        data-testid="bar-step"
      >
        +{s.step_hours}&nbsp;h
      </Button>
      {(action.error || stepM.error) && <span className="sr-only" role="alert">The replay action failed; use the session panel to retry.</span>}
    </div>
  );
}
