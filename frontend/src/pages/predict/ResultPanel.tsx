/**
 * The right-hand result panel and its states. A result is always shown with the model and
 * the inputs that produced it; when the inputs change afterwards it is marked stale and
 * dimmed rather than silently presented as current.
 */
import { AlertOctagon, CheckCircle2, CircleSlash, History, Info, Loader2, ServerOff, TriangleAlert } from "lucide-react";
import { forwardRef, type ReactNode } from "react";

import type { ModelSummary, RiskBand } from "../../api/types";
import { RiskTrendChart } from "../../components/charts/TimeSeries";
import { PredictionWarnings } from "../../components/domain/Warnings";
import { DataTable } from "../../components/ui/DataTable";
import { Badge, cx, Skeleton } from "../../components/ui/primitives";
import { RiskBadge } from "../../components/ui/RiskBadge";
import { ErrorState } from "../../components/ui/states";
import { riskStyle } from "../../lib/risk";
import { algorithmLabel, int, num, pct, shortHash, simTimeLong } from "../../lib/format";
import { ExplainPreview, type ExplainMutation } from "./ExplainPreview";
import { RiskScale } from "./RiskScale";
import type { Ready } from "./Sources";
import { FAILURE_TITLE, failureKind, modelName, type BatchRun, type Job, type Provenance, type Run, type ScoredRun } from "./shared";

export function provenanceText(p: Provenance): string {
  switch (p.kind) {
    case "patient":
      return `${p.patientId}${p.edited ? " (edited rows)" : ""} · ${p.cohortName}`;
    case "session":
      return `${p.patientId} · session ${p.sessionId}${p.clock ? ` at simulated ${simTimeLong(p.clock)}` : ""}`;
    case "custom":
      return "Custom observation";
    case "batch":
      return `${p.patients} patients · ${p.cohortName}`;
  }
}

function Shell({ title, icon, children, tone = "neutral", testId }: { title: string; icon: ReactNode; children: ReactNode; tone?: "neutral" | "warn" | "danger"; testId: string }) {
  return (
    <div className="space-y-3" data-testid={testId}>
      <div className="flex items-center gap-2.5">
        <span
          className={cx(
            "grid size-9 shrink-0 place-items-center rounded-full",
            tone === "danger" ? "bg-risk-high-soft text-risk-high" : tone === "warn" ? "bg-risk-moderate-soft text-risk-moderate" : "bg-accent-soft text-accent-strong",
          )}
          aria-hidden
        >
          {icon}
        </span>
        <h3 className="font-display text-[16px] font-semibold text-ink">{title}</h3>
      </div>
      <div className="space-y-2 text-[13px] text-ink-2">{children}</div>
    </div>
  );
}

export function ReadyState({ model, ready, blocked, tone }: { model: ModelSummary | undefined; ready: Ready | null; blocked: string | null; tone?: "missing" | "invalid" }) {
  if (blocked) {
    return (
      <Shell testId={tone === "missing" ? "state-missing" : tone === "invalid" ? "state-invalid" : "state-waiting"} title={tone === "missing" ? "No observations to score" : tone === "invalid" ? "Check the inputs" : "Not ready yet"} icon={tone ? <TriangleAlert className="size-4.5" /> : <Loader2 className="size-4.5 motion-safe:animate-spin" />} tone={tone ? "warn" : "neutral"}>
        <p>{blocked}</p>
      </Shell>
    );
  }
  if (!ready) return null;
  const noMeasurements = tone === "missing";
  return (
    <Shell testId={noMeasurements ? "state-missing" : "state-ready"} title={noMeasurements ? "Ready, but nothing is measured" : "Ready to predict"} icon={noMeasurements ? <TriangleAlert className="size-4.5" /> : <CheckCircle2 className="size-4.5" />} tone={noMeasurements ? "warn" : "neutral"}>
      <p className="font-medium text-ink">{ready.title}</p>
      {ready.lines.map((l) => (
        <p key={l}>{l}</p>
      ))}
      {noMeasurements ? (
        <p>Every measurement is blank, so the model would score age and time alone. Enter at least one measurement for a meaningful estimate.</p>
      ) : ready.missing && ready.missing.length > 0 ? (
        <p>
          <span className="font-medium text-ink">Not measured in the scored row:</span> {ready.missing.join(", ")}. They are sent as missing; nothing is filled in.
        </p>
      ) : null}
      <p>
        Model: <span className="font-medium text-ink">{modelName(model)}</span> · threshold {pct(model?.threshold)}. Press <span className="font-medium text-ink">Predict risk</span> to score.
      </p>
    </Shell>
  );
}

export function LoadingState({ job }: { job: Job }) {
  return (
    <div aria-busy="true" className="space-y-3" data-testid="state-loading">
      <p className="flex items-center gap-2 text-[13px] text-ink-2">
        <Loader2 className="size-4 motion-safe:animate-spin" aria-hidden />
        Scoring {provenanceText(job.provenance)} with {job.modelLabel ?? "the selected model"}…
      </p>
      <Skeleton className="h-10 w-40" />
      <Skeleton className="h-12 w-full" />
      <Skeleton className="h-24 w-full" />
    </div>
  );
}

export function FailureState({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const kind = failureKind(error);
  const Icon = kind === "unreachable" ? ServerOff : kind === "model" ? CircleSlash : AlertOctagon;
  return (
    <Shell testId={`state-${kind}`} title={FAILURE_TITLE[kind]} icon={<Icon className="size-4.5" />} tone="danger">
      <p>
        {kind === "unreachable"
          ? "The local backend could not be reached, so nothing was scored."
          : kind === "model"
            ? "The selected model could not be used. Choose another model or check the model registry."
            : kind === "invalid"
              ? "Nothing was scored. The backend's validation details are below."
              : "Nothing was scored."}
      </p>
      <ErrorState error={error} compact onRetry={onRetry} />
    </Shell>
  );
}

function Facts({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-1 gap-x-6 gap-y-2.5 text-[12.5px] @sm:grid-cols-2" data-testid="result-facts">
      {items.map(([k, v]) => (
        <div key={k} className="min-w-0">
          <dt className="text-ink-3">{k}</dt>
          <dd className="font-medium text-ink">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function StaleBanner({ stale }: { stale: boolean }) {
  if (!stale) return null;
  return (
    <div role="status" className="flex items-start gap-2 rounded-md border border-risk-moderate/40 bg-risk-moderate-soft px-3 py-2 text-[12.5px] text-ink" data-testid="result-stale">
      <History className="mt-0.5 size-4 shrink-0 text-risk-moderate" aria-hidden />
      <span>
        <strong className="font-semibold">Out of date.</strong> The model or inputs changed after this prediction, or the replay has revealed more observations. It still describes the earlier inputs listed below; press Predict risk to score the current ones.
      </span>
    </div>
  );
}

export const ScoredResult = forwardRef<HTMLHeadingElement, { run: ScoredRun; stale: boolean; explain: ExplainMutation }>(function ScoredResult({ run, stale, explain }, ref) {
  const { model, result } = run.response;
  const last = result.predictions.at(-1);
  const h = result.history as { type?: string; n_observations?: number; span_hours?: number };
  const single = h.type === "single_observation";
  const p = run.provenance;
  const label = provenanceText(p);
  return (
    <div className="space-y-4" data-testid="prediction-result" data-stale={stale}>
      <StaleBanner stale={stale} />
      <div className={cx("space-y-4", stale && "opacity-85 grayscale")}>
        <div>
          <h3 ref={ref} tabIndex={-1} className="font-display text-[15px] font-semibold text-ink-2 outline-none">
            Model-estimated risk
          </h3>
          <p className="text-[12.5px] text-ink-3">{label}</p>
        </div>
        {last ? (
          <>
            <div className="flex flex-wrap items-end gap-x-3 gap-y-2">
              <span className="font-display text-5xl leading-none font-semibold tracking-tight text-ink tabular" data-testid="prediction-probability">
                {pct(last.probability)}
              </span>
              <div className="flex flex-wrap items-center gap-1.5 pb-1">
                <RiskBadge category={last.risk_category} />
                {last.above_threshold ? (
                  <Badge tone="danger">
                    <AlertOctagon className="size-3.5" aria-hidden /> At or above alert threshold
                  </Badge>
                ) : (
                  <Badge>Below alert threshold</Badge>
                )}
              </div>
            </div>
            <RiskScale probability={last.probability} threshold={model.threshold} bands={(model.risk_bands ?? []) as RiskBand[]} />
          </>
        ) : (
          <p className="text-[13px] text-ink-2">The backend returned no prediction for these rows.</p>
        )}
        <p className="flex gap-2 rounded-md bg-surface-2 px-3 py-2 text-[12.5px] text-ink-2">
          <Info className="mt-0.5 size-4 shrink-0 text-ink-3" aria-hidden />
          <span>
            The model's calibrated probability that the simulated deterioration begins within 6 hours, learned from synthetic data. It is not a diagnosis, and it is not the model's accuracy.
          </span>
        </p>
        <Facts
          items={[
            ["Model", <span key="m">{algorithmLabel(model.algorithm)} <span className="font-mono text-[11.5px] font-normal text-ink-3">{model.model_id} · {shortHash(model.artifact_sha256, 8)}</span></span>],
            ["Decision threshold", <span key="t">{pct(model.threshold)} <span className="font-normal text-ink-3">(validation-derived)</span></span>],
            ["Scored observation", simTimeLong(last?.timestamp)],
            ["Context", single ? "Single observation, no history" : `${int(h.n_observations ?? 0)} observations over ${num(h.span_hours ?? 0, 0)} h`],
            ["Status", stale ? <span key="s" className="text-risk-moderate">Out of date</span> : <span key="s">Current for these inputs</span>],
            ["Category bands", ((model.risk_bands ?? []) as RiskBand[]).map((b) => `${riskStyle(b.category).label}${b.upper != null ? ` < ${pct(b.upper)}` : ""}`).join(" · ")],
          ]}
        />
        {p.kind === "session" && p.sessionModelId && (p.sessionModelId !== model.model_id || (p.sessionThreshold != null && Math.abs(p.sessionThreshold - (model.threshold ?? 0)) > 1e-9)) && (
          <p className="text-[12.5px] text-ink-2" data-testid="session-difference">
            The session monitors with <span className="font-mono text-[12px]">{p.sessionModelId}</span> at a {pct(p.sessionThreshold)} alert threshold. This prediction uses {modelName(model)} and its own {pct(model.threshold)} threshold, so it can differ from the session's alerts.
          </p>
        )}
        {single && (
          <div className="flex gap-2 rounded-md border border-risk-moderate/35 bg-risk-moderate-soft px-3 py-2 text-[12.5px] text-ink">
            <TriangleAlert className="mt-0.5 size-4 shrink-0 text-risk-moderate" aria-hidden />
            <span>
              <strong className="block font-semibold">Limited historical context</strong>
              A single observation gives the model no trend, so the same values can score differently inside a full history.
            </span>
          </div>
        )}
        {result.predictions.length > 1 && (
          <RiskTrendChart
            title="Risk over the supplied history"
            points={result.predictions}
            threshold={model.threshold}
            height={200}
          />
        )}
        {(result.warnings.length > 0 || result.validation_warnings.length > 0) && (
          <details className="group rounded-md border border-line px-3 py-2">
            <summary className="cursor-pointer text-[12.5px] font-medium text-ink-2">
              Input notes from the backend ({result.warnings.length + result.validation_warnings.length})
            </summary>
            <div className="mt-2">
              <PredictionWarnings issues={result.validation_warnings} warnings={result.warnings} />
            </div>
          </details>
        )}
      </div>
      {/* The explanation belongs to the same (possibly out-of-date) prediction, so it dims with it. */}
      <div className={cx(stale && "opacity-85 grayscale")}>
        <ExplainPreview run={run} explain={explain} stale={stale} label={label} />
      </div>
      <p className="text-[11.5px] text-ink-3">{run.response.disclaimer}</p>
    </div>
  );
});

export const BatchResult = forwardRef<HTMLHeadingElement, { run: BatchRun; stale: boolean }>(function BatchResult({ run, stale }, ref) {
  const { model, results } = run.response;
  return (
    <div className="space-y-3" data-testid="batch-result" data-stale={stale}>
      <StaleBanner stale={stale} />
      <div className={cx("space-y-3", stale && "opacity-85 grayscale")}>
        <div>
          <h3 ref={ref} tabIndex={-1} className="font-display text-[15px] font-semibold text-ink-2 outline-none">
            Batch results
          </h3>
          <p className="text-[12.5px] text-ink-3">
            {provenanceText(run.provenance)} · {algorithmLabel(model.algorithm)} <span className="font-mono">{model.model_id}</span> · threshold {pct(model.threshold)}
          </p>
        </div>
        <DataTable
          caption="Batch prediction results"
          rows={results}
          rowKey={(r) => r.patient_id ?? ""}
          initialSort={{ key: "p", dir: "desc" }}
          columns={[
            { key: "id", header: "Patient", cell: (r) => <span className="font-mono text-[12px] whitespace-nowrap">{r.patient_id}</span>, sort: (r) => r.patient_id },
            { key: "t", header: "Scored at", cell: (r) => <span className="whitespace-nowrap">{simTimeLong(r.predictions[0]?.timestamp)}</span>, sort: (r) => r.predictions[0]?.timestamp },
            { key: "p", header: "Probability", align: "right", cell: (r) => pct(r.predictions[0]?.probability), sort: (r) => r.predictions[0]?.probability },
            { key: "c", header: "Category", cell: (r) => <RiskBadge category={r.predictions[0]?.risk_category} />, sort: (r) => r.predictions[0]?.probability },
            {
              key: "th",
              header: `Threshold ${pct(model.threshold)}`,
              headerTitle: "The model's decision threshold, chosen on validation data; the backend reports whether each score reaches it",
              cell: (r) =>
                r.predictions[0] == null ? (
                  "—"
                ) : r.predictions[0].above_threshold ? (
                  <Badge tone="danger">at or above</Badge>
                ) : (
                  <span className="text-ink-2">below</span>
                ),
              sort: (r) => (r.predictions[0]?.above_threshold ? 1 : 0),
            },
            {
              key: "w",
              header: "Notes",
              align: "right",
              cell: (r) => (r.warnings.length + r.validation_warnings.length ? <Badge tone="warn" title={r.warnings.join(" ")}>{r.warnings.length + r.validation_warnings.length}</Badge> : "0"),
            },
          ]}
        />
        <p className="text-[11.5px] text-ink-3">{run.response.disclaimer}</p>
      </div>
    </div>
  );
});

export function isScored(r: Run): r is ScoredRun {
  return r.kind !== "batch";
}
