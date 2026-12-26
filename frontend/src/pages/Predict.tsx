import { PhysioNetLink } from "../components/research/PhysioNet";

/**
 * Risk prediction workspace: inputs on the left, the result on the right when the content
 * area is wide enough, stacked otherwise. Every prediction is user-initiated; a displayed
 * result is tied to the exact model and inputs that produced it (see predict/shared.ts).
 */
import { useMutation } from "@tanstack/react-query";
import { Activity, Calculator, CheckCircle2, Layers, PencilLine, RotateCcw, UserRound } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useSearchParams } from "react-router";

import { useActiveModelId, useExplainPrediction, useModels } from "../api/hooks";
import { Button, cx, Notice, PageHeader } from "../components/ui/primitives";
import { toMs } from "../components/charts/TimeSeries";
import { pct } from "../lib/format";
import { usePrefersReducedMotion } from "../lib/prefs";
import { riskStyle } from "../lib/risk";
import { ModelPicker } from "./predict/ModelPicker";
import { BatchResult, FailureState, isScored, LoadingState, ReadyState, ScoredResult } from "./predict/ResultPanel";
import { failureKind, FAILURE_TITLE, modelName, SOURCES, type Job, type Run, type Source } from "./predict/shared";
import { useBatchSource, useCustomSource, usePatientSource, useSessionSource } from "./predict/Sources";

const SOURCE_ICON: Record<Source, ReactNode> = {
  patient: <UserRound className="size-4" aria-hidden />,
  session: <Activity className="size-4" aria-hidden />,
  custom: <PencilLine className="size-4" aria-hidden />,
  batch: <Layers className="size-4" aria-hidden />,
};
const isSource = (v: string | null): v is Source => SOURCES.some((s) => s.value === v);

function Step({ n, title, children, aside }: { n: number; title: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <section aria-labelledby={`predict-step-${n}`} className="space-y-3 px-4 py-4 sm:px-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 id={`predict-step-${n}`} className="flex items-center gap-2 font-display text-[15px] font-semibold text-ink">
          <span className="grid size-5 place-items-center rounded-full bg-navy text-[11px] font-bold text-navy-ink" aria-hidden>
            {n}
          </span>
          {title}
        </h2>
        {aside}
      </div>
      {children}
    </section>
  );
}

export default function Predict() {
  const models = useModels();
  const [chosen, setChosen] = useState<string | null>(null);
  const modelId = useActiveModelId(chosen);
  const model = models.data?.items.find((m) => m.model_id === modelId);
  const [params, setParams] = useSearchParams();
  const source: Source = isSource(params.get("source")) ? (params.get("source") as Source) : "patient";

  const sources = {
    patient: usePatientSource(modelId, source === "patient"),
    session: useSessionSource(modelId, source === "session"),
    custom: useCustomSource(modelId),
    batch: useBatchSource(modelId),
  };
  const cur = sources[source];

  const run = useMutation<Run, Error, Job>({ mutationKey: ["predict"], mutationFn: (job) => job.execute() });
  const explain = useExplainPrediction();
  const [announce, setAnnounce] = useState("");
  const resultRef = useRef<HTMLHeadingElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);

  // A failed background refetch keeps the cached list usable; only a list never loaded blocks.
  const modelBlocked = models.error && !models.data
    ? "The model list could not be loaded."
    : !modelId
      ? models.isPending
        ? "Loading models…"
        : "No trained model is available."
      : model && model.status !== "available"
        ? `${modelName(model)} is unavailable${model.status_reason ? `: ${model.status_reason}` : "."}`
        : null;
  const blocked = modelBlocked ?? cur.blocked;
  const canSubmit = !run.isPending && !modelBlocked && (!!cur.job || !!cur.onBlockedSubmit);

  const result = run.data;
  // Session results also go out of date when the replay reveals more rows than were scored.
  const clockMoved =
    !!result && result.provenance.kind === "session" && !!cur.liveClock && !!result.provenance.clock && toMs(cur.liveClock) > toMs(result.provenance.clock);
  const stale = !!result && (result.sig !== cur.job?.sig || clockMoved);
  const reducedMotion = usePrefersReducedMotion();

  // Keep a focused field clear of the sticky action bar when the page scrolls to it.
  useEffect(() => {
    const el = document.documentElement;
    const prev = el.style.scrollPaddingBottom;
    el.style.scrollPaddingBottom = "4.5rem";
    return () => {
      el.style.scrollPaddingBottom = prev;
    };
  }, []);

  /** Every request goes through here (Predict and Retry), so all announce and reset alike. */
  const start = (job: Job) => {
    if (run.isPending) return; // one request at a time
    explain.reset();
    setAnnounce("");
    run.mutate(job, {
      onSuccess: (r) => {
        // Pin the model that produced the result: a Settings change elsewhere must not switch it.
        setChosen((c) => c ?? r.response.model.model_id);
        const last = isScored(r) ? r.response.result.predictions.at(-1) : undefined;
        setAnnounce(
          isScored(r)
            ? last
              ? `Prediction complete: ${pct(last.probability)}, ${riskStyle(last.risk_category).label} model risk, ${last.above_threshold ? "at or above" : "below"} the ${pct(r.response.model.threshold)} alert threshold.`
              : "Prediction complete with no scored row."
            : `Batch prediction complete for ${r.response.results.length} patients.`,
        );
      },
      onError: (e) => setAnnounce(`${FAILURE_TITLE[failureKind(e)]}. Nothing was scored.`),
    });
  };
  const submit = () => {
    if (run.isPending || modelBlocked) return;
    if (!cur.job) return cur.onBlockedSubmit?.();
    start({ ...cur.job, modelLabel: modelName(model) });
  };

  // Move focus to the result once it arrives (scrolls it into view on stacked layouts).
  useEffect(() => {
    if (run.isSuccess) resultRef.current?.focus({ preventScroll: true });
    if (run.isSuccess || run.isError) panelRef.current?.scrollIntoView?.({ block: "nearest", behavior: reducedMotion ? "auto" : "smooth" });
  }, [run.isSuccess, run.isError, run.data, reducedMotion]);

  const resetAll = () => {
    cur.reset();
    run.reset();
    explain.reset();
    setAnnounce("");
  };

  let panel: ReactNode;
  if (models.error && !models.data && !run.data) panel = <FailureState error={models.error} onRetry={() => void models.refetch()} />;
  else if (run.isPending && run.variables) panel = <LoadingState job={run.variables} />;
  else if (run.error && run.variables?.sig === cur.job?.sig) panel = <FailureState error={run.error} onRetry={run.variables ? () => start(run.variables!) : undefined} />;
  else if (result) panel = isScored(result) ? <ScoredResult ref={resultRef} run={result} stale={stale} explain={explain} /> : <BatchResult ref={resultRef} run={result} stale={stale} />;
  else panel = <ReadyState model={model} ready={cur.ready} blocked={blocked} tone={modelBlocked ? undefined : cur.tone} />;

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Synthetic data · model estimate, not a diagnosis"
        title="Risk prediction"
        description="Score synthetic observations with a trained model and see how it reached its estimate. Probabilities are calibrated on validation patients; categories use each model's validation-derived threshold."
      />
      <div className="text-sm text-ink-2">Interactive predictions use synthetic models. <PhysioNetLink /></div>
      <p className="sr-only" role="status" aria-live="polite" data-testid="predict-announcer">
        {announce}
      </p>

      <div className="@container/pw">
        <div className="grid grid-cols-1 items-start gap-5 @4xl/pw:grid-cols-[minmax(0,1.08fr)_minmax(0,1fr)]">
          <form
            noValidate
            aria-label="Prediction inputs"
            className="@container min-w-0 divide-y divide-line rounded-lg border border-line bg-surface shadow-xs"
            onSubmit={(e) => {
              e.preventDefault();
              submit();
            }}
          >
            <Step n={1} title="Choose the observations">
              <fieldset className="min-w-0">
                <legend className="sr-only">Observation source</legend>
                <div className="grid grid-cols-2 gap-2 @2xl:grid-cols-4" data-testid="source-picker">
                  {SOURCES.map((s) => (
                    <label
                      key={s.value}
                      className={cx(
                        "flex min-h-11 cursor-pointer items-center gap-2 rounded-md border px-3 py-2 text-[13px] font-semibold transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-focus",
                        source === s.value ? "border-accent bg-accent-soft/50 text-ink ring-1 ring-accent" : "border-line text-ink-2 hover:border-line-strong hover:bg-hover",
                      )}
                      data-testid={`source-${s.value}`}
                    >
                      <input
                        type="radio"
                        name="predict-source"
                        value={s.value}
                        checked={source === s.value}
                        onChange={() => setParams((p) => (p.set("source", s.value), p), { replace: true })}
                        className="sr-only"
                      />
                      <span className={source === s.value ? "text-accent-strong" : "text-ink-3"}>{SOURCE_ICON[s.value]}</span>
                      <span className="min-w-0 flex-1">{s.label}</span>
                      {source === s.value && <CheckCircle2 className="size-4 shrink-0 text-accent-strong" aria-hidden />}
                    </label>
                  ))}
                </div>
              </fieldset>
              <p className="text-[12.5px] text-ink-2" data-testid="source-description">
                {SOURCES.find((s) => s.value === source)!.description}
              </p>
              <div data-source-panel>{cur.ui}</div>
            </Step>
            <Step n={2} title="Choose the model">
              <ModelPicker value={modelId} onChange={setChosen} />
            </Step>
            <div className="sticky bottom-0 z-10 flex flex-wrap items-center gap-2 rounded-b-lg border-t border-line bg-surface/95 px-4 py-3 shadow-[0_-4px_12px_-8px_rgb(0_0_0/0.25)] backdrop-blur-sm sm:px-5">
              <Button type="submit" variant="primary" disabled={!canSubmit} loading={run.isPending} icon={<Calculator className="size-4" aria-hidden />} data-testid="predict-submit">
                Predict risk
              </Button>
              <Button type="button" variant="ghost" onClick={resetAll} disabled={run.isPending} icon={<RotateCcw className="size-4" aria-hidden />} data-testid="predict-reset">
                Reset
              </Button>
              <span className={cx("min-w-0 text-[12px]", blocked && !run.isPending ? "text-ink-2" : "text-ink-3")} data-testid="predict-status">
                {run.isPending ? `Scoring with ${run.variables?.modelLabel ?? modelName(model)}…` : (blocked ?? `${modelName(model)} · threshold ${pct(model?.threshold)}`)}
              </span>
            </div>
          </form>

          <div ref={panelRef} className="min-w-0 scroll-mt-20 rounded-lg border border-line bg-surface p-4 shadow-xs sm:p-5" aria-labelledby="result-panel-title" role="region">
            <h2 id="result-panel-title" className="sr-only">
              Prediction result
            </h2>
            <div className="@container">{panel}</div>
          </div>
        </div>
      </div>

      <Notice tone="neutral">Educational use with synthetic data only. Do not enter real patient information. Estimates are model outputs, not diagnoses or treatment advice.</Notice>
    </div>
  );
}
