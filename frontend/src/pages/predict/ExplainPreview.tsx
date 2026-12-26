/**
 * Compact explanation of the displayed prediction. It is requested only on demand, with
 * the exact rows that produced the prediction, and shows contributions in the model's own
 * explained output space (never as percentage points of probability).
 */
import type { UseMutationResult } from "@tanstack/react-query";
import { ArrowDownRight, ArrowUpRight, BrainCircuit, ExternalLink, TriangleAlert } from "lucide-react";
import { useNavigate } from "react-router";

import { ApiError } from "../../api/client";
import type { ExplainPredictionRequest, PredictionExplanation } from "../../api/types";
import { Badge, Button, cx, Skeleton } from "../../components/ui/primitives";
import { ErrorState } from "../../components/ui/states";
import { humanize, num, outputSpaceLabel, pct, signed, simTimeLong } from "../../lib/format";
import { featureName } from "../../lib/features";
import { signalLabel } from "../../lib/signals";
import { CUSTOM_PATIENT_ID, type ScoredRun } from "./shared";

export type ExplainMutation = UseMutationResult<PredictionExplanation, Error, ExplainPredictionRequest>;

export const explainRequestFor = (run: ScoredRun): ExplainPredictionRequest => ({
  patient_id: run.patientId ?? CUSTOM_PATIENT_ID,
  observations: run.rows,
  model_id: run.response.model.model_id,
  top_k: 10,
});

function ScaleNote({ e }: { e: PredictionExplanation }) {
  const space = e.explanation.explained_output;
  const unit = outputSpaceLabel(space);
  return (
    <p className="text-[12px] text-ink-2" data-testid="explain-scale">
      SHAP explains the model's score before calibration. Base value {signed(e.explanation.base_value)} + contributions {signed(e.explanation.contributions_sum)} = model output {signed(e.explanation.model_output)}, all in{" "}
      <strong className="font-semibold text-ink">{unit}</strong>.{" "}
      {space === "log_odds" || space === "decision_score"
        ? "They are not percentage-point changes in probability."
        : "They are on the model's uncalibrated probability scale, not the calibrated probability shown above."}{" "}
      Calibration then maps that score to the {pct(e.prediction.calibrated_probability)} shown above
      {e.explanation.calibrated_output.exact ? " (a monotone transformation, so the direction of each contribution is kept)" : ""}.
    </p>
  );
}

export function ExplainPreview({ run, explain, stale, label }: { run: ScoredRun; explain: ExplainMutation; stale: boolean; label: string }) {
  const navigate = useNavigate();
  const e = explain.data;
  const unavailable = explain.error instanceof ApiError && (explain.error.status === 503 || explain.error.status === 501);
  return (
    <section aria-labelledby="explain-preview-title" className="space-y-3 border-t border-line pt-4" data-testid="explain-preview">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="explain-preview-title" className="font-display text-[15px] font-semibold text-ink">
          Why the model gave this score
        </h3>
        {!e && (
          <Button
            variant="secondary"
            size="sm"
            icon={<BrainCircuit className="size-4" aria-hidden />}
            loading={explain.isPending}
            disabled={stale}
            title={stale ? "Predict again before explaining: the inputs changed" : undefined}
            onClick={() => explain.mutate(explainRequestFor(run))}
            data-testid="explain-prediction"
          >
            Explain this prediction
          </Button>
        )}
      </div>
      {!e && !explain.isPending && !explain.error && (
        <p className="text-[12.5px] text-ink-3">SHAP feature contributions for this exact prediction, computed on request from the same rows. Nothing is shown until they are computed.</p>
      )}
      {explain.isPending && (
        <div aria-busy="true" aria-label="Computing the explanation" className="space-y-2" data-testid="explain-loading">
          <p className="text-[12.5px] text-ink-2">Computing SHAP contributions…</p>
          {[0, 1, 2, 3].map((i) => (
            <Skeleton key={i} className="h-5 w-full" />
          ))}
        </div>
      )}
      {explain.error && (
        <div data-testid="explain-unavailable">
          {unavailable && <p className="mb-2 text-[12.5px] text-ink-2">The explanation is unavailable for this model; the prediction above is unaffected.</p>}
          <ErrorState error={explain.error} compact onRetry={() => explain.mutate(explainRequestFor(run))} />
        </div>
      )}
      {e && <ExplanationSummary e={e} label={label} onOpen={() => navigate("/app/explain", { state: { fromPredict: { explanation: e, label, custom: run.patientId === null } } })} />}
    </section>
  );
}

function ExplanationSummary({ e, label, onOpen }: { e: PredictionExplanation; label: string; onOpen: () => void }) {
  const unit = outputSpaceLabel(e.explanation.explained_output);
  const top = [...e.top_contributions].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 8);
  const max = Math.max(...top.map((c) => Math.abs(c.contribution)), 1e-9);
  const missing = Object.entries(e.missing_indicators)
    .filter(([, v]) => v)
    .map(([k]) => signalLabel(k));
  return (
    <div className="space-y-3" data-testid="explanation">
      <div className="flex flex-wrap gap-1.5 text-[12px]">
        <Badge tone="accent">Method: {humanize(e.explanation.method)}</Badge>
        <Badge>Scale: {unit}</Badge>
        <Badge>At {simTimeLong(e.timestamp)}</Badge>
      </div>
      <table className="w-full table-fixed text-[12.5px]">
        <caption className="sr-only">Largest feature contributions to this prediction, in {unit}</caption>
        <thead className="text-left text-[11.5px] text-ink-3">
          <tr>
            <th scope="col" className="w-[42%] pb-1 font-medium">Feature</th>
            <th scope="col" className="w-[18%] pb-1 text-right font-medium">Feature value</th>
            <th scope="col" className="pb-1 pl-3 font-medium">Contribution</th>
          </tr>
        </thead>
        <tbody>
          {top.map((c) => {
            const up = c.contribution > 0;
            const zero = c.contribution === 0;
            const Icon = up ? ArrowUpRight : ArrowDownRight;
            const f = featureName(c.feature);
            return (
              <tr key={c.feature} className="border-t border-line" data-testid="contribution-row">
                <td className="py-1.5 pr-2 align-top">
                  <span className={cx("block font-medium text-ink", f.derived ? "text-[12px]" : "")}>{f.name}</span>
                  <span className="block truncate font-mono text-[11px] text-ink-3" title={c.feature}>
                    {c.feature}
                  </span>
                </td>
                <td className="py-1.5 text-right align-top tabular">{c.is_missing ? <Badge>missing</Badge> : num(c.value, 2)}</td>
                <td className="py-1.5 pl-3 align-top">
                  <div className="flex items-center gap-2">
                    {/* Diverging bar around a centre line: right raises, left lowers the model output. */}
                    <div className="relative h-2.5 min-w-0 flex-1" aria-hidden>
                      <span className="absolute inset-y-[-2px] left-1/2 w-px bg-line-strong" />
                      <span
                        className={cx("absolute inset-y-0 rounded-sm", up ? "left-1/2 bg-risk-high/70" : "right-1/2 bg-accent/70")}
                        style={{ width: `${(Math.abs(c.contribution) / max) * 50}%` }}
                      />
                    </div>
                    <span className="inline-flex w-[4.5rem] shrink-0 items-center justify-end gap-0.5 tabular">
                      {!zero && <Icon className={cx("size-3.5", up ? "text-risk-high" : "text-accent-strong")} aria-hidden />}
                      {signed(c.contribution)}
                      <span className="sr-only"> {zero ? "no effect on" : up ? "raises" : "lowers"} the model output</span>
                    </span>
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="flex flex-wrap gap-x-4 gap-y-1 text-[11.5px] text-ink-3">
        <span className="inline-flex items-center gap-1">
          <ArrowUpRight className="size-3.5 text-risk-high" aria-hidden /> raises the model output
        </span>
        <span className="inline-flex items-center gap-1">
          <ArrowDownRight className="size-3.5 text-accent-strong" aria-hidden /> lowers it
        </span>
      </p>
      <ScaleNote e={e} />
      {(e.api?.warnings ?? []).map((w) => (
        <p key={w} className="flex gap-2 rounded-md border border-risk-moderate/35 bg-risk-moderate-soft px-3 py-2 text-[12px] text-ink" data-testid="explain-warning">
          <TriangleAlert className="mt-0.5 size-3.5 shrink-0 text-risk-moderate" aria-hidden />
          {w}
        </p>
      ))}
      <p className="text-[12px] text-ink-2" data-testid="explain-missing">
        <span className="font-medium text-ink">Not measured in the explained row: </span>
        {missing.length ? missing.join(", ") : "none"}. {e.missing_features.length} engineered feature{e.missing_features.length === 1 ? " was" : "s were"} missing.
      </p>
      <p className="text-[12px] text-ink-3">Attributions describe how this model, trained on synthetic data, used its inputs. They are not medical causes.</p>
      <Button variant="secondary" size="sm" icon={<ExternalLink className="size-3.5" aria-hidden />} onClick={onOpen} data-testid="open-explain-workspace" aria-label={`Open the full explanation of ${label} in the Explainability workspace`}>
        Open in Explainability workspace
      </Button>
    </div>
  );
}
