/**
 * Renders a schema-6.0 prediction explanation. Contributions are shown in the model's
 * explained output space (log-odds, decision score or probability) and are labelled as
 * such; they are never converted to or described as percentage points.
 */
import { AlertTriangle, Info } from "lucide-react";

import type { ApiExplainBlock, PredictionExplanation } from "../../api/types";
import { humanize, num, outputSpaceLabel, pct, shortHash, signed, simTimeLong } from "../../lib/format";
import { featureLabel, featureName, featureShort } from "../../lib/features";
import { signalLabel } from "../../lib/signals";
import { RankedBars, SignedBars, Waterfall } from "../charts/Bars";
import { RiskBadge } from "../ui/RiskBadge";
import { Badge, Card, KeyValues, Notice } from "../ui/primitives";
import { ProvenanceBadge } from "./models";

export function ExplanationMeta({ api }: { api?: ApiExplainBlock }) {
  if (!api) return null;
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2 text-[12.5px]">
        <Badge tone="accent">{api.model_id}</Badge>
        <Badge>version {api.model_version}</Badge>
        <ProvenanceBadge status={api.provenance_status} />
      </div>
      <p className="text-[12.5px] text-ink-2">
        <span className="font-medium text-ink">Background: </span>
        {api.background.used
          ? `${api.background.source}${api.background.rows ? ` · ${api.background.rows} rows` : ""}${api.background.patients ? ` from ${api.background.patients} training patients` : ""}${api.background.sha256 ? ` · sha256 ${shortHash(api.background.sha256)}` : ""}`
          : (api.background.reason ?? api.background.source)}
      </p>
      {api.warnings.map((w) => (
        <Notice key={w} tone="warn" icon={<AlertTriangle className="size-4 text-risk-moderate" />}>
          {w}
        </Notice>
      ))}
    </div>
  );
}

export function ExplanationView({ e, compact = false }: { e: PredictionExplanation; compact?: boolean }) {
  const space = e.explanation.explained_output;
  const unit = outputSpaceLabel(space);
  const groups = Object.entries(e.group_contributions).map(([k, v]) => ({ name: e.group_labels[k] ?? humanize(k), value: v }));
  const missingSignals = Object.entries(e.missing_indicators).filter(([, v]) => v).map(([k]) => signalLabel(k));
  const cal = e.explanation.calibrated_output;
  return (
    <div className="space-y-4" data-testid="explanation">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
        <Card title="Prediction being explained">
          <div className="mb-3 flex flex-wrap items-center gap-3">
            <span className="text-3xl font-semibold tracking-tight text-ink">{pct(e.prediction.calibrated_probability)}</span>
            <RiskBadge category={e.prediction.risk_category} />
            {e.prediction.alert ? <Badge tone="danger">Above alert threshold</Badge> : <Badge>Below alert threshold</Badge>}
          </div>
          <KeyValues
            items={[
              ["Patient / time", `${e.patient_id} · ${simTimeLong(e.timestamp)}`],
              ["Calibrated probability", pct(e.prediction.calibrated_probability)],
              ["Uncalibrated probability", pct(e.prediction.uncalibrated_probability)],
              ["Alert threshold", pct(e.prediction.threshold)],
              ["Model score", `${num(e.prediction.model_score, 3)} (${outputSpaceLabel(e.prediction.model_score_space)})`],
              ["Explanation method", `${humanize(e.explanation.method)} · ${humanize(e.explanation.algorithm)}`],
              ["Explained output", unit],
              ["Base value (expected output)", `${signed(e.explanation.base_value)} ${unit}`],
              ["Sum of contributions", `${signed(e.explanation.contributions_sum)} ${unit}`],
              ["Additivity error", num(e.explanation.additivity_error, 6)],
            ]}
          />
        </Card>
        <Card title="How to read this">
          <div className="space-y-2.5 text-[13px] text-ink-2">
            <Notice tone="info" icon={<Info className="size-4 text-info" />}>
              Contributions are in <strong className="text-ink">{unit}</strong>: base value + contributions = model output (
              {signed(e.explanation.model_output)}). {space === "log_odds" || space === "decision_score" ? "They are not percentage-point changes in probability." : "They are on the uncalibrated probability scale, not the calibrated probability shown above."}
            </Notice>
            <p>
              <span className="font-medium text-ink">Calibration: </span>
              {cal.exact ? (cal.note ?? cal.reason) : cal.reason ?? "The calibrated probability is not an exact sum of these contributions."}
            </p>
            {e.api && <p>{e.api.units_note}</p>}
            <p>
              Feature attributions describe how this model, trained on synthetic data, used its inputs. They do not show
              medical causes.
            </p>
            {!compact && <ExplanationMeta api={e.api} />}
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Contribution waterfall" description={`Largest contributions, in ${unit}`}>
          <Waterfall
            title="From base value to model output"
            base={e.explanation.base_value}
            output={e.explanation.model_output}
            contributions={e.top_contributions.map((c) => ({ name: featureShort(c.feature), value: c.contribution }))}
            unit={unit}
          />
        </Card>
        <Card title="Positive and negative contributions" description="Top features pushing the score up and down">
          <SignedBars
            title="Signed contributions"
            unit={unit}
            data={[...e.positive_contributions, ...e.negative_contributions].map((c) => ({
              name: featureShort(c.feature),
              value: c.contribution,
              detail: `${featureLabel(c.feature)}: ${c.is_missing ? "missing" : num(c.value, 2)}`,
            }))}
          />
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Feature-group contributions" description="Sum of member contributions (additive)">
          <SignedBars title="Group contributions" unit={unit} data={groups} />
        </Card>
        <Card title="Observed values and missingness">
          <div className="space-y-3">
            <table className="w-full text-[12.5px]">
              <caption className="sr-only">Top contributing features with observed values</caption>
              <thead className="text-left text-ink-3">
                <tr>
                  <th scope="col" className="border-b border-line py-1 font-medium">Feature</th>
                  <th scope="col" className="border-b border-line py-1 font-medium">Kind</th>
                  <th scope="col" className="border-b border-line py-1 font-medium">Group</th>
                  <th scope="col" className="border-b border-line py-1 pr-3 text-right font-medium">Value</th>
                  <th scope="col" className="border-b border-line py-1 text-right font-medium">Contribution</th>
                </tr>
              </thead>
              <tbody>
                {e.top_contributions.map((c) => (
                  <tr key={c.feature} className="border-b border-line last:border-0">
                    <td className="py-1 pr-2 text-ink">
                      {featureLabel(c.feature)}
                      <span className="block font-mono text-[10.5px] text-ink-3">{c.feature}</span>
                    </td>
                    <td className="py-1 pr-2 text-[11.5px] text-ink-2">{featureName(c.feature).derived ? "engineered" : "raw measurement"}</td>
                    <td className="py-1 text-ink-2">{e.group_labels[c.group] ?? humanize(c.group)}</td>
                    <td className="py-1 pr-3 text-right tabular">{c.is_missing ? <Badge>missing</Badge> : num(c.value, 2)}</td>
                    <td className="py-1 text-right tabular">{signed(c.contribution)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-[12px] text-ink-3">
              Raw measurements are values as recorded. Engineered features are computed causally from this patient's earlier rows (rolling statistics, trends, counts, carried-forward values).
            </p>
            <p className="text-[12.5px] text-ink-2">
              <span className="font-medium text-ink">Not measured at this time: </span>
              {missingSignals.length ? missingSignals.join(", ") : "none"}. {e.missing_features.length} engineered features were
              missing; tree models handle missing values natively, linear/KNN/SVM pipelines impute them with training medians.
            </p>
          </div>
        </Card>
      </div>
      <p className="text-[12px] text-ink-3">{e.disclaimer}</p>
    </div>
  );
}

export function GroupImportance({ title, groups, labels, unit }: { title: string; groups: Record<string, number>; labels?: Record<string, string>; unit: string }) {
  return <RankedBars title={title} unit={unit} data={Object.entries(groups).map(([k, v]) => ({ name: labels?.[k] ?? humanize(k), value: v }))} />;
}
