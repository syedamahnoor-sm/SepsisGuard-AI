/**
 * Model evaluation. Two sources are kept apart and never ranked together:
 *  1. the supervised research report (CV on training, a validation comparison of every
 *     algorithm, one test evaluation of the validation-selected algorithm, and an
 *     early-warning replay), and
 *  2. served registry artifacts, a separate training run, each evaluated on the test
 *     split regenerated from its own provenance record.
 */
import { PhysioNetResearch } from "../components/research/PhysioNet";

import { ArrowRight, FlaskConical, Server } from "lucide-react";
import { useState } from "react";

import { useCurvesFor, useModelDetails, useModels, useReportSection } from "../api/hooks";
import type { ModelSummary } from "../api/types";
import { CalibrationChart, ConfusionMatrix, type CalibrationBin } from "../components/charts/Analytics";
import { RankedBars } from "../components/charts/Bars";
import { LabelledScatter, MultiCurveChart } from "../components/charts/Research";
import { ModelStatusBadge, ProvenanceBadge } from "../components/domain/models";
import { MetricValue, ReportSection, ResearchBrief, ScopeTag, useReport, useViewParam } from "../components/research/Research";
import { DataTable } from "../components/ui/DataTable";
import { Field, Select } from "../components/ui/forms";
import { Tabs } from "../components/ui/overlay";
import { Badge, Button, Card, cx, KeyValues, Notice, PageHeader, Skeleton, Stat } from "../components/ui/primitives";
import { ErrorState, Unavailable } from "../components/ui/states";
import { algorithmLabel, humanize, int, num, pct, shortHash, wallTime } from "../lib/format";

type Row = Record<string, number | string | null> & { algorithm: string };
type Ranking = { algorithm: string; validation_auprc?: number; validation_precision_at_target_recall?: number; validation_recall?: number };
type Selection = { criterion?: string; tolerance?: number; ranking?: Ranking[]; selected?: string; rationale?: string };
type Comparison = { table: { columns: string[]; rows: Row[] }; selection?: Selection };
type Metrics = { split: string; algorithm: string; threshold: number; metrics: Record<string, number> };
type Confusion = { split: string; labels: string[]; matrix: number[][]; layout: string };
type Calib = { split: string; calibrated: { bins: CalibrationBin[]; expected_calibration_error: number; max_calibration_error: number }; uncalibrated?: { bins: CalibrationBin[]; expected_calibration_error: number; max_calibration_error?: number } };
type EW = {
  n_patients: number;
  n_event_patients: number;
  n_alerts?: number;
  patient_detection_rate: number;
  pre_onset_detection_rate: number;
  detection_within_window: Record<string, number>;
  lead_time_hours: { n: number; median: number | null; mean: number | null };
  false_alerts_per_patient_day: number;
  non_event_patients_with_false_alert_rate: number;
  missed_event_rate: number;
  policy?: { threshold: number; cooldown_hours: number };
};
type EarlyWarning = { split: string; patient_level: EW; validation_by_model?: Record<string, EW> };
type Split = { n_patients: number; n_rows: number; row_prevalence: number; patient_event_rate?: number; n_event_patients?: number };
type Summary = {
  experiment: { name: string; algorithms: string[]; search: Record<string, unknown>; seed: number; split: number[]; target_recall: number; selection_tolerance?: number; calibration_methods?: string[]; generator?: Record<string, unknown> };
  dataset: { n_rows: number; n_patients: number };
  features: { n_features: number };
  splits: Record<string, Split | string>;
  leakage_checks: Record<string, unknown>;
  selection?: Selection;
  warnings?: string[];
  limitations?: string[];
};
type Curves = {
  model_id: string;
  split: string;
  n_rows: number;
  n_patients: number;
  prevalence: number;
  roc: { fpr: number[]; tpr: number[]; auroc?: number };
  pr: { recall: number[]; precision: number[]; auprc?: number };
  calibration: { bins: CalibrationBin[]; expected_calibration_error?: number };
  metrics_at_threshold: Record<string, number> & { confusion_matrix: { tn: number; fp: number; fn: number; tp: number } };
  point_sampling: string;
};

/** Validation metrics stored per algorithm in the comparison table. `low` = lower is better. */
const VAL_METRICS = [
  { key: "validation_auprc", label: "AUPRC calibrated" },
  { key: "validation_auprc_uncalibrated", label: "AUPRC uncalibrated" },
  { key: "validation_auroc", label: "AUROC" },
  { key: "validation_precision", label: "Precision" },
  { key: "validation_recall", label: "Recall" },
  { key: "validation_f1", label: "F1" },
  { key: "validation_specificity", label: "Specificity" },
  { key: "validation_brier", label: "Brier", low: true },
] as const;
type ValKey = (typeof VAL_METRICS)[number]["key"];

const METRIC_ROWS = [
  ["Accuracy", "accuracy"],
  ["Precision", "precision"],
  ["Recall (sensitivity)", "recall"],
  ["F1", "f1"],
  ["Specificity", "specificity"],
  ["Balanced accuracy", "balanced_accuracy"],
  ["AUROC", "auroc"],
  ["AUPRC", "auprc"],
  ["Brier score (lower is better)", "brier"],
] as const;

const metricRows = (m: Record<string, number | null | undefined>) =>
  METRIC_ROWS.map(([l, k]) => [l, <MetricValue key={k} value={m[k]} reason="not recorded" />] as [string, React.ReactNode]);

const VIEWS = ["comparison", "test", "early", "served", "protocol"] as const;

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

/* ---------------- two evaluation tracks ---------------- */

function Tracks({ rid, models, onServed, onProtocol }: { rid: string | undefined; models: { items: ModelSummary[]; selected_model_id?: string | null; default_model_id?: string | null } | undefined; onServed: () => void; onProtocol: () => void }) {
  const c = useReportSection<Comparison>(rid, "comparison");
  const seed = useReport("seed_study");
  const perModel = useReportSection<SeedPerModel>(seed.id, "per_model").data?.data;
  const seedCounts = perModel
    ? (() => {
        const list = Object.entries(perModel)
          .map(([a, v]) => [a, v.times_selected] as [string, number])
          .filter(([, n]) => n > 0)
          .sort((x, y) => y[1] - x[1]);
        return { n: list.reduce((t, [, n]) => t + n, 0), list };
      })()
    : null;
  const selected = c.data?.data?.selection?.selected;
  const served = models?.items ?? [];
  const pref = models?.selected_model_id ? served.find((m) => m.model_id === models.selected_model_id) : undefined;
  const def = models?.default_model_id ? served.find((m) => m.model_id === models.default_model_id) : undefined;
  return (
    <section aria-label="Research model and interactive models" className="grid grid-cols-1 gap-3 lg:grid-cols-2" data-testid="evaluation-tracks">
      <div className="rounded-lg border border-line bg-surface p-4">
        <p className="flex items-center gap-1.5 text-[11.5px] font-semibold tracking-wide text-accent-strong uppercase">
          <FlaskConical className="size-3.5" aria-hidden /> Research experiment
        </p>
        <p className="mt-1.5 text-[14px] text-ink">
          Selected on validation:{" "}
          <strong data-testid="research-selected">{c.isPending ? "…" : selected ? algorithmLabel(selected) : "not recorded"}</strong>
        </p>
        <p className="mt-1 text-[12.5px] text-ink-2">
          {c.data?.data?.table?.rows?.length ?? "All"} algorithms compared on validation patients. Only the selected one was then scored, once, on the held-out test patients.
        </p>
        {seedCounts && (
          <p className="mt-1 text-[12.5px] text-ink-2" data-testid="selection-seed-dependence">
            The choice depends on the seed: across {seedCounts.n} repeats of the whole procedure,{" "}
            {seedCounts.list.map(([a, n]) => `${algorithmLabel(a)} ${n}×`).join(", ")}.{" "}
            <button type="button" className="inline-flex min-h-6 items-center font-medium text-accent-strong hover:underline" onClick={onProtocol}>
              Seed study
            </button>
          </p>
        )}
      </div>
      <div className="rounded-lg border border-line bg-surface p-4">
        <p className="flex items-center gap-1.5 text-[11.5px] font-semibold tracking-wide text-accent-strong uppercase">
          <Server className="size-3.5" aria-hidden /> Interactive models (served artifacts)
        </p>
        <p className="mt-1.5 text-[14px] text-ink" data-testid="served-roles">
          {models ? (
            <>
              Used by the app: <strong>{pref ? `${pref.model_id} (${algorithmLabel(pref.algorithm)})` : "server default"}</strong>
              {def && def.model_id !== pref?.model_id && (
                <span className="text-ink-2">
                  {" "}
                  · server fallback {def.model_id} ({algorithmLabel(def.algorithm)})
                </span>
              )}
            </>
          ) : (
            "…"
          )}
        </p>
        <p className="mt-1 text-[12.5px] text-ink-2">
          {served.length} artifacts from a separate training run, each tested on its own provenance-verified test split. Their numbers are not comparable with the research report.{" "}
          <button type="button" className="inline-flex min-h-6 items-center gap-0.5 font-medium text-accent-strong underline-offset-2 hover:underline" onClick={onServed}>
            Evaluate served artifacts <ArrowRight className="size-3.5" aria-hidden />
          </button>
        </p>
      </div>
    </section>
  );
}

/* ---------------- report: comparison ---------------- */

function bestOf(rows: Row[], key: string, low: boolean): number | null {
  const vals = rows.map((r) => r[key]).filter(finite);
  if (!vals.length) return null;
  return low ? Math.min(...vals) : Math.max(...vals);
}

function MetricCell({ value, best }: { value: number | string | null; best: number | null }) {
  if (!finite(value)) return <MetricValue value={null} reason="not recorded in the report" />;
  const isBest = best != null && value === best;
  return (
    <span className={cx("tabular", isBest && "font-semibold text-ink")}>
      {value.toFixed(3)}
      {isBest && (
        <>
          <span aria-hidden className="ml-1 inline-block size-1.5 -translate-y-0.5 rounded-full bg-accent" />
          <span className="sr-only"> (best in column)</span>
        </>
      )}
    </span>
  );
}

function ComparisonView({ rid, target }: { rid: string | undefined; target: number | undefined }) {
  const [metric, setMetric] = useState<ValKey>("validation_auprc");
  return (
    <ReportSection<Comparison> rid={rid} name="comparison">
      {(c, notes) => {
        const sel = c.selection?.selected;
        const m = VAL_METRICS.find((x) => x.key === metric)!;
        const plotted = c.table.rows.filter((r) => finite(r[metric]));
        const missing = c.table.rows.filter((r) => !finite(r[metric])).map((r) => algorithmLabel(r.algorithm));
        const ops = c.table.rows.filter((r) => finite(r.validation_recall) && finite(r.validation_precision));
        return (
          <div className="space-y-4">
            <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
              <Card
                title={`Validation ${m.label} by algorithm`}
                description={<span className="flex flex-wrap items-center gap-1.5">Calibrated probabilities <ScopeTag scope="validation" /></span>}
                actions={
                  <Field label={<span className="sr-only">Metric</span>}>
                    {({ id }) => (
                      <Select id={id} value={metric} onChange={(e) => setMetric(e.target.value as ValKey)} className="h-9 w-44" data-testid="metric-select">
                        {VAL_METRICS.map((x) => (
                          <option key={x.key} value={x.key}>
                            {x.label}
                            {"low" in x ? " (lower is better)" : ""}
                          </option>
                        ))}
                      </Select>
                    )}
                  </Field>
                }
              >
                <RankedBars
                  title={`${m.label} on the validation split`}
                  unit={m.label}
                  data={plotted.map((r) => ({ name: algorithmLabel(r.algorithm), value: Number(r[metric]) }))}
                  max={10}
                  highlight={sel ? algorithmLabel(sel) : undefined}
                  highlightLabel="selected"
                />
                {"low" in m && <p className="mt-1 text-[12px] text-ink-3">For the Brier score a shorter bar is better.</p>}
                {missing.length > 0 && <p className="mt-1 text-[12px] text-ink-3">Not recorded for {missing.join(", ")}; left out rather than drawn as zero.</p>}
              </Card>
              <Card
                title="Operating points at the chosen thresholds"
                description={<span className="flex flex-wrap items-center gap-1.5">Each threshold was set on validation to reach the target recall <ScopeTag scope="validation" /></span>}
              >
                <LabelledScatter
                  title="Validation precision against recall"
                  xLabel="Recall"
                  yLabel="Precision"
                  xDomain={[0.6, 1]}
                  yDomain={ops.length ? [Math.max(0, Math.floor(Math.min(...ops.map((r) => Number(r.validation_precision))) * 10) / 10 - 0.1), Math.min(1, Math.ceil(Math.max(...ops.map((r) => Number(r.validation_precision))) * 10) / 10 + 0.1)] : [0, 1]}
                  points={ops.map((r) => ({
                    key: r.algorithm,
                    label: algorithmLabel(r.algorithm),
                    x: Number(r.validation_recall),
                    y: Number(r.validation_precision),
                    emphasis: r.algorithm === sel,
                    detail: `threshold ${num(r.threshold as number, 3)}`,
                  }))}
                  refX={target != null ? { value: target, label: `Target recall ${num(target, 2)}` } : undefined}
                  note="Axes are zoomed to the data range; recall starts at 0.6 because every threshold was chosen to reach the target recall"
                />
                <p className="mt-1 text-[12px] text-ink-3">At the same recall, a higher point raises fewer false alerts. Both axes are zoomed to the data range and do not start at 0.</p>
              </Card>
            </div>

            <Card title="How the algorithm was selected" description={<span className="flex flex-wrap items-center gap-1.5">Uncalibrated validation scores, as recorded by the experiment <ScopeTag scope="validation" /></span>}>
              {c.selection ? (
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
                  <div className="space-y-2 text-[13px] text-ink-2">
                    <p>{c.selection.criterion}</p>
                    {c.selection.tolerance != null && <p>Tie tolerance: AUPRC differences within {num(c.selection.tolerance, 3)} count as a tie.</p>}
                    {c.selection.rationale && <p className="text-ink">{c.selection.rationale}</p>}
                    <p className="text-[12px] text-ink-3">Selection ranks the uncalibrated AUPRC. The table below shows both; calibration (for example isotonic) can change AUPRC, so the two columns differ for some algorithms.</p>
                    <p className="text-[12px] text-ink-3">Accuracy is not used for selection: with about one positive row in five it would reward predicting “no deterioration”.</p>
                  </div>
                  <ol className="space-y-1.5" aria-label="Selection ranking" data-testid="selection-ranking">
                    {(c.selection.ranking ?? []).map((r, i) => (
                      <li key={r.algorithm} className={cx("flex items-center gap-3 rounded-md border px-3 py-1.5 text-[13px]", r.algorithm === sel ? "border-accent/40 bg-accent-soft/50" : "border-line")}>
                        <span className="w-5 text-right text-ink-3 tabular">{i + 1}</span>
                        <span className="min-w-0 flex-1 truncate font-medium text-ink">{algorithmLabel(r.algorithm)}</span>
                        {r.algorithm === sel && <Badge tone="accent">selected</Badge>}
                        <span className="text-ink-2 tabular" title="Validation AUPRC (uncalibrated)">
                          AUPRC {num(r.validation_auprc ?? null, 3)}
                        </span>
                        <span className="hidden text-ink-3 tabular sm:inline" title="Validation precision at the target-recall threshold">
                          prec. {num(r.validation_precision_at_target_recall ?? null, 3)}
                        </span>
                      </li>
                    ))}
                  </ol>
                </div>
              ) : (
                <Unavailable reason="The report does not record a selection." />
              )}
            </Card>

            <Card
              title="All algorithms"
              description={
                <span className="flex flex-wrap items-center gap-1.5">
                  Training cross-validation and validation-split results; no test results here <ScopeTag scope="cv" /> <ScopeTag scope="validation" />
                </span>
              }
            >
              <DataTable
                caption="Comparison of all research-evaluated algorithms"
                dense
                rows={c.table.rows}
                rowKey={(r) => r.algorithm}
                selectedKey={sel}
                initialSort={{ key: "validation_auprc", dir: "desc" }}
                columns={[
                  {
                    key: "a",
                    header: "Algorithm",
                    cell: (r) => <span className="font-medium whitespace-nowrap">{algorithmLabel(r.algorithm)}</span>,
                    sort: (r) => algorithmLabel(r.algorithm),
                  },
                  { key: "role", header: "Role", cell: (r) => (r.algorithm === sel ? <Badge tone="accent">selected</Badge> : <span className="sr-only">not selected</span>) },
                  { key: "cv_auprc", header: "CV AUPRC", headerTitle: "Patient-grouped cross-validation on the training split", align: "right", cell: (r) => <MetricCell value={r.cv_auprc ?? null} best={bestOf(c.table.rows, "cv_auprc", false)} />, sort: (r) => r.cv_auprc as number },
                  ...VAL_METRICS.map((x) => ({
                    key: x.key,
                    header: `Val ${x.label}`,
                    headerTitle: "low" in x ? "Validation split, lower is better" : "Validation split",
                    align: "right" as const,
                    cell: (r: Row) => <MetricCell value={r[x.key] ?? null} best={bestOf(c.table.rows, x.key, "low" in x)} />,
                    sort: (r: Row) => r[x.key] as number,
                  })),
                  { key: "thr", header: "Threshold", align: "right", cell: (r) => num(r.threshold as number, 3), sort: (r) => r.threshold as number },
                  { key: "cal", header: "Calibration", cell: (r) => <span className="whitespace-nowrap">{humanize(String(r.calibration_method ?? "—"))}</span> },
                ]}
              />
              <p className="mt-2 text-[12px] text-ink-3">
                <span aria-hidden className="mr-1 inline-block size-1.5 -translate-y-0.5 rounded-full bg-accent" />
                marks the best value in each column. Differences of a few thousandths are within run-to-run variation. {notes.join(" ")}
              </p>
            </Card>
          </div>
        );
      }}
    </ReportSection>
  );
}

/* ---------------- report: selected model on test ---------------- */

function TestView({ rid, onServed }: { rid: string | undefined; onServed: () => void }) {
  return (
    <div className="space-y-4">
      <ReportSection<Metrics> rid={rid} name="metrics">
        {(m) => (
          <section aria-label="Held-out test metrics of the selected algorithm" className="space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-[12.5px]">
              <Badge tone="accent">{algorithmLabel(m.algorithm)}</Badge>
              <ScopeTag scope="test" />
              <Badge>threshold {num(m.threshold, 3)} (set on validation)</Badge>
              <Badge>
                {int(m.metrics.n)} rows · prevalence {pct(m.metrics.prevalence)}
              </Badge>
            </div>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <Stat label="AUPRC" value={<MetricValue value={m.metrics.auprc} />} hint={`no-skill level ${pct(m.metrics.prevalence)}`} />
              <Stat label="AUROC" value={<MetricValue value={m.metrics.auroc} />} hint="0.5 = chance" />
              <Stat label="Recall at threshold" value={<MetricValue value={m.metrics.recall} />} hint="threshold chosen on validation for a target recall" />
              <Stat label="Precision at threshold" value={<MetricValue value={m.metrics.precision} />} hint="share of alerts that were positive rows" />
            </div>
          </section>
        )}
      </ReportSection>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="All test metrics" description="Validation-selected algorithm only, at its validation-chosen threshold">
          <ReportSection<Metrics> rid={rid} name="metrics">
            {(m) => <KeyValues items={metricRows(m.metrics)} />}
          </ReportSection>
        </Card>
        <Card title="Confusion matrix" description="Patient-hours, held-out test split">
          <ReportSection<Confusion> rid={rid} name="confusion_matrix">
            {(c) => <ConfusionMatrix labels={c.labels} matrix={c.matrix} caption={`${c.layout}; ${c.split} split`} />}
          </ReportSection>
        </Card>
      </div>
      <Card title="Calibration" description="Do predicted probabilities match observed rates? Held-out test split">
        <ReportSection<Calib> rid={rid} name="calibration">
          {(c) => (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
              <CalibrationChart title="Reliability diagram" series={[{ label: "Calibrated", bins: c.calibrated.bins }, ...(c.uncalibrated ? [{ label: "Uncalibrated", bins: c.uncalibrated.bins }] : [])]} />
              <div className="space-y-3">
                <KeyValues
                  items={[
                    ["Expected calibration error, calibrated", <MetricValue key="e" value={c.calibrated.expected_calibration_error} digits={4} />],
                    ["Maximum calibration error, calibrated", <MetricValue key="m" value={c.calibrated.max_calibration_error} digits={4} />],
                    ...(c.uncalibrated ? [["Expected calibration error, uncalibrated", <MetricValue key="u" value={c.uncalibrated.expected_calibration_error} digits={4} />] as [string, React.ReactNode]] : []),
                    ["Split", c.split],
                  ]}
                />
                <p className="text-[12px] text-ink-3">ECE is the count-weighted gap between mean predicted probability and observed rate across bins. Points on the diagonal are perfectly calibrated; bins with few rows are noisy.</p>
              </div>
            </div>
          )}
        </ReportSection>
      </Card>
      <Card title="ROC and precision-recall curves">
        <ReportSection<unknown> rid={rid} name="roc_curve">
          {() => null}
        </ReportSection>
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <p className="text-[12.5px] text-ink-2">The research report stores threshold-free summaries only. Curves are available for the served artifacts.</p>
          <Button size="sm" variant="secondary" onClick={onServed}>
            Open served-artifact curves
          </Button>
        </div>
      </Card>
    </div>
  );
}

/* ---------------- report: early warning ---------------- */

function EarlyWarningView({ rid, selected }: { rid: string | undefined; selected: string | undefined }) {
  return (
    <ReportSection<EarlyWarning> rid={rid} name="early_warning">
      {(e) => {
        const p = e.patient_level;
        const byModel = Object.entries(e.validation_by_model ?? {});
        return (
          <div className="space-y-4">
            <Card
              title="Alert replay on held-out test patients"
              description={
                <span className="flex flex-wrap items-center gap-1.5">
                  {p.policy ? `Alert when the calibrated probability reaches ${num(p.policy.threshold, 3)}, at most once per ${p.policy.cooldown_hours} h per patient.` : "Alert policy not recorded."} <ScopeTag scope="test" />
                </span>
              }
            >
              <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
                <Stat label="Event patients alerted before onset" value={pct(p.pre_onset_detection_rate)} hint={`${p.n_event_patients} event patients`} />
                <Stat label="Median lead time" value={p.lead_time_hours.median == null ? "—" : `${num(p.lead_time_hours.median, 1)} h`} hint={`n = ${p.lead_time_hours.n} alerted before onset`} />
                <Stat label="False alerts per patient-day" value={num(p.false_alerts_per_patient_day, 2)} />
                <Stat label="Non-event patients with a false alert" value={pct(p.non_event_patients_with_false_alert_rate)} hint={`${p.n_patients - p.n_event_patients} non-event patients`} />
              </div>
              <div className="mt-4">
                <KeyValues
                  items={[
                    ["Event patients alerted at any time", pct(p.patient_detection_rate)],
                    ...Object.entries(p.detection_within_window).map(([w, v]) => [`Alerted within ${w} before onset`, pct(v)] as [string, string]),
                    ["Missed events", pct(p.missed_event_rate)],
                  ]}
                />
              </div>
              <p className="mt-3 text-[12px] text-ink-3">Onset is the simulator's hidden deterioration time. With {p.n_event_patients} event patients one patient moves a rate by {pct(1 / Math.max(1, p.n_event_patients), 0)}.</p>
            </Card>
            {byModel.length > 0 && (
              <Card
                title="The same alert policy for every algorithm"
                description={
                  <span className="flex flex-wrap items-center gap-1.5">
                    Replayed on validation patients with each algorithm's own threshold <ScopeTag scope="validation" />
                  </span>
                }
              >
                <div className="grid grid-cols-1 gap-4 2xl:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
                  <LabelledScatter
                    title="Early detection against false-alert burden"
                    xLabel="False alerts per patient-day"
                    yLabel="Alerted before onset"
                    xDomain={[0, Math.max(1, Math.ceil(Math.max(...byModel.map(([, v]) => v.false_alerts_per_patient_day)) * 2) / 2)]}
                    xFormat={(v) => num(v, 2)}
                    format={(v) => pct(v, 0)}
                    points={byModel.map(([k, v]) => ({ key: k, label: algorithmLabel(k), x: v.false_alerts_per_patient_day, y: v.pre_onset_detection_rate, emphasis: k === selected }))}
                  />
                  <DataTable
                    caption="Early warning by algorithm (validation)"
                    dense
                    rows={byModel}
                    rowKey={([k]) => k}
                    selectedKey={selected}
                    initialSort={{ key: "pre", dir: "desc" }}
                    columns={[
                      { key: "a", header: "Algorithm", cell: ([k]) => <span className="whitespace-nowrap">{algorithmLabel(k)}</span>, sort: ([k]) => algorithmLabel(k) },
                      { key: "pre", header: "Before onset", align: "right", cell: ([, v]) => pct(v.pre_onset_detection_rate), sort: ([, v]) => v.pre_onset_detection_rate },
                      { key: "6h", header: "Within 6 h", align: "right", cell: ([, v]) => pct(v.detection_within_window["6h"]), sort: ([, v]) => v.detection_within_window["6h"] },
                      { key: "lead", header: "Median lead (h)", align: "right", cell: ([, v]) => num(v.lead_time_hours.median, 1), sort: ([, v]) => v.lead_time_hours.median },
                      { key: "fa", header: "False / pt-day", headerTitle: "False alerts per patient-day", align: "right", cell: ([, v]) => num(v.false_alerts_per_patient_day, 2), sort: ([, v]) => v.false_alerts_per_patient_day },
                    ]}
                  />
                </div>
                <p className="mt-2 text-[12px] text-ink-3">Upper left is better: earlier detection with fewer false alerts. Validation has few event patients, so rates move in large steps.</p>
              </Card>
            )}
          </div>
        );
      }}
    </ReportSection>
  );
}

/* ---------------- served models ---------------- */

function ServedView({ models }: { models: ModelSummary[] }) {
  const available = models.filter((m) => m.status === "available");
  const ids = available.map((m) => m.model_id);
  const details = useModelDetails(ids);
  const curves = useCurvesFor<Curves>(ids);
  const [id, setId] = useState<string>("");
  const mid = id || ids[0] || null;
  const idx = mid ? ids.indexOf(mid) : -1;
  const loaded = ids.map((m, i) => ({ id: m, algo: available[i]!.algorithm, c: curves[i]?.data?.available ? curves[i]!.data!.data : null })).filter((x): x is { id: string; algo: string; c: Curves } => !!x.c);
  const pending = curves.some((q) => q.isPending);
  const failed = curves.find((q) => q.error)?.error;
  const cur = idx >= 0 ? curves[idx] : undefined;
  const detail = idx >= 0 ? details[idx]?.data : undefined;
  return (
    <div className="space-y-4">
      <Card title="Served artifacts" description="Select an artifact for its full test evaluation">
        <DataTable
          caption="Served model artifacts"
          dense
          rows={models}
          rowKey={(m) => m.model_id}
          selectedKey={mid ?? undefined}
          onRowClick={(m) => m.status === "available" && setId(m.model_id)}
          rowLabel={(m) => `Evaluate ${m.model_id}`}
          columns={[
            { key: "id", header: "Model", cell: (m) => <span className="font-mono text-[12px]">{m.model_id}</span>, sort: (m) => m.model_id },
            { key: "a", header: "Algorithm", cell: (m) => <span className="whitespace-nowrap">{algorithmLabel(m.algorithm)}</span>, sort: (m) => m.algorithm },
            { key: "t", header: "Threshold", align: "right", cell: (m) => num(m.threshold, 3), sort: (m) => m.threshold },
            {
              key: "vauprc",
              header: "Val AUPRC",
              headerTitle: "Recorded at training time on this artifact's validation split",
              align: "right",
              cell: (m) => <MetricValue value={details[ids.indexOf(m.model_id)]?.data?.evaluation_summary?.validation_metrics?.auprc} reason="not recorded" />,
              sort: (m) => details[ids.indexOf(m.model_id)]?.data?.evaluation_summary?.validation_metrics?.auprc ?? null,
            },
            {
              key: "tauprc",
              header: "Test AUPRC",
              headerTitle: "This artifact's regenerated held-out test split",
              align: "right",
              cell: (m) => <MetricValue value={loaded.find((x) => x.id === m.model_id)?.c.metrics_at_threshold.auprc} reason="curves not loaded" />,
              sort: (m) => loaded.find((x) => x.id === m.model_id)?.c.metrics_at_threshold.auprc ?? null,
            },
            { key: "c", header: "Created", cell: (m) => <span className="whitespace-nowrap">{wallTime(m.created_at)}</span>, sort: (m) => m.created_at },
            {
              key: "s",
              header: "Status",
              cell: (m) => (
                <span className="flex flex-wrap gap-1">
                  <ModelStatusBadge m={m} />
                  <ProvenanceBadge status={m.provenance_status} compact />
                </span>
              ),
            },
          ]}
        />
        <p className="mt-2 text-[12px] text-ink-3">Validation figures were recorded when each artifact was trained; test figures are recomputed here from the artifact's provenance-verified test split.</p>
      </Card>

      {pending ? (
        <Skeleton className="h-72" />
      ) : failed && !loaded.length ? (
        <ErrorState error={failed} />
      ) : (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          <Card title="ROC curves" description={<span className="flex flex-wrap items-center gap-1.5">All served artifacts <ScopeTag scope="test" /></span>}>
            <MultiCurveChart
              title="ROC, held-out test split"
              xLabel="False positive rate"
              yLabel="True positive rate"
              diagonal
              series={loaded.map((x) => ({ key: x.id, label: x.id, x: x.c.roc.fpr, y: x.c.roc.tpr, summary: `AUROC ${num(x.c.metrics_at_threshold.auroc, 3)}` }))}
            />
          </Card>
          <Card title="Precision-recall curves" description={<span className="flex flex-wrap items-center gap-1.5">All served artifacts <ScopeTag scope="test" /></span>}>
            <MultiCurveChart
              title="Precision-recall, held-out test split"
              xLabel="Recall"
              yLabel="Precision"
              series={loaded.map((x) => ({ key: x.id, label: x.id, x: x.c.pr.recall, y: x.c.pr.precision, summary: `AUPRC ${num(x.c.metrics_at_threshold.auprc, 3)}` }))}
              baselines={[...new Set(loaded.map((x) => x.c.prevalence.toFixed(4)))].map((p) => ({ value: Number(p), label: `No skill = prevalence ${pct(Number(p))}` }))}
            />
          </Card>
        </div>
      )}

      {mid &&
        (cur?.isPending ? (
          <Skeleton className="h-64" />
        ) : cur?.error ? (
          <ErrorState error={cur.error} onRetry={() => void cur.refetch()} />
        ) : !cur?.data?.available || !cur.data.data ? (
          <Unavailable reason={cur?.data?.reason ?? "No curves for this artifact."} />
        ) : (
          (() => {
            const c = cur.data.data;
            const m = c.metrics_at_threshold;
            const cm = m.confusion_matrix;
            return (
              <Card
                title={`${mid} · ${algorithmLabel(available[idx]!.algorithm)}`}
                description={<span className="flex flex-wrap items-center gap-1.5">At the artifact's own threshold {num(m.threshold, 3)} <ScopeTag scope="test" /></span>}
              >
                <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
                  <KeyValues items={metricRows(m)} />
                  <ConfusionMatrix labels={["negative (0)", "positive (1)"]} matrix={[[cm.tn, cm.fp], [cm.fn, cm.tp]]} caption="rows = true label, columns = predicted label" />
                  <CalibrationChart title="Reliability diagram (test)" series={[{ label: mid, bins: c.calibration.bins }]} />
                </div>
                {detail && (
                  <div className="mt-4 border-t border-line pt-3">
                    <KeyValues
                      items={[
                        ["Trained on", detail.training?.trained_on ?? "—"],
                        ["Threshold rule", detail.training?.threshold_rule ?? "—"],
                        ["Artifact sha256", <span key="h" className="font-mono text-[11.5px]">{shortHash(detail.artifact_sha256, 16)}</span>],
                        ["Training seed", String(detail.training_seed ?? "—")],
                      ]}
                    />
                  </div>
                )}
                <p className="mt-3 text-[12px] text-ink-3">
                  {c.n_rows} rows from {c.n_patients} held-out test patients, regenerated from the artifact's provenance record; {c.point_sampling}.
                </p>
              </Card>
            );
          })()
        ))}
    </div>
  );
}

/* ---------------- protocol and robustness ---------------- */

function ProtocolView({ rid }: { rid: string | undefined }) {
  const seed = useReport("seed_study");
  const signal = useReport("signal_study");
  const hasStudies = !!(seed.id || signal.id);
  return (
    <div className="space-y-4">
    <TuningCard rid={rid} />
    {seed.id && <SeedStudyCard rid={seed.id} />}
    {signal.id && <SignalStudyCard rid={signal.id} />}
    <ReportSection<Summary> rid={rid} name="summary">
      {(s) => {
        const splits = Object.entries(s.splits).filter(([, v]) => typeof v === "object") as [string, Split][];
        const gen = s.experiment.generator ?? {};
        return (
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <Card title="Experiment configuration">
              <KeyValues
                items={[
                  ["Experiment", s.experiment.name],
                  ["Algorithms", s.experiment.algorithms.map(algorithmLabel).join(", ")],
                  ["Dataset", `${int(s.dataset.n_rows)} patient-hours · ${s.dataset.n_patients} synthetic patients`],
                  ["Engineered features", int(s.features.n_features)],
                  ["Split (train / validation / test)", s.experiment.split.join(" / ") + (typeof s.splits.stratified_by === "string" ? `, stratified by ${s.splits.stratified_by}` : "")],
                  ["Target recall for thresholds", pct(s.experiment.target_recall, 0)],
                  ["Calibration methods tried", (s.experiment.calibration_methods ?? []).map(humanize).join(", ") || "—"],
                  ["Hyperparameter search", Object.entries(s.experiment.search).map(([k, v]) => `${humanize(k).toLowerCase()} ${String(v)}`).join(", ")],
                  ["Seed", String(s.experiment.seed)],
                ]}
              />
            </Card>
            <Card title="Patient-level splits" description="No patient appears in more than one split">
              <DataTable
                caption="Splits"
                dense
                rows={splits}
                rowKey={([k]) => k}
                columns={[
                  { key: "s", header: "Split", cell: ([k]) => humanize(k) },
                  { key: "p", header: "Patients", align: "right", cell: ([, v]) => v.n_patients },
                  { key: "e", header: "Event patients", align: "right", cell: ([, v]) => (v.n_event_patients ?? "—") },
                  { key: "r", header: "Patient-hours", align: "right", cell: ([, v]) => int(v.n_rows) },
                  { key: "pr", header: "Positive rows", align: "right", cell: ([, v]) => pct(v.row_prevalence) },
                ]}
              />
              <div className="mt-3">
                <p className="mb-1 text-[12px] font-medium text-ink-3">Leakage checks recorded by the experiment</p>
                <KeyValues items={Object.entries(s.leakage_checks).map(([k, v]) => [humanize(k), String(v)])} />
              </div>
            </Card>
            {!hasStudies && <Card title="Seed variability and signal strength" className="xl:col-span-2" description="How much would these results move with another seed or a weaker signal?">
              <div data-testid="robustness-unavailable" className="space-y-2 text-[13px] text-ink-2">
                <p>
                  This report is a <strong>single run</strong>: seed {s.experiment.seed}
                  {gen.pre_onset_signal != null && <>, pre-onset signal {String(gen.pre_onset_signal)}</>}. Its patient split, hyperparameter search and calibration folds all depend on that seed.
                  With {splits.find(([k]) => k === "validation")?.[1].n_event_patients ?? "few"} validation event patients, AUPRC gaps of a few hundredths between algorithms can reverse under another seed.
                </p>
                <p>
                  The library includes <code className="font-mono text-[12px]">seed-study</code> and <code className="font-mono text-[12px]">signal-study</code> commands, which repeat the experiment over seeds and over absent, weak and strong pre-onset signals. No stored results from those studies are loaded, so none are shown here.
                </p>
              </div>
            </Card>}
            {(s.limitations?.length || s.warnings?.length) && (
              <Card title="Limitations and warnings recorded in the report" className="xl:col-span-2">
                <ul className="list-disc space-y-1 pl-5 text-[13px] text-ink-2">
                  {[...(s.limitations ?? []), ...(s.warnings ?? [])].map((l) => (
                    <li key={l}>{l}</li>
                  ))}
                </ul>
              </Card>
            )}
          </div>
        );
      }}
    </ReportSection>
    </div>
  );
}

/* ---------------- tuning and robustness studies (Phase 8.8) ---------------- */

type Tuning = {
  search: { budget?: string; cv_folds?: number; n_iter?: number; scoring?: string };
  strategy: string | null;
  protocol: string;
  per_model: Record<string, { n_candidates: number | null; n_fits: number | null; best_params: Record<string, unknown> | null; best_cv_score: number | null; cv_score_std: number | null; search_seconds: number | null }>;
};
type MeanSd = { mean: number | null; sd: number | null; n: number };
type SeedPerModel = Record<string, { validation_auprc: MeanSd; validation_auroc: MeanSd; times_selected: number }>;
type SeedTest = Record<string, MeanSd>;

/** mean ± SD; when a metric was undefined in some runs, the runs it rests on are shown, and
 *  an SD from a single run is not presented as zero spread. */
const meanSd = (v: MeanSd | undefined, digits = 3, percent = false, runs?: number) => {
  if (!v || v.mean == null) return <MetricValue value={null} reason={v?.n === 0 ? "not defined in any run" : "not recorded"} />;
  const f = (x: number) => (percent ? pct(x) : num(x, digits));
  const partial = runs != null && v.n < runs ? ` (n = ${v.n} of ${runs})` : "";
  return v.n < 2 ? `${f(v.mean)} (one run; no SD)${partial}` : `${f(v.mean)} ± ${f(v.sd ?? 0)}${partial}`;
};
const TEST_ROWS: [string, string, boolean?][] = [
  ["auprc", "AUPRC"],
  ["auroc", "AUROC"],
  ["recall", "Recall at threshold"],
  ["precision", "Precision at threshold"],
  ["brier", "Brier score (lower is better)"],
  ["pre_onset_detection_rate", "Deteriorations detected before onset", true],
  ["median_lead_time_hours", "Median lead time (h)"],
  ["false_alerts_per_patient_day", "False alerts per patient-day"],
];
const paramText = (p: Record<string, unknown> | null) => (p ? Object.entries(p).map(([k, v]) => `${k.replace(/^clf__/, "")}=${v === null ? "none" : String(v)}`).join(", ") : "—");

function TuningCard({ rid }: { rid: string | undefined }) {
  return (
    <Card title="Hyperparameter tuning" description={<span className="flex flex-wrap items-center gap-1.5">As recorded by the experiment for each algorithm <ScopeTag scope="cv" /></span>}>
      <ReportSection<Tuning> rid={rid} name="tuning">
        {(t) => (
          <div className="space-y-3" data-testid="tuning-table">
            <p className="text-[13px] text-ink-2">
              {t.strategy ?? "Search strategy not recorded"} · {t.search.cv_folds ?? "?"} folds · {t.protocol}, scored by {t.search.scoring === "average_precision" ? "average precision (AUPRC)" : (t.search.scoring ?? "the recorded scorer")}.
              {t.search.budget === "quick" && " The quick budget does not use n_iter (that applies to the extended randomised search)."}
            </p>
            <DataTable
              caption="Hyperparameter search by algorithm"
              dense
              rows={Object.entries(t.per_model)}
              rowKey={([k]) => k}
              columns={[
                { key: "a", header: "Algorithm", cell: ([k]) => <span className="whitespace-nowrap">{algorithmLabel(k)}</span>, sort: ([k]) => algorithmLabel(k) },
                { key: "c", header: "Candidates", align: "right", cell: ([, v]) => <MetricValue value={v.n_candidates} digits={0} reason="not recorded" />, sort: ([, v]) => v.n_candidates },
                { key: "f", header: "Fits", align: "right", cell: ([, v]) => <MetricValue value={v.n_fits} digits={0} reason="not recorded" />, sort: ([, v]) => v.n_fits },
                { key: "s", header: "Best CV AUPRC", headerTitle: "Mean ± SD across the grouped cross-validation folds of the training split (not across seeds)", align: "right", cell: ([, v]) => (v.best_cv_score == null ? <MetricValue value={null} reason="not recorded" /> : `${num(v.best_cv_score, 3)} ± ${num(v.cv_score_std ?? 0, 3)}`), sort: ([, v]) => v.best_cv_score },
                { key: "p", header: "Chosen parameters", cell: ([, v]) => <span className="font-mono text-[11.5px] break-all">{paramText(v.best_params)}</span> },
                { key: "t", header: "Search (s)", align: "right", cell: ([, v]) => num(v.search_seconds, 1), sort: ([, v]) => v.search_seconds },
              ]}
            />
          </div>
        )}
      </ReportSection>
    </Card>
  );
}

function SeedStudyCard({ rid }: { rid: string }) {
  const summary = useReportSection<{ seeds?: number[]; experiment?: { name?: string }; provenance?: { source?: string; generated_in?: string } }>(rid, "summary").data?.data;
  const seeds = summary?.seeds ?? [];
  return (
    <Card
      title="Seed robustness"
      description={
        <span className="flex flex-wrap items-center gap-1.5">
          The whole experiment repeated with {seeds.length || "several"} seeds ({seeds.join(", ")}): new synthetic cohort, split, tuning and calibration each time <ScopeTag scope="report">Stored study</ScopeTag>
        </span>
      }
    >
      <div className="grid grid-cols-1 gap-4 2xl:grid-cols-2" data-testid="seed-study">
        <ReportSection<SeedPerModel> rid={rid} name="per_model">
          {(pm) => (
            <div className="space-y-2">
              <RankedBars
                title="How often each algorithm was selected"
                unit="runs"
                valueDigits={0}
                data={Object.entries(pm).filter(([, v]) => v.times_selected > 0).map(([k, v]) => ({ name: algorithmLabel(k), value: v.times_selected }))}
                summaryNote="Algorithms never selected are omitted; all are in the table"
              />
              <DataTable
                caption="Validation results across seeds (mean ± SD)"
                dense
                rows={Object.entries(pm)}
                rowKey={([k]) => k}
                initialSort={{ key: "auprc", dir: "desc" }}
                columns={[
                  { key: "a", header: "Algorithm", cell: ([k]) => <span className="whitespace-nowrap">{algorithmLabel(k)}</span> },
                  { key: "auprc", header: "Val AUPRC uncal.", headerTitle: "Uncalibrated validation AUPRC, the selection score", align: "right", cell: ([, v]) => meanSd(v.validation_auprc), sort: ([, v]) => v.validation_auprc.mean },
                  { key: "auroc", header: "Val AUROC", align: "right", cell: ([, v]) => meanSd(v.validation_auroc), sort: ([, v]) => v.validation_auroc.mean },
                  { key: "sel", header: "Selected", align: "right", cell: ([, v]) => `${v.times_selected} / ${seeds.length || "?"}`, sort: ([, v]) => v.times_selected },
                ]}
              />
            </div>
          )}
        </ReportSection>
        <ReportSection<SeedTest> rid={rid} name="selected_model_test">
          {(t) => (
            <div className="space-y-2">
              <p className="flex flex-wrap items-center gap-1.5 text-[12.5px] font-semibold text-ink">
                Each run's selected model on its own test patients <ScopeTag scope="test" />
              </p>
              <KeyValues items={TEST_ROWS.map(([k, l, p]) => [l, <span key={k}>{meanSd(t[k], 3, !!p, seeds.length || undefined)}</span>])} />
              <ReportSection<Record<string, string>> rid={rid} name="selected_per_seed">
                {(sel) => (
                  <p className="text-[12px] text-ink-2">
                    Selected per seed:{" "}
                    {Object.entries(sel)
                      // JS orders integer-like keys numerically; show the study's own seed order.
                      .sort(([x], [y]) => (seeds.indexOf(Number(x)) + 1 || 1e9) - (seeds.indexOf(Number(y)) + 1 || 1e9))
                      .map(([sd, a]) => `${sd} → ${algorithmLabel(a)}`)
                      .join(" · ")}
                  </p>
                )}
              </ReportSection>
              <p className="text-[12px] text-ink-3">
                SD is the population SD across the {seeds.length} runs, or across fewer where a metric was undefined in some runs (shown as n). Each run tests a different model on a different synthetic cohort, so this is the spread of the whole procedure, not a confidence interval for one model.
                {summary?.provenance?.source ? ` Source: ${summary.provenance.source}.` : ""}
              </p>
            </div>
          )}
        </ReportSection>
      </div>
    </Card>
  );
}

type SignalResults = Record<string, { pre_onset_signal: number; per_model: SeedPerModel; selected_per_seed: Record<string, string>; selected_model_test: SeedTest }>;
const STRENGTH_ORDER = ["absent", "weak", "strong"];

function SignalStudyCard({ rid }: { rid: string }) {
  const [metric, setMetric] = useState("auprc");
  return (
    <Card
      title="Signal strength"
      description={<span className="flex flex-wrap items-center gap-1.5">The same seeded experiment with no, weak and strong pre-onset drift in the simulator; everything else held fixed <ScopeTag scope="report">Stored study</ScopeTag></span>}
      actions={
        <Field label={<span className="sr-only">Metric</span>}>
          {({ id }) => (
            <Select id={id} value={metric} onChange={(e) => setMetric(e.target.value)} className="h-9 w-56" data-testid="signal-metric">
              {TEST_ROWS.map(([k, l]) => (
                <option key={k} value={k}>
                  {l}
                </option>
              ))}
            </Select>
          )}
        </Field>
      }
    >
      <ReportSection<SignalResults> rid={rid} name="results">
        {(r) => {
          const arms = Object.entries(r).sort(([a], [b]) => STRENGTH_ORDER.indexOf(a) - STRENGTH_ORDER.indexOf(b));
          const label = TEST_ROWS.find(([k]) => k === metric)?.[1] ?? metric;
          const pctMetric = !!TEST_ROWS.find(([k]) => k === metric)?.[2];
          return (
            <div className="space-y-3" data-testid="signal-study">
              <RankedBars
                title={`${label} of the selected model on test, mean over seeds`}
                unit={label}
                keepOrder
                errorKey
                summaryNote="Bars are means; whiskers are ±1 SD across seeds"
                data={arms.filter(([, v]) => v.selected_model_test[metric]?.mean != null).map(([k, v]) => ({ name: `${humanize(k)} (${v.pre_onset_signal})`, value: v.selected_model_test[metric]!.mean!, sd: v.selected_model_test[metric]!.sd, note: `over ${v.selected_model_test[metric]!.n} runs` }))}
              />
              <DataTable
                caption="Signal-strength study"
                dense
                rows={arms}
                rowKey={([k]) => k}
                columns={[
                  { key: "s", header: "Pre-onset signal", cell: ([k, v]) => `${humanize(k)} (${v.pre_onset_signal})` },
                  { key: "m", header: `${label} (mean ± SD)`, align: "right", cell: ([, v]) => meanSd(v.selected_model_test[metric], 3, pctMetric, Object.keys(v.selected_per_seed).length || undefined) },
                  { key: "d", header: "Detected before onset", align: "right", cell: ([, v]) => meanSd(v.selected_model_test.pre_onset_detection_rate, 3, true, Object.keys(v.selected_per_seed).length || undefined) },
                  { key: "sel", header: "Most often selected", cell: ([, v]) => {
                    const counts = Object.entries(v.per_model).sort((a, b) => b[1].times_selected - a[1].times_selected);
                    return counts.length ? `${algorithmLabel(counts[0]![0])} (${counts[0]![1].times_selected}×)` : "—";
                  } },
                ]}
              />
              <p className="text-[12px] text-ink-3">
                “Absent” removes the simulated drift before onset, so any detection before onset there comes from noise, confounders or the 6-hour label window, not from early physiological change. These are properties of the simulator's hand-chosen rules, not evidence about how early real deterioration can be detected.
              </p>
            </div>
          );
        }}
      </ReportSection>
    </Card>
  );
}

export default function Models() {
  const report = useReport("supervised");
  const rid = report.id;
  const models = useModels();
  const summary = useReportSection<Summary>(rid, "summary");
  const comparison = useReportSection<Comparison>(rid, "comparison");
  const [view, setView] = useViewParam(VIEWS, "comparison");
  const s = summary.data?.data;
  const selected = comparison.data?.data?.selection?.selected;
  const toServed = () => setView("served");
  return (
    <div className="space-y-5">
      <PageHeader
        title="Model evaluation"
        description="How seven supervised algorithms compare on synthetic patients, how the research model was chosen, and how the artifacts served by this app perform."
      />
      <PhysioNetResearch section="validation" />
      <ResearchBrief
        report={report.info}
        limitations={s?.limitations}
        brief={{
          technique: "Binary classifiers that score each patient-hour for whether simulated deterioration begins within the next 6 hours.",
          data: s ? `${s.dataset.n_patients} synthetic patients, ${int(s.dataset.n_rows)} patient-hours, ${s.features.n_features} causal features; patient-level ${s.experiment.split.join("/")} split.` : "The supervised research report and the served artifacts.",
          use: "Switch views with the tabs. Sort tables by any column, change the plotted metric, and use Table under a chart for exact values.",
          read: "Validation decides thresholds and the selected algorithm. Test is used once, for the selected model only. Each block is labelled with its split.",
        }}
      />
      {report.error != null && <ErrorState error={report.error} />}
      <Tracks rid={rid} models={models.data} onServed={toServed} onProtocol={() => setView("protocol")} />
      <Tabs
        label="Evaluation views"
        value={view}
        onChange={setView}
        tabs={[
          { value: "comparison", label: "Algorithm comparison" },
          { value: "test", label: "Selected model on test" },
          { value: "early", label: "Early warning" },
          { value: "served", label: "Served artifacts" },
          { value: "protocol", label: "Protocol & robustness" },
        ]}
      >
        {view === "comparison" && <ComparisonView rid={rid} target={s?.experiment.target_recall} />}
        {view === "test" && <TestView rid={rid} onServed={toServed} />}
        {view === "early" && <EarlyWarningView rid={rid} selected={selected} />}
        {view === "served" && (models.data ? <ServedView models={models.data.items} /> : models.error ? <ErrorState error={models.error} /> : <Skeleton className="h-40" />)}
        {view === "protocol" && <ProtocolView rid={rid} />}
      </Tabs>
      <Notice tone="neutral">Results from entirely synthetic data; not evidence of clinical performance.</Notice>
    </div>
  );
}
