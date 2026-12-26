/**
 * Anomaly detection. Method results (IQR fences, Isolation Forest, LOF) come from the
 * stored unsupervised report; live screening uses the served IQR detector only. An
 * anomaly is an unusual reading: not sepsis, not an emergency and not model risk.
 */
import { PhysioNetResearch } from "../components/research/PhysioNet";

import { useMutation } from "@tanstack/react-query";
import { FlaskConical, Info, RotateCcw, ScanSearch, Search } from "lucide-react";
import { useState } from "react";

import { ep } from "../api/endpoints";
import { useAnomalyDetector, useCohorts, usePatientAnomalies, useUnsupervised } from "../api/hooks";
import type { AnomalyResult, AnomalyRow } from "../api/types";
import { LabelledScatter, ScoreHistogram, type ScoreHistogramData } from "../components/charts/Research";
import { VitalsChart } from "../components/charts/TimeSeries";
import { draftToObservation, EXAMPLE_DRAFT, ObservationForm, validateDraft, type ObsDraft } from "../components/domain/ObservationForm";
import { MetricValue, ResearchBrief, ScopeTag, Segmented, useReport, useViewParam } from "../components/research/Research";
import { DataTable } from "../components/ui/DataTable";
import { Field, Input, Select } from "../components/ui/forms";
import { Tabs } from "../components/ui/overlay";
import { Badge, Button, Card, cx, KeyValues, Notice, PageHeader, Skeleton, Stat } from "../components/ui/primitives";
import { EmptyState, ErrorState, Unavailable } from "../components/ui/states";
import { humanize, int, num, pct, simTimeLong } from "../lib/format";
import { SIGNALS, signalLabel } from "../lib/signals";

type Method = {
  threshold: number;
  threshold_rule: string;
  fit_seconds?: number;
  train_flagged_fraction: number;
  score_ms_per_1000_rows?: number;
  test: {
    n_rows: number;
    n_flagged: number;
    flagged_fraction: number;
    n_patients_with_flag: number;
    vs_artifacts: { n_artifact_rows: number; precision: number; recall: number; f1: number; auroc: number | null; auprc: number | null; artifact_prevalence: number };
    vs_sepsis_label: { flag_rate_label_1: number; flag_rate_label_0: number; note: string };
  };
  score_distribution?: (ScoreHistogramData & { available: true; split: string; note?: string; n_non_finite: number }) | { available: false; reason: string };
};
const SCORE_UNIT: Record<string, string> = { iqr: "IQR units beyond the training quartiles", isolation_forest: "Isolation Forest score", lof: "LOF score" };
const LABEL: Record<string, string> = { iqr: "IQR fences", isolation_forest: "Isolation Forest", lof: "Local outlier factor" };
const HOW: Record<string, string> = {
  iqr: "Flags a reading when any signal lies more than k interquartile ranges outside the training quartiles. Per-signal and transparent: it says which signal is unusual.",
  isolation_forest: "Random trees isolate unusual rows in fewer splits; the score rises as a row is isolated in fewer splits (a shorter average path). Multivariate, so it says that a row is unusual but not which signal.",
  lof: "Compares each row's local density with its neighbours'. Finds rows in sparse regions; sensitive to the neighbourhood size and to scaling.",
};
const label = (k: string) => LABEL[k] ?? humanize(k);
const VIEWS = ["methods", "patient", "observation"] as const;

/* ---------------- what is and is not an anomaly ---------------- */

function Concepts() {
  const items: [string, string, string][] = [
    ["Statistical anomaly", "warn", "A reading far from what training patients showed. It may be an artifact or a genuine physiological change."],
    ["Injected artifact", "info", "An implausible reading the generator inserted on purpose. These are the only rows with a known anomaly label, used to score the detectors."],
    ["Invalid observation", "danger", "A value outside the validator's accepted range, treated as a measurement error and never scored as physiology."],
    ["Unusual but valid", "neutral", "A plausible value inside the accepted range that still lies outside the fences, such as a real fever or a high lactate."],
  ];
  return (
    <section aria-label="Kinds of unusual data" className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4" data-testid="anomaly-concepts">
      {items.map(([t, tone, d]) => (
        <div key={t} className="rounded-lg border border-line bg-surface p-3.5">
          <Badge tone={tone as "warn"}>{t}</Badge>
          <p className="mt-2 text-[12.5px] leading-relaxed text-ink-2">{d}</p>
        </div>
      ))}
    </section>
  );
}

/* ---------------- report: methods ---------------- */

function Methods() {
  const q = useUnsupervised<Record<string, Method>>("anomaly");
  const [sel, setSel] = useState("iqr");
  const [scale, setScale] = useState<"linear" | "sqrt">("sqrt");
  if (q.isPending) return <Skeleton className="h-64" />;
  if (q.error) return <ErrorState error={q.error} compact onRetry={() => void q.refetch()} />;
  if (!q.data.available || !q.data.data) return <Unavailable reason={q.data.reason} />;
  const data = q.data.data;
  const rows = Object.entries(data);
  const k = data[sel] ? sel : rows[0]![0];
  const m = data[k]!;
  const va = m.test.vs_artifacts;
  const vs = m.test.vs_sepsis_label;
  return (
    <div className="space-y-4">
      <Card
        title="Detector"
        description={
          <span className="flex flex-wrap items-center gap-1.5">
            Fitted on training-patient rows; evaluated once on held-out rows <ScopeTag scope="test" />
          </span>
        }
      >
        <Segmented label="Method" name="anomaly-method" value={k} onChange={setSel} options={rows.map(([x]) => ({ value: x, label: label(x), testId: `anomaly-method-${x}` }))} />
        <p className="mt-3 text-[13px] text-ink-2" data-testid="anomaly-method-how">
          {HOW[k]}
        </p>
        <div className="mt-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Stat label="Held-out rows flagged" value={pct(m.test.flagged_fraction)} hint={`${int(m.test.n_flagged)} of ${int(m.test.n_rows)} rows; ${m.test.n_patients_with_flag} patients`} />
          <Stat label="Precision vs artifacts" value={<MetricValue value={va.precision} />} hint="share of flags that were injected artifacts" />
          <Stat label="Recall vs artifacts" value={<MetricValue value={va.recall} />} hint={`of ${int(va.n_artifact_rows)} artifact rows`} />
          <Stat label="AUPRC vs artifacts" value={<MetricValue value={va.auprc} reason="not computed for this method" />} hint={`no-skill level ${pct(va.artifact_prevalence)}`} />
        </div>
        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <KeyValues
            items={[
              ["Threshold", `${num(m.threshold, 3)} (${m.threshold_rule})`],
              ["Training rows flagged", pct(m.train_flagged_fraction)],
              ["F1 vs artifacts", <MetricValue key="f" value={va.f1} />],
              ["AUROC vs artifacts", <MetricValue key="a" value={va.auroc} reason="not computed for this method" />],
              ["Scoring speed", m.score_ms_per_1000_rows != null ? `${num(m.score_ms_per_1000_rows, 1)} ms per 1,000 rows` : "—"],
            ]}
          />
          <div className="rounded-md border border-line bg-surface-2/50 p-3 text-[12.5px] text-ink-2" data-testid="anomaly-overlap">
            <p className="mb-1 flex items-center gap-1.5 font-medium text-ink">
              Overlap with deterioration <ScopeTag scope="retrospective" />
            </p>
            <p>
              Flagged {pct(vs.flag_rate_label_1)} of rows labelled “deterioration within 6 h” and {pct(vs.flag_rate_label_0)} of other rows.
              {vs.flag_rate_label_1 > vs.flag_rate_label_0 * 1.5
                ? " Deteriorating physiology is itself unusual, so some flags are real change rather than measurement error. That is why a flag is never read as an artifact, or as sepsis, without context."
                : " The flag rates are similar, so this detector mostly does not track deterioration."}
            </p>
            <p className="mt-1 text-[11.5px] text-ink-3">{vs.note}</p>
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-4 2xl:grid-cols-2">
        <Card title="Method comparison" description="Held-out rows, against injected artifacts">
          <DataTable
            caption="Anomaly method comparison"
            dense
            rows={rows}
            rowKey={([x]) => x}
            selectedKey={k}
            onRowClick={([x]) => setSel(x)}
            rowLabel={([x]) => `Show ${label(x)}`}
            initialSort={{ key: "f1", dir: "desc" }}
            columns={[
              { key: "m", header: "Method", cell: ([x]) => <span className="font-medium whitespace-nowrap">{label(x)}</span> },
              { key: "fl", header: "Flagged", align: "right", cell: ([, v]) => pct(v.test.flagged_fraction), sort: ([, v]) => v.test.flagged_fraction },
              { key: "p", header: "Precision", align: "right", cell: ([, v]) => <MetricValue value={v.test.vs_artifacts.precision} />, sort: ([, v]) => v.test.vs_artifacts.precision },
              { key: "r", header: "Recall", align: "right", cell: ([, v]) => <MetricValue value={v.test.vs_artifacts.recall} />, sort: ([, v]) => v.test.vs_artifacts.recall },
              { key: "f1", header: "F1", align: "right", cell: ([, v]) => <MetricValue value={v.test.vs_artifacts.f1} />, sort: ([, v]) => v.test.vs_artifacts.f1 },
              { key: "auroc", header: "AUROC", align: "right", cell: ([, v]) => <MetricValue value={v.test.vs_artifacts.auroc} reason="not computed" />, sort: ([, v]) => v.test.vs_artifacts.auroc },
              { key: "au", header: "AUPRC", align: "right", cell: ([, v]) => <MetricValue value={v.test.vs_artifacts.auprc} reason="not computed" />, sort: ([, v]) => v.test.vs_artifacts.auprc },
            ]}
          />
          <p className="mt-2 text-[12px] text-ink-3">
            {int(m.test.n_rows)} held-out rows, of which {int(va.n_artifact_rows)} carry an injected artifact (prevalence {pct(va.artifact_prevalence)}). The thresholds differ by design: Isolation Forest and LOF flag the top 2% of training scores; IQR uses a fixed k.
          </p>
        </Card>
        <Card title="Precision against recall" description="Each method at its own threshold">
          <LabelledScatter
            title="Artifact detection: precision vs recall"
            pointLabel="Method"
            xLabel="Recall"
            yLabel="Precision"
            points={rows.map(([x, v]) => ({ key: x, label: label(x), x: v.test.vs_artifacts.recall, y: v.test.vs_artifacts.precision, emphasis: x === k, detail: `F1 ${num(v.test.vs_artifacts.f1, 3)}` }))}
            refY={{ value: va.artifact_prevalence, label: `Random flagging ≈ prevalence ${pct(va.artifact_prevalence)}` }}
          />
          <p className="mt-1 text-[12px] text-ink-3">Upper right is better.{rows.every(([, v]) => v.test.vs_artifacts.recall < 0.5) ? " Every method misses most artifacts: an artifact inside the normal range looks ordinary to all three." : ""}</p>
        </Card>
      </div>
      <Card
        title={`Score distribution · ${label(k)}`}
        description={<span className="flex flex-wrap items-center gap-1.5">Every held-out row's score, stacked by the simulator's injected-artifact ground truth <ScopeTag scope="test" /></span>}
        actions={<Segmented label="Row scale" name="anomaly-scale" value={scale} onChange={setScale} options={[{ value: "sqrt", label: "√ scale" }, { value: "linear", label: "Linear" }]} />}
      >
        {m.score_distribution?.available ? (
          <div className="space-y-2" data-testid="anomaly-score-distribution">
            <ScoreHistogram title={`Held-out ${label(k)} scores`} data={m.score_distribution} unit={SCORE_UNIT[k] ?? "Score"} scale={scale} />
            <p className="text-[12px] text-ink-3">
              Rows right of the dashed line are flagged as statistical anomalies. Injected artifacts below it are missed; other rows above it are unusual but not injected (some are genuinely unusual physiology). Invalid readings were excluded before scoring.
              {" "}
              {Object.values(m.score_distribution.groups).some((g) => g.overflow > 0) &&
                `Scores beyond the last bin: ${Object.entries(m.score_distribution.groups)
                  .map(([g, v]) => `${g === "injected_artifact" ? "artifacts" : g === "other_rows" ? "other rows" : "rows"} ${v.overflow}`)
                  .join(", ")} (counted, not drawn, so the axis stays readable).`}
              {scale === "sqrt" && " The row axis uses a square-root scale so that small counts stay visible."}
            </p>
          </div>
        ) : (
          <Unavailable reason={m.score_distribution && !m.score_distribution.available ? m.score_distribution.reason : "This report does not store score distributions (it predates Phase 8.8), so histograms cannot be drawn without fabricating data. Per-observation IQR scores for a real patient are under Patient screening."} />
        )}
      </Card>
    </div>
  );
}

/* ---------------- shared result rendering ---------------- */

function FlagBadges({ counts }: { counts: Record<string, number> }) {
  return (
    <div className="flex flex-wrap gap-2 text-[12.5px]">
      {Object.entries(counts).map(([k, v]) => (
        <Badge key={k} tone={k === "invalid_observation" ? "danger" : k === "statistical_anomaly" ? "warn" : "neutral"}>
          {humanize(k)}: {v}
        </Badge>
      ))}
    </div>
  );
}

/* ---------------- live: patient screening ---------------- */

function PatientScreening() {
  const det = useAnomalyDetector();
  const cohorts = useCohorts();
  const [cohortId, setCohortId] = useState("");
  const cid = cohortId || cohorts.data?.items[0]?.cohort_id || "";
  const [draft, setDraft] = useState("SYN-00001");
  const [pid, setPid] = useState<string | null>(null);
  const valid = /^SYN-\d{5}$/.test(draft);
  const res = usePatientAnomalies(pid, cid || undefined);
  if (det.isPending) return <Skeleton className="h-32" />;
  if (det.error) return <ErrorState error={det.error} compact onRetry={() => void det.refetch()} />;
  if (!det.data.available) return <Unavailable reason={det.data.reason} />;
  const rows = res.data?.rows ?? [];
  const withArtifact = rows.filter((r) => (r.retrospective_injected_artifact_signals ?? []).length > 0);
  return (
    <div className="space-y-4">
      <Card
        title="Screen a stored patient"
        description={
          <span className="flex flex-wrap items-center gap-1.5">
            {humanize(det.data.method)} (k = {det.data.iqr_k}) fitted on training patients; Isolation Forest and LOF are report-only <ScopeTag scope="live" />
          </span>
        }
      >
        <form
          className="grid grid-cols-1 gap-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto]"
          onSubmit={(e) => {
            e.preventDefault();
            if (valid) setPid(draft);
          }}
          aria-label="Screen a patient"
        >
          <Field label="Cohort">
            {({ id }) => (
              <Select id={id} value={cid} onChange={(e) => setCohortId(e.target.value)}>
                {(cohorts.data?.items ?? []).map((c) => (
                  <option key={c.cohort_id} value={c.cohort_id}>
                    {c.name}
                  </option>
                ))}
              </Select>
            )}
          </Field>
          <Field label="Patient ID" error={valid ? null : "Format SYN-00001"}>
            {({ id, describedBy, invalid }) => <Input id={id} aria-describedby={describedBy} aria-invalid={invalid} value={draft} onChange={(e) => setDraft(e.target.value.toUpperCase())} data-testid="anomaly-pid" />}
          </Field>
          <div className="flex items-end">
            <Button type="submit" disabled={!valid || !cid} icon={<Search className="size-4" aria-hidden />} data-testid="anomaly-run">
              Screen
            </Button>
          </div>
        </form>
        <p className="mt-2 text-[12px] text-ink-3">{det.data.note}</p>
      </Card>
      {pid &&
        (res.error ? (
          <ErrorState error={res.error} onRetry={() => void res.refetch()} />
        ) : !res.data ? (
          <Skeleton className="h-48" />
        ) : (
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]" data-testid="anomaly-result">
            <Card title={`Outlier score · ${pid}`} description={`Largest distance of any signal beyond the training quartiles (Q1–Q3), in IQR units (0 = between Q1 and Q3); flagged above ${det.data?.iqr_k ?? "k"}`}>
              <VitalsChart title="IQR outlier score" rows={rows.map((r) => ({ timestamp: r.timestamp, score: r.score }))} series={[{ key: "score", label: "Outlier score", unit: "IQR" }]} height={200} />
              <div className="mt-2">
                <FlagBadges counts={res.data.counts} />
              </div>
            </Card>
            <Card title="How to read these flags">
              <KeyValues
                items={[
                  ["Statistical anomaly", "Unusual relative to training patients (physiological or artifact)"],
                  ["Invalid observation", "Outside the validator's accepted range; treated as a measurement error"],
                  ["Model risk", "A separate quantity from the prediction models; not shown here"],
                ]}
              />
              <p className="mt-2 text-[12px] text-ink-3">{res.data.note}</p>
              <p className="mt-2 text-[12.5px] text-ink-2" data-testid="anomaly-ground-truth">
                Retrospective ground truth: {withArtifact.length} of {rows.length} observations carry an injected artifact; {withArtifact.filter((r) => r.status !== "within_fences").length} of those were flagged.
              </p>
            </Card>
            <Card title="Flagged observations" className="xl:col-span-2">
              <DataTable
                caption="Flagged observations"
                dense
                rows={rows.filter((r) => r.status !== "within_fences" || (r.retrospective_injected_artifact_signals ?? []).length > 0)}
                rowKey={(r) => r.timestamp}
                empty={<EmptyState title="No flags">Every observation for this patient is within the training IQR fences, and none carries an injected artifact.</EmptyState>}
                columns={[
                  { key: "t", header: "Time", cell: (r) => <span className="whitespace-nowrap">{simTimeLong(r.timestamp)}</span>, sort: (r) => r.timestamp },
                  { key: "s", header: "Flag", cell: (r) => <StatusBadge r={r} />, sort: (r) => r.status },
                  { key: "sc", header: "Score (IQR)", align: "right", cell: (r) => <MetricValue value={r.score} digits={2} reason="not scored: invalid reading" />, sort: (r) => r.score },
                  { key: "inv", header: "Invalid signals", cell: (r) => r.invalid_signals.map(signalLabel).join(", ") || "—" },
                  { key: "fl", header: "Outlying signals", cell: (r) => r.flagged_signals.map(signalLabel).join(", ") || "—" },
                  { key: "art", header: "Injected artifact (retrospective)", cell: (r) => (r.retrospective_injected_artifact_signals ?? []).map(signalLabel).join(", ") || "—" },
                ]}
              />
              <p className="mt-2 text-[12px] text-ink-3">Rows that are within the fences but carry an injected artifact are listed too: they are the detector's misses.</p>
              {res.data.retrospective_note && <p className="mt-1 text-[12px] text-ink-3">{res.data.retrospective_note}</p>}
            </Card>
          </div>
        ))}
    </div>
  );
}

function StatusBadge({ r }: { r: AnomalyRow }) {
  if (r.status === "within_fences") return <Badge tone="neutral">missed (within fences)</Badge>;
  return <Badge tone={r.status === "invalid_observation" ? "danger" : "warn"}>{humanize(r.status)}</Badge>;
}

/* ---------------- live: one observation ---------------- */

const UNUSUAL_DRAFT: ObsDraft = { ...EXAMPLE_DRAFT, heart_rate: "88", respiratory_rate: "18", temperature: "37.1", oxygen_saturation: "97", systolic_bp: "124", diastolic_bp: "72", mean_arterial_pressure: "89", lactate: "7.5" };
const INVALID_DRAFT: ObsDraft = { ...UNUSUAL_DRAFT, lactate: "1.2", temperature: "46.5" };

function ObservationScreening() {
  const [draft, setDraft] = useState<ObsDraft>(EXAMPLE_DRAFT);
  // Only the number format is checked here: out-of-range values are sent on purpose, so
  // the backend can label them invalid rather than the form silently refusing them.
  const errors = validateDraft(draft, {});
  const n = Object.keys(errors).length;
  const run = useMutation<AnomalyResult, Error, ObsDraft>({ mutationFn: (d) => ep.anomalyScore({ patient_id: "SYN-90000", observations: [draftToObservation(d)] }) });
  const row = run.data?.rows[0];
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
      <Card
        title="Screen one observation"
        description={
          <span className="flex flex-wrap items-center gap-1.5">
            Enter synthetic values; the served IQR detector reports which signals are outside its fences or invalid. Nothing is stored <ScopeTag scope="live" />
          </span>
        }
      >
        <div className="mb-3 flex flex-wrap gap-2">
          <Button size="sm" variant="secondary" icon={<FlaskConical className="size-3.5" aria-hidden />} onClick={() => setDraft(EXAMPLE_DRAFT)}>
            Deteriorating-looking example
          </Button>
          <Button size="sm" variant="secondary" onClick={() => setDraft(UNUSUAL_DRAFT)} data-testid="anomaly-preset-unusual">
            Unusual but valid lactate
          </Button>
          <Button size="sm" variant="secondary" onClick={() => setDraft(INVALID_DRAFT)} data-testid="anomaly-preset-invalid">
            Impossible temperature
          </Button>
          <Button size="sm" variant="ghost" icon={<RotateCcw className="size-3.5" aria-hidden />} onClick={() => run.reset()}>
            Clear result
          </Button>
        </div>
        <ObservationForm value={draft} onChange={setDraft} errors={errors} />
        <Button className="mt-3" disabled={n > 0} loading={run.isPending} icon={<ScanSearch className="size-4" aria-hidden />} onClick={() => run.mutate(draft)} data-testid="anomaly-observation-run">
          Screen observation
        </Button>
      </Card>
      <div className="space-y-4" aria-live="polite">
        {run.error && <ErrorState error={run.error} />}
        {!row && !run.error && (
          <Card title="Result">
            <p className="text-[13px] text-ink-3">The detector's verdict and per-signal breakdown appear here.</p>
          </Card>
        )}
        {row && run.data && (
          <div data-testid="anomaly-observation-result">
          <Card title="Result">
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge r={row} />
              <span className="text-[13px] text-ink-2">
                {row.score == null ? "Not scored: invalid readings are excluded before scoring" : <>Score {num(row.score, 2)} IQR units (flagged above {run.data.method.k})</>}
              </span>
            </div>
            <ul className="mt-3 divide-y divide-line text-[13px]" data-testid="anomaly-signal-list">
              {SIGNALS.map((s) => {
                const value = draft[s.key].trim();
                const invalid = row.invalid_signals.includes(s.key);
                const flagged = row.flagged_signals.includes(s.key);
                return (
                  <li key={s.key} className="flex items-center justify-between gap-3 py-1.5">
                    <span className="text-ink-2">
                      {s.label} <span className="text-ink-3">({s.unit})</span>
                    </span>
                    <span className="flex items-center gap-2">
                      <span className={cx("tabular", value ? "text-ink" : "text-ink-3")}>{value || "not measured"}</span>
                      {invalid ? <Badge tone="danger">invalid</Badge> : flagged ? <Badge tone="warn">outside fences</Badge> : value ? <span className="text-[11.5px] text-ink-3">within</span> : null}
                    </span>
                  </li>
                );
              })}
            </ul>
            <p className="mt-3 text-[12px] text-ink-3">{run.data.note}</p>
          </Card>
          </div>
        )}
      </div>
    </div>
  );
}

export default function Anomalies() {
  const report = useReport("unsupervised");
  const [view, setView] = useViewParam(VIEWS, "methods");
  return (
    <div className="space-y-5">
      <PageHeader title="Anomaly detection" description="Unusual readings found without labels by IQR fences, Isolation Forest and the local outlier factor, scored against the generator's injected measurement artifacts." />
      <PhysioNetResearch section="anomalies" />
      <ResearchBrief
        report={report.info}
        brief={{
          technique: "Three unsupervised detectors: per-signal IQR fences, Isolation Forest and the local outlier factor, each with a threshold set on training rows.",
          data: "Observation-level features of synthetic patients. Training rows fit the detectors; held-out rows with injected artifacts evaluate them.",
          use: "Compare methods, then screen a stored patient or a single observation you enter with the served IQR detector.",
          read: "Precision and recall are measured against injected artifacts only. A flag means unusual, not wrong and not ill. This is offline screening, not real-time detection.",
        }}
      />
      <Notice tone="info" icon={<Info className="size-4 text-info" />}>
        An anomaly is an unusual reading, not a sign of sepsis and not an emergency. Physiological extremes, measurement artifacts, invalid values and model risk are separate concepts and are reported separately.
      </Notice>
      <Concepts />
      <Tabs
        label="Anomaly views"
        value={view}
        onChange={setView}
        tabs={[
          { value: "methods", label: "Method results" },
          { value: "patient", label: "Patient screening" },
          { value: "observation", label: "Single observation" },
        ]}
      >
        {view === "methods" && <Methods />}
        {view === "patient" && <PatientScreening />}
        {view === "observation" && <ObservationScreening />}
      </Tabs>
    </div>
  );
}

