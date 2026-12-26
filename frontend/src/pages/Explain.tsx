/**
 * Explainability workspace. Every number shown comes from the backend explainers or
 * the saved explainability report; contributions stay in each model's own output space.
 * Live explanations use the served model chosen in the header; stored report examples
 * come from the report's own models and are labelled as such.
 */
import { PhysioNetResearch } from "../components/research/PhysioNet";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { BrainCircuit, Info } from "lucide-react";
import { useCallback, useState } from "react";
import { useLocation } from "react-router";

import { ep } from "../api/endpoints";
import { qk, useActiveModelId, useCohorts, useExplainPrediction, useExplainTrajectory, useGlobalExplanation, useModels, useReportSection } from "../api/hooks";
import type { GlobalExplanation, MaybeJob, Observation, PredictionExplanation, Trajectory } from "../api/types";
import { Heatmap } from "../components/charts/Analytics";
import { RankedBars } from "../components/charts/Bars";
import { RiskTrendChart } from "../components/charts/TimeSeries";
import { ExplanationMeta, ExplanationView } from "../components/domain/Explanation";
import { JobPanel } from "../components/domain/JobPanel";
import { ModelSelect } from "../components/domain/models";
import { ReportSection, ResearchBrief, ScopeTag, Segmented, useReport, useViewParam } from "../components/research/Research";
import { DataTable } from "../components/ui/DataTable";
import { Field, Input, Select } from "../components/ui/forms";
import { Tabs } from "../components/ui/overlay";
import { Badge, Button, Card, KeyValues, Notice, PageHeader, Skeleton } from "../components/ui/primitives";
import { RiskBadge } from "../components/ui/RiskBadge";
import { EmptyState, ErrorState, Unavailable } from "../components/ui/states";
import { featureLabel, featureName, featureShort } from "../lib/features";
import { algorithmLabel, humanize, int, num, outputSpaceLabel, pct, signed, simTimeLong } from "../lib/format";
import { signalLabel } from "../lib/signals";
import { allPages } from "./predict/Sources";
import { toObservation } from "./predict/shared";

const VIEWS = ["global", "individual", "trajectory", "ablation"] as const;

/* ---------------- global ---------------- */

type ReportModel = {
  algorithm: string;
  explainer: string;
  output_space: string;
  n_explained: number;
  explained_patients: number;
  background_size: number;
  additivity_max_error: number;
  base_value: number;
  calibrated_exact: boolean;
  calibrated_reason?: string;
  permutation?: { data: string; n_rows: number; baseline_auprc: number; repeats: number; top: { feature: string; mean: number; std: number; group: string }[] };
};

function ReportExplainers({ rid }: { rid: string | undefined }) {
  return (
    <Card title="Explainers recorded in the explainability report" description={<span className="flex flex-wrap items-center gap-1.5">Each algorithm is explained in its own output space <ScopeTag scope="report" /></span>}>
      <ReportSection<Record<string, ReportModel>> rid={rid} name="models" missing="No explainability report is loaded. Run the bootstrap.">
        {(m) => (
          <DataTable
            caption="Explainers per algorithm"
            dense
            rows={Object.values(m)}
            rowKey={(r) => r.algorithm}
            columns={[
              { key: "a", header: "Algorithm", cell: (r) => <span className="whitespace-nowrap font-medium">{algorithmLabel(r.algorithm)}</span> },
              { key: "e", header: "Explainer", cell: (r) => humanize(r.explainer) },
              { key: "o", header: "Output explained", cell: (r) => outputSpaceLabel(r.output_space) },
              { key: "b", header: "Base value", align: "right", cell: (r) => signed(r.base_value, 3) },
              { key: "n", header: "Rows (patients)", align: "right", cell: (r) => `${r.n_explained} (${r.explained_patients})` },
              { key: "ae", header: "Max additivity error", align: "right", cell: (r) => r.additivity_max_error.toExponential(1) },
              { key: "c", header: "Calibrated output exact?", cell: (r) => (r.calibrated_exact ? <Badge tone="ok">yes</Badge> : <span title={r.calibrated_reason}>no</span>) },
            ]}
          />
        )}
      </ReportSection>
      <p className="mt-2 text-[12px] text-ink-3">
        The additivity error checks that base value + contributions reproduces the model output. “Exact” means calibrated log-odds are an exact linear function of the explained output.
      </p>
    </Card>
  );
}

function GlobalView({ modelId, algorithm, rid }: { modelId: string; algorithm: string | null; rid: string | undefined }) {
  const g = useGlobalExplanation(modelId);
  const qc = useQueryClient();
  const models = useReportSection<Record<string, ReportModel>>(rid, "models");
  const onResult = useCallback(
    (r: GlobalExplanation) => qc.setQueryData<MaybeJob<GlobalExplanation>>(qk.global(modelId), { kind: "result", data: r }),
    [qc, modelId],
  );

  if (g.isPending) return <Skeleton className="h-72" />;
  if (g.error) return <ErrorState error={g.error} onRetry={() => void g.refetch()} />;
  if (g.data.kind === "job")
    return (
      <Card title="Global explanation is being computed">
        <JobPanel<GlobalExplanation>
          jobId={g.data.job.job_id}
          onResult={onResult}
          onRestart={() => void qc.resetQueries({ queryKey: qk.global(modelId) })}
          description={g.data.job.reason ?? "Model-agnostic SHAP for this model runs as a background job. The result is cached once computed."}
        />
      </Card>
    );
  const e = g.data.data;
  const unit = `mean |SHAP|, ${outputSpaceLabel(e.model.output_space)}`;
  const perm = algorithm ? models.data?.data?.[algorithm]?.permutation : undefined;
  const builtinRows = e.builtin?.table ?? [];
  const builtinKey = builtinRows[0] ? Object.keys(builtinRows[0]).find((k) => k !== "feature" && typeof builtinRows[0]![k] === "number") : undefined;
  const top = Object.entries(e.mean_abs_shap)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 15);
  const engineered = top.filter(([k]) => featureName(k).derived).length;

  return (
    <div className="space-y-4" data-testid="global-explanation">
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <Card
          title="Global SHAP importance"
          description={
            <span className="flex flex-wrap items-center gap-1.5">
              Mean absolute contribution over {e.data.n_rows} rows from {e.data.n_patients} held-out patients <ScopeTag scope="live" />
            </span>
          }
        >
          <RankedBars title="Top features by mean |SHAP|" unit={unit} data={top.map(([k, v]) => ({ name: featureShort(k), value: v, note: `${featureLabel(k)} (${k})` }))} max={15} />
          <p className="mt-2 text-[12px] text-ink-3" data-testid="engineered-share">
            {engineered} of the top {top.length} are engineered features (rolling statistics, trends, counts or carried-forward values), not single measurements. Hover a bar, or open Table, for the full feature name.
          </p>
        </Card>
        <Card title="How this explanation was computed">
          <KeyValues
            items={[
              ["Explainer", humanize(e.model.explainer)],
              ["Output explained", outputSpaceLabel(e.model.output_space)],
              ["Rows explained", `${e.data.n_rows} (${e.data.rows_from})`],
              ["Sampling", e.data.sampling],
              ["Background size", String(e.background_size)],
              ["Additivity max error", num(e.additivity_max_error, 6)],
              ["Calibration", e.calibrated_output.reason ?? (e.calibrated_output.exact ? "Exact in this output space" : "Not exact")],
            ]}
          />
          <div className="mt-3">
            <ExplanationMeta api={e.api} />
          </div>
        </Card>
      </div>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Feature-group importance" description="Mean |sum of member contributions| per group">
          <RankedBars title="Group importance" unit={unit} data={Object.entries(e.group_mean_abs).map(([k, v]) => ({ name: humanize(k), value: v }))} />
        </Card>
        <Card
          title="Permutation importance"
          description={
            <span className="flex flex-wrap items-center gap-1.5">
              Drop in AUPRC when one feature is shuffled <ScopeTag scope="report" />
            </span>
          }
        >
          {perm ? (
            <>
              <RankedBars
                title="Permutation importance"
                unit="AUPRC drop"
                errorKey
                data={perm.top.map((t) => ({ name: featureShort(t.feature), value: t.mean, sd: t.std, note: `${featureLabel(t.feature)} · ${humanize(t.group)}` }))}
                summaryNote={`Baseline AUPRC ${num(perm.baseline_auprc, 3)}, ${perm.repeats} repeats on ${perm.n_rows} ${perm.data} rows`}
              />
              <p className="mt-2 text-[12px] text-ink-3">
                Measured for the report's {algorithmLabel(algorithm)} model on the {perm.data}: baseline AUPRC {num(perm.baseline_auprc, 3)}, {perm.repeats} repeats. The report's model comes from a different training run than the served artifact. Small drops (around 0.001) are within shuffle noise; correlated features share credit, so each one alone can look unimportant.
              </p>
            </>
          ) : models.isPending && rid ? (
            <Skeleton className="h-48" />
          ) : (
            <Unavailable reason={rid ? `The explainability report has no permutation result for ${algorithmLabel(algorithm)} (it covers ${Object.keys(models.data?.data ?? {}).map(algorithmLabel).join(", ") || "no models"}).` : "No explainability report is loaded. Run the bootstrap."} />
          )}
        </Card>
      </div>
      {e.builtin && (
        <Card title="Built-in model importance" description={e.builtin.kind ?? undefined}>
          {e.builtin.available && builtinKey ? (
            <RankedBars title={e.builtin.kind ?? "Built-in importance"} unit={builtinKey.includes("coef") ? `|${humanize(builtinKey).toLowerCase()}| (sign dropped)` : humanize(builtinKey)} data={builtinRows.map((r) => ({ name: featureShort(String(r.feature)), value: Math.abs(Number(r[builtinKey])), note: featureLabel(String(r.feature)) }))} max={12} />
          ) : (
            <Unavailable reason={e.builtin.reason ?? "Not available for this algorithm."} />
          )}
          {e.builtin.caveat && <p className="mt-2 text-[12px] text-ink-3">{e.builtin.caveat}</p>}
        </Card>
      )}
      <ReportExplainers rid={rid} />
      <Notice tone="info" icon={<Info className="size-4 text-info" />}>
        Importance describes how this model, trained on synthetic data, uses its inputs. It does not show that a feature causes deterioration.
      </Notice>
    </div>
  );
}

/* ---------------- patient picker ---------------- */

const PID = /^SYN-\d{5}$/;

/**
 * Picks a stored patient and a cut-off observation by its real timestamp, so the label
 * never assumes hourly rows. Rows after the cut-off are never sent.
 */
function usePatientRows(testPrefix: string) {
  const cohorts = useCohorts();
  const [cohortId, setCohortId] = useState("");
  const cid = cohortId || cohorts.data?.items[0]?.cohort_id || "";
  const [pid, setPid] = useState("SYN-00001");
  const [cut, setCut] = useState<string>("");
  const rows = useQuery({
    queryKey: ["explainRows", cid, pid],
    queryFn: async ({ signal }) => (await allPages((offset) => ep.patientObservations(pid, { cohort_id: cid, limit: 200, offset }, { signal }))).items.map((r) => toObservation(r as Record<string, unknown>)),
    enabled: !!cid && PID.test(pid),
    staleTime: Infinity,
  });
  const all = rows.data ?? [];
  const idx = cut === "" ? Math.min(24, all.length - 1) : Math.min(Number(cut), all.length - 1);
  const selected: Observation[] = idx >= 0 ? all.slice(0, idx + 1) : [];
  const picker = (
    <div className="space-y-2">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,0.8fr)_minmax(0,1.3fr)]">
        <Field label="Cohort">
          {({ id }) => (
            <Select id={id} value={cid} onChange={(e) => (setCohortId(e.target.value), setCut(""))}>
              {(cohorts.data?.items ?? []).map((c) => (
                <option key={c.cohort_id} value={c.cohort_id}>
                  {c.name}
                </option>
              ))}
            </Select>
          )}
        </Field>
        <Field label="Patient ID" error={PID.test(pid) ? null : "Format SYN-00001"}>
          {({ id, describedBy, invalid }) => <Input id={id} aria-describedby={describedBy} aria-invalid={invalid} value={pid} onChange={(e) => (setPid(e.target.value.toUpperCase()), setCut(""))} data-testid="explain-pid" />}
        </Field>
        <Field label="Explain at observation" hint={all.length ? `${selected.length} of ${all.length} rows are sent; later rows never are` : undefined}>
          {({ id, describedBy }) => (
            <Select id={id} aria-describedby={describedBy} value={idx >= 0 ? String(idx) : ""} onChange={(e) => setCut(e.target.value)} disabled={!all.length} data-testid={`${testPrefix}-cut`}>
              {all.map((o, i) => (
                <option key={o.timestamp} value={i}>
                  Row {i} · {simTimeLong(o.timestamp)}
                </option>
              ))}
            </Select>
          )}
        </Field>
      </div>
      {rows.isPending && PID.test(pid) && cid && <Skeleton className="h-4 w-64" />}
      {rows.error && <ErrorState error={rows.error} compact onRetry={() => void rows.refetch()} />}
    </div>
  );
  return { picker, rows: selected, pid, valid: !!cid && PID.test(pid) && selected.length > 0 };
}

type Handoff = { explanation: PredictionExplanation; label: string; custom?: boolean };
type Examples = Record<string, PredictionExplanation & { retrospective_label?: number | null }>;
type Trajectories = Record<string, Trajectory & { model?: { algorithm?: string }; retrospective?: { available: boolean; deteriorates?: boolean; onset_time?: string | null; note?: string } }>;

function StoredNotice({ algorithm }: { algorithm: string }) {
  return (
    <Notice tone="neutral" icon={<Info className="size-4 text-ink-3" />} title="Stored report example">
      <span data-testid="stored-example-note">
        Computed when the explainability report was built, with the report's own {algorithmLabel(algorithm)} model. That model comes from a separate training run, not the served model chosen above, and nothing is recomputed here.
      </span>
    </Notice>
  );
}

function IndividualView({ modelId, handoff, rid }: { modelId: string; handoff?: Handoff; rid: string | undefined }) {
  const { picker, rows, pid, valid } = usePatientRows("explain");
  const explain = useExplainPrediction();
  const [source, setSource] = useState<"live" | "report">("live");
  const [example, setExample] = useState("");
  // An explanation handed over from Risk prediction is shown until a new one is requested.
  const shown = explain.data ?? (explain.isPending || explain.error ? undefined : handoff?.explanation);
  return (
    <div className="space-y-4">
      <Segmented
        label="What to explain"
        name="explain-source"
        value={source}
        onChange={setSource}
        options={[
          { value: "live", label: "A stored patient, with the served model", testId: "explain-source-live" },
          { value: "report", label: "A stored report example", testId: "explain-source-report" },
        ]}
      />
      {source === "live" ? (
        <>
          <Card title="Explain one prediction" description="Uses the patient's stored synthetic observations up to the chosen observation.">
            {picker}
            <Button
              className="mt-3"
              disabled={!valid}
              loading={explain.isPending}
              icon={<BrainCircuit className="size-4" aria-hidden />}
              data-testid="run-individual"
              onClick={() => explain.mutate({ patient_id: pid, observations: rows, model_id: modelId, top_k: 12 })}
            >
              Explain
            </Button>
          </Card>
          {explain.error && <ErrorState error={explain.error} />}
          {handoff && shown === handoff.explanation && (
            <Notice tone="info" icon={<Info className="size-4 text-info" />} title="Opened from Risk prediction">
              <span data-testid="explain-handoff">
                The explanation of the prediction for {handoff.label}, computed there from the same rows and shown here without recomputation. Use the form above to explain a stored patient instead.
              </span>
            </Notice>
          )}
          {/* A custom observation has no patient: the request's placeholder ID is not shown as one. */}
          {shown && <ExplanationView e={handoff?.custom && shown === handoff.explanation ? { ...shown, patient_id: "Custom observation" } : shown} />}
        </>
      ) : (
        <ReportSection<Examples> rid={rid} name="examples" missing="No explainability report is loaded. Run the bootstrap.">
          {(ex) => {
            const keys = Object.keys(ex);
            const k = example && ex[example] ? example : keys[0]!;
            const e = ex[k]!;
            return (
              <div className="space-y-4">
                <Card title="Report examples" description="Three rows chosen by the report: a high-risk positive, a low-risk negative and a borderline case">
                  <Field label="Example">
                    {({ id }) => (
                      <Select id={id} value={k} onChange={(ev) => setExample(ev.target.value)} className="sm:w-96" data-testid="explain-example">
                        {keys.map((x) => (
                          <option key={x} value={x}>
                            {humanize(x)} · {ex[x]!.patient_id}
                          </option>
                        ))}
                      </Select>
                    )}
                  </Field>
                  {e.retrospective_label != null && (
                    <p className="mt-2 text-[12.5px] text-ink-2">
                      Simulation label for this row, shown afterwards for evaluation: <strong className="text-ink">{e.retrospective_label === 1 ? "deterioration within 6 h" : "no deterioration within 6 h"}</strong>. The model never sees it.
                    </p>
                  )}
                </Card>
                <StoredNotice algorithm={e.explanation.algorithm} />
                <ExplanationView e={e} />
              </div>
            );
          }}
        </ReportSection>
      )}
    </div>
  );
}

/* ---------------- trajectory ---------------- */

function TrajectoryResult({ t }: { t: Trajectory }) {
  const unit = outputSpaceLabel(t.explained_output);
  const cm = t.contribution_matrix;
  // contribution_matrix.values is features x timestamps.
  const alertTimes = t.alert_events.map((a) => a.timestamp);
  return (
    <div className="space-y-4" data-testid="trajectory">
      <Card title={`Risk trajectory · ${t.patient_id}`} description={`Calibrated probability at each observation · threshold ${pct(t.threshold)} · cooldown ${t.alert_policy.cooldown_hours} h · ${t.alert_events.length} alert event(s)`}>
        <RiskTrendChart points={t.points.map((p) => ({ timestamp: p.timestamp, probability: p.probability, risk_category: p.risk_category }))} threshold={t.threshold} alertTimes={alertTimes} />
      </Card>
      <Card title="How each feature's contribution changed" description={`Contribution at each observation, ${unit}; ${cm.feature_selection}`}>
        <Heatmap rows={cm.features.map(featureShort)} columns={cm.timestamps} values={cm.values} unit={unit} caption={`Feature contributions over time, ${unit}`} />
      </Card>
      <Card title="Feature-group contributions over time">
        <Heatmap rows={t.group_matrix.groups.map(humanize)} columns={cm.timestamps} values={t.group_matrix.values} unit={unit} caption={`Group contributions over time, ${unit}`} />
      </Card>
      <Card title="What changed at each observation" description="Newest first; scroll within the table">
        <div className="max-h-[520px] overflow-y-auto">
        <DataTable
          caption="Trajectory points"
          dense
          rows={[...t.points].reverse()}
          rowKey={(p) => p.timestamp}
          columns={[
            { key: "t", header: "Time", cell: (p) => <span className="whitespace-nowrap">{simTimeLong(p.timestamp)}</span> },
            { key: "p", header: "Probability", align: "right", cell: (p) => pct(p.probability) },
            { key: "c", header: "Category", cell: (p) => <RiskBadge category={p.risk_category} /> },
            { key: "a", header: "Alert", cell: (p) => (p.alert_event ? <Badge tone="danger">alert</Badge> : null) },
            { key: "top", header: `Top contributions (${unit})`, cell: (p) => <span className="text-[11.5px]">{p.top_features.slice(0, 3).map((f) => `${featureLabel(f.feature)} ${signed(f.contribution, 2)}`).join(" · ")}</span> },
            { key: "chg", header: "Largest change", cell: (p) => (p.largest_contribution_change ? <span className="text-[11.5px]">{`${featureLabel(p.largest_contribution_change.feature)} ${signed(p.largest_contribution_change.change, 2)}`}</span> : "—") },
            { key: "m", header: "Not measured", cell: (p) => <span className="text-[11.5px] text-ink-3">{p.missing_signals.map(signalLabel).join(", ") || "—"}</span> },
          ]}
        />
        </div>
      </Card>
      <ExplanationMeta api={t.api} />
    </div>
  );
}

function TrajectoryView({ modelId, rid }: { modelId: string; rid: string | undefined }) {
  const { picker, rows, pid, valid } = usePatientRows("trajectory");
  const traj = useExplainTrajectory();
  const [source, setSource] = useState<"live" | "report">("live");
  const [example, setExample] = useState("");
  const [result, setResult] = useState<Trajectory | null>(null);
  const onResult = useCallback((r: Trajectory) => setResult(r), []);
  const job = traj.data?.kind === "job" ? traj.data.job : null;
  const shown = result ?? (traj.data?.kind === "result" ? traj.data.data : null);
  return (
    <div className="space-y-4">
      <Segmented
        label="Which trajectory"
        name="trajectory-source"
        value={source}
        onChange={setSource}
        options={[
          { value: "live", label: "A stored patient, with the served model", testId: "trajectory-source-live" },
          { value: "report", label: "A stored report trajectory", testId: "trajectory-source-report" },
        ]}
      />
      {source === "live" ? (
        <>
          <Card title="Explain a risk trajectory" description="Scores and explains every observation up to the chosen one, using only rows at or before each time. Slower models run as a background job.">
            {picker}
            <Button
              className="mt-3"
              disabled={!valid}
              loading={traj.isPending}
              icon={<BrainCircuit className="size-4" aria-hidden />}
              data-testid="run-trajectory"
              onClick={() => {
                setResult(null);
                traj.mutate({ patient_id: pid, observations: rows, model_id: modelId, cooldown_hours: 6, n_features: 10 });
              }}
            >
              Explain trajectory
            </Button>
          </Card>
          {traj.error && <ErrorState error={traj.error} />}
          {job && !result && <JobPanel<Trajectory> jobId={job.job_id} onResult={onResult} description={job.reason} />}
          {shown && <TrajectoryResult t={shown} />}
        </>
      ) : (
        <ReportSection<Trajectories> rid={rid} name="trajectories" missing="No explainability report is loaded. Run the bootstrap.">
          {(tr) => {
            const keys = Object.keys(tr);
            const k = example && tr[example] ? example : keys[0]!;
            const t = tr[k]!;
            const retro = t.retrospective;
            return (
              <div className="space-y-4">
                <Card title="Report trajectories" description="Patients the report chose to show typical outcomes of the alert policy">
                  <Field label="Trajectory">
                    {({ id }) => (
                      <Select id={id} value={k} onChange={(ev) => setExample(ev.target.value)} className="sm:w-96" data-testid="trajectory-example">
                        {keys.map((x) => (
                          <option key={x} value={x}>
                            {humanize(x)} · {tr[x]!.patient_id}
                          </option>
                        ))}
                      </Select>
                    )}
                  </Field>
                  {retro?.available && (
                    <p className="mt-2 text-[12.5px] text-ink-2" data-testid="trajectory-retrospective">
                      <strong className="text-ink">{retro.deteriorates ? `Simulated deterioration onset: ${simTimeLong(retro.onset_time)}` : "No simulated deterioration"}</strong>. {retro.note}
                    </p>
                  )}
                </Card>
                <StoredNotice algorithm={t.model?.algorithm ?? "unknown"} />
                <TrajectoryResult t={t} />
              </div>
            );
          }}
        </ReportSection>
      )}
    </div>
  );
}

/* ---------------- ablation ---------------- */

type Ablation = {
  protocol: string;
  seeds: number[];
  rows: { seed: number; feature_set: string; n_features: number; algorithm: string; val_auprc: number; test_auprc: number; test_auroc: number; selected: boolean }[];
  summary: Record<string, { test_auprc_mean: number; test_auroc_mean: number; selected_algorithms: string[]; n_features: number; delta_vs_all_mean: number }>;
};

function AblationView({ rid }: { rid: string | undefined }) {
  return (
    <ReportSection<Ablation> rid={rid} name="ablation" missing="No explainability report is loaded. Run the bootstrap." skeleton="h-60">
      {(a) => {
        const sets = Object.entries(a.summary);
        return (
          <div className="space-y-4">
            <Card
              title="Feature-set ablation"
              description={
                <span className="flex flex-wrap items-center gap-1.5">
                  {a.protocol} <ScopeTag scope="test" />
                </span>
              }
            >
              <RankedBars
                title="Test AUPRC by feature set (algorithm selected on validation within each set)"
                unit="test AUPRC"
                data={sets.map(([k, v]) => ({ name: humanize(k), value: v.test_auprc_mean, note: v.selected_algorithms.map(algorithmLabel).join(", ") }))}
              />
              <DataTable
                caption="Ablation summary"
                dense
                rows={sets}
                rowKey={([k]) => k}
                columns={[
                  { key: "s", header: "Feature set", cell: ([k]) => humanize(k) },
                  { key: "n", header: "Features", align: "right", cell: ([, v]) => int(v.n_features) },
                  { key: "a", header: "Test AUPRC", align: "right", cell: ([, v]) => num(v.test_auprc_mean, 3), sort: ([, v]) => v.test_auprc_mean },
                  { key: "r", header: "Test AUROC", align: "right", cell: ([, v]) => num(v.test_auroc_mean, 3), sort: ([, v]) => v.test_auroc_mean },
                  { key: "d", header: "Δ AUPRC vs all", align: "right", cell: ([, v]) => signed(v.delta_vs_all_mean, 3), sort: ([, v]) => v.delta_vs_all_mean },
                  { key: "sel", header: "Selected algorithm", cell: ([, v]) => v.selected_algorithms.map(algorithmLabel).join(", ") },
                ]}
              />
              <p className="mt-2 text-[12px] text-ink-3">
                Seeds: {a.seeds.join(", ")}. With {a.seeds.length === 1 ? "a single seed" : `${a.seeds.length} seeds`}, differences of this size are within run-to-run noise; they are not evidence that a feature set is better. Test scores were recorded for every algorithm; the summary uses only the algorithm selected on validation for each feature set. Test scores of the other rows are descriptive and played no part in any choice.
              </p>
            </Card>
            <Card title="All runs">
              <DataTable
                caption="Ablation runs"
                dense
                rows={a.rows}
                rowKey={(r) => `${r.seed}-${r.feature_set}-${r.algorithm}`}
                columns={[
                  { key: "s", header: "Feature set", cell: (r) => humanize(r.feature_set), sort: (r) => r.feature_set },
                  { key: "a", header: "Algorithm", cell: (r) => algorithmLabel(r.algorithm), sort: (r) => r.algorithm },
                  { key: "v", header: "Validation AUPRC", align: "right", cell: (r) => num(r.val_auprc, 3), sort: (r) => r.val_auprc },
                  { key: "t", header: "Test AUPRC", headerTitle: "Recorded for every run; only selected rows feed the summary", align: "right", cell: (r) => num(r.test_auprc, 3), sort: (r) => r.test_auprc },
                  { key: "sel", header: "Selected", cell: (r) => (r.selected ? <Badge tone="accent">selected on validation</Badge> : null) },
                ]}
              />
            </Card>
          </div>
        );
      }}
    </ReportSection>
  );
}

export default function Explain() {
  const handoff = (useLocation().state as { fromPredict?: Handoff } | null)?.fromPredict;
  const [modelId, setModelId] = useState<string | null>(handoff?.explanation.api?.model_id ?? null);
  const active = useActiveModelId(modelId);
  const models = useModels();
  const report = useReport("explainability");
  const algorithm = models.data?.items.find((m) => m.model_id === active)?.algorithm ?? null;
  const [view, setView] = useViewParam(VIEWS, handoff ? "individual" : "global");
  return (
    <div className="space-y-5">
      <PageHeader
        title="Explainability"
        description="How the risk models use their inputs: across many rows, for one prediction, and over a patient's stay."
        actions={<ModelSelect value={active} onChange={setModelId} className="w-72" />}
      />
      <PhysioNetResearch section="importance" />
      <ResearchBrief
        report={report.info}
        brief={{
          technique: "SHAP attributions (tree, linear or permutation explainers), permutation importance, built-in importance and a feature-set ablation.",
          data: "Stored synthetic patients scored by the served model chosen above, plus stored examples and studies from the explainability report.",
          use: "Pick a model at the top right. Global ranks features; Individual explains one row; Risk trajectory follows a patient over time.",
          read: "Contributions are in the model's own output space: log-odds, decision score or uncalibrated probability. They are never percentage points of the calibrated risk.",
        }}
      />
      <Notice tone="info" icon={<Info className="size-4 text-info" />}>
        Log-odds and decision-score contributions add up in that space only; they are not percentage-point changes in probability. Attributions describe model behaviour, not causes.
      </Notice>
      {!active ? (
        models.error ? <ErrorState error={models.error} /> : <EmptyState title="No model available">Run the bootstrap to train the demonstration models.</EmptyState>
      ) : (
        <Tabs
          label="Explainability views"
          value={view}
          onChange={setView}
          tabs={[
            { value: "global", label: "Global" },
            { value: "individual", label: "Individual prediction" },
            { value: "trajectory", label: "Risk trajectory" },
            { value: "ablation", label: "Ablation" },
          ]}
        >
          {view === "global" && <GlobalView key={active} modelId={active} algorithm={algorithm} rid={report.id} />}
          {view === "individual" && <IndividualView key={active} modelId={active} rid={report.id} handoff={handoff && handoff.explanation.api?.model_id === active ? handoff : undefined} />}
          {view === "trajectory" && <TrajectoryView key={active} modelId={active} rid={report.id} />}
          {view === "ablation" && <AblationView rid={report.id} />}
        </Tabs>
      )}
    </div>
  );
}
