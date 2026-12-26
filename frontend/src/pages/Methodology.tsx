import { PhysioNetLink } from "../components/research/PhysioNet";

/**
 * Methodology: the end-to-end research pipeline as a navigable diagram, with the settings
 * each step actually used read from the stored reports where they exist. Everything here
 * is synthetic research; planned work on real data is listed separately as not done.
 */
import { ArrowRight, CheckCircle2, CircleDashed, ShieldAlert } from "lucide-react";
import { useState, type ReactNode } from "react";
import { Link } from "react-router";

import { useReportSection } from "../api/hooks";
import { ResearchBrief, useReport } from "../components/research/Research";
import { Badge, Card, cx, KeyValues, Notice, PageHeader } from "../components/ui/primitives";
import { humanize, int, pct } from "../lib/format";

type Gen = Record<string, unknown> & { n_patients?: number; hours?: number; seed?: number; missing_rate?: number; deterioration_fraction?: number; prediction_horizon_hours?: number; vital_interval_hours?: number; lab_interval_hours?: number; pre_onset_signal?: number; confounder_fraction?: number; min_onset_hour?: number };
type SupSummary = {
  experiment?: { name?: string; generator?: Gen; algorithms?: string[]; seed?: number; split?: number[]; target_recall?: number; selection_tolerance?: number; calibration_methods?: string[]; search?: Record<string, unknown>; features?: { windows?: number[]; rolling_stats?: string[] } };
  dataset?: { n_rows?: number; n_patients?: number };
  features?: { n_features?: number };
  splits?: Record<string, unknown>;
  leakage_checks?: Record<string, unknown>;
  limitations?: string[];
};
type AnySummary = { leakage_checks?: Record<string, unknown>; limitations?: string[] };

const SHAP_ROWS = [
  ["Logistic regression", "LinearExplainer (after imputer + scaler)", "log-odds"],
  ["XGBoost", "TreeExplainer, interventional, training background", "log-odds (margin)"],
  ["Histogram gradient boosting", "TreeExplainer, tree-path-dependent", "log-odds"],
  ["Random forest", "TreeExplainer, tree-path-dependent", "probability (uncalibrated)"],
  ["Decision tree", "TreeExplainer, tree-path-dependent", "probability (uncalibrated)"],
  ["SVM (RBF)", "PermutationExplainer on the whole pipeline", "SVM decision score"],
  ["KNN", "PermutationExplainer on the whole pipeline", "probability (uncalibrated)"],
];

type Step = { title: string; what: ReactNode; guard?: ReactNode; to?: [string, string] };
type Stage = { name: string; steps: Step[] };

function useStages(s: SupSummary | undefined): Stage[] {
  const g = s?.experiment?.generator ?? {};
  const split = s?.experiment?.split?.join(" / ") ?? "60 / 20 / 20";
  return [
    {
      name: "Data",
      steps: [
        {
          title: "Synthetic generation",
          what: (
            <>
              {g.n_patients ? `${g.n_patients} patients over ${g.hours} h (seed ${g.seed}). ` : ""}Vital signs every {String(g.vital_interval_hours ?? 1)} h, labs every {String(g.lab_interval_hours ?? 6)} h with extra draws. {g.deterioration_fraction != null ? `${pct(g.deterioration_fraction as number, 0)} of patients` : "A fraction of patients"} get a hidden deterioration onset (never before hour {String(g.min_onset_hour ?? 12)}), with a weak pre-onset drift
              {g.pre_onset_signal != null ? ` (${String(g.pre_onset_signal)})` : ""}, confounding non-infectious episodes and injected artifacts.
            </>
          ),
          guard: "The label is 1 from 6 h before onset; it comes from the hidden trajectory and is never a feature.",
          to: ["/app/patients", "Browse synthetic patients"],
        },
        { title: "Validation", what: "Schema, types, ordering, duplicate rows, identifiers and physiological ranges are checked. Out-of-range values are flagged as invalid, not silently corrected.", guard: "Invalid readings are kept visible and handled separately, for example by the anomaly views." },
        { title: "Missing values", what: `About ${pct((g.missing_rate as number | undefined) ?? 0.05, 0)} of readings are missing at random, plus labs not drawn. Missingness is summarised per signal and per patient.`, guard: "Never filled from later rows: forward fill within a patient only; values never observed are imputed with training medians inside the model pipeline." },
        { title: "Preprocessing", what: "MAP consistency checks, carry-forward within a patient, and scaling or imputation fitted on training patients only (tree models use native missing handling).", guard: "Every fitted statistic comes from the training split." },
        { title: "Exploratory analysis", what: "Missing-value summaries, patient outcome rates and split summaries; the NLP corpus has its own statistics. There is no separate EDA report; the data can be browsed under Synthetic patients and Overview.", to: ["/app/patients", "Browse the data"] },
        {
          title: "Feature engineering",
          what: `${s?.features?.n_features ?? 164} causal features per patient-hour: last value, rolling ${(s?.experiment?.features?.rolling_stats ?? ["mean", "min", "max", "std"]).join("/")} over ${(s?.experiment?.features?.windows ?? [3, 6, 12]).join(", ")} h, change, trend, time since measurement, missing flags, counts, age and hours since admission.`,
          guard: "Features at time t use only rows at or before t, tested by truncating and corrupting the future.",
        },
      ],
    },
    {
      name: "Supervised modelling",
      steps: [
        { title: "Patient-level split", what: `${split} train / validation / test by patient, stratified by whether the patient ever deteriorates.`, guard: "No patient appears in two splits; this is checked on every run." },
        { title: "Supervised learning", what: `${(s?.experiment?.algorithms ?? []).length || 7} algorithms: logistic regression, decision tree, random forest, KNN, SVM (RBF), histogram gradient boosting and XGBoost, with class weighting for imbalance.`, to: ["/app/models", "Model evaluation"] },
        {
          title: "Tuning",
          what: (() => {
            const sr = s?.experiment?.search;
            const folds = sr?.cv_folds != null ? `${String(sr.cv_folds)} patient-grouped folds` : "patient-grouped cross-validation";
            const kind =
              sr?.budget === "quick" ? "Grid search over small per-algorithm grids (quick budget)" : sr?.budget === "extended" ? `Randomised search (extended budget, ${String(sr.n_iter)} candidates per algorithm)` : "Hyperparameter search";
            return `${kind}, ${folds} on training patients, scored by average precision (AUPRC).`;
          })(),
          guard: "Validation and test patients are never seen during tuning.",
        },
        { title: "Calibration", what: `${(s?.experiment?.calibration_methods ?? ["none", "sigmoid", "isotonic"]).map(humanize).join(", ")} fitted on out-of-fold training predictions; the lowest validation Brier score is kept. Isotonic needs at least 1,000 rows and 50 positives.` },
        {
          title: "Evaluation and selection",
          what: `Thresholds: the highest one giving validation recall of at least ${s?.experiment?.target_recall ?? 0.8}. Selection: highest validation AUPRC, near-ties (within ${s?.experiment?.selection_tolerance ?? 0.005}) broken by precision. Only the selected model is evaluated, once, on test; then an alert replay measures early warning.`,
          guard: "A test checks that changing test labels leaves every choice unchanged.",
          to: ["/app/models", "See the comparison"],
        },
      ],
    },
    {
      name: "Further analysis",
      steps: [
        { title: "Unsupervised learning", what: "K-Means, agglomerative, DBSCAN and Gaussian-mixture clustering of 12-hour patient summaries, plus PCA. Labels are used only retrospectively.", to: ["/app/unsupervised", "Clustering & PCA"] },
        { title: "Anomaly detection", what: "IQR fences, Isolation Forest and LOF fitted on training rows and scored against injected artifacts; invalid readings are separated first.", to: ["/app/anomalies", "Anomaly detection"] },
        { title: "Clinical NLP", what: "27 template families of synthetic notes, split by family; bag-of-words and TF-IDF with four classifiers; rule-based concepts with negation and history; a multimodal comparison.", guard: "Held-out families test unseen phrasings; notes never use future observations.", to: ["/app/nlp", "Clinical NLP"] },
        { title: "Explainable AI", what: "SHAP in each model's own output space, permutation and built-in importance, feature groups, trajectories and a feature-set ablation.", guard: "Backgrounds are training rows verified against the artifact's provenance hash.", to: ["/app/explain", "Explainability"] },
      ],
    },
    {
      name: "Delivery",
      steps: [
        { title: "FastAPI backend", what: "A local API serving predictions, explanations, simulations, alerts and the stored reports, with input validation and request limits.", guard: "Binds to localhost; Host and CORS limited to loopback; note text is not stored." },
        { title: "React interface", what: "This application: monitoring, prediction, explanation and the research pages, reading only what the backend returns.", guard: "No tracking or external requests; only display preferences are kept in the browser.", to: ["/app", "Overview"] },
      ],
    },
  ];
}

/* ---------------- pipeline diagram ---------------- */

function Pipeline({ stages }: { stages: Stage[] }) {
  const flat = stages.flatMap((st) => st.steps.map((s) => ({ ...s, stage: st.name })));
  const [sel, setSel] = useState(0);
  const cur = flat[sel]!;
  let n = 0;
  return (
    <Card title="Research pipeline" description={`${flat.length} steps from synthetic data to this interface. Select a step for its details.`}>
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2" data-testid="pipeline-diagram">
          {stages.map((st) => (
            <section key={st.name} aria-label={`${st.name} stage`} className="rounded-lg border border-line bg-surface-2/40 p-3">
              <h3 className="mb-2 text-[11.5px] font-semibold tracking-wide text-accent-strong uppercase">{st.name}</h3>
              <ol className="space-y-1.5">
                {st.steps.map((s) => {
                  const i = n++;
                  const active = i === sel;
                  return (
                    <li key={s.title}>
                      <button
                        type="button"
                        onClick={() => setSel(i)}
                        aria-pressed={active}
                        data-testid={`pipeline-step-${i + 1}`}
                        className={cx(
                          "flex min-h-10 w-full items-center gap-2.5 rounded-md border px-2.5 py-1.5 text-left text-[13px] transition-colors motion-reduce:transition-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:outline-none",
                          active ? "border-accent/50 bg-accent-soft text-ink" : "border-line bg-surface text-ink-2 hover:border-line-strong hover:text-ink",
                        )}
                      >
                        <span className={cx("flex size-6 shrink-0 items-center justify-center rounded-full text-[11.5px] font-semibold tabular", active ? "bg-accent text-white" : "bg-surface-2 text-ink-2")}>{i + 1}</span>
                        <span className="min-w-0 flex-1 font-medium">{s.title}</span>
                        {i < flat.length - 1 && <ArrowRight className="size-3.5 shrink-0 text-ink-3" aria-hidden />}
                      </button>
                    </li>
                  );
                })}
              </ol>
            </section>
          ))}
        </div>
        <div className="rounded-lg border border-line p-4 xl:sticky xl:top-20 xl:self-start" aria-live="polite" data-testid="pipeline-detail">
          <p className="text-[11.5px] font-semibold tracking-wide text-ink-3 uppercase">
            Step {sel + 1} of {flat.length} · {cur.stage}
          </p>
          <h3 className="mt-1 font-display text-[17px] font-bold text-ink">{cur.title}</h3>
          <p className="mt-2 text-[13px] leading-relaxed text-ink-2">{cur.what}</p>
          {cur.guard && (
            <p className="mt-3 rounded-md bg-ok-soft/60 px-3 py-2 text-[12.5px] text-ink-2">
              <span className="font-medium text-ok">Safeguard: </span>
              {cur.guard}
            </p>
          )}
          {cur.to && (
            <Link to={cur.to[0]} className="mt-3 inline-flex items-center gap-1 text-[13px] font-medium text-accent-strong hover:underline">
              {cur.to[1]} <ArrowRight className="size-3.5" aria-hidden />
            </Link>
          )}
        </div>
      </div>
    </Card>
  );
}

/* ---------------- leakage and limitations from every report ---------------- */

function useAllSummaries() {
  const kinds = [
    ["supervised", "Supervised"],
    ["unsupervised", "Unsupervised"],
    ["nlp", "NLP"],
    ["multimodal", "Multimodal"],
    ["explainability", "Explainability"],
  ] as const;
  const ids = {
    supervised: useReport("supervised").id,
    unsupervised: useReport("unsupervised").id,
    nlp: useReport("nlp").id,
    multimodal: useReport("multimodal").id,
    explainability: useReport("explainability").id,
  };
  const sums = {
    supervised: useReportSection<AnySummary>(ids.supervised, "summary").data?.data,
    unsupervised: useReportSection<AnySummary>(ids.unsupervised, "summary").data?.data,
    nlp: useReportSection<AnySummary>(ids.nlp, "summary").data?.data,
    multimodal: useReportSection<AnySummary>(ids.multimodal, "summary").data?.data,
    explainability: useReportSection<AnySummary>(ids.explainability, "summary").data?.data,
  };
  return kinds.map(([k, l]) => ({ kind: k, label: l, id: ids[k], summary: sums[k] }));
}

const fmtCheck = (v: unknown): string => (typeof v === "boolean" ? (v ? "yes" : "no") : Array.isArray(v) ? (v.length ? v.join(", ") : "none") : v == null ? "—" : typeof v === "object" ? Object.entries(v as Record<string, unknown>).map(([k, x]) => `${humanize(k)}: ${fmtCheck(x)}`).join("; ") : String(v));

function LeakageChecks({ all }: { all: ReturnType<typeof useAllSummaries> }) {
  const loaded = all.filter((r) => r.summary?.leakage_checks && Object.keys(r.summary.leakage_checks).length);
  return (
    <Card title="Leakage checks recorded by each experiment" description="Read from the stored reports, as each experiment wrote them">
      {loaded.length === 0 ? (
        <p className="text-[13px] text-ink-3">No report summaries are loaded, so no recorded checks can be shown.</p>
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2" data-testid="leakage-checks">
          {loaded.map((r) => (
            <div key={r.kind} className="rounded-md border border-line p-3">
              <p className="mb-2 flex items-center justify-between text-[13px] font-semibold text-ink">
                {r.label} <span className="font-mono text-[11px] font-normal text-ink-3">{r.id}</span>
              </p>
              <KeyValues items={Object.entries(r.summary!.leakage_checks!).map(([k, v]) => [humanize(k), <span key={k} className="break-words">{fmtCheck(v)}</span>])} />
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}

/* ---------------- page ---------------- */

function useStudies() {
  const seed = useReport("seed_study");
  const signal = useReport("signal_study");
  const seeds = useReportSection<{ seeds?: number[] }>(seed.id, "summary").data?.data?.seeds;
  return { seed: !!seed.id, signal: !!signal.id, seedN: seeds?.length ?? 0 };
}

export default function Methodology() {
  const sup = useReport("supervised");
  const s = useReportSection<SupSummary>(sup.id, "summary").data?.data ?? undefined;
  const stages = useStages(s);
  const all = useAllSummaries();
  const studies = useStudies();
  const g = s?.experiment?.generator;
  return (
    <div className="space-y-5">
      <PageHeader title="Methodology" description="How the synthetic data, models, evaluation and explanations in this application are produced, step by step, with the settings the stored experiments used." />
      <p className="text-sm text-ink-2">PhysioNet research uses a disjoint patient split, causal forward filling and a training-fitted preprocessor. <PhysioNetLink /></p>
      <ResearchBrief
        brief={{
          technique: "An end-to-end research pipeline: synthetic data, causal features, a patient-level split, supervised, unsupervised and text models, calibration, evaluation and explanation.",
          data: "Entirely synthetic patients, observations, labels and notes from the project's own generator. No real or private data.",
          use: "Select a step in the pipeline for what it does, the safeguard it applies and where to see it in the app. The sections below cover data, splits, leakage, reproducibility and limits.",
          read: "Numbers come from the stored reports. Completed synthetic work and planned real-data work are listed separately.",
        }}
      />
      <Notice tone="warn" icon={<ShieldAlert className="size-4 text-risk-moderate" />} title="Synthetic data statement">
        Every patient, measurement, label and note is produced by a random simulator. No real patient data, private dataset or external clinical source is used, and no result here should be read as clinical evidence.
      </Notice>

      <Pipeline stages={stages} />

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Dataset characteristics" description={s ? `Supervised experiment “${s.experiment?.name ?? "—"}”` : "Generator defaults (no report loaded)"}>
          <KeyValues
            items={[
              ["Patients and hours", g ? `${g.n_patients} patients × up to ${g.hours} h` : "—"],
              ["Patient-hours", s?.dataset?.n_rows ? int(s.dataset.n_rows) : "—"],
              ["Signals", "9: heart rate, respiratory rate, temperature, SpO₂, systolic, diastolic and mean arterial pressure, white cell count, lactate; plus age"],
              ["Sampling", g ? `vitals every ${g.vital_interval_hours} h, labs every ${g.lab_interval_hours} h` : "—"],
              ["Deteriorating patients", g?.deterioration_fraction != null ? pct(g.deterioration_fraction, 0) : "—"],
              ["Prediction target", g?.prediction_horizon_hours != null ? `deterioration onset within ${g.prediction_horizon_hours} h` : "—"],
              ["Missing at random", g?.missing_rate != null ? pct(g.missing_rate, 0) : "—"],
              ["Confounding episodes", g?.confounder_fraction != null ? `${pct(g.confounder_fraction, 0)} of patients` : "—"],
            ]}
          />
        </Card>
        <Card title="Evaluation and reproducibility">
          <ul className="list-disc space-y-1.5 pl-5 text-[13px] leading-relaxed text-ink-2">
            <li>Model choice and thresholds use validation patients only; the test split is used once, for the selected model.</li>
            <li>AUPRC is the primary metric because positives are rare; accuracy is reported but never used for selection.</li>
            <li>Patient-level early warning (detection before onset, lead time, false alerts per patient-day) complements row-level metrics.</li>
            <li>
              Every experiment is seeded{s?.experiment?.seed != null ? ` (supervised seed ${s.experiment.seed})` : ""}; reports record library versions, and served artifacts store SHA-256 hashes of their training split and explanation background, which the backend verifies before use.
            </li>
            <li>
              {studies.seed || studies.signal
                ? `Each experiment report is a single run. ${studies.seedN ? `A stored seed study repeats the supervised experiment over ${studies.seedN} seeds` : "A stored seed study repeats the supervised experiment"}${studies.signal ? ", and a signal study repeats it with absent, weak and strong pre-onset drift" : ""}; both are under Model evaluation → Protocol & robustness. Other experiments have no repeated-seed results.`
                : "The stored reports are single runs. Seed-study and signal-strength commands exist in the library, but no stored results are shown in this app."}
            </li>
          </ul>
        </Card>
      </div>

      <LeakageChecks all={all} />

      <Card title="Explainers by algorithm" description="SHAP explains each model's uncalibrated output in its own space">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[520px] text-[13px]">
            <caption className="sr-only">Explainer and explained output for each algorithm</caption>
            <thead className="text-left text-ink-3">
              <tr>
                <th scope="col" className="border-b border-line py-1.5 font-medium">Algorithm</th>
                <th scope="col" className="border-b border-line py-1.5 font-medium">Explainer</th>
                <th scope="col" className="border-b border-line py-1.5 font-medium">Explained output</th>
              </tr>
            </thead>
            <tbody>
              {SHAP_ROWS.map(([a, e, o]) => (
                <tr key={a} className="border-b border-line last:border-0">
                  <td className="py-1.5 text-ink">{a}</td>
                  <td className="py-1.5 text-ink-2">{e}</td>
                  <td className="py-1.5 text-ink-2">{o}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-2 text-[12px] text-ink-3">Platt calibration is linear in log-odds, so log-odds contributions map exactly onto calibrated log-odds (except where the calibrator clips). They are never converted into percentage points of probability. Attributions describe model behaviour, not causes.</p>
      </Card>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Completed and planned" description="What this project has and has not done">
          <div className="space-y-3" data-testid="completed-planned">
            <div>
              <p className="mb-1.5 text-[12px] font-semibold tracking-wide text-ok uppercase">Completed, on synthetic data</p>
              <ul className="space-y-1 text-[13px] text-ink-2">
                {["Synthetic generator, validation and causal features", "Seven supervised algorithms with tuning, calibration, selection and one test evaluation", "Early-warning replay and the live monitoring simulation", "Clustering, PCA and anomaly detection", "Template-based NLP, concept extraction and a multimodal comparison", "SHAP, permutation importance, trajectories and ablation", "Local FastAPI backend and this React interface"].map((t) => (
                  <li key={t} className="flex gap-2">
                    <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-ok" aria-hidden />
                    {t}
                  </li>
                ))}
              </ul>
            </div>
            <div>
              <p className="mb-1.5 text-[12px] font-semibold tracking-wide text-ink-3 uppercase">Planned or possible, not done</p>
              <ul className="space-y-1 text-[13px] text-ink-2">
                {[
                  "Applying the pipeline to the intended public structured dataset (PhysioNet). It is not integrated, downloaded or evaluated in this project, and it has no clinical notes.",
                  "Bootstrap confidence intervals, and repeated-seed results for the unsupervised, NLP and explainability experiments",
                  "Thresholds chosen on patient-level objectives such as a false-alert budget",
                  "Missing-not-at-random mechanisms and treatment effects in the generator",
                  "Evaluation on a licensed, de-identified note corpus, only with approval and data governance",
                ].map((t) => (
                  <li key={t} className="flex gap-2">
                    <CircleDashed className="mt-0.5 size-4 shrink-0 text-ink-3" aria-hidden />
                    {t}
                  </li>
                ))}
              </ul>
            </div>
            <Badge tone="warn">No clinical validation has been performed</Badge>
          </div>
        </Card>
        <Card title="Limitations and educational restrictions" description="General restrictions, then the limitations each stored report records">
          <ul className="list-disc space-y-1.5 pl-5 text-[13px] leading-relaxed text-ink-2">
            <li>Results on a synthetic generator show how methods behave under known, hand-chosen rules. They do not transfer to real patients.</li>
            <li>The interface is for teaching and demonstration only: not a medical device, not for diagnosis, treatment or triage, and not real-time hospital monitoring.</li>
          </ul>
          {all
            .filter((r) => r.summary?.limitations?.length)
            .map((r) => (
              <details key={r.kind} className="mt-2 rounded-md border border-line px-3 py-2 text-[13px]" data-testid={`limitations-${r.kind}`}>
                <summary className="cursor-pointer font-medium text-ink">
                  {r.label} experiment ({r.summary!.limitations!.length})
                </summary>
                <ul className="mt-1.5 list-disc space-y-1 pl-5 leading-relaxed text-ink-2">
                  {r.summary!.limitations!.map((l) => (
                    <li key={l}>{l}</li>
                  ))}
                </ul>
              </details>
            ))}
        </Card>
      </div>
    </div>
  );
}
