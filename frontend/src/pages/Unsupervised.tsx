/**
 * Clustering & PCA. Everything shown is read from the stored unsupervised report
 * (/unsupervised/{section}); nothing is refitted in the browser and no unseen patient is
 * assigned to a cluster here. Clusters are statistical groupings, not clinical subtypes.
 */
import { PhysioNetResearch } from "../components/research/PhysioNet";

import { Info, TriangleAlert } from "lucide-react";
import { useState } from "react";

import { useReportSection, useUnsupervised } from "../api/hooks";
import { VarianceChart, XYLines } from "../components/charts/Analytics";
import { CategoryBars, RankedBars, SignedBars } from "../components/charts/Bars";
import { SERIES } from "../components/charts/ChartFrame";
import { PcaScatter } from "../components/charts/Research";
import { MetricValue, ResearchBrief, ScopeTag, useReport } from "../components/research/Research";
import { DataTable } from "../components/ui/DataTable";
import { Field, Select } from "../components/ui/forms";
import { Badge, Card, cx, KeyValues, Notice, PageHeader, Skeleton } from "../components/ui/primitives";
import { ErrorState, Unavailable } from "../components/ui/states";
import { featureLabel, featureShort } from "../lib/features";
import { humanize, int, num, pct } from "../lib/format";
import { SIGNALS } from "../lib/signals";

type SplitMetrics = {
  n_rows: number;
  n_clusters: number;
  cluster_sizes: Record<string, number>;
  noise_points: number;
  noise_fraction: number;
  silhouette: number | null;
  davies_bouldin: number | null;
  calinski_harabasz: number | null;
  largest_cluster_fraction: number;
};
type Method = {
  params: Record<string, unknown>;
  supports_prediction_on_unseen: boolean;
  train: SplitMetrics;
  test: SplitMetrics | null;
  stability: { pairwise_ari_mean: number | null; pairwise_ari_min: number | null; n_clusters_per_run: number[]; note: string | null; seeds: number[]; subsample?: number };
  notes: string[];
  retrospective?: Record<string, { adjusted_rand_index: number; normalized_mutual_info: number } | null>;
};
type Clustering = Record<string, Method>;
type Profile = {
  cluster: string;
  n_patients: number;
  fraction: number;
  mean_of_window_means: Record<string, number | null>;
  overall_missing_fraction: number;
  distinguishing_features: { feature: string; standardised_difference: number }[];
};
type KSel = { curve: { k: number; inertia: number; silhouette: number; davies_bouldin: number }[]; elbow_k: number; silhouette_k: number; rule: string };
type Pca = {
  n_components: number;
  n_features: number;
  explained_variance_ratio: number[];
  cumulative_explained_variance: number[];
  top_contributions: Record<string, { feature: string; loading: number; share: number }[]>;
  scores?: { components: string[]; note?: string; patients: { patient_id: string; split: "train" | "test"; pc1: number; pc2: number; clusters: Record<string, number | null> }[] };
};
type Summary = {
  experiment?: { patient_data?: { window_hours?: number; aggregates?: string[] } };
  data?: { n_patients_train?: number; n_patients_test?: number; n_patient_features?: number; retrospective_event_rate_train?: number };
  limitations?: string[];
  warnings?: string[];
};

const ALGO_LABEL: Record<string, string> = { kmeans: "K-Means", agglomerative: "Agglomerative", dbscan: "DBSCAN", gmm: "Gaussian mixture" };
const ALGO_NOTE: Record<string, string> = {
  kmeans: "Partitions patients around K centroids; assigns a new patient to the nearest centroid.",
  agglomerative: "Merges patients bottom-up (Ward linkage); builds a hierarchy but has no rule for new patients.",
  dbscan: "Groups dense regions and labels isolated points as noise; has no rule for new patients.",
  gmm: "Fits a mixture of Gaussians (soft assignment); can assign a new patient to its most likely component.",
};
const algo = (k: string) => ALGO_LABEL[k] ?? humanize(k);
const clusterName = (k: string) => (k === "-1" || k === "noise" || k === "C-1" ? "Noise" : k.startsWith("C") ? k : `C${k}`);

function Guard<T>({ q, children, skeleton = "h-48" }: { q: ReturnType<typeof useUnsupervised<T>>; children: (d: T) => React.ReactNode; skeleton?: string }) {
  if (q.isPending) return <Skeleton className={skeleton} />;
  if (q.error) return <ErrorState error={q.error} compact onRetry={() => void q.refetch()} />;
  if (!q.data.available || q.data.data == null) return <Unavailable reason={q.data.reason} />;
  return <>{children(q.data.data)}</>;
}

const UNDEFINED_REASON = "undefined: fewer than two clusters, or no test assignment for this method";

/* ---------------- key finding ---------------- */

function Finding({ c }: { c: Clustering }) {
  const entries = Object.entries(c);
  const sils = entries.flatMap(([, m]) => [m.train.silhouette, m.test?.silhouette ?? null]).filter((v): v is number => v != null);
  const aris = entries.map(([, m]) => m.retrospective?.train_vs_outcome?.adjusted_rand_index).filter((v): v is number => v != null);
  if (!sils.length) return null;
  const best = Math.max(...sils);
  const maxAri = aris.length ? Math.max(...aris.map(Math.abs)) : null;
  return (
    <Notice tone="warn" icon={<TriangleAlert className="size-4 text-risk-moderate" />} title={best < 0.25 ? "Main finding: weak cluster structure" : "Cluster structure"}>
      <span data-testid="weak-separation">
        The best silhouette in this report is {num(best, 2)} (1 means well-separated groups, 0 means overlapping ones)
        {maxAri != null && <>, and agreement with the simulated outcome {maxAri < 0.1 ? "is close to chance" : "is"} (largest |ARI| {num(maxAri, 3)})</>}. {best < 0.25 ? "Below 0.25 means no substantial structure: the synthetic patients do not fall into distinct groups, and the clusters are a convenient split of a continuum. " : ""}Clusters are not clinical subtypes or phenotypes.
      </span>
    </Notice>
  );
}

/* ---------------- method detail ---------------- */

function MethodDetail({ k, m }: { k: string; m: Method }) {
  const sizes = Object.entries(m.train.cluster_sizes).map(([c, v]) => ({ key: c, label: c === "-1" ? "Noise" : `C${c}`, value: v }));
  // Noise is reported separately from cluster sizes; draw it as its own (grey) bar.
  if (m.train.noise_points > 0 && !("-1" in m.train.cluster_sizes)) sizes.push({ key: "-1", label: "Noise", value: m.train.noise_points });
  const retroTrain = m.retrospective?.train_vs_outcome;
  const retroTest = m.retrospective?.test_vs_outcome;
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
      <div className="space-y-3">
        <CategoryBars title={`Training patients per cluster (${algo(k)})`} valueLabel="Patients" data={sizes} colorFor={(c, i) => (c === "-1" ? "var(--viz-axis)" : SERIES[i % 8]!)} height={200} />
        {m.train.noise_points > 0 && (
          <p className="text-[12px] text-ink-3">
            Grey bar: noise points, which DBSCAN leaves unassigned ({int(m.train.noise_points)} patients, {pct(m.train.noise_fraction)}).
          </p>
        )}
      </div>
      <div className="space-y-3">
        <p className="text-[13px] text-ink-2">{ALGO_NOTE[k]}</p>
        <table className="w-full text-[12.5px]" data-testid="method-metrics">
          <caption className="sr-only">{algo(k)} internal metrics by split</caption>
          <thead className="text-left text-ink-3">
            <tr>
              <th scope="col" className="border-b border-line py-1 font-medium">Metric</th>
              <th scope="col" className="border-b border-line py-1 text-right font-medium">Training patients</th>
              <th scope="col" className="border-b border-line py-1 text-right font-medium">Held-out patients</th>
            </tr>
          </thead>
          <tbody>
            {(
              [
                ["Clusters found", m.train.n_clusters, m.test?.n_clusters ?? null, 0],
                ["Silhouette (higher is better)", m.train.silhouette, m.test?.silhouette ?? null, 3],
                ["Davies-Bouldin (lower is better)", m.train.davies_bouldin, m.test?.davies_bouldin ?? null, 2],
                ["Calinski-Harabasz (higher is better)", m.train.calinski_harabasz, m.test?.calinski_harabasz ?? null, 1],
              ] as const
            ).map(([l, a, b, d]) => (
              <tr key={l} className="border-b border-line last:border-0">
                <th scope="row" className="py-1 text-left font-normal text-ink-2">
                  {l}
                </th>
                <td className="py-1 text-right">
                  <MetricValue value={a} digits={d} reason={UNDEFINED_REASON} />
                </td>
                <td className="py-1 text-right">{m.test ? <MetricValue value={b} digits={d} reason={UNDEFINED_REASON} /> : <span className="text-ink-3">not assigned</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <KeyValues
          items={[
            ["Parameters", Object.entries(m.params).map(([p, v]) => `${p} = ${String(v)}`).join(", ")],
            [
              "Stability",
              m.stability.note ? (
                <span key="s" className="text-ink-2">
                  {humanize(m.stability.note)} (clusters per run: {m.stability.n_clusters_per_run.join(", ")})
                </span>
              ) : (
                `mean ARI ${num(m.stability.pairwise_ari_mean, 2)}, min ${num(m.stability.pairwise_ari_min, 2)}, across ${m.stability.seeds.length} refits on ${pct(m.stability.subsample ?? null, 0)} subsamples`
              ),
            ],
            [
              "Agreement with outcome (retrospective)",
              <span key="r">
                ARI {num(retroTrain?.adjusted_rand_index ?? null, 3)}, NMI {num(retroTrain?.normalized_mutual_info ?? null, 3)} on training
                {retroTest ? `; ARI ${num(retroTest.adjusted_rand_index, 3)} on held-out` : ""}
              </span>,
            ],
          ]}
        />
        {!m.supports_prediction_on_unseen && <Notice tone="neutral">{algo(k)} cannot assign new patients to clusters, so there are no held-out metrics and no assignment of unseen patients.</Notice>}
        {m.notes.map((n) => (
          <p key={n} className="text-[12px] text-ink-3">
            Report note: {n}
          </p>
        ))}
      </div>
    </div>
  );
}

/* ---------------- profiles ---------------- */

function ProfileTable({ list }: { list: Profile[] }) {
  const signals = SIGNALS.filter((s) => list.some((c) => c.mean_of_window_means[s.key] != null));
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[420px] text-[12.5px]" data-testid="profile-table">
        <caption className="sr-only">Mean of each patient's window means, by cluster</caption>
        <thead className="text-left text-ink-3">
          <tr>
            <th scope="col" className="border-b border-line py-1 font-medium">Signal (unit)</th>
            {list.map((c) => (
              <th key={c.cluster} scope="col" className="border-b border-line py-1 text-right font-medium">
                {clusterName(c.cluster)} <span className="font-normal">({c.n_patients})</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {signals.map((s) => (
            <tr key={s.key} className="border-b border-line last:border-0">
              <th scope="row" className="py-1 pr-3 text-left font-normal text-ink-2">
                {s.label} <span className="text-ink-3">({s.unit})</span>
              </th>
              {list.map((c) => (
                <td key={c.cluster} className="py-1 text-right tabular text-ink">
                  {num(c.mean_of_window_means[s.key] ?? null, s.step < 1 ? 2 : 1)}
                </td>
              ))}
            </tr>
          ))}
          <tr>
            <th scope="row" className="py-1 pr-3 text-left font-normal text-ink-2">
              Share of readings missing
            </th>
            {list.map((c) => (
              <td key={c.cluster} className="py-1 text-right tabular text-ink">
                {pct(c.overall_missing_fraction)}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

/* ---------------- metric guide ---------------- */

function MetricGuide() {
  const items: [string, string][] = [
    ["Silhouette", "For each patient, how much closer it is to its own cluster than to the next one, averaged; from −1 to 1. Below about 0.25 the groups overlap substantially."],
    ["Davies-Bouldin", "Average ratio of within-cluster spread to between-cluster distance. Lower is better; 0 is perfect separation."],
    ["Calinski-Harabasz", "Between-cluster to within-cluster variance ratio. Higher is better, but it grows with sample size, so compare only within one dataset."],
    ["Stability (ARI)", "Refit on random subsamples and compare the labelings with the adjusted Rand index: 1 = identical, 0 = chance. Undefined when a run finds fewer than two clusters."],
    ["ARI / NMI vs outcome", "Retrospective agreement between clusters and the simulated deterioration label. Labels are never used for fitting; values near 0 mean the clusters do not track outcome."],
    ["Noise", "DBSCAN only: patients in no dense region. They are not a cluster and are excluded from internal metrics."],
  ];
  return (
    <details className="group rounded-lg border border-line bg-surface px-4 py-3" data-testid="metric-guide">
      <summary className="cursor-pointer text-[13.5px] font-semibold text-ink">How to read the clustering metrics</summary>
      <dl className="mt-3 grid grid-cols-1 gap-x-6 gap-y-2.5 md:grid-cols-2">
        {items.map(([t, d]) => (
          <div key={t}>
            <dt className="text-[12.5px] font-medium text-ink">{t}</dt>
            <dd className="text-[12.5px] text-ink-2">{d}</dd>
          </div>
        ))}
      </dl>
    </details>
  );
}

/* ---------------- page ---------------- */

export default function Unsupervised() {
  const clustering = useUnsupervised<Clustering>("clustering");
  const profiles = useUnsupervised<Record<string, Profile[]>>("cluster_profiles");
  const ksel = useUnsupervised<KSel>("k_selection");
  const pca = useUnsupervised<Pca>("pca");
  const report = useReport("unsupervised");
  const summary = useReportSection<Summary>(report.id, "summary").data?.data;
  const [chosen, setMethod] = useState("kmeans");
  const [pc, setPc] = useState("PC1");
  const win = summary?.experiment?.patient_data?.window_hours;
  const methods = clustering.data?.data ? Object.keys(clustering.data.data) : Object.keys(ALGO_LABEL);
  // Fall back to the first method in the report when the preferred one is absent.
  const method = methods.includes(chosen) ? chosen : (methods[0] ?? chosen);

  return (
    <div className="space-y-5">
      <PageHeader
        title="Clustering & PCA"
        description={`Unsupervised structure in patient-level summaries of the first ${win ?? 12} hours. Fitted on training patients only; outcome labels are never used for fitting.`}
      />
      <PhysioNetResearch section="clusters" />
      <ResearchBrief
        report={report.info}
        limitations={[...(summary?.limitations ?? []), ...(summary?.warnings ?? [])]}
        brief={{
          technique: "K-Means, agglomerative (Ward), DBSCAN and Gaussian-mixture clustering in a PCA space, plus PCA explained variance and loadings.",
          data: summary?.data
            ? `${summary.data.n_patients_train} training and ${summary.data.n_patients_test} held-out synthetic patients, each summarised by ${summary.data.n_patient_features} standardised features (mean, min, max, SD, last value and missing share of 9 signals).`
            : "Patient-level summaries of the first hours of each synthetic stay.",
          use: "Choose an algorithm to see its clusters, metrics, stability and profiles. PCA and K selection are shown below. Use Table under any chart for exact values.",
          read: "Silhouette and Davies-Bouldin describe separation; stability shows whether refits agree. Outcome agreement is retrospective only.",
        }}
      />
      <Notice tone="info" icon={<Info className="size-4 text-info" />}>
        Clustering groups similar synthetic patients; it is not classification and does not predict deterioration. Agreement with outcomes is reported only retrospectively.
      </Notice>
      {clustering.data?.data && <Finding c={clustering.data.data} />}

      <Card title="Method comparison" description={<span className="flex flex-wrap items-center gap-1.5">Internal validity on training and held-out patients; select a row or use the algorithm menu <ScopeTag scope="train" /> <ScopeTag scope="test">Held-out patients</ScopeTag> <ScopeTag scope="retrospective">Outcome agreement: retrospective</ScopeTag></span>}>
        <Guard q={clustering}>
          {(c) => (
            <DataTable
              caption="Clustering methods"
              dense
              rows={Object.entries(c)}
              rowKey={([k]) => k}
              selectedKey={method}
              onRowClick={([k]) => setMethod(k)}
              rowLabel={([k]) => `Show ${algo(k)}`}
              columns={[
                { key: "m", header: "Method", cell: ([k]) => <span className="font-medium whitespace-nowrap">{algo(k)}</span> },
                { key: "k", header: "Clusters", align: "right", cell: ([, v]) => v.train.n_clusters },
                { key: "s", header: "Silhouette train", align: "right", headerTitle: "Higher is better, range −1 to 1", cell: ([, v]) => <MetricValue value={v.train.silhouette} reason={UNDEFINED_REASON} />, sort: ([, v]) => v.train.silhouette },
                { key: "st", header: "Silhouette held-out", align: "right", cell: ([, v]) => (v.test ? <MetricValue value={v.test.silhouette} reason={UNDEFINED_REASON} /> : <span className="text-ink-3">not assigned</span>), sort: ([, v]) => v.test?.silhouette ?? null },
                { key: "db", header: "Davies-Bouldin train", align: "right", headerTitle: "Lower is better", cell: ([, v]) => <MetricValue value={v.train.davies_bouldin} digits={2} reason={UNDEFINED_REASON} />, sort: ([, v]) => v.train.davies_bouldin },
                { key: "n", header: "Noise", align: "right", cell: ([, v]) => pct(v.train.noise_fraction, 1) },
                { key: "stab", header: "Stability (ARI)", align: "right", cell: ([, v]) => <MetricValue value={v.stability.pairwise_ari_mean} digits={2} reason={v.stability.note ?? undefined} />, sort: ([, v]) => v.stability.pairwise_ari_mean },
                { key: "p", header: "New patients", cell: ([, v]) => (v.supports_prediction_on_unseen ? <Badge tone="ok">can assign</Badge> : <Badge title="This method has no predict step; test metrics are not computed">cannot assign</Badge>) },
                { key: "o", header: "ARI vs outcome", headerTitle: "Retrospective, training patients", align: "right", cell: ([, v]) => num(v.retrospective?.train_vs_outcome?.adjusted_rand_index ?? null, 3) },
              ]}
            />
          )}
        </Guard>
      </Card>

      <MetricGuide />

      <Card
        title={`${algo(method)} · cluster sizes`}
        description={<span className="flex flex-wrap items-center gap-1.5">Training patients <ScopeTag scope="train" /></span>}
        actions={
          <Field label={<span className="sr-only">Clustering algorithm</span>}>
            {({ id }) => (
              <Select id={id} value={method} onChange={(e) => setMethod(e.target.value)} className="h-9 w-48" data-testid="cluster-method">
                {methods.map((k) => (
                  <option key={k} value={k}>
                    {algo(k)}
                  </option>
                ))}
              </Select>
            )}
          </Field>
        }
      >
        <Guard q={clustering}>{(c) => (c[method] ? <MethodDetail k={method} m={c[method]} /> : <Unavailable reason={`${algo(method)} is not in this report.`} />)}</Guard>
      </Card>

      <Card title={`${algo(method)} · cluster profiles`} description="What differs between clusters: standardised difference from the other clusters, and the average level of each signal">
        <Guard q={profiles}>
          {(p) => {
            const list = p[method];
            if (!list?.length) return <Unavailable reason={`No profiles for ${algo(method)}.`} />;
            return (
              <div className="space-y-4">
                <div className={cx("grid grid-cols-1 gap-4", list.length > 1 && "lg:grid-cols-2", list.length > 2 && "2xl:grid-cols-3")}>
                  {list.map((c) => (
                    <div key={c.cluster} className="rounded-md border border-line p-3">
                      <p className="mb-2 flex items-center justify-between text-[13px]">
                        <span className="font-semibold text-ink">{clusterName(c.cluster)}</span>
                        <span className="text-ink-3">
                          {c.n_patients} patients · {pct(c.fraction, 0)}
                        </span>
                      </p>
                      <SignedBars
                        title={`${clusterName(c.cluster)}: most distinguishing features`}
                        unit="standardised difference (SD units)"
                        posLabel="Higher than other clusters"
                        negLabel="Lower than other clusters"
                        data={c.distinguishing_features.slice(0, 6).map((f) => ({ name: featureShort(f.feature), value: f.standardised_difference, detail: featureLabel(f.feature) }))}
                      />
                    </div>
                  ))}
                </div>
                <ProfileTable list={list} />
                <p className="text-[12px] text-ink-3">
                  With two clusters the profiles mirror each other: one is higher where the other is lower. Differences of one or two SD in a few summaries describe where the algorithm drew its boundary, not a distinct patient type.
                </p>
              </div>
            );
          }}
        </Guard>
      </Card>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Choosing K (K-Means)" description={<span className="flex flex-wrap items-center gap-1.5">Training patients only <ScopeTag scope="train" /></span>}>
          <Guard q={ksel}>
            {(k) => (
              <>
                <XYLines
                  title="Silhouette by K (training patients)"
                  data={k.curve.map((r) => ({ k: r.k, silhouette: r.silhouette }))}
                  x="k"
                  xLabel="K"
                  yLabel="Silhouette"
                  series={[{ key: "silhouette", label: "Silhouette" }]}
                  markers={[{ x: k.silhouette_k, label: `best K=${k.silhouette_k}` }]}
                />
                <XYLines title="Inertia by K (elbow)" data={k.curve.map((r) => ({ k: r.k, inertia: r.inertia }))} x="k" xLabel="K" yLabel="Inertia" series={[{ key: "inertia", label: "Inertia" }]} markers={[{ x: k.elbow_k, label: `elbow K=${k.elbow_k}` }]} digits={0} />
                <p className="mt-1 text-[12px] text-ink-3">
                  {k.rule} Both y-axes are zoomed to the data range. Every silhouette value is below {num(Math.ceil(Math.max(...k.curve.map((r) => r.silhouette)) * 100) / 100, 2)}, so no K gives well-separated groups{k.elbow_k !== k.silhouette_k ? `, and the elbow (K=${k.elbow_k}) and silhouette (K=${k.silhouette_k}) disagree` : ""}.
                </p>
              </>
            )}
          </Guard>
        </Card>
        <div className="space-y-4">
          <Card title="Principal component analysis" description={<span className="flex flex-wrap items-center gap-1.5">Fitted on training patients <ScopeTag scope="train" /></span>}>
            <Guard q={pca}>
              {(d) => (
                <>
                  <VarianceChart ratios={d.explained_variance_ratio} cumulative={d.cumulative_explained_variance} />
                  <p className="mt-1 text-[12px] text-ink-3">
                    {d.n_components} components from {d.n_features} standardised patient-level features. The first two explain {pct(d.cumulative_explained_variance[1])} of the variance and all {d.n_components} explain {pct(d.cumulative_explained_variance.at(-1))}, so a 2-D projection hides most of the structure.
                  </p>
                </>
              )}
            </Guard>
          </Card>
          <Card
            title="Component loadings"
            actions={
              pca.data?.data ? (
                <Field label={<span className="sr-only">Component</span>}>
                  {({ id }) => (
                    <Select id={id} value={pc} onChange={(e) => setPc(e.target.value)} className="h-9 w-28" data-testid="pca-component">
                      {Object.keys(pca.data.data!.top_contributions).map((k) => (
                        <option key={k} value={k}>
                          {k}
                        </option>
                      ))}
                    </Select>
                  )}
                </Field>
              ) : null
            }
          >
            <Guard q={pca}>{(d) => <RankedBars title={`Top contributions to ${pc}`} unit="share of squared loading" data={(d.top_contributions[pc] ?? []).map((f) => ({ name: featureShort(f.feature), value: f.share, note: `${featureLabel(f.feature)}; loading ${num(f.loading, 3)}` }))} />}</Guard>
          </Card>
        </div>
      </div>
      <Card
        title="PCA scatter"
        description={
          <span className="flex flex-wrap items-center gap-1.5">
            Stored coordinates of every patient on the first two components, coloured by the {algo(method)} clusters chosen above <ScopeTag scope="train">Training: fitted</ScopeTag> <ScopeTag scope="test">Held-out: projected</ScopeTag>
          </span>
        }
      >
        <Guard q={pca}>
          {(d) =>
            d.scores?.patients?.length ? (
              <div className="space-y-2" data-testid="pca-scatter">
                <PcaScatter
                  title={`PC1 against PC2 · ${algo(method)} clusters`}
                  evr={[d.explained_variance_ratio[0] ?? 0, d.explained_variance_ratio[1] ?? 0]}
                  points={d.scores.patients.map((p) => ({ patient_id: p.patient_id, split: p.split, pc1: p.pc1, pc2: p.pc2, cluster: p.clusters[method] ?? null }))}
                />
                <p className="text-[12px] text-ink-3">
                  {d.scores.note} The first two components hold {pct((d.explained_variance_ratio[0] ?? 0) + (d.explained_variance_ratio[1] ?? 0))} of the training variance; clusters were found in {d.n_components} components, so groups that overlap here may separate slightly in the others. Overlapping colours are another view of the weak structure above.
                </p>
              </div>
            ) : (
              <Unavailable title="Not available" reason="The unsupervised report stores explained variance and loadings, but not per-patient component scores, so a PCA scatter cannot be drawn without fabricating points." />
            )
          }
        </Guard>
      </Card>
    </div>
  );
}
