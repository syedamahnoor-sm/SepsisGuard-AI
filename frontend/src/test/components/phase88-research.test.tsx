/**
 * Phase 8.8 research evidence: PCA scatter from stored per-patient coordinates, stored
 * anomaly score histograms, recorded tuning, and stored seed/signal studies. Each view
 * shows only what the report holds and falls back to an explicit "not available" state.
 */
import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import Anomalies from "../../pages/Anomalies";
import Models from "../../pages/Models";
import Unsupervised from "../../pages/Unsupervised";
import comparison from "../fixtures/comparison.json";
import reports from "../fixtures/reports.json";
import { mockApi, renderWithApp } from "../utils";

const section = (data: unknown, name = "s") => ({ body: { section: name, available: true, reason: null, data, notes: [] } });
const unavailable = (reason: string) => ({ body: { section: "x", available: false, reason, data: null, notes: [] } });
const metrics = (sil: number) => ({ n_clusters: 2, cluster_sizes: { "0": 3, "1": 2 }, silhouette: sil, davies_bouldin: 2.1, calinski_harabasz: 10, noise_points: 0, noise_fraction: 0 });
const kmeans = { params: {}, supports_prediction_on_unseen: true, train: metrics(0.1), test: metrics(0.12), stability: { pairwise_ari_mean: 0.5, pairwise_ari_min: 0.3, n_clusters_per_run: [2], note: null, seeds: [1] }, notes: [], retrospective: { train_vs_outcome: { adjusted_rand_index: 0, normalized_mutual_info: 0 } } };
const pca = (scores: unknown) => ({
  n_components: 3,
  explained_variance_ratio: [0.2, 0.1, 0.05],
  n_features: 54,
  cumulative_explained_variance: [0.2, 0.3, 0.35],
  top_contributions: { PC1: [{ feature: "heart_rate__mean", loading: 0.4, share: 0.2 }] },
  scores,
});

describe("PCA scatter", () => {
  it("plots stored per-patient coordinates coloured by the selected method, with train and held-out marked", async () => {
    const patients = [
      { patient_id: "SYN-1", split: "train", pc1: -1.5, pc2: 0.2, clusters: { kmeans: 0 } },
      { patient_id: "SYN-2", split: "train", pc1: 1.2, pc2: -0.4, clusters: { kmeans: 1 } },
      { patient_id: "SYN-3", split: "test", pc1: 0.7, pc2: 1.1, clusters: { kmeans: 1 } },
    ];
    mockApi({
      "GET /unsupervised/clustering": section({ kmeans }),
      "GET /unsupervised/pca": section(pca({ components: ["PC1", "PC2"], note: "PCA fitted on training patients only.", patients })),
      "GET /unsupervised/:s": unavailable("not run"),
    });
    renderWithApp(<Unsupervised />, { path: "/app/unsupervised", route: "/app/unsupervised" });
    const card = await screen.findByTestId("pca-scatter");
    const summary = within(card).getByText(/3 patients on the first two principal components/);
    expect(summary).toHaveTextContent("20.0% and 10.0%");
    expect(summary).toHaveTextContent(/C0 · training 1, C1 · training 1, C1 · held-out 1/);
    expect(within(card).getByText(/fitted on training patients only/i)).toBeInTheDocument();
    expect(screen.queryByText(/without fabricating points/)).toBeNull();
  });

  it("keeps the explicit not-available state when a report has no stored scores", async () => {
    mockApi({ "GET /unsupervised/clustering": section({ kmeans }), "GET /unsupervised/pca": section(pca(undefined)), "GET /unsupervised/:s": unavailable("not run") });
    renderWithApp(<Unsupervised />, { path: "/app/unsupervised", route: "/app/unsupervised" });
    expect(await screen.findByText(/without fabricating points/)).toBeInTheDocument();
    expect(screen.queryByTestId("pca-scatter")).toBeNull();
  });
});

const anomalyMethod = (dist: unknown) => ({
  threshold: 3,
  threshold_rule: "score > 3",
  train_flagged_fraction: 0.04,
  test: {
    n_rows: 20,
    n_flagged: 2,
    flagged_fraction: 0.1,
    n_patients_with_flag: 2,
    vs_artifacts: { n_artifact_rows: 3, precision: 0.5, recall: 0.33, f1: 0.4, auroc: 0.9, auprc: 0.4, artifact_prevalence: 0.15 },
    vs_sepsis_label: { flag_rate_label_1: 0.2, flag_rate_label_0: 0.05, note: "" },
  },
  score_distribution: dist,
});

describe("Anomaly score distribution", () => {
  it("draws the stored histogram stacked by artifact truth, with the threshold and overflow counts", async () => {
    const dist = {
      available: true,
      split: "test",
      bin_edges: [0, 2, 4, 6],
      threshold: 3,
      n_non_finite: 0,
      groups: { injected_artifact: { counts: [0, 1, 1], overflow: 1, n: 3 }, other_rows: { counts: [12, 3, 1], overflow: 1, n: 17 } },
    };
    mockApi({ "GET /unsupervised/anomaly": section({ iqr: anomalyMethod(dist) }), "GET /unsupervised/:s": unavailable("not run") });
    renderWithApp(<Anomalies />, { path: "/app/anomalies", route: "/app/anomalies" });
    const card = await screen.findByTestId("anomaly-score-distribution");
    expect(within(card).getByText(/Other rows \(incl. unusual but valid\) 17 rows; Injected artifact \(ground truth\) 3 rows/)).toHaveTextContent("Flag threshold 3.00 IQR units");
    expect(within(card).getByText(/beyond the last bin: artifacts 1, other rows 1/)).toBeInTheDocument();
  });

  it("says a report without stored scores cannot show histograms", async () => {
    mockApi({ "GET /unsupervised/anomaly": section({ iqr: anomalyMethod(undefined) }), "GET /unsupervised/:s": unavailable("not run") });
    renderWithApp(<Anomalies />, { path: "/app/anomalies", route: "/app/anomalies" });
    expect(await screen.findByText(/predates Phase 8.8/)).toBeInTheDocument();
    expect(screen.queryByTestId("anomaly-score-distribution")).toBeNull();
  });
});

describe("Model evaluation: tuning and robustness studies", () => {
  const withStudies = {
    ...reports,
    items: [
      ...reports.items,
      { report_id: "seed-x", report_type: "sepsis_synth_seed_study", schema_version: "3.0", kind: "seed_study", created_at: "2026-12-25T00:00:00+00:00", sections: ["summary", "per_model", "selected_per_seed", "selected_model_test"] },
      { report_id: "signal-x", report_type: "sepsis_synth_signal_study", schema_version: "3.0", kind: "signal_study", created_at: "2026-12-25T00:00:00+00:00", sections: ["summary", "results"] },
    ],
  };
  const ms = (mean: number | null, sd: number | null, n = 3) => ({ mean, sd, n });
  const perModel = { xgboost: { validation_auprc: ms(0.86, 0.015), validation_auroc: ms(0.91, 0.02), times_selected: 2 }, random_forest: { validation_auprc: ms(0.85, 0.02), validation_auroc: ms(0.9, 0.02), times_selected: 1 }, decision_tree: { validation_auprc: ms(0.73, 0.02), validation_auroc: ms(0.84, 0.03), times_selected: 0 } };
  const test = { auprc: ms(0.81, 0.04), auroc: ms(0.9, 0.01), pre_onset_detection_rate: ms(0.54, 0.13), median_lead_time_hours: ms(null, null, 0) };
  const routes = {
    "GET /analytics/reports": { body: withStudies },
    "GET /analytics/reports/:id/comparison": { body: comparison },
    "GET /analytics/reports/:id/tuning": section({
      search: { budget: "quick", cv_folds: 3, scoring: "average_precision" },
      strategy: "GridSearchCV over small per-algorithm grids",
      protocol: "patient-grouped cross-validation on the training split only",
      per_model: { xgboost: { n_candidates: 4, n_fits: 12, best_params: { clf__max_depth: 5 }, best_cv_score: 0.744, cv_score_std: 0.041, search_seconds: 313.8 } },
    }),
    "GET /analytics/reports/seed-x/summary": section({ seeds: [42, 1, 2], provenance: { source: "weak arm of signal-x" } }),
    "GET /analytics/reports/seed-x/per_model": section(perModel),
    "GET /analytics/reports/seed-x/selected_per_seed": section({ "42": "random_forest", "1": "xgboost", "2": "xgboost" }),
    "GET /analytics/reports/seed-x/selected_model_test": section(test),
    "GET /analytics/reports/signal-x/results": section({
      strong: { pre_onset_signal: 0.4, per_model: perModel, selected_per_seed: {}, selected_model_test: { ...test, auprc: ms(0.95, 0.01) } },
      absent: { pre_onset_signal: 0, per_model: perModel, selected_per_seed: {}, selected_model_test: { ...test, auprc: ms(0.7, 0.06) } },
    }),
    "GET /analytics/reports/:id/:s": unavailable("not stored"),
  };

  it("shows recorded tuning and the stored seed study with means, SDs and selection counts", async () => {
    mockApi(routes);
    renderWithApp(<Models />, { path: "/app/models?view=protocol", route: "/app/models" });
    const tuning = await screen.findByTestId("tuning-table");
    expect(tuning).toHaveTextContent(/GridSearchCV over small per-algorithm grids · 3 folds/);
    expect(within(tuning).getByText("0.744 ± 0.041")).toBeInTheDocument();
    expect(within(tuning).getByText("max_depth=5")).toBeInTheDocument();
    const seed = await screen.findByTestId("seed-study");
    expect(within(seed).getByText("2 / 3")).toBeInTheDocument();
    expect(within(seed).getByText("0.810 ± 0.040")).toBeInTheDocument();
    // A lead time with no defined runs stays undefined, never 0.
    expect(within(seed).getAllByText("undefined").length).toBeGreaterThan(0);
    expect(within(seed).getByText(/42 → Random forest · 1 → XGBoost/)).toBeInTheDocument();
    expect(screen.queryByTestId("robustness-unavailable")).toBeNull();
    // The research track states that the selection depends on the seed.
    await waitFor(() => expect(screen.getByTestId("selection-seed-dependence")).toHaveTextContent("XGBoost 2×, Random forest 1×"));
  });

  it("shows on how many runs a partly undefined metric rests, and no SD from one run", async () => {
    mockApi({
      ...routes,
      "GET /analytics/reports/seed-x/selected_model_test": section({ ...test, median_lead_time_hours: ms(4.3, 0.5, 2), brier: ms(0.07, 0, 1) }),
    });
    renderWithApp(<Models />, { path: "/app/models?view=protocol", route: "/app/models" });
    const seed = await screen.findByTestId("seed-study");
    expect(await within(seed).findByText("4.300 ± 0.500 (n = 2 of 3)")).toBeInTheDocument();
    expect(within(seed).getByText("0.070 (one run; no SD) (n = 1 of 3)")).toBeInTheDocument();
  });

  it("orders the signal arms absent → strong and keeps the simulator caveat", async () => {
    mockApi(routes);
    renderWithApp(<Models />, { path: "/app/models?view=protocol", route: "/app/models" });
    const sig = await screen.findByTestId("signal-study");
    const rows = within(sig).getAllByRole("row").slice(1).map((r) => r.textContent ?? "");
    expect(rows[0]).toMatch(/^Absent \(0\)0\.700 ± 0\.060/);
    expect(rows[1]).toMatch(/^Strong \(0\.4\)0\.950 ± 0\.010/);
    expect(sig).toHaveTextContent(/not evidence about how early real deterioration can be detected/);
  });

  it("shows no study views or seed claims when no study reports exist", async () => {
    mockApi({ ...routes, "GET /analytics/reports": { body: reports } });
    renderWithApp(<Models />, { path: "/app/models?view=protocol", route: "/app/models" });
    await screen.findByTestId("tuning-table");
    expect(screen.queryByTestId("seed-study")).toBeNull();
    expect(screen.queryByTestId("signal-study")).toBeNull();
    expect(screen.queryByTestId("selection-seed-dependence")).toBeNull();
  });
});
