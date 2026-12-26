/**
 * Phase 8.7 research workspace: report-backed pages show stored values with their scope,
 * keep undefined metrics undefined, and never compute what the backend did not return.
 */
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { MetricValue } from "../../components/research/Research";
import { featureLabel, featureName, featureShort } from "../../lib/features";
import Anomalies from "../../pages/Anomalies";
import Explain from "../../pages/Explain";
import Methodology from "../../pages/Methodology";
import Models from "../../pages/Models";
import Nlp from "../../pages/Nlp";
import Unsupervised from "../../pages/Unsupervised";
import comparison from "../fixtures/comparison.json";
import explanation from "../fixtures/explanation.json";
import nlpClassify from "../fixtures/nlp_classify.json";
import nlpConcepts from "../fixtures/nlp_concepts.json";
import nlpExplain from "../fixtures/nlp_explain.json";
import nlpModels from "../fixtures/nlp_models.json";
import { mockApi, renderWithApp, type Call } from "../utils";

const section = (data: unknown, name = "s") => ({ body: { section: name, available: true, reason: null, data, notes: [] } });
const unavailable = (reason: string) => ({ body: { section: "x", available: false, reason, data: null, notes: [] } });

describe("feature naming", () => {
  it("names raw signals, engineered windows and patient-level aggregates without changing the id", () => {
    expect(featureName("heart_rate")).toMatchObject({ derived: false });
    expect(featureName("temperature_max_3h").derived).toBe(true);
    expect(featureShort("temperature_max_3h")).toBe("Temp · max 3 h");
    expect(featureLabel("lactate__missing_frac")).toMatch(/share of readings missing/i);
    // Window aggregates are not carried-forward values.
    expect(featureShort("lactate__last")).not.toMatch(/carried/i);
    expect(featureShort("lactate_last")).toMatch(/carried fwd/i);
  });
});

describe("MetricValue", () => {
  it("shows undefined values as undefined with a reason, never as zero", () => {
    render(
      <p>
        <MetricValue value={null} reason="fewer than two clusters" />
        <MetricValue value={0} />
      </p>,
    );
    expect(screen.getByText("undefined")).toBeInTheDocument();
    expect(screen.getByText(/fewer than two clusters/)).toHaveClass("sr-only");
    expect(screen.getByText("0.000")).toBeInTheDocument();
  });
});

describe("Model evaluation", () => {
  it("separates the research-selected algorithm from the served artifacts and explains the selection", async () => {
    const summary = {
      experiment: { name: "t", algorithms: ["random_forest"], seed: 42, split: [0.6, 0.2, 0.2], target_recall: 0.8, calibration_methods: ["sigmoid"], search: { n_iter: 2 }, generator: { pre_onset_signal: 0.15 } },
      dataset: { n_rows: 100, n_patients: 10 },
      features: { n_features: 164 },
      splits: { validation: { n_patients: 32, n_event_patients: 10, n_rows: 20, row_prevalence: 0.2 } },
      leakage_checks: { patient_overlap: 0 },
    };
    mockApi({ "GET /analytics/reports/:id/comparison": { body: comparison }, "GET /analytics/reports/:id/summary": section(summary), "GET /analytics/reports/:id/:s": unavailable("not stored") });
    renderWithApp(<Models />, { path: "/app/models", route: "/app/models" });
    await waitFor(() => expect(screen.getByTestId("research-selected")).toHaveTextContent(/random forest/i));
    expect(screen.getByTestId("served-roles")).toHaveTextContent("xgb-demo");
    expect(screen.getByTestId("served-roles")).toHaveTextContent("knn-demo");
    expect(screen.getByTestId("selection-ranking")).toBeInTheDocument();
    // The comparison is validation data, labelled as such.
    expect(document.querySelectorAll('[data-scope="validation"]').length).toBeGreaterThan(0);
    // Robustness studies are not stored: say so instead of plotting anything.
    await userEvent.click(screen.getByRole("tab", { name: "Protocol & robustness" }));
    const robust = await screen.findByTestId("robustness-unavailable");
    expect(robust).toHaveTextContent(/single run/i);
    expect(robust).toHaveTextContent(/10 validation event patients/);
    expect(robust).toHaveTextContent(/no stored results/i);
  });
});

describe("Explainability report examples", () => {
  it("shows a stored example as stored, with the retrospective label kept separate", async () => {
    mockApi({
      "GET /explain/global/:id": { status: 503, body: { error: { code: "unavailable", message: "x" } } },
      "GET /analytics/reports/:id/examples": section({ borderline: { ...explanation, retrospective_label: 1 } }, "examples"),
      "GET /analytics/reports/:id/:s": unavailable("not stored"),
    });
    renderWithApp(<Explain />, { path: "/app/explain?view=individual", route: "/app/explain" });
    await userEvent.click(await screen.findByTestId("explain-source-report"));
    expect(await screen.findByTestId("stored-example-note")).toHaveTextContent(/nothing is recomputed/i);
    expect(screen.getByText(/the model never sees it/i)).toBeInTheDocument();
    expect(screen.getByTestId("explanation")).toBeInTheDocument();
  });
});

const metrics = (sil: number | null, n = 2) => ({ n_rows: 10, n_clusters: n, cluster_sizes: { "0": 6, "1": 4 }, noise_points: 0, noise_fraction: 0, silhouette: sil, davies_bouldin: sil == null ? null : 1.8, calinski_harabasz: null, largest_cluster_fraction: 0.6 });
const method = (sil: number | null, extra: object = {}) => ({
  params: {},
  supports_prediction_on_unseen: true,
  train: metrics(sil),
  test: metrics(sil),
  stability: { pairwise_ari_mean: sil == null ? null : 0.4, pairwise_ari_min: null, n_clusters_per_run: [2, 2], note: sil == null ? "undefined: at least one run found fewer than 2 clusters" : null, seeds: [1, 2] },
  notes: [],
  retrospective: { train_vs_outcome: { adjusted_rand_index: 0.01, normalized_mutual_info: 0.02 } },
  ...extra,
});

describe("Review regressions", () => {
  it("labels a probability-type text model as probabilities, not decision scores", async () => {
    mockApi({
      "GET /nlp/models": { body: nlpModels },
      "POST /nlp/classify": { body: { ...nlpClassify, score_kind: "probability", scores: { routine: 0.2, infection_concern: 0.7, non_infectious_concern: 0.1 } } },
      "POST /nlp/concepts": { body: nlpConcepts },
      "POST /nlp/explain": { body: nlpExplain },
    });
    renderWithApp(<Nlp />, { path: "/app/nlp", route: "/app/nlp" });
    await waitFor(() => expect(screen.getByTestId("nlp-run")).toBeEnabled());
    await userEvent.click(screen.getByTestId("nlp-run"));
    const result = await screen.findByTestId("nlp-result");
    expect(result).toHaveTextContent(/class probabilities/i);
    expect(result).not.toHaveTextContent(/decision score by category/i);
  });

  it("draws DBSCAN noise as its own bar when it is reported separately from cluster sizes", async () => {
    const db = method(null, { supports_prediction_on_unseen: false, test: null });
    db.train = { ...db.train, cluster_sizes: { "0": 9 } as never, noise_points: 3, noise_fraction: 0.25, n_clusters: 1 };
    mockApi({ "GET /unsupervised/clustering": section({ dbscan: db }), "GET /unsupervised/:s": unavailable("not run") });
    renderWithApp(<Unsupervised />, { path: "/app/unsupervised", route: "/app/unsupervised" });
    expect(await screen.findByText(/Grey bar: noise points/)).toBeInTheDocument();
    expect(screen.getAllByText("Noise").length).toBeGreaterThan(0);
  });
});

describe("Clustering", () => {
  it("states the weak separation from the data and keeps DBSCAN's metrics undefined", async () => {
    mockApi({
      "GET /unsupervised/clustering": section({ kmeans: method(0.12), dbscan: method(null, { supports_prediction_on_unseen: false, test: null }) }),
      "GET /unsupervised/:s": unavailable("not run"),
    });
    renderWithApp(<Unsupervised />, { path: "/app/unsupervised", route: "/app/unsupervised" });
    const finding = await screen.findByTestId("weak-separation");
    expect(finding).toHaveTextContent("0.12");
    expect(finding).toHaveTextContent(/not clinical subtypes/i);
    expect(screen.getAllByText("undefined").length).toBeGreaterThan(0);
    expect(screen.queryByText("NaN")).toBeNull();
  });
});

describe("Anomaly detection: single observation", () => {
  it("sends one synthetic observation and marks an invalid reading as invalid, not as an anomaly score", async () => {
    const posts: Call[] = [];
    mockApi({
      "GET /anomaly/detector": { body: { available: true, method: "iqr", iqr_k: 3, note: "IQR fences" } },
      "GET /unsupervised/:s": unavailable("not run"),
      "POST /anomaly/score": (c: Call) => {
        posts.push(c);
        return {
          body: {
            patient_id: "SYN-90000",
            method: { name: "iqr", k: 3, score: "max IQR distance", fit_on: {} },
            counts: { invalid_observation: 1 },
            rows: [{ timestamp: "2025-01-01T00:00:00", status: "invalid_observation", score: null, invalid_signals: ["temperature"], flagged_signals: [] }],
            note: "Statistical screening only.",
          },
        };
      },
    });
    renderWithApp(<Anomalies />, { path: "/app/anomalies?view=observation", route: "/app/anomalies" });
    expect(screen.getByTestId("anomaly-concepts")).toBeInTheDocument();
    await userEvent.click(await screen.findByTestId("anomaly-preset-invalid"));
    await userEvent.click(screen.getByTestId("anomaly-observation-run"));
    const result = await screen.findByTestId("anomaly-observation-result");
    expect(result).toHaveTextContent(/not scored/i);
    expect(within(screen.getByTestId("anomaly-signal-list")).getByText("invalid")).toBeInTheDocument();
    const body = posts[0]!.body as { patient_id: string; observations: { temperature: number }[] };
    expect(body.patient_id).toBe("SYN-90000");
    expect(body.observations).toHaveLength(1);
    expect(body.observations[0]!.temperature).toBe(46.5);
  });
});

describe("Clinical NLP report views", () => {
  const nlpRoutes = {
    "GET /analytics/reports/:id/preprocessing_examples": section([{ raw: "Pt denies fever.", normalized: "pt denies fever.", tokens: ["pt", "denies", "fever", "."], expanded: ["patient", "denies", "fever", "."], final: ["patient", "denies", "fever"], unigrams: ["patient", "denies", "fever"], bigrams: ["patient denies", "denies fever"] }]),
    "GET /analytics/reports/:id/comparison": section({
      table: { rows: [{ configuration: "linear_svm|tfidf_unigram", algorithm: "linear_svm", representation: "tfidf_unigram", cv_family_grouped_macro_f1: 0.67, cv_random_macro_f1: 0.93, template_gap: 0.26, validation_macro_f1: 0.96 }] },
      selection: { rule: "Highest validation macro-F1.", selected: "linear_svm|tfidf_unigram", ranking: [] },
    }),
    "GET /analytics/reports/:id/:s": unavailable("not stored in this report"),
  };

  it("walks through stored preprocessing examples and keeps negation words", async () => {
    mockApi(nlpRoutes);
    renderWithApp(<Nlp />, { path: "/app/nlp?view=pipeline", route: "/app/nlp" });
    expect(await screen.findByText("Pt denies fever.")).toBeInTheDocument();
    expect(screen.getAllByText("denies").length).toBeGreaterThan(0);
    expect(screen.getAllByText("not stored in this report").length).toBeGreaterThan(0);
  });

  it("names configurations readably and says seed-robustness runs are not stored", async () => {
    mockApi(nlpRoutes);
    renderWithApp(<Nlp />, { path: "/app/nlp?view=comparison", route: "/app/nlp" });
    expect((await screen.findAllByText(/Linear SVM · TF-IDF · unigrams/)).length).toBeGreaterThan(0);
    expect(screen.getByText(/results are not stored here/i)).toBeInTheDocument();
  });
});

describe("Methodology", () => {
  it("shows a 17-step pipeline with selectable detail and separates planned real-data work", async () => {
    mockApi({ "GET /analytics/reports/:id/:s": unavailable("not stored") });
    renderWithApp(<Methodology />, { path: "/app/methodology", route: "/app/methodology" });
    const diagram = await screen.findByTestId("pipeline-diagram");
    expect(within(diagram).getAllByRole("button")).toHaveLength(17);
    await userEvent.click(screen.getByTestId("pipeline-step-7"));
    await waitFor(() => expect(screen.getByTestId("pipeline-detail")).toHaveTextContent(/Patient-level split/));
    expect(screen.getByTestId("pipeline-step-7")).toHaveAttribute("aria-pressed", "true");
    const plan = screen.getByTestId("completed-planned");
    expect(plan).toHaveTextContent(/not integrated, downloaded or evaluated/i);
    expect(plan).toHaveTextContent(/no clinical validation/i);
    expect(screen.queryByText(/Linear SVM/)).toBeNull();
  });
});
