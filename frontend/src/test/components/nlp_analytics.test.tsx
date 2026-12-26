import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import Models from "../../pages/Models";
import Nlp from "../../pages/Nlp";
import Unsupervised from "../../pages/Unsupervised";
import comparison from "../fixtures/comparison.json";
import nlpClassify from "../fixtures/nlp_classify.json";
import nlpConcepts from "../fixtures/nlp_concepts.json";
import nlpExplain from "../fixtures/nlp_explain.json";
import nlpModels from "../fixtures/nlp_models.json";
import rocUnavailable from "../fixtures/roc_unavailable.json";
import { mockApi, renderWithApp, type Call } from "../utils";

describe("NLP", () => {
  it("classifies a note, labels decision scores as non-probabilities and highlights concepts as text", async () => {
    const posts: Call[] = [];
    const rec = (body: unknown) => (c: Call) => {
      posts.push(c);
      return { body };
    };
    mockApi({ "GET /nlp/models": { body: nlpModels }, "POST /nlp/classify": rec(nlpClassify), "POST /nlp/concepts": rec(nlpConcepts), "POST /nlp/explain": rec(nlpExplain) });
    renderWithApp(<Nlp />, { path: "/app/nlp", route: "/app/nlp" });
    const box = await screen.findByTestId("nlp-text");
    await userEvent.clear(box);
    await userEvent.type(box, "No fever. <b>chest pain</b>");
    await waitFor(() => expect(screen.getByTestId("nlp-run")).toBeEnabled());
    await userEvent.click(screen.getByTestId("nlp-run"));
    expect(await screen.findByTestId("nlp-result")).toHaveTextContent(/not probabilities/i);
    expect(posts.map((p) => p.path).sort()).toEqual(["/nlp/classify", "/nlp/concepts", "/nlp/explain"]);
    expect((posts[0]!.body as { model_id: string }).model_id).toBe("nlp-demo");
    expect(document.querySelector("b")).toBeNull(); // user text is never parsed as HTML
    expect(screen.getByText(/template corpus limitation/i)).toBeInTheDocument();
  });

  it("enforces the text length limit", async () => {
    mockApi({ "GET /nlp/models": { body: nlpModels } });
    renderWithApp(<Nlp />, { path: "/app/nlp", route: "/app/nlp" });
    const box = await screen.findByTestId("nlp-text");
    await userEvent.clear(box);
    await userEvent.click(box);
    await userEvent.paste("x".repeat(2001));
    expect(await screen.findByText("At most 2000 characters")).toBeInTheDocument();
    expect(screen.getByTestId("nlp-run")).toBeDisabled();
  });
});

describe("Analytics", () => {
  it("shows the backend's reason when a report section is unavailable", async () => {
    mockApi({
      "GET /analytics/reports/:id/comparison": { body: comparison },
      "GET /analytics/reports/:id/roc_curve": { body: rocUnavailable },
      "GET /analytics/reports/:id/:s": { body: { section: "x", available: false, reason: "not stored in this report", data: null, notes: [] } },
    });
    renderWithApp(<Models />, { path: "/app/models", route: "/app/models" });
    expect(await screen.findByText("All algorithms")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Selected model on test" }));
    expect(await screen.findByText(/curves for registry models with verified provenance/i)).toBeInTheDocument();
  });

  it("refuses to draw a PCA scatter without per-patient scores", async () => {
    const section = (data: unknown) => ({ body: { section: "s", available: true, reason: null, data, notes: [] } });
    mockApi({
      "GET /unsupervised/clustering": section({}),
      "GET /unsupervised/cluster_profiles": section({}),
      "GET /unsupervised/k_selection": { body: { section: "k", available: false, reason: "k selection not run", data: null, notes: [] } },
      "GET /unsupervised/pca": section({ n_components: 2, n_features: 4, explained_variance_ratio: [0.4, 0.2], cumulative_explained_variance: [0.4, 0.6], top_contributions: { PC1: [] } }),
    });
    renderWithApp(<Unsupervised />, { path: "/app/unsupervised", route: "/app/unsupervised" });
    expect(await screen.findByText(/cannot be drawn without fabricating points/i)).toBeInTheDocument();
    expect(screen.getByText("k selection not run")).toBeInTheDocument();
    expect(screen.getAllByText(/not classification/i).length).toBeGreaterThan(0);
  });
});
