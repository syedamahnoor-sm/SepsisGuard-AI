import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import Explain from "../../pages/Explain";
import Predict from "../../pages/Predict";
import comparison from "../fixtures/comparison.json";
import explanation from "../fixtures/explanation.json";
import models from "../fixtures/models.json";
import predict from "../fixtures/predict.json";
import simObs from "../fixtures/sim_obs.json";
import simulation from "../fixtures/simulation.json";
import { mockApi, renderWithApp, type Routes } from "../utils";

const COHORT = "coh-00b6ca7296c6";
const hourly = (n: number) =>
  Array.from({ length: n }, (_, i) => ({ ...simObs.items[0]!, patient_id: "SYN-00001", timestamp: `2025-01-01T${String(i).padStart(2, "0")}:00:00`, heart_rate: 80 + i }));
const patientRoutes: Routes = {
  "GET /patients": { body: { total: 2, limit: 200, offset: 0, cohort_id: COHORT, items: [{ patient_id: "SYN-00001", age: 71, n_observations: 12, first_timestamp: "2025-01-01T00:00:00", last_timestamp: "2025-01-01T11:00:00" }, { patient_id: "SYN-00002", age: 50, n_observations: 12, first_timestamp: "2025-01-01T00:00:00", last_timestamp: "2025-01-01T11:00:00" }] } },
  "GET /patients/:pid/observations": { body: { total: 12, limit: 200, offset: 0, cohort_id: COHORT, patient_id: "SYN-00001", items: hourly(12) } },
};
/** A history response whose last point is high risk (31.98 %, above the xgb threshold). */
const historyResponse = (n = 6) => ({
  ...predict,
  result: {
    ...predict.result,
    patient_id: "SYN-00001",
    history: { type: "history", n_observations: n, span_hours: n - 1 },
    predictions: hourly(n).map((r, i) => ({ timestamp: r.timestamp, probability: i === n - 1 ? 0.3198 : 0.05, risk_category: i === n - 1 ? "high" : "low", above_threshold: i === n - 1 })),
  },
});

const toCustom = async () => {
  await userEvent.click(await screen.findByRole("radio", { name: "Custom observation" }));
  await screen.findByLabelText(/heart rate/i);
};
const ready = () => waitFor(() => expect(screen.getByTestId("predict-submit")).toBeEnabled());

describe("Prediction", () => {
  it("validates ranges and blocks submission", async () => {
    const { calls } = mockApi({ "POST /predict": { body: predict } });
    renderWithApp(<Predict />);
    await toCustom();
    const hr = await screen.findByLabelText(/heart rate/i);
    await userEvent.type(hr, "400");
    await userEvent.click(screen.getByTestId("predict-submit"));
    expect(await screen.findByText(/accepted range 20–250/i)).toBeInTheDocument();
    expect(calls.some((c) => c.path === "/predict")).toBe(false);
    // The summary names the field and focus moves to it.
    expect(screen.getByTestId("form-errors")).toHaveTextContent(/Heart rate/);
    await waitFor(() => expect(hr).toHaveFocus());
    expect(screen.getByTestId("state-invalid")).toBeInTheDocument();
  });

  it("sends blank fields as explicit nulls, labels limited context and explains", async () => {
    const { calls } = mockApi({ "POST /predict": { body: predict }, "POST /explain/prediction": { body: explanation } });
    renderWithApp(<Predict />);
    await toCustom();
    await ready();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "112");
    await userEvent.click(screen.getByTestId("predict-submit"));
    expect(await screen.findByTestId("prediction-result")).toBeInTheDocument();
    const req = calls.find((c) => c.path === "/predict")!.body as { model_id: string; observation: Record<string, unknown> };
    expect(req.model_id).toBe("xgb-demo");
    expect(req.observation.heart_rate).toBe(112);
    expect(req.observation.lactate).toBeNull(); // not silently filled
    expect(req.observation.wbc_count).toBeNull();
    expect(screen.getByText("Limited historical context")).toBeInTheDocument();
    expect(screen.getByTestId("prediction-warnings")).toHaveTextContent(/missing/i);
    await userEvent.click(screen.getByTestId("explain-prediction"));
    expect(await screen.findByTestId("explanation")).toBeInTheDocument();
    expect(screen.getAllByText(/log-odds/i).length).toBeGreaterThan(0);
  });

  it("uses the chosen model", async () => {
    const { calls } = mockApi({ "POST /predict": { body: predict } });
    renderWithApp(<Predict />);
    await toCustom();
    const lr = await screen.findByRole("radio", { name: /Logistic regression/ });
    await waitFor(() => expect(lr).toBeEnabled());
    await userEvent.click(lr);
    await userEvent.type(screen.getByLabelText(/heart rate/i), "90");
    await userEvent.click(screen.getByTestId("predict-submit"));
    await waitFor(() => expect(calls.some((c) => c.path === "/predict")).toBe(true));
    expect((calls.find((c) => c.path === "/predict")!.body as { model_id: string }).model_id).toBe("lr-demo");
  });

  it("shows 422 validation details from the backend", async () => {
    mockApi({ "POST /predict": { status: 422, body: { error: { code: "invalid_input", message: "request failed validation", details: [{ loc: ["body", "observation", "age"], msg: "too old" }] } } } });
    renderWithApp(<Predict />);
    await toCustom();
    await ready();
    await userEvent.click(screen.getByTestId("predict-submit"));
    expect(await screen.findByText("Invalid input")).toBeInTheDocument();
    expect(screen.getByText(/too old/)).toBeInTheDocument();
    expect(screen.getByTestId("state-invalid")).toHaveTextContent("The backend rejected the input");
  });
});

describe("Prediction workspace: sources and models", () => {
  it("defaults to a stored patient, sends nothing until Predict, then sends only rows up to the chosen hour", async () => {
    const { calls } = mockApi({ ...patientRoutes, "POST /predict/history": { body: historyResponse(6) } });
    renderWithApp(<Predict />);
    expect(await screen.findByRole("radio", { name: "Synthetic patient" })).toBeChecked();
    await ready();
    expect(screen.getByTestId("state-ready")).toHaveTextContent("SYN-00001 · first 12 of 12 rows");
    await userEvent.type(screen.getByTestId("predict-hour"), "5");
    expect(await screen.findByText("SYN-00001 · first 6 of 12 rows")).toBeInTheDocument();
    expect(calls.some((c) => c.path.startsWith("/predict"))).toBe(false); // never automatic
    await userEvent.click(screen.getByTestId("predict-submit"));
    await screen.findByTestId("prediction-result");
    const body = calls.find((c) => c.path === "/predict/history")!.body as { patient_id: string; observations: { timestamp: string }[]; model_id: string };
    expect(body.patient_id).toBe("SYN-00001");
    expect(body.observations.map((o) => o.timestamp)).toEqual(hourly(6).map((r) => r.timestamp));
    expect(body.observations[0]).not.toHaveProperty("patient_id");
    expect(screen.getByRole("figure", { name: "Risk over the supplied history" })).toBeInTheDocument();
  });

  it("rejects an hour outside the record without sending anything", async () => {
    const { calls } = mockApi({ ...patientRoutes });
    renderWithApp(<Predict />);
    await ready();
    await userEvent.type(screen.getByTestId("predict-hour"), "40");
    // Rows are counted, not hours: stored records need not be hourly.
    expect(await screen.findByText("Row numbers 0–11")).toBeInTheDocument();
    expect(screen.getByTestId("predict-submit")).toBeDisabled();
    expect(screen.getByTestId("state-invalid")).toHaveTextContent("between 0 and 11");
    expect(calls.some((c) => c.path.startsWith("/predict"))).toBe(false);
  });

  it("from a monitoring session sends only observations revealed by its clock", async () => {
    const future = { ...simObs.items[0]!, timestamp: "2025-01-02T05:00:00", heart_rate: 199 };
    const { calls } = mockApi({
      "GET /simulations/:id": { body: simulation },
      "GET /simulations/:id/patients/:pid/observations": { body: { ...simObs, total: simObs.items.length + 1, items: [...simObs.items, future] } },
      "POST /predict/history": { body: { ...historyResponse(3), model: { ...predict.model, model_id: "lr-demo", algorithm: "logistic_regression", threshold: 0.163 } } },
    });
    renderWithApp(<Predict />, { path: "/app?source=session" });
    expect(await screen.findByTestId("predict-session-clock")).toHaveTextContent("simulated 2025-01-02 00:00");
    await ready();
    await userEvent.click(screen.getByTestId("predict-submit"));
    await screen.findByTestId("prediction-result");
    const body = calls.find((c) => c.path === "/predict/history")!.body as { observations: { timestamp: string; heart_rate: number }[] };
    expect(body.observations).toHaveLength(simObs.items.length);
    expect(body.observations.every((o) => o.timestamp <= "2025-01-02T00:00:00")).toBe(true);
    expect(screen.getByText(/at simulated 2025-01-02 00:00/)).toBeInTheDocument();
    // The session monitors with xgb-demo; this result came from another model and says so.
    expect(screen.getByTestId("session-difference")).toHaveTextContent("xgb-demo");
  });

  it("shows a missing-observations state for a session patient with nothing revealed", async () => {
    const notStarted = { ...simulation, current_time: null, patients: simulation.patients.map((p) => ({ ...p, n_revealed_observations: 0, status: "not_started", latest_observation: null, latest_prediction: null })) };
    mockApi({ "GET /simulations/:id": { body: notStarted } });
    renderWithApp(<Predict />, { path: "/app?source=session" });
    expect(await screen.findByTestId("state-missing")).toHaveTextContent(/No observations of SYN-00001 have been revealed/);
    expect(screen.getByTestId("predict-submit")).toBeDisabled();
  });

  it("flags a custom observation with no measurements before it is scored", async () => {
    mockApi({ "POST /predict": { body: predict } });
    renderWithApp(<Predict />);
    await toCustom();
    expect(await screen.findByTestId("state-missing")).toHaveTextContent("Ready, but nothing is measured");
    expect(screen.getByTestId("measured-count")).toHaveTextContent("0 of 9 measurements entered");
    await userEvent.type(screen.getByLabelText(/lactate/i), "2.1");
    expect(await screen.findByTestId("state-ready")).toHaveTextContent(/Not measured in the scored row:.*Heart rate/);
  });

  it("names models by algorithm, shows their own recorded metrics and keeps research algorithms separate", async () => {
    mockApi({
      "GET /models/:id": (c) => ({ body: { ...models.items.find((m) => c.path.endsWith(m.model_id)), evaluation_summary: { validation_metrics: { auroc: 0.8857, auprc: 0.8076 } } } }),
      "GET /analytics/reports/:id/comparison": { body: comparison },
    });
    renderWithApp(<Predict />);
    const xgb = await screen.findByTestId("model-option-xgb-demo");
    expect(within(xgb).getByText("XGBoost")).toBeInTheDocument();
    expect(within(xgb).getByRole("radio")).toBeChecked();
    expect(within(xgb).getByText("Default")).toBeInTheDocument();
    await waitFor(() => expect(within(xgb).getByTestId("model-metrics")).toHaveTextContent("Validation AUROC 0.886 · AUPRC 0.808"));
    const research = await screen.findByTestId("research-algorithms");
    expect(research).toHaveTextContent(/Evaluated during research: \d+ algorithms/);
    expect(research).toHaveTextContent("4 are served as trained artifacts");
  });

  it("disables an unavailable model and blocks prediction when it is the active one", async () => {
    const broken = { ...models, items: models.items.map((m) => (m.model_id === "xgb-demo" ? { ...m, status: "integrity_failed", status_reason: "sha256 mismatch" } : m)) };
    mockApi({ "GET /models": { body: broken }, ...patientRoutes });
    renderWithApp(<Predict />);
    const xgb = await screen.findByTestId("model-option-xgb-demo");
    expect(within(xgb).getByRole("radio")).toBeDisabled();
    expect(within(xgb).getByText("Integrity failed")).toBeInTheDocument();
    // The active model falls back to the server default (knn), never silently to the broken one.
    await waitFor(() => expect(within(screen.getByTestId("model-option-knn-demo")).getByRole("radio")).toBeChecked());
  });
});

describe("Prediction workspace: results", () => {
  it("places the probability and threshold markers from the backend values and keeps the category", async () => {
    const high = { ...predict, result: { ...predict.result, predictions: [{ ...predict.result.predictions[0]!, probability: 0.3198, risk_category: "high", above_threshold: true }] } };
    mockApi({ "POST /predict": { body: high } });
    renderWithApp(<Predict />);
    await toCustom();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "112");
    await userEvent.click(screen.getByTestId("predict-submit"));
    const result = await screen.findByTestId("prediction-result");
    expect(within(result).getByTestId("prediction-probability")).toHaveTextContent("32.0%");
    expect(within(result).getByText("High")).toBeInTheDocument();
    expect(within(result).getByText("At or above alert threshold")).toBeInTheDocument();
    expect(screen.getByTestId("risk-scale-marker")).toHaveAttribute("data-value", "0.3198");
    expect(screen.getByTestId("risk-scale-threshold")).toHaveAttribute("data-value", String(predict.model.threshold));
    expect(screen.getByRole("img", { name: /Probability 32\.0% .* Alert threshold 17\.7%/ })).toBeInTheDocument();
    expect(screen.getByTestId("result-facts")).toHaveTextContent(/XGBoost.*xgb-demo/);
    expect(screen.getByTestId("predict-announcer")).toHaveTextContent("Prediction complete: 32.0%, High model risk, at or above the 17.7% alert threshold.");
    await waitFor(() => expect(screen.getByRole("heading", { name: "Model-estimated risk" })).toHaveFocus());
  });

  it("marks the result out of date when inputs or the model change, and blocks explaining it", async () => {
    mockApi({ "POST /predict": { body: predict } });
    renderWithApp(<Predict />);
    await toCustom();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "112");
    await userEvent.click(screen.getByTestId("predict-submit"));
    const result = await screen.findByTestId("prediction-result");
    expect(result).toHaveAttribute("data-stale", "false");
    await userEvent.type(screen.getByLabelText(/heart rate/i), "0");
    expect(result).toHaveAttribute("data-stale", "true");
    expect(screen.getByTestId("result-stale")).toHaveTextContent("Out of date");
    expect(screen.getByTestId("explain-prediction")).toBeDisabled();
    // Back to the predicted inputs: current again. A different model makes it stale again.
    await userEvent.type(screen.getByLabelText(/heart rate/i), "{Backspace}");
    expect(result).toHaveAttribute("data-stale", "false");
    await userEvent.click(screen.getByRole("radio", { name: /Logistic regression/ }));
    expect(result).toHaveAttribute("data-stale", "true");
  });

  it("explains the rows that were predicted with the model that predicted them", async () => {
    const { calls, router } = (() => {
      const m = mockApi({ "POST /predict": { body: predict }, "POST /explain/prediction": { body: explanation } });
      return { ...m, router: renderWithApp(<Predict />).router };
    })();
    await toCustom();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "112");
    await userEvent.click(screen.getByTestId("predict-submit"));
    await screen.findByTestId("prediction-result");
    expect(screen.queryByTestId("explanation")).toBeNull(); // nothing until requested
    await userEvent.click(screen.getByTestId("explain-prediction"));
    const ex = await screen.findByTestId("explanation");
    const body = calls.find((c) => c.path === "/explain/prediction")!.body as { model_id: string; observations: { heart_rate: number }[] };
    expect(body.model_id).toBe("xgb-demo");
    expect(body.observations).toHaveLength(1);
    expect(body.observations[0]!.heart_rate).toBe(112);
    expect(within(ex).getByText(/Method: Tree interventional/i)).toBeInTheDocument();
    expect(within(ex).getByText("Scale: log-odds")).toBeInTheDocument();
    expect(within(ex).getAllByTestId("contribution-row").length).toBeGreaterThan(0);
    expect(within(ex).getByTestId("explain-scale")).toHaveTextContent("not percentage-point changes in probability");
    expect(ex).not.toHaveTextContent(/percentage points? (higher|lower|increase)/i);
    expect(within(ex).getByTestId("explain-missing")).toHaveTextContent(/Respiratory rate.*White cell count.*Lactate/);
    await userEvent.click(within(ex).getByTestId("open-explain-workspace"));
    await waitFor(() => expect(router.state.location.pathname).toBe("/app/explain"));
    expect((router.state.location.state as { fromPredict: { explanation: unknown } }).fromPredict.explanation).toEqual(explanation);
  });

  it("shows an unavailable explanation without hiding the prediction", async () => {
    mockApi({ "POST /predict": { body: predict }, "POST /explain/prediction": { status: 503, body: { error: { code: "explainer_unavailable", message: "SHAP is not available for this model" } } } });
    renderWithApp(<Predict />);
    await toCustom();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "90");
    await userEvent.click(screen.getByTestId("predict-submit"));
    await screen.findByTestId("prediction-result");
    await userEvent.click(screen.getByTestId("explain-prediction"));
    expect(await screen.findByTestId("explain-unavailable")).toHaveTextContent("SHAP is not available for this model");
    expect(screen.getByTestId("prediction-probability")).toBeInTheDocument();
  });

  it("sends one request however often Predict is pressed while it runs", async () => {
    let release: () => void = () => undefined;
    const { calls } = mockApi({
      "POST /predict": async () => {
        await new Promise<void>((r) => (release = r));
        return { body: predict };
      },
    });
    renderWithApp(<Predict />);
    await toCustom();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "90");
    const btn = screen.getByTestId("predict-submit");
    await userEvent.click(btn);
    expect(await screen.findByTestId("state-loading")).toHaveTextContent("Scoring Custom observation with XGBoost");
    expect(btn).toBeDisabled();
    await userEvent.click(btn);
    await act(async () => {
      screen.getByLabelText(/heart rate/i).closest("form")!.requestSubmit();
    });
    expect(calls.filter((c) => c.path === "/predict")).toHaveLength(1);
    release();
    expect(await screen.findByTestId("prediction-result")).toBeInTheDocument();
  });

  it("distinguishes an unreachable backend, an unavailable model and a failure, and recovers on retry", async () => {
    let mode: "down" | "model" | "error" | "ok" = "down";
    mockApi({
      "POST /predict": () => {
        if (mode === "down") throw new TypeError("Failed to fetch");
        if (mode === "model") return { status: 503, body: { error: { code: "model_unavailable", message: "model artifact failed its integrity check" } } };
        if (mode === "error") return { status: 500, body: { error: { code: "internal_error", message: "boom" } } };
        return { body: predict };
      },
    });
    renderWithApp(<Predict />);
    await toCustom();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "90");
    await userEvent.click(screen.getByTestId("predict-submit"));
    expect(await screen.findByTestId("state-unreachable")).toHaveTextContent("Backend unavailable");
    expect(screen.getByTestId("predict-announcer")).toHaveTextContent("Backend unavailable. Nothing was scored.");
    mode = "model";
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByTestId("state-model")).toHaveTextContent("integrity check");
    mode = "error";
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByTestId("state-failed")).toHaveTextContent("Prediction failed");
    mode = "ok";
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByTestId("prediction-result")).toBeInTheDocument();
  });

  it("shows the backend-unavailable state when models cannot be loaded", async () => {
    mockApi({
      "GET /models": () => {
        throw new TypeError("Failed to fetch");
      },
    });
    renderWithApp(<Predict />);
    expect(await screen.findByTestId("state-unreachable", {}, { timeout: 4000 })).toBeInTheDocument();
    expect(screen.getByTestId("predict-submit")).toBeDisabled();
  });

  it("Reset clears the result and the inputs of the current source", async () => {
    mockApi({ "POST /predict": { body: predict } });
    renderWithApp(<Predict />);
    await toCustom();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "90");
    await userEvent.click(screen.getByTestId("predict-submit"));
    await screen.findByTestId("prediction-result");
    await userEvent.click(screen.getByTestId("predict-reset"));
    expect(screen.queryByTestId("prediction-result")).toBeNull();
    expect(screen.getByLabelText(/heart rate/i)).toHaveValue("");
  });

  it("runs a batch and lists each patient's backend category", async () => {
    const batch = { model: predict.model, disclaimer: predict.disclaimer, results: [{ ...historyResponse(2).result, patient_id: "SYN-00001" }, { ...historyResponse(2).result, patient_id: "SYN-00002", predictions: [{ timestamp: "2025-01-01T01:00:00", probability: 0.12, risk_category: "moderate", above_threshold: false }] }] };
    const { calls } = mockApi({ ...patientRoutes, "POST /predict/batch": { body: batch } });
    renderWithApp(<Predict />, { path: "/app?source=batch" });
    await ready();
    await userEvent.click(screen.getByTestId("predict-submit"));
    const table = await screen.findByRole("table", { name: "Batch prediction results" });
    expect(within(table).getByText("Moderate")).toBeInTheDocument();
    // The model threshold is shown with the backend's above/below decision for each patient.
    expect(within(table).getByRole("columnheader", { name: /threshold/i })).toBeInTheDocument();
    expect(within(table).getAllByText("below").length).toBeGreaterThan(0);
    const body = calls.find((c) => c.path === "/predict/batch")!.body as { patients: { observations: unknown[] }[] };
    expect(body.patients[0]!.observations).toHaveLength(12); // first 24 h requested, 12 stored
  });
});

describe("Explainability workspace hand-off", () => {
  it("opens on the individual view with the explanation computed on the prediction page", async () => {
    mockApi({ "GET /explain/global/:id": { status: 503, body: { error: { code: "unavailable", message: "x" } } } });
    renderWithApp(<Explain />, { route: "/app/explain", path: "/app/explain", state: { fromPredict: { explanation, label: "Custom observation" } } });
    expect(await screen.findByTestId("explain-handoff")).toHaveTextContent("Custom observation");
    expect(screen.getByRole("tab", { name: "Individual prediction" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByTestId("explanation")).toBeInTheDocument();
  });
});

describe("Prediction workspace: review regressions", () => {
  it("does not read monitoring sessions unless the session source is chosen (reads advance a running replay)", async () => {
    const { calls } = mockApi({ ...patientRoutes, "GET /simulations/:id": { body: simulation } });
    renderWithApp(<Predict />);
    await ready();
    expect(calls.some((c) => c.path.startsWith("/simulations"))).toBe(false);
    await userEvent.click(screen.getByRole("radio", { name: "Monitoring session" }));
    await waitFor(() => expect(calls.some((c) => c.path === `/simulations/${simulation.session_id}`)).toBe(true));
  });

  it("marks a session result out of date once the replay reveals more observations", async () => {
    let clock = "2025-01-02T00:00:00";
    mockApi({
      "GET /simulations/:id": () => ({ body: { ...simulation, status: "running", current_time: clock } }),
      "POST /simulations/:id/sync": () => ({ body: { ...simulation, status: "running", current_time: clock } }),
      "GET /simulations/:id/patients/:pid/observations": { body: simObs },
      "POST /predict/history": { body: historyResponse(3) },
    });
    renderWithApp(<Predict />, { path: "/app?source=session" });
    await ready();
    await userEvent.click(screen.getByTestId("predict-submit"));
    const result = await screen.findByTestId("prediction-result");
    expect(result).toHaveAttribute("data-stale", "false");
    clock = "2025-01-02T03:00:00";
    await waitFor(() => expect(result).toHaveAttribute("data-stale", "true"), { timeout: 6000 });
    expect(screen.getByTestId("result-stale")).toHaveTextContent("revealed more observations");
  }, 10_000);

  it("keeps Reset disabled while a prediction runs and announces a successful retry", async () => {
    let release: () => void = () => undefined;
    let fail = true;
    mockApi({
      "POST /predict": async () => {
        if (fail) return { status: 500, body: { error: { code: "internal_error", message: "boom" } } };
        await new Promise<void>((r) => (release = r));
        return { body: predict };
      },
    });
    renderWithApp(<Predict />);
    await toCustom();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "90");
    await userEvent.click(screen.getByTestId("predict-submit"));
    await screen.findByTestId("state-failed");
    fail = false;
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByTestId("state-loading")).toBeInTheDocument();
    expect(screen.getByTestId("predict-reset")).toBeDisabled();
    release();
    await screen.findByTestId("prediction-result");
    expect(screen.getByTestId("predict-announcer")).toHaveTextContent(/^Prediction complete/);
  });

  it("labels engineered features as derived, says SHAP explains the pre-calibration score, and shows explainer warnings", async () => {
    const warned = { ...explanation, api: { ...explanation.api, warnings: ["Explained patient was in the training split (in-sample)."] } };
    mockApi({ "POST /predict": { body: predict }, "POST /explain/prediction": { body: warned } });
    renderWithApp(<Predict />);
    await toCustom();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "90");
    await userEvent.click(screen.getByTestId("predict-submit"));
    await screen.findByTestId("prediction-result");
    await userEvent.click(screen.getByTestId("explain-prediction"));
    const ex = await screen.findByTestId("explanation");
    expect(within(ex).getByText("Mean arterial pressure · number of measurements so far")).toBeInTheDocument();
    expect(within(ex).getByTestId("explain-scale")).toHaveTextContent(/before calibration.*maps that score to the \d+\.\d% shown above/);
    expect(within(ex).getByTestId("explain-warning")).toHaveTextContent("in-sample");
  });

  it("ignores the hour while the JSON editor decides the rows", async () => {
    mockApi({ ...patientRoutes });
    renderWithApp(<Predict />);
    await ready();
    await userEvent.click(screen.getByRole("checkbox", { name: /Edit the rows as JSON/ }));
    expect(screen.getByTestId("predict-hour")).toBeDisabled();
    expect(await screen.findByTestId("state-ready")).toHaveTextContent("12 edited rows");
  });

  it("rejects hexadecimal and exponent input that Number() would accept", async () => {
    const { calls } = mockApi({ "POST /predict": { body: predict } });
    renderWithApp(<Predict />);
    await toCustom();
    await userEvent.type(screen.getByLabelText(/heart rate/i), "0x50");
    await userEvent.type(screen.getByLabelText(/lactate/i), "1e1");
    await userEvent.click(screen.getByTestId("predict-submit"));
    expect(await screen.findAllByText("Must be a number")).toHaveLength(2);
    expect(calls.some((c) => c.path === "/predict")).toBe(false);
  });

  it("does not show the placeholder patient ID of a custom observation in the Explainability workspace", async () => {
    mockApi({ "GET /explain/global/:id": { status: 503, body: { error: { code: "unavailable", message: "x" } } } });
    renderWithApp(<Explain />, { route: "/app/explain", path: "/app/explain", state: { fromPredict: { explanation: { ...explanation, patient_id: "SYN-90000" }, label: "Custom observation", custom: true } } });
    const view = await screen.findByTestId("explanation");
    expect(view).not.toHaveTextContent("SYN-90000");
    expect(view).toHaveTextContent("Custom observation");
  });
});
