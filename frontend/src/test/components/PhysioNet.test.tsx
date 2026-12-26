import { fireEvent, screen } from "@testing-library/react";
import { expect, it } from "vitest";

import { PhysioNetResearch } from "../../components/research/PhysioNet";
import { mockApi, renderWithApp } from "../utils";

it("loads aggregate validation data only when the PhysioNet panel opens", async () => {
  const { calls } = mockApi({
    "GET /research/physionet": {
      body: {
        validation: [
          { model: "Random Forest", status: "evaluated", auprc: 0.11, auroc: 0.73, f1: 0.15 },
          { model: "XGBoost", status: "blocked", auprc: null, auroc: null, f1: null },
        ],
        clusters: [],
        anomalies: [],
        pca_explained_variance_ratio: [],
        explanation_model: null,
        importance: [],
      },
    },
  });
  renderWithApp(<PhysioNetResearch section="validation" />);
  expect(calls.some((call) => call.path.includes("physionet"))).toBe(false);

  const details = screen.getByText(/PhysioNet research/).closest("details")!;
  details.open = true;
  fireEvent(details, new Event("toggle"));

  expect(await screen.findByRole("rowheader", { name: "Random Forest" })).toBeInTheDocument();
  expect(screen.getByText("0.110")).toBeInTheDocument();
  expect(screen.getByText("Dependency unavailable")).toBeInTheDocument();
});
