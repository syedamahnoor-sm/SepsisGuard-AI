import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ExplanationView } from "../../components/domain/Explanation";
import { JobPanel } from "../../components/domain/JobPanel";
import type { PredictionExplanation } from "../../api/types";
import { Providers } from "../../App";
import explanation from "../fixtures/explanation.json";
import { mockApi, testClient } from "../utils";

const wrap = (ui: React.ReactElement) => render(<Providers client={testClient()}>{ui}</Providers>);

describe("Explanation rendering", () => {
  it("shows probability, base value, method, output space and provenance without causal language", () => {
    mockApi();
    wrap(<ExplanationView e={explanation as unknown as PredictionExplanation} />);
    const root = screen.getByTestId("explanation");
    expect(root).toHaveTextContent("Base value");
    expect(root).toHaveTextContent(/tree interventional/i);
    expect(root).toHaveTextContent(/log-odds/i);
    expect(root).toHaveTextContent(/not percentage-point changes/i);
    expect(root).toHaveTextContent(/do not show medical causes/i);
    expect(root).not.toHaveTextContent(/\bcaused by\b|\bbecause of\b/i);
  });
});

describe("Job polling", () => {
  it("polls until completion, then hands over the result", async () => {
    let n = 0;
    mockApi({
      "GET /jobs/:id": () => {
        n += 1;
        const status = n < 2 ? "running" : "completed";
        return { body: { job_id: "j1", kind: "explain_global", status, progress: null, created_at: "2026-12-22T19:00:00+00:00", started_at: "2026-12-22T19:00:01+00:00", finished_at: null, expires_at: null, error: null, result: status === "completed" ? { ok: 1 } : null, still_executing: false } };
      },
    });
    const onResult = vi.fn();
    wrap(<JobPanel jobId="j1" onResult={onResult} />);
    expect(await screen.findByText("Running on the server")).toBeInTheDocument();
    await waitFor(() => expect(onResult).toHaveBeenCalledWith({ ok: 1 }), { timeout: 4000 });
    expect(screen.queryByText(/%/)).toBeNull(); // no fabricated progress percentage
  });

  it("cancels a running job", async () => {
    let cancelled = false;
    const job = (status: string) => ({ job_id: "j2", kind: "explain_global", status, progress: null, created_at: "2026-12-22T19:00:00+00:00", started_at: null, finished_at: null, expires_at: null, error: null, result: null, still_executing: status === "cancelled" });
    mockApi({
      "GET /jobs/:id": () => ({ body: job(cancelled ? "cancelled" : "pending") }),
      "DELETE /jobs/:id": () => {
        cancelled = true;
        return { body: job("cancelled") };
      },
    });
    wrap(<JobPanel jobId="j2" onResult={() => undefined} />);
    await userEvent.click(await screen.findByRole("button", { name: "Cancel job" }));
    expect(await screen.findByText("Cancelled")).toBeInTheDocument();
    expect(screen.getByText(/keeps its job slot/i)).toBeInTheDocument();
  });
});
