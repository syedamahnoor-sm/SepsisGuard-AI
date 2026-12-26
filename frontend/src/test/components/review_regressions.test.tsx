/** Regression tests for the independent review findings (Phase 8). */
import { render, renderHook, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";

import { Providers } from "../../App";
import { ApiClient, validateApiBase } from "../../api/client";
import { endpoints } from "../../api/endpoints";
import { useHealth, useSessionPatient } from "../../api/hooks";
import { JobPanel } from "../../components/domain/JobPanel";
import { PREFS_KEY } from "../../lib/prefs";
import Monitoring from "../../pages/Monitoring";
import PatientDetail from "../../pages/PatientDetail";
import cohorts from "../fixtures/cohorts.json";
import simulation from "../fixtures/simulation.json";
import simObs from "../fixtures/sim_obs.json";
import simRisk from "../fixtures/sim_risk.json";
import { mockApi, renderWithApp, testClient } from "../utils";

const job = (over: Record<string, unknown>) => ({
  job_id: "j9", kind: "explain_global", status: "running", progress: null, created_at: "2026-12-22T19:00:00+00:00",
  started_at: null, finished_at: null, expires_at: null, error: null, result: null, still_executing: false, ...over,
});

describe("review regressions", () => {
  it("#1 switching patient never shows the previous patient's revealed data", async () => {
    let release: () => void = () => undefined;
    mockApi({
      "GET /simulations/:id/patients/:pid/observations": async (c) => {
        if (c.path.includes("SYN-00002")) await new Promise<void>((r) => (release = r));
        return { body: simObs };
      },
      "GET /simulations/:id/patients/:pid/risk": { body: simRisk },
    });
    const client = testClient();
    const wrapper = ({ children }: { children: ReactNode }) => <Providers client={client}>{children}</Providers>;
    const { result, rerender } = renderHook(({ pid }) => useSessionPatient("sim-1", pid, "2025-01-02T00:00:00"), {
      wrapper,
      initialProps: { pid: "SYN-00001" },
    });
    await waitFor(() => expect(result.current.obs.data).toBeDefined());
    rerender({ pid: "SYN-00002" });
    await waitFor(() => expect(result.current.obs.isFetching).toBe(true));
    expect(result.current.obs.data).toBeUndefined(); // not SYN-00001's rows
    release();
    await waitFor(() => expect(result.current.obs.data).toBeDefined());
  });

  it("#1 the same patient keeps its data across clock ticks (no flicker)", async () => {
    mockApi({
      "GET /simulations/:id/patients/:pid/observations": async () => {
        await new Promise((r) => setTimeout(r, 50));
        return { body: simObs };
      },
      "GET /simulations/:id/patients/:pid/risk": { body: simRisk },
    });
    const client = testClient();
    const wrapper = ({ children }: { children: ReactNode }) => <Providers client={client}>{children}</Providers>;
    const { result, rerender } = renderHook(({ t }) => useSessionPatient("sim-1", "SYN-00001", t), { wrapper, initialProps: { t: "2025-01-01T01:00:00" } });
    await waitFor(() => expect(result.current.obs.data).toBeDefined());
    rerender({ t: "2025-01-01T02:00:00" });
    expect(result.current.obs.data).toBeDefined();
    expect(result.current.obs.isPlaceholderData).toBe(true);
  });

  it("#2 a failed or cancelled job offers a restart", async () => {
    mockApi({ "GET /jobs/:id": { body: job({ status: "failed", error: "timed out", finished_at: "2026-12-22T19:05:00+00:00" }) } });
    const onRestart = vi.fn();
    render(
      <Providers client={testClient()}>
        <JobPanel jobId="j9" onResult={() => undefined} onRestart={onRestart} />
      </Providers>,
    );
    await userEvent.click(await screen.findByRole("button", { name: "Start again" }));
    expect(onRestart).toHaveBeenCalledOnce();
  });

  it("#6 a terminal job is polled until still_executing clears", async () => {
    let n = 0;
    mockApi({ "GET /jobs/:id": () => ({ body: job({ status: "cancelled", still_executing: ++n < 2 }) }) });
    render(
      <Providers client={testClient()}>
        <JobPanel jobId="j9" onResult={() => undefined} />
      </Providers>,
    );
    expect(await screen.findByText(/keeps its job slot/)).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByText(/keeps its job slot/)).toBeNull(), { timeout: 4000 });
  });

  it("#3 a saved API base is used by the very first request after load", async () => {
    window.localStorage.setItem(PREFS_KEY, JSON.stringify({ apiBase: "http://127.0.0.1:8001/api/v1" }));
    const { fetchMock } = mockApi();
    const client = testClient();
    renderHook(() => useHealth(), { wrapper: ({ children }) => <Providers client={client}>{children}</Providers> });
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    expect(String(fetchMock.mock.calls[0]![0])).toMatch(/^http:\/\/127\.0\.0\.1:8001\/api\/v1\/health/);
  });

  it("#4 the session form uses the server's patient cap", async () => {
    mockApi({ "GET /simulations": { body: { total: 0, limit: 50, offset: 0, items: [] } } });
    renderWithApp(<Monitoring />, { path: "/app/monitoring", route: "/app/monitoring" });
    await userEvent.click(await screen.findByTestId("new-session"));
    const n = screen.getByLabelText("Patients");
    await userEvent.clear(n);
    await userEvent.type(n, "50");
    expect(await screen.findByText("1–20 patients")).toBeInTheDocument();
    expect(screen.getByTestId("create-session")).toBeDisabled();
  });

  it("#7/#8 patient detail shows only its cohort's alerts and the cohort's real horizon", async () => {
    const cohort = { ...cohorts.items[0]!, generator: { ...cohorts.items[0]!.generator, prediction_horizon_hours: 4 } };
    const base = { alert_id: 1, session_id: "sim-a", patient_id: "SYN-00001", observation_time: "2025-01-01T05:00:00", probability: 0.4, risk_category: "high", threshold: 0.2, model_id: "xgb-demo", model_version: "v", created_at: "2026-12-22T19:00:00+00:00", acknowledged_at: null, acknowledged_note: null };
    mockApi({
      "GET /cohorts": { body: { ...cohorts, items: [cohort] } },
      "GET /patients/:pid": { body: { patient_id: "SYN-00001", cohort_id: cohort.cohort_id, age: 60, n_observations: 3, first_timestamp: "2025-01-01T00:00:00", last_timestamp: "2025-01-01T02:00:00", missing_fraction: {}, retrospective: { deteriorates: true, onset_hour: 20, confounder_type: null, n_positive_label_rows: 5, n_injected_artifacts: 0 } } },
      "GET /patients/:pid/observations": { body: { total: 0, limit: 200, offset: 0, items: [] } },
      "GET /patients/:pid/anomalies": { status: 503, body: { error: { code: "unavailable", message: "no fences" } } },
      "GET /simulations": { body: { total: 2, limit: 50, offset: 0, items: [
        { session_id: "sim-a", cohort_id: cohort.cohort_id, model_id: "xgb-demo", status: "paused", created_at: "", updated_at: "", n_patients: 5 },
        { session_id: "sim-b", cohort_id: "coh-other", model_id: "xgb-demo", status: "paused", created_at: "", updated_at: "", n_patients: 5 },
      ] } },
      "GET /alerts": { body: { total: 2, limit: 200, offset: 0, items: [base, { ...base, alert_id: 2, session_id: "sim-b" }] } },
      "POST /predict/history": { status: 503, body: { error: { code: "unavailable", message: "x" } } },
    });
    renderWithApp(<PatientDetail />, { path: "/app/patients/SYN-00001", route: "/app/patients/:patientId" });
    const table = await screen.findByRole("table", { name: "Patient alerts" });
    expect(table).toHaveTextContent("sim-a");
    expect(table).not.toHaveTextContent("sim-b");
    await userEvent.click(screen.getByTestId("retro-toggle"));
    expect(await screen.findByText("Rows labelled positive (onset within 4 h)")).toBeInTheDocument();
  });

  it("#9 readiness 503 returns the server's body", async () => {
    const body = { status: "not_ready", components: { models: { ok: false, available: 0, total: 4 } } };
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(body), { status: 503 })));
    expect(await endpoints(new ApiClient("/api/v1")).ready()).toEqual(body);
  });

  it("#11 API base accepts only http loopback with a valid port", () => {
    expect(validateApiBase("https://127.0.0.1:8000/api/v1")).toBeNull();
    expect(validateApiBase("http://127.0.0.1:99999/api/v1")).toBeNull();
    expect(validateApiBase("http://127.0.0.1:0")).toBeNull();
    expect(validateApiBase("http://127.0.0.1:65535/api/v1")).toBe("http://127.0.0.1:65535/api/v1");
  });

  it("#12 the timeout also covers a stalled response body", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_u: string, init: RequestInit) => {
        const stream = new ReadableStream({
          start(ctl) {
            init.signal!.addEventListener("abort", () => ctl.error(new DOMException("aborted", "AbortError")));
          },
        });
        return new Response(stream, { status: 200 });
      }),
    );
    const err = await new ApiClient("/api/v1").get<never>("/slow-body", { timeoutMs: 30 }).catch((e: unknown) => e as { code?: string });
    expect(err.code).toBe("timeout");
  });

  it("#13 the monitoring table shows revealed rows and hides rows after the clock", async () => {
    const future = { ...simObs, items: [...simObs.items, { ...simObs.items[0]!, timestamp: "2025-01-05T00:00:00", heart_rate: 199 }] };
    mockApi({
      "GET /simulations/:id": { body: simulation },
      "GET /simulations/:id/patients/:pid/observations": { body: future },
      "GET /simulations/:id/patients/:pid/risk": { body: simRisk },
    });
    renderWithApp(<Monitoring />, { path: `/app/monitoring?session=${simulation.session_id}&patient=SYN-00001`, route: "/app/monitoring" });
    await screen.findByTestId("patient-panel");
    await userEvent.click(screen.getByRole("tab", { name: "Vitals" })); // vitals live in their own tab
    await userEvent.click(within(screen.getByRole("figure", { name: "Heart rate" })).getByRole("button", { name: "Table" }));
    const t = simObs.items[0]!.timestamp.replace("T", " ").slice(0, 16);
    expect((await screen.findAllByText(t)).length).toBeGreaterThan(0);
    expect(screen.queryByText("2025-01-05 00:00")).toBeNull();
  });
});
