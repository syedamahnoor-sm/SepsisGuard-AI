/**
 * Phase 8.8: reads never move the monitoring replay clock. While a session runs, the
 * frontend applies elapsed steps with POST /simulations/{id}/sync and never relies on a
 * GET having side effects.
 */
import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import Alerts from "../../pages/Alerts";
import Monitoring from "../../pages/Monitoring";
import PatientDetail from "../../pages/PatientDetail";
import Overview from "../../pages/Dashboard";
import dashboard from "../fixtures/dashboard.json";
import simObs from "../fixtures/sim_obs.json";
import simRisk from "../fixtures/sim_risk.json";
import sessions from "../fixtures/sessions.json";
import simulation from "../fixtures/simulation.json";
import { mockApi, renderWithApp } from "../utils";

const running = { ...simulation, status: "running", clock: { pending_steps: 3, sync_required: true } };
const synced = { ...simulation, status: "running", clock: { pending_steps: 0, sync_required: false } };

describe("Monitoring replay sync", () => {
  it("syncs a running session that reports pending steps, then polls with sync only", async () => {
    const { calls } = mockApi({
      "GET /simulations/:id": { body: running },
      "POST /simulations/:id/sync": { body: synced },
      "GET /simulations/:id/patients/:pid/observations": { body: simObs },
      "GET /simulations/:id/patients/:pid/risk": { body: simRisk },
      "GET /alerts": { body: { total: 0, limit: 25, offset: 0, items: [] } },
    });
    renderWithApp(<Monitoring />, { path: `/app/monitoring?session=${simulation.session_id}`, route: "/app/monitoring" });
    const sid = simulation.session_id;
    const n = (m: string, p: string) => calls.filter((c) => c.method === m && c.path === p).length;
    await waitFor(() => expect(n("POST", `/simulations/${sid}/sync`)).toBeGreaterThanOrEqual(1));
    const gets = n("GET", `/simulations/${sid}`);
    await waitFor(() => expect(n("POST", `/simulations/${sid}/sync`)).toBeGreaterThanOrEqual(2), { timeout: 8000 });
    expect(n("GET", `/simulations/${sid}`)).toBe(gets); // later polls are syncs, not reads
  }, 12_000);

  it("does not sync a paused session", async () => {
    const { calls } = mockApi({
      "GET /simulations/:id": { body: { ...simulation, status: "paused", clock: { pending_steps: 0, sync_required: false } } },
      "GET /simulations/:id/patients/:pid/observations": { body: simObs },
      "GET /simulations/:id/patients/:pid/risk": { body: simRisk },
      "GET /alerts": { body: { total: 0, limit: 25, offset: 0, items: [] } },
    });
    renderWithApp(<Monitoring />, { path: `/app/monitoring?session=${simulation.session_id}`, route: "/app/monitoring" });
    await screen.findByTestId("sim-status");
    await new Promise((r) => setTimeout(r, 400));
    expect(calls.some((c) => c.path.endsWith("/sync"))).toBe(false);
  });

  it("the dashboard syncs the running session it shows before refreshing", async () => {
    const shown = { ...dashboard, session: { ...(dashboard as { session: object }).session, status: "running" } } as typeof dashboard;
    const { calls } = mockApi({ "GET /dashboard/summary": { body: shown }, "POST /simulations/:id/sync": { body: synced } });
    renderWithApp(<Overview />, { path: "/app", route: "/app" });
    await waitFor(() => expect(calls.some((c) => c.method === "POST" && c.path.endsWith("/sync"))).toBe(true), { timeout: 8000 });
  }, 12_000);
});

describe("Invalid links (Phase 8.8 reliability audit)", () => {
  it("explains a malformed patient link without calling the API and offers a way back", async () => {
    const { calls } = mockApi({});
    renderWithApp(<PatientDetail />, { path: "/app/patients/SYN-00001?cohort=coh-bogus", route: "/app/patients/:patientId" });
    expect(await screen.findByRole("heading", { level: 1, name: "Patient link not valid" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Browse synthetic patients" })).toHaveAttribute("href", "/app/patients");
    expect(calls.some((c) => c.path.startsWith("/patients/"))).toBe(false);
  });

  it("shows a not-found patient as not found, not as an unexpected error with a retry", async () => {
    mockApi({ "GET /patients/:pid": { status: 404, body: { error: { code: "patient_not_found", message: "patient 'SYN-09999' not found", details: [] } } } });
    renderWithApp(<PatientDetail />, { path: "/app/patients/SYN-09999", route: "/app/patients/:patientId" });
    expect(await screen.findByText("Patient not found")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /retry/i })).toBeNull();
  });

  it("says when a linked monitoring session no longer exists", async () => {
    mockApi({ "GET /simulations": { body: { total: 0, limit: 50, offset: 0, items: [] } }, "GET /simulations/:id": { status: 404, body: { error: { code: "session_not_found", message: "not found", details: [] } } } });
    renderWithApp(<Monitoring />, { path: "/app/monitoring?session=sim-0123456789ab", route: "/app/monitoring" });
    expect(await screen.findByTestId("missing-session")).toHaveTextContent("sim-0123456789ab does not exist");
  });
});

describe("Alerts list while a replay runs (review finding)", () => {
  it("syncs running sessions before each poll, and never a paused one", async () => {
    const [a, b] = sessions.items;
    const { calls } = mockApi({
      "GET /simulations": { body: { ...sessions, items: [{ ...a, status: "running" }, b] } },
      "POST /simulations/:id/sync": { body: simulation },
      "GET /alerts": { body: { total: 0, limit: 25, offset: 0, items: [] } },
    });
    renderWithApp(<Alerts />, { path: "/app/alerts", route: "/app/alerts" });
    const syncs = () => calls.filter((c) => c.method === "POST" && c.path.endsWith("/sync"));
    await waitFor(() => expect(syncs().length).toBeGreaterThanOrEqual(1));
    expect(syncs().every((c) => c.path === `/simulations/${a!.session_id}/sync`)).toBe(true);
    // The first read can precede the session list; from then on each sync is followed by a read.
    await waitFor(() => {
      const order = calls.filter((c) => c.path.endsWith("/sync") || c.path === "/alerts").map((c) => c.path);
      const i = order.findIndex((x) => x.endsWith("/sync"));
      expect(order[i + 1]).toBe("/alerts");
    });
  });
});
