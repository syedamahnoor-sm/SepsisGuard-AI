import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import Dashboard from "../../pages/Dashboard";
import alerts from "../fixtures/alerts.json";
import cohorts from "../fixtures/cohorts.json";
import dashboard from "../fixtures/dashboard.json";
import simulation from "../fixtures/simulation.json";
import { mockApi, renderWithApp } from "../utils";

const noSession = {
  ...dashboard,
  session: null,
  alerts: null,
  risk_distribution: null,
  recent_observations: null,
  n_sessions: 0,
  alerts_all_sessions: { total: 0, unacknowledged: 0, by_risk_category: {} },
  risk_distribution_reason: "no simulation session exists; create one with POST /api/v1/simulations",
};
const sessionAlerts = { ...alerts, items: alerts.items.filter((a) => a.session_id === dashboard.session!.session_id).slice(0, 5) };

describe("Overview: summary figures", () => {
  it("shows a loading state, then four key figures taken from the summary endpoint", async () => {
    mockApi();
    renderWithApp(<Dashboard />);
    expect(document.querySelector('[aria-busy="true"]')).not.toBeNull();
    const figures = await screen.findByRole("region", { name: "Key figures" });
    const n = dashboard.patients.default_cohort!.n_patients;
    expect(within(figures).getByTestId("metric-patients")).toHaveTextContent(String(n));
    const avail = dashboard.models.filter((m) => m.status === "available").length;
    expect(within(figures).getByTestId("metric-models")).toHaveTextContent(`${avail}/${dashboard.models.length}`);
    expect(within(figures).getByTestId("metric-alerts")).toHaveTextContent(String(dashboard.alerts_all_sessions.unacknowledged));
    const acked = dashboard.alerts_all_sessions.total - dashboard.alerts_all_sessions.unacknowledged;
    expect(within(figures).getByTestId("metric-alerts")).toHaveTextContent(`${acked} acknowledged`);
    const reports = new Set(Object.values(dashboard.experiments).flat()).size;
    expect(within(figures).getByTestId("metric-reports")).toHaveTextContent(String(reports));
    // Backend status is shown once, in the app header, not repeated as a figure.
    expect(figures).not.toHaveTextContent(/backend|ready|degraded|offline/i);
  });

  it("shows the selected model and its validation metrics in model readiness", async () => {
    mockApi();
    renderWithApp(<Dashboard />);
    const panel = await screen.findByTestId("model-readiness");
    expect(within(panel).getByTestId("selected-model")).toHaveTextContent(dashboard.selected_model_id!);
    const auroc = dashboard.performance.find((p) => p.model_id === dashboard.selected_model_id)!.validation_metrics!.auroc!;
    expect(panel).toHaveTextContent(auroc.toFixed(3));
    expect(panel).toHaveTextContent(/validation split/i);
  });
});

describe("Overview: active monitoring session", () => {
  it("renders session status, clock, risk counts, observations and session alerts from the backend", async () => {
    const { calls } = mockApi({ "GET /alerts": { body: sessionAlerts } });
    renderWithApp(<Dashboard />);
    const session = await screen.findByTestId("session-panel");
    expect(session).toHaveAttribute("data-status", dashboard.session!.status);
    expect(within(session).getByTestId("session-clock")).toHaveTextContent("2025-01-02");
    expect(within(session).getByRole("progressbar")).toHaveAttribute("aria-valuenow", String(Math.round(dashboard.session!.progress * 100)));
    expect(within(session).getByTestId("ov-open-monitoring")).toHaveAttribute("href", `/app/monitoring?session=${dashboard.session!.session_id}`);

    expect(screen.getByTestId("risk-count-high")).toHaveTextContent(/^High/);
    expect(screen.getByTestId("risk-value-high")).toHaveTextContent(new RegExp(`^${dashboard.risk_distribution!.counts.high}$`));
    expect(screen.getByTestId("risk-value-low")).toHaveTextContent(new RegExp(`^${dashboard.risk_distribution!.counts.low}$`));
    // A category the backend did not report is not invented as zero.
    expect(screen.queryByTestId("risk-count-moderate")).toBeNull();

    // Patient links open the clock-bounded monitoring view of this session, never the full record.
    const first = dashboard.recent_observations![0]!.patient_id!;
    const obsTable = screen.getByRole("region", { name: "Latest revealed observations" });
    expect(within(obsTable).getByRole("link", { name: first })).toHaveAttribute("href", `/app/monitoring?session=${dashboard.session!.session_id}&patient=${first}`);

    const list = await screen.findByTestId("recent-alerts");
    expect(within(list).getAllByRole("listitem")).toHaveLength(sessionAlerts.items.length);
    for (const link of within(list).getAllByRole("link")) expect(link.getAttribute("href")).toMatch(/^\/app\/monitoring\?session=sim-[0-9a-f]+&patient=SYN-\d{5}$/);
    // Alerts are requested for the session shown, not across all sessions.
    await waitFor(() => expect(calls.some((c) => c.path === "/alerts" && c.query.get("session_id") === dashboard.session!.session_id)).toBe(true));
  });

  it("shows missing vitals as missing (—), never as zero", async () => {
    const rows = dashboard.recent_observations!.map((r, i) => (i === 0 ? { ...r, temperature: null, systolic_bp: null } : r));
    mockApi({ "GET /dashboard/summary": { body: { ...dashboard, recent_observations: rows } } });
    renderWithApp(<Dashboard />);
    const table = await screen.findByRole("region", { name: "Latest revealed observations" });
    const first = within(table).getAllByRole("row")[1]!;
    const cells = within(first).getAllByRole("cell").map((c) => c.textContent);
    expect(cells[4]).toBe("—"); // Temp
    expect(cells[6]).toBe("—"); // SBP
    expect(cells).not.toContain("0");
  });

  it("distinguishes 'no alerts yet' from an alerts error", async () => {
    mockApi();
    renderWithApp(<Dashboard />);
    expect(await screen.findByTestId("no-alerts")).toHaveTextContent(/no alerts in this session yet/i);
  });

  it("shows an error, not an empty list, when alerts cannot be loaded", async () => {
    mockApi({ "GET /alerts": { status: 500, body: { error: { code: "internal_error", message: "boom" } } } });
    renderWithApp(<Dashboard />);
    await screen.findByTestId("session-panel");
    expect(await screen.findByText("Server error")).toBeInTheDocument();
    expect(screen.queryByTestId("no-alerts")).toBeNull();
  });

  it("labels unscored patients as not yet scored, never as low risk", async () => {
    mockApi({
      "GET /dashboard/summary": {
        body: { ...dashboard, session: { ...dashboard.session!, current_time: null, progress: 0 }, recent_observations: [], risk_distribution: { source: "x", counts: { not_yet_observed: 5 }, n_patients: 5 } },
      },
    });
    renderWithApp(<Dashboard />);
    expect(await screen.findByTestId("risk-count-not_yet_observed")).toHaveTextContent(/^Not yet scored/);
    expect(screen.getByTestId("risk-value-not_yet_observed")).toHaveTextContent(/^5$/);
    expect(screen.queryByTestId("risk-count-low")).toBeNull();
    expect(screen.getByText(/not the same as low risk/i)).toBeInTheDocument();
    expect(screen.getByTestId("session-clock")).toHaveTextContent("Not started");
    expect(screen.getByTestId("no-observations")).toBeInTheDocument();
    expect(screen.getByTestId("ov-start")).toBeEnabled();
  });

  it("steps the session through the existing simulation endpoint", async () => {
    const { calls } = mockApi({ "POST /simulations/:sid/step": { body: simulation } });
    renderWithApp(<Dashboard />);
    await userEvent.click(await screen.findByTestId("ov-step"));
    await waitFor(() => expect(calls.find((c) => c.method === "POST" && c.path.endsWith("/step"))?.body).toEqual({ steps: 1 }));
    expect(calls.find((c) => c.path.endsWith("/step"))!.path).toBe(`/simulations/${dashboard.session!.session_id}/step`);
  });

  it("switches the session shown via the session menu", async () => {
    const { calls } = mockApi();
    const { router } = renderWithApp(<Dashboard />);
    const select = await screen.findByTestId("overview-session-select");
    await userEvent.selectOptions(select, "sim-65b98c74c0f6ad75");
    await waitFor(() => expect(router.state.location.search).toBe("?session=sim-65b98c74c0f6ad75"));
    await waitFor(() => expect(calls.some((c) => c.path === "/dashboard/summary" && c.query.get("session_id") === "sim-65b98c74c0f6ad75")).toBe(true));
  });
});

describe("Overview: session lifecycle", () => {
  it("offers 'Replay again' instead of dead controls when the replay is finished", async () => {
    const { calls } = mockApi({
      "GET /dashboard/summary": { body: { ...dashboard, session: { ...dashboard.session!, status: "completed", progress: 1 } } },
      "POST /simulations/:sid/reset": { body: simulation },
    });
    renderWithApp(<Dashboard />);
    expect(await screen.findByTestId("ov-finished")).toHaveTextContent(/replay finished/i);
    expect(screen.queryByTestId("ov-step")).toBeNull();
    await userEvent.click(screen.getByTestId("ov-reset"));
    await waitFor(() => expect(calls.some((c) => c.method === "POST" && c.path === `/simulations/${dashboard.session!.session_id}/reset`)).toBe(true));
  });

  it("pauses a running session", async () => {
    const { calls } = mockApi({
      "GET /dashboard/summary": { body: { ...dashboard, session: { ...dashboard.session!, status: "running" } } },
      "POST /simulations/:sid/pause": { body: simulation },
    });
    renderWithApp(<Dashboard />);
    expect(await screen.findByTestId("ov-step")).toBeDisabled(); // manual stepping needs a paused clock
    await userEvent.click(screen.getByTestId("ov-pause"));
    await waitFor(() => expect(calls.some((c) => c.method === "POST" && c.path.endsWith("/pause"))).toBe(true));
  });

  it("opens the new-simulation panel from the header and creates a second session", async () => {
    const { calls } = mockApi({ "POST /simulations": { body: simulation } });
    const { router } = renderWithApp(<Dashboard />);
    const toggle = await screen.findByTestId("ov-new-session");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    const panel = screen.getByRole("region", { name: "New monitoring session" });
    const create = within(panel).getByTestId("qs-create");
    await waitFor(() => expect(create).toBeEnabled());
    await userEvent.click(create);
    await waitFor(() => expect(calls.some((c) => c.method === "POST" && c.path === "/simulations")).toBe(true));
    await waitFor(() => expect(router.state.location.search).toBe(`?session=${simulation.session_id}`));
    expect(screen.queryByRole("region", { name: "New monitoring session" })).toBeNull();
  });

  it("falls back to the latest session when a requested one no longer exists", async () => {
    mockApi({
      "GET /dashboard/summary": (c) =>
        c.query.get("session_id") ? { status: 404, body: { error: { code: "not_found", message: "session not found" } } } : { body: dashboard },
    });
    const { router } = renderWithApp(<Dashboard />, { path: "/app?session=sim-0000000000000000" });
    await userEvent.click(await screen.findByRole("button", { name: /show the most recent session instead/i }));
    await waitFor(() => expect(router.state.location.search).toBe(""));
    expect(await screen.findByTestId("session-panel")).toBeInTheDocument();
  });
});

describe("Overview: first launch", () => {
  it("shows onboarding instead of empty panels and creates a session only on submit", async () => {
    const { calls } = mockApi({ "GET /dashboard/summary": { body: noSession }, "POST /simulations": { body: simulation } });
    const { router } = renderWithApp(<Dashboard />);
    const onboarding = await screen.findByTestId("onboarding");
    expect(within(onboarding).getByRole("heading", { level: 2 })).toHaveTextContent(/replay a synthetic ward/i);
    expect(screen.queryByTestId("session-panel")).toBeNull();
    expect(screen.getByTestId("metric-alerts")).toHaveTextContent(/no monitoring sessions yet/i);
    expect(screen.getByRole("link", { name: /risk prediction/i })).toHaveAttribute("href", "/app/predict");
    expect(screen.getByRole("link", { name: /explainability/i })).toHaveAttribute("href", "/app/explain");
    expect(screen.getByRole("link", { name: /model evaluation/i })).toHaveAttribute("href", "/app/models");
    expect(screen.getByRole("link", { name: /clinical nlp/i })).toHaveAttribute("href", "/app/nlp");

    const create = await within(onboarding).findByTestId("qs-create");
    await waitFor(() => expect(create).toBeEnabled());
    expect(calls.some((c) => c.method === "POST")).toBe(false); // nothing created automatically
    await userEvent.click(create);
    await waitFor(() => expect(calls.some((c) => c.method === "POST" && c.path === "/simulations")).toBe(true));
    const body = calls.find((c) => c.method === "POST" && c.path === "/simulations")!.body as Record<string, unknown>;
    expect(body.cohort_id).toBe(cohorts.items[0]!.cohort_id);
    expect(body.n_patients).toBe(6);
    expect(body.threshold).toBeNull();
    await waitFor(() => expect(router.state.location.search).toBe(`?session=${simulation.session_id}`));
  });

  it("validates the patient count against the backend limit", async () => {
    mockApi({ "GET /dashboard/summary": { body: noSession } });
    renderWithApp(<Dashboard />);
    const n = await screen.findByTestId("qs-patients");
    await userEvent.clear(n);
    await userEvent.type(n, "21");
    expect(await screen.findByText("Between 1 and 20 patients")).toBeInTheDocument();
    expect(screen.getByTestId("qs-create")).toBeDisabled();
  });
});

describe("Overview: errors", () => {
  it("shows server errors with the request ID and a retry", async () => {
    mockApi({ "GET /dashboard/summary": { status: 500, body: { error: { code: "internal_error", message: "internal server error" } } } });
    renderWithApp(<Dashboard />);
    expect(await screen.findByText("Server error")).toBeInTheDocument();
    expect(screen.getByText("srv-test")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /retry/i })).toBeInTheDocument();
  });
});
