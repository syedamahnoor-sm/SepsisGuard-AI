import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import Monitoring from "../../pages/Monitoring";
import alerts from "../fixtures/alerts.json";
import simulation from "../fixtures/simulation.json";
import simObs from "../fixtures/sim_obs.json";
import simRisk from "../fixtures/sim_risk.json";
import { mockApi, renderWithApp, type Call } from "../utils";

const SID = simulation.session_id;
const openAlerts = { ...alerts, items: alerts.items.map((a) => ({ ...a, session_id: SID, acknowledged_at: null, acknowledged_note: null })) };
const sessionRoutes = (over: Partial<typeof simulation> = {}) => ({
  "GET /simulations/:id": { body: { ...simulation, ...over } },
  "POST /simulations/:id/sync": { body: { ...simulation, ...over } },
  "GET /simulations/:id/patients/:pid/observations": { body: simObs },
  "GET /simulations/:id/patients/:pid/risk": { body: simRisk },
  "GET /alerts": { body: openAlerts },
});
const render = (query = "") => renderWithApp(<Monitoring />, { path: `/app/monitoring${query}`, route: "/app/monitoring" });
const roster = () => screen.getByRole("table", { name: "Patients in session" });
const rosterIds = () =>
  within(roster())
    .getAllByRole("row")
    .slice(1)
    .map((r) => r.getAttribute("aria-label")?.match(/SYN-\d{5}/)?.[0]);
const summary = (k: string) => within(screen.getByTestId(`summary-${k}`)).getByRole("definition");

describe("Monitoring", () => {
  it("shows session status and clock, and selects patients", async () => {
    mockApi(sessionRoutes());
    render();
    expect(await screen.findByTestId("sim-time")).toHaveTextContent("2025-01-02 00:00");
    expect(screen.getByTestId("sim-status")).toHaveAttribute("data-status", "paused");
    expect(screen.getAllByText(/simulated replay/i).length).toBeGreaterThan(0);
    const rows = within(roster()).getAllByRole("row");
    const target = rows[2]!.getAttribute("aria-label")!.match(/SYN-\d{5}/)![0];
    await userEvent.click(rows[2]!);
    await waitFor(() => expect(screen.getByTestId("patient-panel")).toHaveAttribute("data-patient", target));
  });

  it("sends resume, manual step and reset to the backend", async () => {
    const actions: Call[] = [];
    const record = (c: Call) => {
      actions.push(c);
      return { body: simulation };
    };
    mockApi({ ...sessionRoutes(), "POST /simulations/:id/resume": record, "POST /simulations/:id/step": record, "POST /simulations/:id/reset": record });
    render();
    await userEvent.click(await screen.findByTestId("sim-resume"));
    const steps = screen.getByLabelText("Steps to advance");
    await userEvent.clear(steps);
    await userEvent.type(steps, "3");
    await userEvent.click(screen.getByTestId("sim-step"));
    await userEvent.click(screen.getByTestId("sim-reset"));
    // Reset deletes the session's alerts, so it asks first and nothing is sent until confirmed.
    const dialog = await screen.findByRole("dialog", { name: "Reset this session?" });
    expect(within(dialog).getByTestId("reset-consequences")).toHaveTextContent(/alerts? raised in this session .* permanently deleted/);
    expect(actions.map((a) => a.path.split("/").pop())).toEqual(["resume", "step"]);
    await userEvent.click(within(dialog).getByTestId("sim-reset-confirm"));
    await waitFor(() => expect(actions.map((a) => a.path.split("/").pop())).toEqual(["resume", "step", "reset"]));
    expect(actions[1]!.body).toEqual({ steps: 3 });
  });

  it("announces replay status changes politely, not clock ticks", async () => {
    mockApi({ ...sessionRoutes(), "POST /simulations/:id/resume": { body: { ...simulation, status: "running", current_time: "2025-01-02T01:00:00" } } });
    render();
    const live = await screen.findByTestId("monitoring-announcer");
    expect(live).toHaveAttribute("aria-live", "polite");
    expect(live).toHaveTextContent("");
    await userEvent.click(await screen.findByTestId("sim-resume"));
    await waitFor(() => expect(live).toHaveTextContent("Replay running"));
    expect(live.textContent).not.toMatch(/\d{2}:\d{2}/);
  });

  it("offers pause while running and disables manual stepping", async () => {
    mockApi(sessionRoutes({ status: "running" }));
    render();
    expect(await screen.findByTestId("sim-pause")).toBeInTheDocument();
    expect(screen.getByTestId("sim-step")).toBeDisabled();
  });

  it("does not poll a paused session", async () => {
    const { calls } = mockApi(sessionRoutes());
    render();
    await screen.findByTestId("sim-time");
    const n = calls.filter((c) => c.path === `/simulations/${SID}`).length;
    await new Promise((r) => setTimeout(r, 2600)); // longer than the 2 s poll interval
    expect(calls.filter((c) => c.path === `/simulations/${SID}`).length).toBe(n);
  });

  it("never draws observations later than the simulated clock", async () => {
    const future = { ...simObs, items: [...simObs.items, { ...simObs.items[0]!, timestamp: "2025-01-05T00:00:00", heart_rate: 199 }] };
    mockApi({ ...sessionRoutes(), "GET /simulations/:id/patients/:pid/observations": { body: future } });
    render();
    await screen.findByTestId("patient-panel");
    await userEvent.click(screen.getByRole("tab", { name: "Vitals" }));
    const hr = screen.getByRole("figure", { name: "Heart rate" });
    await userEvent.click(within(hr).getByRole("button", { name: "Table" }));
    expect(within(hr).getByRole("table")).toBeInTheDocument();
    expect(screen.queryByText("2025-01-05 00:00")).toBeNull();
    expect(screen.queryByText("199.0")).toBeNull();
  });

  it("never draws predictions or alert markers later than the simulated clock", async () => {
    const risk = { ...simRisk, points: [...simRisk.points, { timestamp: "2025-01-03T05:00:00", probability: 0.99, risk_category: "high", above_threshold: true }] };
    mockApi({ ...sessionRoutes(), "GET /simulations/:id/patients/:pid/risk": { body: risk } });
    render("?patient=SYN-00001");
    const fig = await screen.findByRole("figure", { name: "Model risk over simulated time" });
    await userEvent.click(within(fig).getByRole("button", { name: "Table" }));
    expect(within(fig).queryByText("2025-01-03 05:00")).toBeNull();
    expect(within(fig).queryByText("99.0%")).toBeNull();
  });

  it("holds back session alerts timed after the displayed clock", async () => {
    const ahead = { ...openAlerts.items[0]!, alert_id: 999, observation_time: "2025-01-02T03:00:00", patient_id: "SYN-00004" };
    mockApi({ ...sessionRoutes(), "GET /alerts": { body: { ...openAlerts, items: [ahead, ...openAlerts.items], total: openAlerts.total + 1 } } });
    render("?patient=SYN-00004");
    const list = await screen.findByTestId("session-alerts");
    await waitFor(() => expect(within(list).getAllByTestId("ack-button").length).toBeGreaterThan(0));
    expect(within(list).queryByText("2025-01-02 03:00")).toBeNull();
    expect(within(list).queryByRole("button", { name: "Open SYN-00004's alerts" })).toBeNull();
  });

  it("a poll still in flight when Pause is pressed cannot flip the replay back to running", async () => {
    let gate: (() => void) | null = null;
    let reads = 0;
    const poll = async () => {
      reads += 1;
      if (reads > 1) await new Promise<void>((r) => (gate = r)); // a background poll that is slow to return
      return { body: { ...simulation, status: "running" } };
    };
    mockApi({
      ...sessionRoutes(),
      // Polls of a running session are syncs since Phase 8.8 (reads never move the clock).
      "GET /simulations/:id": poll,
      "POST /simulations/:id/sync": poll,
      "POST /simulations/:id/pause": { body: { ...simulation, status: "paused" } },
    });
    render();
    await screen.findByTestId("sim-pause");
    await waitFor(() => expect(gate).not.toBeNull(), { timeout: 5000 }); // the next poll is now in flight
    await userEvent.click(screen.getByTestId("sim-pause"));
    await waitFor(() => expect(screen.getByTestId("sim-status")).toHaveAttribute("data-status", "paused"));
    gate!(); // the stale "running" response arrives after the pause
    await new Promise((r) => setTimeout(r, 300));
    expect(screen.getByTestId("sim-status")).toHaveAttribute("data-status", "paused");
    expect(screen.getByTestId("sim-resume")).toBeInTheDocument();
  });

  it("refreshes the session state and alert lists after an acknowledgement", async () => {
    const { calls } = mockApi({ ...sessionRoutes(), "POST /alerts/:id/acknowledge": { body: { ...openAlerts.items[0], acknowledged_at: "2026-12-25T10:00:00+00:00" } } });
    render("?patient=SYN-00001");
    const list = await screen.findByTestId("session-alerts");
    await waitFor(() => expect(within(list).getAllByTestId("ack-button").length).toBeGreaterThan(0));
    const count = (path: RegExp) => calls.filter((c) => c.method === "GET" && path.test(c.path)).length;
    const before = { state: count(/^\/simulations\/[^/]+$/), alerts: count(/^\/alerts$/) };
    await userEvent.click(within(list).getAllByTestId("ack-button")[0]!);
    await userEvent.click(await screen.findByTestId("ack-confirm"));
    await waitFor(() => expect(count(/^\/simulations\/[^/]+$/)).toBeGreaterThan(before.state)); // roster + summary counts
    await waitFor(() => expect(count(/^\/alerts$/)).toBeGreaterThan(before.alerts)); // session and patient alert lists
  });

  it("changes the replay speed through the backend", async () => {
    const calls: Call[] = [];
    mockApi({
      ...sessionRoutes(),
      "PUT /simulations/:id/speed": (c) => {
        calls.push(c);
        return { body: { ...simulation, speed: 5 } };
      },
    });
    render();
    await userEvent.selectOptions(await screen.findByLabelText("Speed"), "5");
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0]!.body).toEqual({ speed: 5 });
    await waitFor(() => expect(screen.getByLabelText("Speed")).toHaveValue("5"));
  });

  it("summarises risk from the session state and updates it when the clock moves", async () => {
    const later = {
      ...simulation,
      current_time: "2025-01-02T01:00:00",
      patients: simulation.patients.map((p) =>
        p.patient_id === "SYN-00003" ? { ...p, latest_prediction: { timestamp: "2025-01-02T01:00:00", probability: 0.4, risk_category: "high", above_threshold: true } } : p,
      ),
      alerts: { total: 8, unacknowledged: 8, by_risk_category: { high: 8 } },
    };
    mockApi({ ...sessionRoutes(), "POST /simulations/:id/step": { body: later } });
    render();
    await screen.findByTestId("risk-summary");
    expect(summary("total")).toHaveTextContent("5");
    expect(summary("high")).toHaveTextContent("2");
    expect(summary("moderate")).toHaveTextContent("0");
    expect(summary("low")).toHaveTextContent("3");
    expect(summary("not_scored")).toHaveTextContent("0");
    expect(summary("alerts")).toHaveTextContent("7");
    await userEvent.click(screen.getByTestId("sim-step"));
    await waitFor(() => expect(summary("high")).toHaveTextContent("3"));
    expect(summary("low")).toHaveTextContent("2");
    expect(summary("alerts")).toHaveTextContent("8");
    expect(screen.getByTestId("sim-time")).toHaveTextContent("2025-01-02 01:00");
  });

  it("counts patients without a revealed observation as not yet scored", async () => {
    const early = { ...simulation, patients: simulation.patients.map((p, i) => (i === 4 ? { ...p, status: "not_started", latest_prediction: null, latest_observation: null, n_revealed_observations: 0 } : p)) };
    mockApi({ ...sessionRoutes(), "GET /simulations/:id": { body: early } });
    render();
    await screen.findByTestId("risk-summary");
    expect(summary("not_scored")).toHaveTextContent("1");
    expect(summary("low")).toHaveTextContent("2");
    expect(within(roster()).getByText("Not yet scored")).toBeInTheDocument();
  });

  it("searches, filters and sorts the roster", async () => {
    mockApi(sessionRoutes());
    render("?patient=SYN-00004");
    await screen.findByTestId("roster");
    expect(rosterIds()).toEqual(["SYN-00004", "SYN-00001", "SYN-00005", "SYN-00002", "SYN-00003"]); // by risk, highest first
    await userEvent.type(screen.getByLabelText("Search patient ID"), "0000");
    expect(rosterIds()).toHaveLength(5);
    await userEvent.type(screen.getByLabelText("Search patient ID"), "2");
    expect(rosterIds()).toEqual(["SYN-00002"]);
    await userEvent.clear(screen.getByLabelText("Search patient ID"));
    await userEvent.selectOptions(screen.getByLabelText("Risk category"), "high");
    expect(rosterIds()).toEqual(["SYN-00004", "SYN-00001"]);
    await userEvent.selectOptions(screen.getByLabelText("Risk category"), "moderate");
    expect(screen.getByText("No patients match")).toBeInTheDocument();
    await userEvent.click(screen.getAllByRole("button", { name: "Clear filters" }).at(-1)!);
    expect(rosterIds()).toHaveLength(5);
    await userEvent.click(within(roster()).getByRole("button", { name: /patient/i }));
    expect(rosterIds()).toEqual(["SYN-00005", "SYN-00004", "SYN-00003", "SYN-00002", "SYN-00001"]); // first click sorts descending
    await userEvent.click(within(roster()).getByRole("button", { name: /patient/i }));
    expect(rosterIds()[0]).toBe("SYN-00001");
  });

  it("keeps the selected patient when filters hide it, and says so", async () => {
    mockApi(sessionRoutes());
    render("?patient=SYN-00003");
    await waitFor(() => expect(screen.getByTestId("patient-panel")).toHaveAttribute("data-patient", "SYN-00003"));
    await userEvent.selectOptions(screen.getByLabelText("Risk category"), "high");
    expect(screen.getByTestId("selection-hidden")).toHaveTextContent("SYN-00003");
    expect(screen.getByTestId("patient-panel")).toHaveAttribute("data-patient", "SYN-00003");
    await userEvent.click(within(roster()).getByRole("button", { name: /risk/i })); // re-sort
    expect(screen.getByTestId("patient-panel")).toHaveAttribute("data-patient", "SYN-00003");
    await userEvent.click(within(screen.getByTestId("selection-hidden")).getByRole("button", { name: "Clear filters" }));
    expect(screen.queryByTestId("selection-hidden")).toBeNull();
    expect(within(roster()).getByRole("row", { name: /Show SYN-00003/ })).toHaveAttribute("aria-current", "true");
  });

  it("selects the highest-risk patient on first arrival and records it in the URL", async () => {
    mockApi(sessionRoutes());
    const { router } = render();
    await waitFor(() => expect(screen.getByTestId("patient-panel")).toHaveAttribute("data-patient", "SYN-00004"));
    expect(router.state.location.search).toContain("patient=SYN-00004");
  });

  it("organises patient detail into keyboard-operable tabs", async () => {
    mockApi(sessionRoutes());
    render("?patient=SYN-00001");
    const list = await screen.findByRole("tablist", { name: "Views for SYN-00001" });
    const tabs = within(list).getAllByRole("tab");
    expect(tabs.map((t) => t.textContent)).toEqual(["Risk trend", "Vitals", "Laboratory", "Alerts, 4 open"]);
    expect(tabs[0]).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByRole("figure", { name: "Model risk over simulated time" })).toBeInTheDocument();
    act(() => tabs[0]!.focus());
    await userEvent.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "Vitals" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "Vitals" })).toHaveFocus();
    for (const name of ["Heart rate", "Respiratory rate", "Blood pressure", "Temperature", "Oxygen saturation"]) expect(screen.getByRole("figure", { name })).toBeInTheDocument();
    await userEvent.keyboard("{End}");
    expect(screen.getByRole("tab", { name: /Alerts/ })).toHaveAttribute("aria-selected", "true");
    // The chosen view persists when another patient is selected.
    await userEvent.click(within(roster()).getByRole("row", { name: /Show SYN-00004/ }));
    await waitFor(() => expect(screen.getByTestId("patient-panel")).toHaveAttribute("data-patient", "SYN-00004"));
    expect(screen.getByRole("tab", { name: /Alerts/ })).toHaveAttribute("aria-selected", "true");
  });

  it("shows unmeasured laboratory values as missing, never as a line, with a table alternative", async () => {
    const obs = { ...simObs, items: simObs.items.map((r) => ({ ...r, lactate: null })) };
    mockApi({ ...sessionRoutes(), "GET /simulations/:id/patients/:pid/observations": { body: obs } });
    render("?patient=SYN-00001");
    await userEvent.click(await screen.findByRole("tab", { name: "Laboratory" }));
    const lac = screen.getByRole("figure", { name: "Lactate" });
    expect(within(lac).getByTestId("chart-no-data")).toHaveTextContent("No lactate measurement revealed in this window.");
    expect(within(lac).queryByRole("button", { name: "Table" })).toBeNull();
    const wbc = screen.getByRole("figure", { name: "White cell count" });
    await userEvent.click(within(wbc).getByRole("button", { name: "Table" }));
    expect(within(wbc).getAllByText("not measured").length).toBeGreaterThan(0);
  });

  it("acknowledges a patient alert without presenting it as a change in risk", async () => {
    const acks: Call[] = [];
    mockApi({
      ...sessionRoutes(),
      "POST /alerts/:id/acknowledge": (c) => {
        acks.push(c);
        return { body: { ...openAlerts.items[0], acknowledged_at: "2026-12-25T10:00:00+00:00" } };
      },
    });
    render("?patient=SYN-00001");
    await userEvent.click(await screen.findByRole("tab", { name: /Alerts/ }));
    const panel = await screen.findByTestId("patient-alerts");
    expect(panel).toHaveTextContent("does not change the model's risk or the patient's condition");
    await userEvent.click(within(panel).getAllByTestId("patient-ack-button")[0]!);
    await userEvent.click(await screen.findByTestId("ack-confirm"));
    await waitFor(() => expect(acks).toHaveLength(1));
    expect(acks[0]!.path).toMatch(/^\/alerts\/\d+\/acknowledge$/);
  });

  it("opens a patient's alerts from the session alert list", async () => {
    mockApi(sessionRoutes());
    render("?patient=SYN-00004");
    const list = await screen.findByTestId("session-alerts");
    expect(within(list).getByTestId("session-alert-counts")).toHaveTextContent("7 raised · 7 open · 0 acknowledged");
    await userEvent.click(within(list).getAllByRole("button", { name: "Open SYN-00001's alerts" })[0]!);
    await waitFor(() => expect(screen.getByTestId("patient-panel")).toHaveAttribute("data-patient", "SYN-00001"));
    expect(screen.getByRole("tab", { name: /Alerts/ })).toHaveAttribute("aria-selected", "true");
  });

  it("switches between roster and patient views in single-pane mode, keeping the selection", async () => {
    mockApi(sessionRoutes());
    const { router } = render("?patient=SYN-00004");
    const ws = await screen.findByTestId("workspace");
    expect(ws).toHaveAttribute("data-pane", "roster");
    await userEvent.click(within(roster()).getByRole("row", { name: /Show SYN-00001/ }));
    await waitFor(() => expect(ws).toHaveAttribute("data-pane", "patient"));
    expect(router.state.location.search).toContain("pane=patient");
    await waitFor(() => expect(screen.getByRole("heading", { name: "SYN-00001" })).toHaveFocus());
    await userEvent.click(screen.getByTestId("back-to-patients"));
    await waitFor(() => expect(ws).toHaveAttribute("data-pane", "roster"));
    expect(router.state.location.search).toContain("patient=SYN-00001");
    expect(router.state.location.search).toContain(`session=${SID}`);
    await waitFor(() => expect(within(roster()).getByRole("row", { name: /Show SYN-00001/ })).toHaveFocus());
  });

  it("blocks overlapping actions: while the replay bar steps, every session control waits", async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const steps: Call[] = [];
    mockApi({
      ...sessionRoutes(),
      "POST /simulations/:id/step": async (c) => {
        steps.push(c);
        await gate;
        return { body: { ...simulation, current_time: "2025-01-02T01:00:00" } };
      },
    });
    render("?patient=SYN-00004&pane=patient");
    const bar = await screen.findByTestId("replay-bar");
    await userEvent.click(within(bar).getByTestId("bar-step"));
    await waitFor(() => expect(steps).toHaveLength(1));
    expect(steps[0]!.body).toEqual({ steps: 1 });
    for (const id of ["sim-resume", "sim-step", "sim-reset", "sim-delete", "bar-play"]) expect(screen.getByTestId(id)).toBeDisabled();
    expect(screen.getByLabelText("Speed")).toBeDisabled();
    release();
    await waitFor(() => expect(screen.getByTestId("sim-time")).toHaveTextContent("2025-01-02 01:00"));
    expect(screen.getByTestId("sim-resume")).toBeEnabled();
    expect(steps).toHaveLength(1);
  });

  it("starts with the create form and an empty state when there is no session", async () => {
    mockApi({ "GET /simulations": { body: { total: 0, limit: 50, offset: 0, items: [] } } });
    render();
    expect(await screen.findByRole("heading", { name: "Start your first monitoring session" })).toBeInTheDocument();
    expect(await screen.findByTestId("create-session")).toBeInTheDocument();
    expect(screen.queryByTestId("workspace")).toBeNull();
  });

  it("shows a recoverable error when the session cannot be loaded", async () => {
    let fail = true;
    mockApi({
      ...sessionRoutes(),
      "GET /simulations/:id": () => (fail ? { status: 503, body: { error: { code: "unavailable", message: "store busy" } } } : { body: simulation }),
    });
    render(`?session=${SID}`);
    const retry = await screen.findByRole("button", { name: /retry/i }, { timeout: 8000 });
    expect(screen.queryByTestId("workspace")).toBeNull();
    fail = false;
    await userEvent.click(retry);
    expect(await screen.findByTestId("workspace")).toBeInTheDocument();
  }, 15_000);
});

describe("Monitoring: long records", () => {
  it("fetches the newest page of observations when more than one page has been revealed", async () => {
    const page = (offset: number) => ({
      total: 230,
      limit: 200,
      offset,
      current_time: "2025-01-10T13:00:00",
      items: Array.from({ length: 200 }, (_, i) => ({ ...simObs.items[0]!, timestamp: new Date(Date.UTC(2025, 0, 1, offset + i)).toISOString().slice(0, 19) })),
    });
    const { calls } = mockApi({
      ...sessionRoutes({ current_time: "2025-01-10T13:00:00" }),
      "GET /simulations/:id/patients/:pid/observations": (c) => ({ body: page(Number(c.query.get("offset") ?? 0)) }),
    });
    render("?patient=SYN-00001");
    await userEvent.click(await screen.findByRole("tab", { name: "Vitals" }));
    await waitFor(() => expect(calls.some((c) => c.path.endsWith("/observations") && c.query.get("offset") === "30")).toBe(true));
    expect(await screen.findByText(/Showing the latest 200 of 230 revealed observations/)).toBeInTheDocument();
    // The 24 h window ends at the clock and has data in it (it was empty with the oldest page).
    expect(within(screen.getByRole("figure", { name: "Heart rate" })).queryByTestId("chart-no-data")).toBeNull();
  });
});

describe("Monitoring: reset confirmation", () => {
  it("cancelling the reset dialog sends nothing and keeps the session", async () => {
    const { calls } = mockApi({ ...sessionRoutes(), "POST /simulations/:id/reset": { body: simulation } });
    render();
    await userEvent.click(await screen.findByTestId("sim-reset"));
    const dialog = await screen.findByRole("dialog", { name: "Reset this session?" });
    expect(dialog).toHaveTextContent(/model, alert threshold, cooldown and speed are kept/);
    await userEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(calls.some((c) => c.path.endsWith("/reset"))).toBe(false);
  });
});
