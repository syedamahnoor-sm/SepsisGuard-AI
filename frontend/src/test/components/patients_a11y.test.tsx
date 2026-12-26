import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { RouterProvider } from "react-router";
import { describe, expect, it } from "vitest";

import { Providers } from "../../App";
import { Dialog, Tabs } from "../../components/ui/overlay";
import Patients from "../../pages/Patients";
import Predict from "../../pages/Predict";
import Settings from "../../pages/Settings";
import { createTestRouter } from "../../router";
import cohorts from "../fixtures/cohorts.json";
import { mockApi, renderWithApp, testClient, type Call } from "../utils";

const patientsPage = { total: 2, limit: 20, offset: 0, items: [
  { patient_id: "SYN-00001", age: 80, n_observations: 31, first_timestamp: "2025-01-01T00:00:00", last_timestamp: "2025-01-02T06:00:00" },
  { patient_id: "SYN-00002", age: 31, n_observations: 24, first_timestamp: "2025-01-01T00:00:00", last_timestamp: "2025-01-01T23:00:00" },
] };

describe("Patients", () => {
  it("searches and filters through the backend and opens a patient", async () => {
    const { calls } = mockApi({ "GET /patients": { body: patientsPage } });
    const { router } = renderWithApp(<Patients />, { path: "/app/patients", route: "/app/patients" });
    expect(await screen.findByText("SYN-00002")).toBeInTheDocument();
    await userEvent.type(screen.getByTestId("patient-search"), "0002");
    await userEvent.type(screen.getByLabelText("Min age"), "30");
    await userEvent.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() => {
      const last = calls.filter((c) => c.path === "/patients").pop()!;
      expect(last.query.get("q")).toBe("0002");
      expect(last.query.get("min_age")).toBe("30");
      expect(last.query.has("outcome")).toBe(false);
    });
    await userEvent.click(screen.getByRole("row", { name: /open SYN-00001/i }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/app/patients/SYN-00001"));
  });

  it("validates and submits cohort generation", async () => {
    let gen: Call | null = null;
    mockApi({
      "GET /patients": { body: patientsPage },
      "POST /cohorts/generate": (c) => {
        gen = c;
        return { body: cohorts.items[0] };
      },
    });
    renderWithApp(<Patients />, { path: "/app/patients", route: "/app/patients" });
    await userEvent.click(await screen.findByTestId("open-generate"));
    const n = screen.getByLabelText("Patients");
    await userEvent.clear(n);
    await userEvent.type(n, "9999");
    expect(await screen.findByText("Whole number 1–200")).toBeInTheDocument();
    expect(screen.getByTestId("generate-cohort")).toBeDisabled();
    await userEvent.clear(n);
    await userEvent.type(n, "12");
    await userEvent.click(screen.getByTestId("generate-cohort"));
    await waitFor(() => expect(gen).not.toBeNull());
    expect(gen!.body).toMatchObject({ n_patients: 12, hours: 48, seed: 7 });
  });
});

describe("Accessibility", () => {
  it.each([
    ["prediction", <Predict key="p" />],
    ["settings", <Settings key="s" />],
  ])("every form control on the %s page has an accessible name", async (_n, ui) => {
    mockApi();
    renderWithApp(ui);
    await screen.findByRole("heading", { level: 1 });
    await waitFor(() => expect(document.querySelectorAll("input, select, textarea").length).toBeGreaterThan(3));
    for (const el of document.querySelectorAll<HTMLElement>("input, select, textarea")) {
      const id = el.id;
      const labelled = (id && document.querySelector(`label[for="${CSS.escape(id)}"]`)) || el.getAttribute("aria-label") || el.closest("label");
      expect(labelled, `unlabelled ${el.outerHTML.slice(0, 80)}`).toBeTruthy();
    }
  });

  it("supports arrow-key navigation between tabs", async () => {
    function T() {
      const [v, setV] = useState<"a" | "b">("a");
      return (
        <Tabs label="demo" value={v} onChange={setV} tabs={[{ value: "a", label: "A" }, { value: "b", label: "B" }]}>
          <p>panel {v}</p>
        </Tabs>
      );
    }
    render(<T />);
    screen.getByRole("tab", { name: "A" }).focus();
    await userEvent.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "B" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "B" })).toHaveFocus();
    expect(screen.getByRole("tabpanel")).toHaveTextContent("panel b");
  });

  it("closes dialogs with Escape", async () => {
    function D() {
      const [open, setOpen] = useState(true);
      return (
        <Dialog open={open} onClose={() => setOpen(false)} title="Demo dialog">
          <p>body</p>
        </Dialog>
      );
    }
    render(<D />);
    expect(screen.getByRole("dialog", { name: "Demo dialog" })).toBeInTheDocument();
    screen.getByRole("dialog").dispatchEvent(new Event("cancel", { cancelable: true }));
    await waitFor(() => expect(screen.queryByText("body")).toBeNull());
  });

  it("provides a skip link and a labelled main landmark", async () => {
    mockApi();
    render(
      <Providers client={testClient()}>
        <RouterProvider router={createTestRouter("/app/about")} />
      </Providers>,
    );
    await screen.findByRole("heading", { level: 1, name: /about/i });
    expect(screen.getByRole("link", { name: "Skip to content" })).toHaveAttribute("href", "#main");
    expect(screen.getByRole("main")).toHaveAttribute("id", "main");
    expect(screen.getByRole("navigation", { name: "Main" })).toBeInTheDocument();
  });
});
