import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import Alerts from "../../pages/Alerts";
import alerts from "../fixtures/alerts.json";
import { mockApi, renderWithApp, type Call } from "../utils";

const open = { ...alerts, items: alerts.items.map((a) => ({ ...a, acknowledged_at: null, acknowledged_note: null })) };

describe("Alerts", () => {
  it("lists alerts with probability, threshold and version, and acknowledges with a note", async () => {
    let ack: Call | null = null;
    mockApi({
      "GET /alerts": { body: open },
      "POST /alerts/:id/acknowledge": (c) => {
        ack = c;
        return { body: { ...open.items[0], acknowledged_at: "2026-12-22T19:00:00+00:00", acknowledged_note: "seen" } };
      },
    });
    renderWithApp(<Alerts />, { path: "/app/alerts", route: "/app/alerts" });
    const first = open.items[0]!;
    expect(await screen.findAllByText(first.patient_id)).not.toHaveLength(0);
    expect(screen.getAllByText(new RegExp(first.model_version)).length).toBeGreaterThan(0);
    await userEvent.click(screen.getAllByTestId("ack-button")[0]!);
    const dialog = await screen.findByRole("dialog", { name: "Acknowledge alert" });
    expect(dialog).toHaveTextContent(/no notification is sent/i);
    await userEvent.type(screen.getByLabelText(/note/i), "seen");
    await userEvent.click(screen.getByTestId("ack-confirm"));
    await waitFor(() => expect(ack).not.toBeNull());
    expect(ack!.path).toBe(`/alerts/${first.alert_id}/acknowledge`);
    expect(ack!.body).toEqual({ note: "seen" });
    expect(await screen.findByText(/acknowledged/i, { selector: "p" })).toBeInTheDocument(); // toast
  });

  it("passes filters to the backend", async () => {
    const { calls } = mockApi({ "GET /alerts": { body: open } });
    renderWithApp(<Alerts />, { path: "/app/alerts", route: "/app/alerts" });
    await userEvent.selectOptions(await screen.findByTestId("severity-filter"), "high");
    await userEvent.selectOptions(screen.getByTestId("state-filter"), "open");
    await waitFor(() => {
      const last = calls.filter((c) => c.path === "/alerts").pop()!;
      expect(last.query.get("risk_category")).toBe("high");
      expect(last.query.get("acknowledged")).toBe("false");
    });
  });
});
