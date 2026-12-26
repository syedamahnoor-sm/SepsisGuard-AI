import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { RouterProvider } from "react-router";
import { afterEach, describe, expect, it } from "vitest";

import { Providers } from "../../App";
import { DISCLAIMER } from "../../components/layout/AppShell";
import { NAV } from "../../components/layout/nav";
import { createTestRouter } from "../../router";
import { mockApi, testClient } from "../utils";

const KEY = "sepsisguard.prefs.v1";

function renderAt(path: string) {
  const router = createTestRouter(path);
  render(
    <Providers client={testClient()}>
      <RouterProvider router={router} />
    </Providers>,
  );
  return router;
}

afterEach(() => window.localStorage.clear());

describe("application shell", () => {
  it("groups navigation into workspace, AI & analytics, research and preferences, all real routes", async () => {
    mockApi();
    renderAt("/app/about");
    await screen.findByRole("heading", { level: 1, name: /about/i });
    expect(NAV.map((g) => g.label)).toEqual(["Workspace", "AI & analytics", "Research", "Preferences"]);
    const nav = screen.getByRole("navigation", { name: "Main" });
    const links = within(nav).getAllByRole("link");
    expect(links.map((l) => l.getAttribute("href"))).toEqual(NAV.flatMap((g) => g.items.map((i) => i.to)));
    expect(within(nav).getByRole("link", { name: "About" })).toHaveAttribute("aria-current", "page");
  });

  it("keeps the educational-use notice visible in the top bar and footer on every page", async () => {
    mockApi();
    renderAt("/app/methodology");
    await screen.findByRole("heading", { level: 1, name: "Methodology" });
    const note = screen.getByTestId("disclaimer");
    expect(note).toHaveAttribute("role", "note");
    expect(note).toHaveTextContent(DISCLAIMER);
    expect(screen.getByTestId("footer-disclaimer")).toHaveTextContent(/not a medical device and not clinically validated; do not use for diagnosis, treatment or triage/i);
  });

  it("offers a clear way back to the project home page", async () => {
    mockApi();
    const router = renderAt("/app/methodology");
    await screen.findByRole("heading", { level: 1, name: "Methodology" });
    await userEvent.click(screen.getByRole("link", { name: "Project home" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/"));
  });

  it("collapses the sidebar, keeps names for assistive tech and shows tooltips on hover and focus", async () => {
    mockApi();
    renderAt("/app/methodology");
    await screen.findByRole("heading", { level: 1, name: "Methodology" });
    await userEvent.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    const toggle = screen.getByRole("button", { name: "Expand sidebar" });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(JSON.parse(window.localStorage.getItem(KEY) ?? "{}").sidebarCollapsed).toBe(true);
    const nav = screen.getByRole("navigation", { name: "Main" });
    const alerts = within(nav).getByRole("link", { name: "Alerts" });
    expect(screen.queryByTestId("nav-tooltip")).toBeNull();
    fireEvent.mouseEnter(alerts);
    expect(screen.getByTestId("nav-tooltip")).toHaveTextContent("Alerts");
    expect(screen.getByTestId("nav-tooltip")).toHaveAttribute("aria-hidden", "true");
    fireEvent.mouseLeave(alerts);
    expect(screen.queryByTestId("nav-tooltip")).toBeNull();
    act(() => alerts.focus());
    expect(screen.getByTestId("nav-tooltip")).toHaveTextContent("Alerts");
    expect(screen.getByRole("link", { name: "Project home page" })).toHaveAttribute("href", "/");
  });

  it("shows no tooltips when the sidebar is expanded", async () => {
    mockApi();
    renderAt("/app/methodology");
    await screen.findByRole("heading", { level: 1, name: "Methodology" });
    fireEvent.mouseEnter(within(screen.getByRole("navigation", { name: "Main" })).getByRole("link", { name: "Alerts" }));
    expect(screen.queryByTestId("nav-tooltip")).toBeNull();
  });

  it("mobile drawer navigates and closes", async () => {
    mockApi();
    const router = renderAt("/app/about");
    await screen.findByRole("heading", { level: 1, name: /about/i });
    await userEvent.click(screen.getByTestId("mobile-nav-button"));
    const dialog = await screen.findByRole("dialog", { name: "Navigation" });
    await userEvent.click(within(dialog).getByRole("link", { name: "Clinical NLP" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/app/nlp"));
  });

  it("shows one backend status and the selected model in the header", async () => {
    mockApi();
    renderAt("/app/about");
    await screen.findByRole("heading", { level: 1, name: /about/i });
    await waitFor(() => expect(screen.getAllByTestId("connection-indicator")).toHaveLength(1));
    expect(await screen.findByRole("link", { name: /4 of 4 models available, selected xgb-demo/i })).toHaveAttribute("href", "/app/models");
  });
});
