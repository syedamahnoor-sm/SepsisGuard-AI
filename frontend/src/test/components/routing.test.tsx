import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { RouterProvider } from "react-router";
import { describe, expect, it } from "vitest";

import { Providers } from "../../App";
import { createTestRouter } from "../../router";
import { mockApi, testClient } from "../utils";

function renderAt(path: string) {
  const router = createTestRouter(path);
  render(
    <Providers client={testClient()}>
      <RouterProvider router={router} />
    </Providers>,
  );
  return router;
}

describe("routing and app shell", () => {
  it("goes from the landing page to the dashboard", async () => {
    mockApi();
    const router = renderAt("/");
    expect(await screen.findByRole("heading", { level: 1, name: /understand risk\.\s*explore the signals\./i })).toBeInTheDocument();
    await userEvent.click(screen.getByTestId("launch-dashboard"));
    expect(await screen.findByRole("heading", { level: 1, name: "Overview" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/app");
  });

  it("shows the persistent disclaimer, breadcrumbs and backend status", async () => {
    mockApi();
    renderAt("/app/methodology");
    expect(await screen.findByRole("heading", { level: 1, name: "Methodology" })).toBeInTheDocument();
    expect(screen.getByTestId("disclaimer")).toHaveTextContent(/synthetic data only/i);
    expect(screen.getByRole("navigation", { name: "Breadcrumb" })).toHaveTextContent("Methodology");
    await waitFor(() => expect(screen.getByTestId("connection-indicator")).toHaveAttribute("data-status", "ready"));
    expect(screen.getByRole("status", { name: "" })).toHaveTextContent("Backend ready");
  });

  it("renders a not-found page for unknown routes", async () => {
    mockApi();
    renderAt("/app/nope");
    expect(await screen.findByRole("heading", { name: "Page not found" })).toBeInTheDocument();
  });

  it("toggles the theme and opens the mobile navigation dialog", async () => {
    mockApi();
    renderAt("/app/about");
    await screen.findByRole("heading", { level: 1, name: /about/i });
    await userEvent.click(screen.getByTestId("theme-toggle"));
    expect(["dark", "light"]).toContain(document.documentElement.dataset.theme);
    const before = document.documentElement.dataset.theme;
    await userEvent.click(screen.getByTestId("theme-toggle"));
    expect(document.documentElement.dataset.theme).not.toBe(before);
    await userEvent.click(screen.getByTestId("mobile-nav-button"));
    const dialog = await screen.findByRole("dialog", { name: "Navigation" });
    expect(dialog).toBeInTheDocument();
  });

  it("indicates an unreachable backend", async () => {
    const { fetchMock } = mockApi();
    fetchMock.mockImplementation(async () => Promise.reject(new TypeError("Failed to fetch")));
    renderAt("/app/about");
    await waitFor(() => expect(screen.getByTestId("connection-indicator")).toHaveAttribute("data-status", "offline"), { timeout: 4000 });
  });
});
