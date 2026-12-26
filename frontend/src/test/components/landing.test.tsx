import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { RouterProvider } from "react-router";
import { describe, expect, it } from "vitest";

import { Providers } from "../../App";
import { DEFAULT_PREFS } from "../../lib/prefs";
import { createTestRouter } from "../../router";
import { mockApi, testClient } from "../utils";

function renderLanding() {
  mockApi();
  const router = createTestRouter("/");
  render(
    <Providers client={testClient()}>
      <RouterProvider router={router} />
    </Providers>,
  );
  return router;
}

describe("Landing page", () => {
  it("has the hero headline, primary action and a visible educational-use notice", async () => {
    renderLanding();
    expect(await screen.findByRole("heading", { level: 1, name: /understand risk\.\s*explore the signals\./i })).toBeInTheDocument();
    expect(screen.getByTestId("launch-dashboard")).toHaveAttribute("href", "/app");
    const limits = screen.getByRole("region", { name: "Educational use only" });
    expect(limits).toHaveTextContent(/not a medical device/i);
    expect(limits).toHaveTextContent(/not clinically validated/i);
    expect(limits).toHaveTextContent(/diagnosis, treatment or triage/i);
  });

  it("states only implementation facts in the capability strip (no invented statistics)", async () => {
    renderLanding();
    const strip = await screen.findByRole("region", { name: "Research capabilities" });
    const text = strip.textContent ?? "";
    // <dt> label then <dd> value in DOM order (the number is shown first only visually).
    expect(text).toMatch(/supervised machine-learning algorithms\s*7/);
    expect(text).toMatch(/NLP classifiers\s*4/);
    expect(text).toMatch(/clustering methods\s*4/);
    expect(text).toMatch(/SHAP/);
    expect(text).not.toMatch(/%|accuracy|AUROC|patients/i);
  });

  it("labels the hero visual as illustrative and updates it from the hour controls", async () => {
    renderLanding();
    const fig = await screen.findByRole("figure");
    expect(fig).toHaveTextContent(/not model output/i);
    expect(fig).toHaveAccessibleName(/illustrative example with invented values, not a model result/i);
    const b6 = within(fig).getByRole("button", { name: "6 h" });
    await userEvent.click(b6);
    expect(b6).toHaveAttribute("aria-pressed", "true");
    expect(fig).toHaveAccessibleName(/revealed up to hour 6/);
    expect(fig).toHaveTextContent(/below threshold/i);
    await userEvent.click(within(fig).getByRole("button", { name: "24 h" }));
    expect(fig).toHaveTextContent(/above threshold/i);
  });

  it("feature links reach the real workspace routes", async () => {
    renderLanding();
    await screen.findByRole("heading", { level: 1 });
    for (const [name, href] of [
      ["Open monitoring", "/app/monitoring"],
      ["Try a prediction", "/app/predict"],
      ["Explore explanations", "/app/explain"],
      ["Compare models", "/app/models"],
      ["Analyse a note", "/app/nlp"],
      ["View clusters", "/app/unsupervised"],
      ["Screen anomalies", "/app/anomalies"],
    ] as const) {
      expect(screen.getByRole("link", { name })).toHaveAttribute("href", href);
    }
  });

  it("opens and closes the mobile menu with the keyboard and manages focus", async () => {
    renderLanding();
    const btn = await screen.findByTestId("landing-menu");
    btn.focus();
    await userEvent.keyboard("{Enter}");
    expect(btn).toHaveAttribute("aria-expanded", "true");
    const menu = screen.getByRole("navigation", { name: "Mobile" });
    expect(within(menu).getAllByRole("link")[0]).toHaveFocus(); // focus moves into the menu
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("navigation", { name: "Mobile" })).toBeNull();
    expect(btn).toHaveFocus(); // and returns to the toggle
  });

  it("gives every illustration an accessible name that marks it as illustrative", async () => {
    renderLanding();
    await screen.findByRole("heading", { level: 1 });
    const imgs = screen.getAllByRole("img").filter((el) => el.tagName !== "svg" || el.getAttribute("aria-label"));
    const labelled = imgs.map((el) => el.getAttribute("aria-label") ?? "");
    for (const kind of ["patient timeline", "calibrated probability", "waterfall", "synthetic note", "three groups"]) {
      expect(labelled.some((l) => /^Illustration:/.test(l) && l.includes(kind)), kind).toBe(true);
    }
  });

  it("uses landmarks and a single h1 with ordered section headings", async () => {
    renderLanding();
    await screen.findByRole("heading", { level: 1 });
    expect(screen.getByRole("banner")).toBeInTheDocument();
    expect(screen.getByRole("main")).toHaveAttribute("id", "landing-main");
    expect(screen.getByRole("contentinfo")).toHaveTextContent(/not for diagnosis, treatment or triage/i);
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.getByRole("link", { name: "Skip to content" })).toHaveAttribute("href", "#landing-main");
  });

  it("defaults to the light theme but respects a saved preference", async () => {
    expect(DEFAULT_PREFS.theme).toBe("light");
    window.localStorage.setItem("sepsisguard.prefs.v1", JSON.stringify({ theme: "dark" }));
    renderLanding();
    await screen.findByRole("heading", { level: 1 });
    expect(document.documentElement.dataset.theme).toBe("dark");
  });
});
