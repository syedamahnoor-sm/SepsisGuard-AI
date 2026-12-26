/**
 * Phase 8.6: the risk prediction workspace against the real local backend and its synthetic
 * cohorts (no mocks). Displayed numbers are checked against the backend's own responses.
 * Captures go to docs/screenshots/phase8.6/.
 */
import type { APIRequestContext, Page } from "@playwright/test";

import { expect, settle, test } from "./fixtures";

const DIR = "../docs/screenshots/phase8.6";
const API = "/api/v1";
const THEMES = ["light", "dark"] as const;
const WIDTHS = [320, 360, 390, 768, 1024, 1280, 1440, 1920];

test.describe.configure({ mode: "serial" });

async function setPrefs(page: Page, extra: Record<string, unknown>) {
  await page.addInitScript((e) => {
    const k = "sepsisguard.prefs.v1";
    const p = JSON.parse(window.localStorage.getItem(k) ?? "{}");
    window.localStorage.setItem(k, JSON.stringify({ ...p, ...e }));
  }, extra);
}
const overflowX = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

/** Full-page capture with the viewport as tall as the page, so sticky bars sit where they belong. */
async function shoot(page: Page, name: string) {
  await settle(page);
  const vp = page.viewportSize()!;
  const h = await page.evaluate(() => document.documentElement.scrollHeight);
  await page.setViewportSize({ width: vp.width, height: Math.min(h, 6000) });
  await page.evaluate(() => window.scrollTo(0, 0));
  await settle(page);
  await page.screenshot({ path: `${DIR}/${name}.png` });
  await page.setViewportSize(vp);
}

// Safe: browser tests always run against a fresh copy of the data (e2e/start-backend.sh,
// reuseExistingServer: false), never a developer database.
async function deleteAllSessions(req: APIRequestContext) {
  const list = await (await req.get(`${API}/simulations?limit=50`)).json();
  for (const s of list.items) expect((await req.delete(`${API}/simulations/${s.session_id}`)).ok()).toBe(true);
}
async function makeSession(req: APIRequestContext, hours: number) {
  const cohorts = await (await req.get(`${API}/cohorts?limit=5`)).json();
  const res = await req.post(`${API}/simulations`, { data: { cohort_id: cohorts.items[0].cohort_id, n_patients: 8, step_hours: 1, speed: 1, cooldown_hours: 6 } });
  expect(res.ok()).toBe(true);
  const sid = (await res.json()).session_id as string;
  for (let left = hours; left > 0; left -= 24) expect((await req.post(`${API}/simulations/${sid}/step`, { data: { steps: Math.min(24, left) } })).ok()).toBe(true);
  return sid;
}
const pctText = (p: number) => `${(p * 100).toFixed(1)}%`;

async function predictAndCheck(page: Page, path: "/predict" | "/predict/history") {
  const [res] = await Promise.all([page.waitForResponse((r) => r.url().endsWith(`${API}${path}`) && r.request().method() === "POST"), page.getByTestId("predict-submit").click()]);
  expect(res.ok()).toBe(true);
  const body = await res.json();
  const last = body.result.predictions.at(-1);
  const result = page.getByTestId("prediction-result");
  await expect(result).toHaveAttribute("data-stale", "false");
  // The display is the backend's own numbers: probability, category, threshold.
  await expect(page.getByTestId("prediction-probability")).toHaveText(pctText(last.probability));
  const cat = last.risk_category === "high" ? "High" : last.risk_category === "moderate" ? "Moderate" : "Low";
  await expect(result.getByText(new RegExp(`^${cat}\\s*model risk$`)).first()).toBeVisible();
  await expect(page.getByTestId("risk-scale-marker")).toHaveAttribute("data-value", String(last.probability));
  await expect(page.getByTestId("risk-scale-threshold")).toHaveAttribute("data-value", String(body.model.threshold));
  await expect(page.getByTestId("predict-announcer")).toHaveText(new RegExp(`^Prediction complete: ${pctText(last.probability).replace(".", "\\.")}`));
  return { req: res.request().postDataJSON(), body };
}

test("desktop: stored patient, result and explanation in both themes", async ({ page }) => {
  test.setTimeout(300_000);
  for (const theme of THEMES) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/app/predict");
    await settle(page);
    await expect(page.getByTestId("state-ready")).toBeVisible();
    await expect(page.getByTestId("model-option-xgb-demo").getByTestId("model-metrics")).toContainText("Validation AUROC");
    await shoot(page, `initial-1440-${theme}`);

    await page.getByTestId("predict-patient").selectOption({ index: 2 });
    await page.getByTestId("predict-hour").fill("20");
    await expect(page.getByTestId("state-ready")).toContainText("first 21 of");
    if (theme === "light") await shoot(page, "patient-selection-1440-light");

    const { req } = await predictAndCheck(page, "/predict/history");
    expect(req.observations).toHaveLength(21); // hour 20 = the first 21 rows, nothing later
    await shoot(page, `result-1440-${theme}`);

    await page.getByTestId("explain-prediction").click();
    const ex = page.getByTestId("explanation");
    await expect(ex).toBeVisible({ timeout: 120_000 });
    await expect(ex).toContainText("Base value");
    await expect(page.getByTestId("explain-scale")).toContainText("log-odds");
    await expect(ex).not.toContainText(/percentage points? (higher|lower|increase)/i);
    await page.getByTestId("explain-preview").scrollIntoViewIfNeeded();
    await settle(page);
    await page.getByTestId("explain-preview").screenshot({ path: `${DIR}/explanation-preview-${theme}.png` });

    // Changing the inputs marks the result out of date rather than presenting it as current.
    await page.getByTestId("predict-hour").fill("10");
    await expect(page.getByTestId("result-stale")).toBeVisible();
    await expect(page.getByTestId("prediction-result")).toHaveAttribute("data-stale", "true");
    if (theme === "light") await shoot(page, "stale-result-1440-light");
    await page.getByTestId("predict-hour").fill("20");
    await expect(page.getByTestId("prediction-result")).toHaveAttribute("data-stale", "false");

    if (theme === "light") {
      await page.getByTestId("open-explain-workspace").click();
      await expect(page).toHaveURL(/\/app\/explain$/);
      await expect(page.getByTestId("explain-handoff")).toBeVisible();
      await expect(page.getByTestId("explanation")).toBeVisible();
      await shoot(page, "explainability-handoff-1440-light");
    }
  }
});

test("custom observation: example, validation error, missing measurements", async ({ page }) => {
  test.setTimeout(180_000);
  for (const theme of THEMES) {
    await setPrefs(page, { theme });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/app/predict?source=custom");
    await settle(page);
    await expect(page.getByTestId("state-missing")).toContainText("Ready, but nothing is measured");
    if (theme === "light") await shoot(page, "missing-measurements-1440-light");
    await page.getByRole("button", { name: "Fill synthetic example" }).click();
    await shoot(page, `custom-form-1440-${theme}`);
    const { req } = await predictAndCheck(page, "/predict");
    expect(req.observation.wbc_count).toBeNull(); // blank stays missing
    await expect(page.getByText("Limited historical context")).toBeVisible();
    if (theme === "light") {
      await shoot(page, "custom-result-1440-light");
      await page.getByLabel(/Heart rate/).fill("400");
      await page.getByTestId("predict-submit").click();
      await expect(page.getByTestId("form-errors")).toContainText("Heart rate");
      await expect(page.getByLabel(/Heart rate/)).toBeFocused();
      await expect(page.getByText("Accepted range 20–250")).toBeVisible();
      await shoot(page, "validation-error-1440-light");
    }
  }
});

test("monitoring session: only revealed observations are sent; nothing revealed is a missing state", async ({ page }) => {
  test.setTimeout(240_000);
  await deleteAllSessions(page.request);
  const sid = await makeSession(page.request, 18);
  const state = await (await page.request.get(`${API}/simulations/${sid}`)).json();
  await setPrefs(page, { theme: "light" });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/app/predict?source=session");
  await settle(page);
  await expect(page.getByTestId("predict-session-clock")).toContainText(state.current_time.slice(0, 10));
  const { req } = await predictAndCheck(page, "/predict/history");
  expect(req.observations.length).toBeGreaterThan(0);
  for (const o of req.observations) expect(o.timestamp <= state.current_time).toBe(true);
  await shoot(page, "session-result-1440-light");

  // A fresh session has revealed nothing: no prediction can be made.
  await deleteAllSessions(page.request);
  await makeSession(page.request, 0);
  await page.goto("/app/predict?source=session");
  await settle(page);
  await expect(page.getByTestId("state-missing")).toContainText("No observations of");
  await expect(page.getByTestId("predict-submit")).toBeDisabled();
  await shoot(page, "missing-session-observations-1440-light");
  await deleteAllSessions(page.request);
});

test("mobile and tablet layouts in both themes", async ({ page }) => {
  test.setTimeout(240_000);
  for (const theme of THEMES) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/app/predict?source=custom");
    await settle(page);
    await page.getByRole("button", { name: "Fill synthetic example" }).click();
    await shoot(page, `mobile-input-390-${theme}`);
    await page.getByTestId("predict-submit").click();
    await expect(page.getByTestId("prediction-result")).toBeVisible();
    // Focus moves to the result heading, so keyboard and screen-reader users land on it.
    await expect(page.getByRole("heading", { name: "Model-estimated risk" })).toBeFocused();
    expect(await overflowX(page)).toBeLessThanOrEqual(0);
    await shoot(page, `mobile-result-390-${theme}`);
  }
  for (const w of [768, 1024]) {
    await setPrefs(page, { theme: "light" });
    await page.setViewportSize({ width: w, height: 1000 });
    await page.goto("/app/predict");
    await settle(page);
    await page.getByTestId("predict-submit").click();
    await expect(page.getByTestId("prediction-result")).toBeVisible();
    await shoot(page, `tablet-${w}-light`);
  }
});

test("no horizontal page scroll at any width, theme or sidebar state, before and after a result", async ({ page }) => {
  test.setTimeout(420_000);
  const bad: string[] = [];
  for (const theme of THEMES) {
    for (const collapsed of [false, true]) {
      await setPrefs(page, { theme, sidebarCollapsed: collapsed });
      for (const w of WIDTHS) {
        if (collapsed && w < 1024) continue; // the collapsed rail exists only on desktop widths
        await page.setViewportSize({ width: w, height: 900 });
        await page.goto("/app/predict");
        await settle(page);
        let o = await overflowX(page);
        if (o > 0) bad.push(`${theme} ${collapsed ? "collapsed" : "expanded"} ${w} ready: ${o}px`);
        await page.getByTestId("predict-submit").click();
        await expect(page.getByTestId("prediction-result")).toBeVisible();
        await settle(page);
        o = await overflowX(page);
        if (o > 0) bad.push(`${theme} ${collapsed ? "collapsed" : "expanded"} ${w} result: ${o}px`);
        if (theme === "light" && collapsed && w === 1280) await shoot(page, "collapsed-sidebar-1280-light");
      }
    }
  }
  expect(bad).toEqual([]);
});

test("keyboard: choose a source and model with arrow keys and predict with Enter", async ({ page }) => {
  await setPrefs(page, { theme: "light" });
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/app/predict");
  await settle(page);
  await page.getByRole("radio", { name: "Synthetic patient" }).focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("radio", { name: "Monitoring session" })).toBeChecked();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("radio", { name: "Custom observation" })).toBeChecked();
  await expect(page).toHaveURL(/source=custom/);
  await page.getByRole("radio", { name: /XGBoost/ }).focus();
  await page.keyboard.press("ArrowUp");
  await expect(page.getByRole("radio", { name: /Random forest/ })).toBeChecked();
  await page.getByLabel(/Heart rate/).fill("101");
  await page.getByLabel(/Heart rate/).press("Enter");
  await expect(page.getByTestId("prediction-result")).toBeVisible();
  await expect(page.getByTestId("result-facts")).toContainText("rf-demo");
  await expect(page.getByTestId("predict-announcer")).toHaveText(/^Prediction complete/);
});

test("monitoring reset asks first and spells out what it deletes", async ({ page }) => {
  test.setTimeout(180_000);
  await deleteAllSessions(page.request);
  const sid = await makeSession(page.request, 30);
  const before = await (await page.request.get(`${API}/simulations/${sid}`)).json();
  await setPrefs(page, { theme: "light" });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/app/monitoring?session=${sid}`);
  await settle(page);
  await page.getByTestId("sim-reset").click();
  const dialog = page.getByRole("dialog", { name: "Reset this session?" });
  await expect(dialog).toBeVisible();
  const n = before.alerts.total as number;
  await expect(page.getByTestId("reset-consequences")).toContainText(n > 0 ? `All ${n} alert` : "no alerts yet");
  await settle(page);
  await page.screenshot({ path: `${DIR}/monitoring-reset-confirm-1440-light.png` });
  await dialog.getByRole("button", { name: "Cancel" }).click();
  expect((await (await page.request.get(`${API}/simulations/${sid}`)).json()).current_time).toBe(before.current_time);
  await page.getByTestId("sim-reset").click();
  await page.getByTestId("sim-reset-confirm").click();
  await expect(page.getByTestId("sim-time")).toContainText("not started");
  const after = await (await page.request.get(`${API}/simulations/${sid}`)).json();
  expect(after.alerts.total ?? 0).toBe(0);
  await deleteAllSessions(page.request);
});
