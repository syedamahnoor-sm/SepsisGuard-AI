/**
 * Phase 8.3 captures: Overview (first launch, live session, revealed observations, alerts),
 * the application shell (expanded, collapsed, mobile drawer) and loading/error states,
 * in light and dark. Runs against the isolated copy of the bootstrap data that
 * e2e/start-backend.sh creates for every Playwright run; outputs/app is never touched.
 *   SG_PHASE=before|after npx playwright test e2e/phase83.spec.ts --project=desktop
 */
import type { APIRequestContext, Page } from "@playwright/test";

import { expect, settle, test } from "./fixtures";

const PHASE = process.env.SG_PHASE ?? "after";
const DIR = `../docs/screenshots/phase8.3/${PHASE}`;
const API = "/api/v1";
const THEMES = ["light", "dark"] as const;

test.describe.configure({ mode: "serial" });

async function setTheme(page: Page, theme: string, extra: Record<string, unknown> = {}) {
  await page.addInitScript(
    ([t, e]) => {
      const k = "sepsisguard.prefs.v1";
      const p = JSON.parse(window.localStorage.getItem(k) ?? "{}");
      window.localStorage.setItem(k, JSON.stringify({ ...p, theme: t, ...(e as object) }));
    },
    [theme, extra] as const,
  );
}

async function deleteAllSessions(req: APIRequestContext) {
  const list = await (await req.get(`${API}/simulations?limit=50`)).json();
  for (const s of list.items) expect((await req.delete(`${API}/simulations/${s.session_id}`)).ok()).toBe(true);
}

async function shoot(page: Page, name: string, full = true) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  if (PHASE === "before") { if (overflow > 0) test.info().annotations.push({ type: "overflow", description: `${name}: ${overflow}px` }); }
  else expect(overflow, `horizontal overflow in ${name}`).toBeLessThanOrEqual(0);
  await page.screenshot({ path: `${DIR}/${name}.png` });
  if (full) await page.screenshot({ path: `${DIR}/${name}-full.png`, fullPage: true });
}

async function overviewAt(page: Page, w: number, h = 900) {
  await page.setViewportSize({ width: w, height: h });
  await page.goto("/app");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await settle(page);
}

test("overview: first launch with no monitoring session", async ({ page }) => {
  test.setTimeout(240_000);
  await deleteAllSessions(page.request);
  for (const theme of THEMES) {
    await setTheme(page, theme);
    for (const w of [1920, 1440, 1024, 768, 390]) {
      await overviewAt(page, w, w === 390 ? 844 : 900);
      await shoot(page, `overview-empty-${w}-${theme}`, w === 1440 || w === 390);
    }
  }
});

test("overview: live session, revealed observations and alerts", async ({ page }) => {
  test.setTimeout(300_000);
  const req = page.request;
  await deleteAllSessions(req);
  const cohorts = await (await req.get(`${API}/cohorts?limit=10`)).json();
  const limits = await (await req.get(`${API}/limits`)).json();
  const created = await req.post(`${API}/simulations`, {
    data: { cohort_id: cohorts.items[0].cohort_id, n_patients: limits.limits.max_session_patients, step_hours: 1, speed: 1, cooldown_hours: 6 },
  });
  expect(created.ok()).toBe(true);
  const sid = (await created.json()).session_id as string;

  for (const theme of THEMES) {
    await setTheme(page, theme);
    await overviewAt(page, 1440);
    await shoot(page, `overview-session-start-1440-${theme}`);
  }

  // Reveal 12 simulated hours.
  expect((await req.post(`${API}/simulations/${sid}/step`, { data: { steps: 12 } })).ok()).toBe(true);
  for (const theme of THEMES) {
    await setTheme(page, theme);
    await overviewAt(page, 1440);
    await shoot(page, `overview-revealed-1440-${theme}`);
  }

  // Keep stepping until the model raises at least one alert (bounded).
  let total = 0;
  for (let i = 0; i < 6 && total === 0; i++) {
    const st = await (await req.post(`${API}/simulations/${sid}/step`, { data: { steps: 6 } })).json();
    total = st.alerts?.total ?? 0;
  }
  test.info().annotations.push({ type: "alerts", description: String(total) });
  for (const theme of THEMES) {
    await setTheme(page, theme);
    for (const w of [1920, 1440, 1024, 768, 390]) {
      await overviewAt(page, w, w === 390 ? 844 : 900);
      await shoot(page, `overview-alerts-${w}-${theme}`, w === 1440 || w === 390);
    }
  }
});

test("shell: expanded, collapsed and mobile navigation", async ({ page }) => {
  test.setTimeout(180_000);
  for (const theme of THEMES) {
    await setTheme(page, theme, { sidebarCollapsed: false });
    await overviewAt(page, 1440);
    await page.screenshot({ path: `${DIR}/shell-expanded-${theme}.png`, clip: { x: 0, y: 0, width: 720, height: 900 } });
    await setTheme(page, theme, { sidebarCollapsed: true });
    await overviewAt(page, 1440);
    // Hover a collapsed item to show its tooltip (if any).
    await page.getByRole("navigation", { name: "Main" }).getByRole("link").nth(1).hover();
    await page.waitForTimeout(400);
    await page.screenshot({ path: `${DIR}/shell-collapsed-${theme}.png`, clip: { x: 0, y: 0, width: 720, height: 900 } });
    await setTheme(page, theme, { sidebarCollapsed: false });
    await overviewAt(page, 390, 844);
    await page.getByTestId("mobile-nav-button").click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await page.waitForTimeout(300);
    await page.screenshot({ path: `${DIR}/shell-mobile-nav-${theme}.png` });
    await page.keyboard.press("Escape");
  }
});

test("overview: loading and error states", async ({ page, allowFailures }) => {
  allowFailures(/dashboard\/summary|500|Internal Server Error/i);
  for (const theme of THEMES) {
    await setTheme(page, theme);
    await page.setViewportSize({ width: 1440, height: 900 });
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    await page.route("**/api/v1/dashboard/summary*", async (route) => {
      await gate;
      await route.continue().catch(() => undefined);
    });
    await page.goto("/app");
    await page.waitForTimeout(600);
    await page.screenshot({ path: `${DIR}/overview-loading-${theme}.png` });
    release();
    await settle(page);
    await page.unrouteAll({ behavior: "ignoreErrors" });

    await page.route("**/api/v1/dashboard/summary*", (route) =>
      route.fulfill({
        status: 500,
        contentType: "application/json",
        body: JSON.stringify({ error: { code: "internal_error", message: "Simulated failure for the error-state capture.", request_id: "e2e-capture" } }),
      }),
    );
    await page.goto("/app");
    await expect(page.getByRole("alert").first()).toBeVisible({ timeout: 30_000 });
    await page.screenshot({ path: `${DIR}/overview-error-${theme}.png` });
    await page.unrouteAll({ behavior: "ignoreErrors" });
  }
});

test("overview: create a session from the UI and render real backend data without future values", async ({ page }) => {
  test.setTimeout(180_000);
  const req = page.request;
  await deleteAllSessions(req);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/app");
  await settle(page);
  await expect(page.getByTestId("onboarding")).toBeVisible();
  expect((await (await req.get(`${API}/simulations`)).json()).total).toBe(0); // nothing auto-created
  await page.getByTestId("qs-patients").fill("8");
  await page.getByTestId("qs-create").click();
  await expect(page.getByText("Monitoring session created")).toBeVisible();
  const panel = page.getByTestId("session-panel");
  await expect(panel).toBeVisible();
  await expect(page).toHaveURL(/\?session=sim-/);
  const sid = new URL(page.url()).searchParams.get("session")!;
  await expect(page.getByTestId("risk-value-not_yet_observed")).toHaveText("8");
  await expect(page.getByTestId("session-clock")).toHaveText("Not started");

  // Reveal three steps through the Overview control and compare with the API.
  for (let i = 0; i < 3; i++) {
    await page.getByTestId("ov-step").click();
    await expect(page.getByTestId("ov-step")).toBeEnabled();
  }
  await settle(page);
  const summary = await (await req.get(`${API}/dashboard/summary?session_id=${sid}`)).json();
  const now: string = summary.session.current_time;
  expect(now).not.toBeNull();
  await expect(page.getByTestId("session-clock")).toHaveText(now.slice(0, 16).replace("T", " "));
  for (const [k, v] of Object.entries(summary.risk_distribution.counts as Record<string, number>)) {
    await expect(page.getByTestId(`risk-value-${k}`)).toHaveText(String(v));
  }
  // Every observation shown is at or before the simulated clock.
  for (const o of summary.recent_observations as { timestamp: string }[]) expect(o.timestamp <= now).toBe(true);
  const times = await page.getByRole("region", { name: "Latest revealed observations" }).locator("tbody tr td:nth-child(2)").allTextContents();
  expect(times.length).toBe(summary.recent_observations.length);
  // Displayed as DD/MM HH:mm; each must equal a revealed timestamp from the API.
  const fmt = (iso: string) => `${iso.slice(8, 10)}/${iso.slice(5, 7)} ${iso.slice(11, 16)}`;
  const allowed = new Set((summary.recent_observations as { timestamp: string }[]).map((o) => fmt(o.timestamp)));
  for (const t of times) expect(allowed.has(t.trim())).toBe(true);
  // Patient links stay inside the clock-bounded monitoring view.
  const href = await page.getByRole("region", { name: "Latest revealed observations" }).getByRole("link").first().getAttribute("href");
  expect(href).toMatch(new RegExp(`^/app/monitoring\\?session=${sid}&patient=SYN-\\d{5}$`));
  await deleteAllSessions(req);
});
