/**
 * Phase 8.5: the patient monitoring workspace against the real local backend and its
 * synthetic cohorts (no mocks). Sessions use the model's own alert threshold.
 * Captures go to docs/screenshots/phase8.5/.
 */
import type { APIRequestContext, Page } from "@playwright/test";

import { expect, settle, test } from "./fixtures";

const DIR = "../docs/screenshots/phase8.5";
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

// Safe: browser tests always run against a fresh copy of the data (e2e/start-backend.sh,
// reuseExistingServer: false), never a developer database.
async function deleteAllSessions(req: APIRequestContext) {
  const list = await (await req.get(`${API}/simulations?limit=50`)).json();
  for (const s of list.items) expect((await req.delete(`${API}/simulations/${s.session_id}`)).ok()).toBe(true);
}

/** A real session over the first stored cohort, stepped to `hours` revealed hours. */
async function makeSession(req: APIRequestContext, hours = 30) {
  const cohorts = await (await req.get(`${API}/cohorts?limit=5`)).json();
  const res = await req.post(`${API}/simulations`, {
    data: { cohort_id: cohorts.items[0].cohort_id, n_patients: 20, step_hours: 1, speed: 1, cooldown_hours: 6 },
  });
  expect(res.ok()).toBe(true);
  const sid = (await res.json()).session_id as string;
  for (let left = hours; left > 0; left -= 24) expect((await req.post(`${API}/simulations/${sid}/step`, { data: { steps: Math.min(24, left) } })).ok()).toBe(true);
  return sid;
}

async function highestRisk(req: APIRequestContext, sid: string) {
  const s = await (await req.get(`${API}/simulations/${sid}`)).json();
  const ps = [...s.patients].sort((a, b) => (b.latest_prediction?.probability ?? -1) - (a.latest_prediction?.probability ?? -1));
  return { state: s, top: ps[0].patient_id as string };
}

async function shoot(page: Page, name: string, full = false) {
  await settle(page);
  // Full-page captures start at the top, so the sticky top bar is drawn where it belongs.
  if (full) await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: `${DIR}/${name}.png`, fullPage: full });
}

test("desktop workspace: split roster and patient detail, every tab, both themes", async ({ page }) => {
  test.setTimeout(240_000);
  await deleteAllSessions(page.request);
  const sid = await makeSession(page.request, 30);
  const { state, top } = await highestRisk(page.request, sid);
  try {
    for (const theme of THEMES) {
      await setPrefs(page, { theme });
      await page.setViewportSize({ width: 1440, height: 1000 });
      await page.goto(`/app/monitoring?session=${sid}`);
      await settle(page);
      // First arrival selects the highest-risk patient and records it in the URL.
      await expect(page).toHaveURL(new RegExp(`patient=${top}`));
      const panel = page.getByTestId("patient-panel");
      await expect(panel).toHaveAttribute("data-patient", top);
      await expect(page.getByTestId("roster")).toBeVisible(); // split: both panes visible
      await expect(page.getByTestId("back-to-patients")).toBeHidden();
      expect(await overflowX(page)).toBeLessThanOrEqual(0);

      // The summary is the backend's own categories at the simulated clock.
      const counts: Record<string, number> = { high: 0, moderate: 0, low: 0 };
      let unscored = 0;
      for (const p of state.patients) if (p.latest_prediction) counts[p.latest_prediction.risk_category] = (counts[p.latest_prediction.risk_category] ?? 0) + 1;
        else unscored++;
      // Each value may be followed by a screen-reader hint ("0, no observation revealed").
      const value = (k: string) => page.getByTestId(`summary-${k}`).getByRole("definition");
      const exactly = (n: number) => new RegExp(`^${n}(,|$)`);
      for (const k of ["high", "moderate", "low"]) await expect(value(k)).toHaveText(exactly(counts[k]!));
      await expect(value("not_scored")).toHaveText(exactly(unscored));
      await expect(value("alerts")).toHaveText(exactly(state.alerts.unacknowledged));

      await shoot(page, `desktop-workspace-1440-${theme}`);
      await shoot(page, `desktop-workspace-1440-${theme}-full`, true);
      for (const [tab, name] of [
        ["Vitals", "vitals"],
        ["Laboratory", "laboratory"],
        [/Alerts/, "alerts"],
        ["Risk trend", "risk-trend"],
      ] as const) {
        await panel.getByRole("tab", { name: tab }).click();
        await settle(page);
        // Clip from a full-page capture at scroll 0 so the sticky top bar never covers the panel.
        await page.evaluate(() => window.scrollTo(0, 0));
        const box = (await panel.boundingBox())!;
        await page.screenshot({ path: `${DIR}/patient-${name}-${theme}.png`, fullPage: true, clip: box });
      }
    }
    // Light-theme widths that change the arrangement.
    await setPrefs(page, { theme: "light" });
    for (const w of [1280, 1920]) {
      await page.setViewportSize({ width: w, height: 1000 });
      await page.goto(`/app/monitoring?session=${sid}&patient=${top}`);
      await shoot(page, `desktop-workspace-${w}-light`);
    }
  } finally {
    await page.request.delete(`${API}/simulations/${sid}`);
  }
});

test("charts never show data after the simulated clock (real backend)", async ({ page }) => {
  const sid = await makeSession(page.request, 20);
  const { state, top } = await highestRisk(page.request, sid);
  try {
    await page.goto(`/app/monitoring?session=${sid}&patient=${top}`);
    await settle(page);
    const now = state.current_time.replace("T", " ").slice(0, 16);
    await expect(page.getByTestId("sim-time")).toHaveText(now);
    await page.getByRole("tab", { name: "Risk trend" }).click();
    const fig = page.getByRole("figure", { name: "Model risk over simulated time" });
    await fig.getByRole("button", { name: "Table" }).click();
    const times = await fig.locator("tbody tr td:first-child").allTextContents();
    expect(times.length).toBeGreaterThan(0);
    for (const t of times) expect(t <= now, `${t} after ${now}`).toBe(true);
    expect(times.at(-1)).toBe(now); // the latest prediction is at the clock for an ongoing record
    await page.getByRole("tab", { name: "Vitals" }).click();
    const hr = page.getByRole("figure", { name: "Heart rate" });
    await hr.getByRole("button", { name: "Table" }).click();
    for (const t of await hr.locator("tbody tr td:first-child").allTextContents()) expect(t <= now).toBe(true);
  } finally {
    await page.request.delete(`${API}/simulations/${sid}`);
  }
});

test("active replay: start, live clock, pause holds, speed and step", async ({ page }) => {
  test.setTimeout(120_000);
  const sid = await makeSession(page.request, 6);
  try {
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.goto(`/app/monitoring?session=${sid}`);
    await settle(page);
    const status = page.getByTestId("sim-status");
    await page.getByTestId("sim-speed").selectOption("2");
    await expect(page.getByTestId("sim-speed")).toHaveValue("2");
    const t0 = await page.getByTestId("sim-time").textContent();
    await page.getByTestId("sim-resume").click();
    await expect(status).toHaveAttribute("data-status", "running");
    await expect(page.getByTestId("sim-step")).toBeDisabled();
    await expect(page.getByTestId("sim-time")).not.toHaveText(t0 ?? "", { timeout: 10_000 });
    // Status changes and new alerts are announced; clock ticks never are.
    await expect(page.getByTestId("monitoring-announcer")).toHaveText(/^(Replay running|\d+ new model risk alerts? at \d{2}\/\d{2} \d{2}:\d{2})$/);
    await shoot(page, "active-replay-1440-light");
    await page.getByTestId("sim-pause").click();
    await expect(status).toHaveAttribute("data-status", "paused");
    const t1 = await page.getByTestId("sim-time").textContent();
    await page.waitForTimeout(2500);
    await expect(page.getByTestId("sim-time")).toHaveText(t1 ?? ""); // a paused clock holds; no stale poll flips it back
    await expect(status).toHaveAttribute("data-status", "paused");
    await page.getByLabel("Steps to advance").fill("3");
    await page.getByTestId("sim-step").click();
    await expect(page.getByTestId("sim-time")).not.toHaveText(t1 ?? "");
  } finally {
    await page.request.delete(`${API}/simulations/${sid}`);
  }
});

test("mobile: roster view, patient view, back keeps the selection (both themes)", async ({ page }) => {
  test.setTimeout(180_000);
  const sid = await makeSession(page.request, 30);
  try {
    for (const theme of THEMES) {
      await setPrefs(page, { theme });
      await page.setViewportSize({ width: 390, height: 844 });
      await page.goto(`/app/monitoring?session=${sid}`);
      await settle(page);
      const ws = page.getByTestId("workspace");
      await expect(ws).toHaveAttribute("data-pane", "roster");
      await expect(page.getByTestId("patient-panel")).toBeHidden();
      expect(await overflowX(page)).toBeLessThanOrEqual(0);
      // At 390 px every roster column fits the card; no sideways scrolling is needed to read it.
      expect(await page.getByRole("region", { name: "Patients in session" }).evaluate((e) => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(0);
      await page.getByTestId("roster").scrollIntoViewIfNeeded();
      await shoot(page, `mobile-roster-390-${theme}`);
      if (theme === "light") await shoot(page, `mobile-roster-390-${theme}-full`, true);

      const row = page.getByRole("row", { name: /Show SYN-/ }).nth(2);
      const pid = (await row.getAttribute("aria-label"))!.match(/SYN-\d{5}/)![0];
      await row.click();
      await expect(ws).toHaveAttribute("data-pane", "patient");
      await expect(page.getByTestId("patient-panel")).toHaveAttribute("data-patient", pid);
      await expect(page.getByRole("heading", { name: pid })).toBeFocused();
      await expect(page.getByTestId("roster")).toBeHidden();
      expect(await overflowX(page)).toBeLessThanOrEqual(0);
      await shoot(page, `mobile-patient-390-${theme}`);
      if (theme === "light") {
        await shoot(page, `mobile-patient-390-${theme}-full`, true);
        await page.getByRole("tab", { name: "Vitals" }).click();
        await shoot(page, `mobile-patient-vitals-390-${theme}`, true);
      }

      // The replay bar stays reachable while the patient's charts scroll.
      await page.mouse.wheel(0, 1500);
      await expect(page.getByTestId("replay-bar")).toBeInViewport();
      // The device back button returns to the roster with the same patient selected.
      await page.goBack();
      await expect(ws).toHaveAttribute("data-pane", "roster");
      await expect(page.getByRole("row", { name: new RegExp(`Show ${pid}`) })).toHaveAttribute("aria-current", "true");
      await expect(page).toHaveURL(new RegExp(`session=${sid}`));
      // And so does the in-page action.
      await page.getByRole("row", { name: new RegExp(`Show ${pid}`) }).click();
      await page.getByTestId("back-to-patients").click();
      await expect(ws).toHaveAttribute("data-pane", "roster");
      await expect(page.getByRole("row", { name: new RegExp(`Show ${pid}`) })).toBeFocused();
    }
  } finally {
    await page.request.delete(`${API}/simulations/${sid}`);
  }
});

test("tablet layouts, and no horizontal page scroll at any width, theme, pane or sidebar state", async ({ page }) => {
  test.setTimeout(300_000);
  const sid = await makeSession(page.request, 30);
  const { top } = await highestRisk(page.request, sid);
  const bad: string[] = [];
  try {
    for (const theme of THEMES) {
      for (const collapsed of [false, true]) {
        await setPrefs(page, { theme, sidebarCollapsed: collapsed });
        for (const w of WIDTHS) {
          if (collapsed && w < 1024) continue; // the collapsed rail exists only on desktop widths
          await page.setViewportSize({ width: w, height: 900 });
          for (const pane of ["", "&pane=patient"]) {
            await page.goto(`/app/monitoring?session=${sid}&patient=${top}${pane}`);
            await settle(page);
            const o = await overflowX(page);
            if (o > 0) bad.push(`${theme} ${collapsed ? "collapsed" : "expanded"} ${w}${pane || " roster"}: ${o}px`);
            if (theme === "light" && !collapsed && (w === 768 || w === 1024)) await shoot(page, `tablet-${w}-light${pane ? "-patient" : "-roster"}`);
          }
        }
      }
    }
    // With the sidebar collapsed, 1024 px has room for the split layout.
    await setPrefs(page, { theme: "light", sidebarCollapsed: true });
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.goto(`/app/monitoring?session=${sid}&patient=${top}`);
    await expect(page.getByTestId("roster")).toBeVisible();
    await expect(page.getByTestId("patient-panel")).toBeVisible();
    await shoot(page, "desktop-collapsed-1280-light");
  } finally {
    await page.request.delete(`${API}/simulations/${sid}`);
  }
  expect(bad).toEqual([]);
});

test("empty-session state (both themes)", async ({ page }) => {
  await deleteAllSessions(page.request);
  for (const theme of THEMES) {
    await setPrefs(page, { theme });
    for (const w of [1440, 390]) {
      await page.setViewportSize({ width: w, height: 900 });
      await page.goto("/app/monitoring");
      await settle(page);
      await expect(page.getByRole("heading", { name: "Start your first monitoring session" })).toBeVisible();
      await expect(page.getByTestId("create-session")).toBeEnabled();
      expect(await overflowX(page)).toBeLessThanOrEqual(0);
      await shoot(page, `empty-session-${w}-${theme}`, w === 390);
    }
  }
});

test("form controls have a 3:1 boundary and the drawer note is fully reachable", async ({ page }) => {
  for (const theme of THEMES) {
    await setPrefs(page, { theme });
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.goto("/app/predict");
    await settle(page);
    const ratio = await page.locator("main input:not(.sr-only), main select").first().evaluate((el) => {
      const cv = document.createElement("canvas");
      cv.width = cv.height = 1;
      const ctx = cv.getContext("2d", { willReadFrequently: true })!;
      const rgb = (c: string) => {
        ctx.clearRect(0, 0, 1, 1);
        ctx.fillStyle = c;
        ctx.fillRect(0, 0, 1, 1);
        return Array.from(ctx.getImageData(0, 0, 1, 1).data.slice(0, 3));
      };
      const lum = (c: number[]) => {
        const [r, g, b] = c.map((v) => {
          const s = v / 255;
          return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
        });
        return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!;
      };
      let bgEl: Element | null = el.parentElement;
      while (bgEl && getComputedStyle(bgEl).backgroundColor.match(/rgba\(.*, 0\)|transparent/)) bgEl = bgEl.parentElement;
      const a = lum(rgb(getComputedStyle(el).borderTopColor));
      const b = lum(rgb(getComputedStyle(bgEl ?? document.body).backgroundColor));
      return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    });
    expect(ratio, `${theme} control border`).toBeGreaterThanOrEqual(3);

    // A short phone screen: the note at the end of the drawer's scrolling nav must come
    // fully into view above the fixed "Project home" footer.
    await page.setViewportSize({ width: 390, height: 600 });
    await page.goto("/app");
    await settle(page);
    await page.getByTestId("mobile-nav-button").click();
    const drawer = page.getByRole("dialog", { name: "Navigation" });
    const nav = drawer.getByRole("navigation", { name: "Main" });
    await nav.evaluate((n) => n.scrollTo(0, n.scrollHeight));
    const note = drawer.getByRole("note");
    const noteBox = (await note.boundingBox())!;
    const navBox = (await nav.boundingBox())!;
    expect(noteBox.y + noteBox.height, `${theme} note bottom inside the scroll area`).toBeLessThanOrEqual(navBox.y + navBox.height + 0.5);
    await expect(note).toBeInViewport({ ratio: 1 });
    await page.screenshot({ path: `${DIR}/drawer-note-390x600-${theme}.png` });
    await page.keyboard.press("Escape");
  }
});
