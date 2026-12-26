/**
 * Responsive and navigation regressions (Phase 8.4).
 * - No page scrolls horizontally at 360–1920 px with a populated session (tables scroll
 *   inside their own region). Regression: an absolutely positioned sr-only label escaped
 *   a non-positioned table scroller and widened /app/monitoring by 176 px at 360 px.
 * - The mobile drawer is navy with readable text in both themes (regression: white drawer
 *   with near-white text in light theme), is keyboard operable and returns focus.
 * Captures of the affected layouts go to docs/screenshots/phase8.4/.
 */
import type { Page } from "@playwright/test";

import { expect, settle, test } from "./fixtures";

const DIR = "../docs/screenshots/phase8.4";
const WIDTHS = [320, 360, 390, 768, 1024, 1280, 1440, 1920];
const ROUTES = ["/app", "/app/monitoring", "/app/patients", "/app/patients/SYN-00001", "/app/alerts", "/app/predict", "/app/explain", "/app/models", "/app/unsupervised", "/app/anomalies", "/app/nlp", "/app/methodology", "/app/settings", "/app/about"];

test.describe.configure({ mode: "serial" });

async function prefs(page: Page, p: Record<string, unknown>) {
  await page.addInitScript((v) => localStorage.setItem("sepsisguard.prefs.v1", JSON.stringify(v)), p);
}
const overflowX = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

/** WCAG contrast of an element's text against the nearest opaque background. */
function contrastOf(page: Page, selector: string) {
  return page.locator(selector).first().evaluate((el) => {
    // Resolve any CSS colour (oklab, color-mix, alpha) by painting it on a 1px canvas:
    // background first, then the text colour over it, so alpha is blended correctly.
    const cv = document.createElement("canvas");
    cv.width = cv.height = 1;
    const ctx = cv.getContext("2d", { willReadFrequently: true })!;
    const px = (fill: string, over?: string) => {
      ctx.clearRect(0, 0, 1, 1);
      if (over) {
        ctx.fillStyle = over;
        ctx.fillRect(0, 0, 1, 1);
      }
      ctx.fillStyle = fill;
      ctx.fillRect(0, 0, 1, 1);
      return Array.from(ctx.getImageData(0, 0, 1, 1).data);
    };
    let bg = "rgb(255, 255, 255)";
    for (let p: Element | null = el; p; p = p.parentElement) {
      const c = getComputedStyle(p).backgroundColor;
      if (px(c)[3]! > 242) {
        bg = c;
        break;
      }
    }
    const lum = ([r, g, b]: number[]) => {
      const f = (c: number) => ((c /= 255) <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
      return 0.2126 * f(r!) + 0.7152 * f(g!) + 0.0722 * f(b!);
    };
    const [a, b] = [lum(px(getComputedStyle(el).color, bg)), lum(px(bg))];
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
  });
}

test("no horizontal page scroll at any width with a populated session", async ({ page }) => {
  test.setTimeout(900_000);
  const req = page.request;
  const cohorts = await (await req.get("/api/v1/cohorts?limit=5")).json();
  const created = await req.post("/api/v1/simulations", { data: { cohort_id: cohorts.items[0].cohort_id, n_patients: 20, step_hours: 1, speed: 1, cooldown_hours: 6 } });
  const sid = (await created.json()).session_id;
  try {
  for (let i = 0; i < 3; i++) await req.post(`/api/v1/simulations/${sid}/step`, { data: { steps: 8 } });
  const bad: string[] = [];
  for (const [collapsed, widths] of [
    [false, WIDTHS],
    [true, [1024, 1280]],
  ] as const) {
    await prefs(page, { theme: "light", sidebarCollapsed: collapsed });
    for (const w of widths) {
      await page.setViewportSize({ width: w, height: 900 });
      for (const r of ROUTES) {
        await page.goto(r);
        await settle(page);
        const o = await overflowX(page);
        if (o > 0) bad.push(`${r} @${w}${collapsed ? " collapsed" : ""}: ${o}px`);
      }
    }
  }
  expect(bad).toEqual([]);
  await page.setViewportSize({ width: 360, height: 800 });
  await prefs(page, { theme: "light", sidebarCollapsed: false });
  await page.goto(`/app/monitoring?session=${sid}`);
  await settle(page);
  await page.screenshot({ path: `${DIR}/monitoring-360-light.png` });
  await page.screenshot({ path: `${DIR}/monitoring-360-light-full.png`, fullPage: true });
  } finally {
    await req.delete(`/api/v1/simulations/${sid}`); // never leak the session into later specs
  }
});

for (const theme of ["light", "dark"] as const) {
  test(`mobile drawer is navy, readable and keyboard operable (${theme})`, async ({ page }) => {
    await prefs(page, { theme });
    for (const w of [360, 390]) {
      await page.setViewportSize({ width: w, height: 800 });
      await page.goto("/app");
      await settle(page);
      const button = page.getByTestId("mobile-nav-button");
      await button.focus();
      await page.keyboard.press("Enter");
      const drawer = page.getByRole("dialog", { name: "Navigation" });
      await expect(drawer).toBeVisible();
      // Navy in both themes (same as the desktop sidebar).
      const bg = await drawer.evaluate((el) => getComputedStyle(el).backgroundColor);
      const sidebarNav = await page.evaluate(() => getComputedStyle(document.documentElement).getPropertyValue("--sg-nav").trim());
      expect(sidebarNav).not.toBe("");
      const [r, g, b] = (bg.match(/\d+/g) ?? []).map(Number);
      expect(r! + g! + b!, `drawer background ${bg}`).toBeLessThan(150);
      // Text contrast: brand, inactive and active items, group label, note, close button.
      const nav = drawer.getByRole("navigation", { name: "Main" });
      const checks: [string, number][] = [
        ['dialog[open] a[aria-current="page"]', 4.5],
        ['dialog[open] nav[aria-label="Main"] a:not([aria-current]) span', 4.5],
        ["dialog[open] nav p", 4.5],
        ['dialog[open] [role="note"] p', 4.5],
        ['dialog[open] button[aria-label="Close"]', 3],
        ["dialog[open] a[aria-label='SepsisGuard AI home'] span span", 4.5],
      ];
      for (const [sel, min] of checks) expect(await contrastOf(page, sel), `${theme} ${w}px ${sel}`).toBeGreaterThanOrEqual(min);
      await expect(nav.getByRole("link", { name: "Overview" })).toHaveAttribute("aria-current", "page");
      if (w === 390) await page.screenshot({ path: `${DIR}/mobile-drawer-390-${theme}.png` });
      if (w === 360) await page.screenshot({ path: `${DIR}/mobile-drawer-360-${theme}.png` });
      // Keyboard: Tab stays inside the modal drawer, Escape closes it, focus returns.
      // More Tabs (and Shift+Tabs) than the drawer has stops. A native modal <dialog> makes
      // the page behind it inert: focus may pass to the browser UI (document.body here) and
      // back, but must never land on page content behind the drawer.
      const where = () =>
        page.evaluate(() => {
          const a = document.activeElement;
          return !a || a === document.body ? "browser" : a.closest("dialog[open]") ? "drawer" : `page:${a.tagName}`;
        });
      const seen = new Set<string>();
      for (let i = 0; i < 25; i++) {
        await page.keyboard.press("Tab");
        seen.add(await where());
      }
      for (let i = 0; i < 25; i++) {
        await page.keyboard.press("Shift+Tab");
        seen.add(await where());
      }
      expect([...seen].filter((x) => x.startsWith("page:"))).toEqual([]);
      expect(seen.has("drawer")).toBe(true); // focus cycled back into the drawer
      await page.keyboard.press("Escape");
      await expect(drawer).toBeHidden();
      await expect(button).toBeFocused();
    }
    // Touch targets in the mobile header are at least 36 px.
    for (const id of ["mobile-nav-button", "theme-toggle", "connection-indicator"]) {
      const box = await page.getByTestId(id).boundingBox();
      expect(Math.min(box!.width, box!.height), id).toBeGreaterThanOrEqual(36);
    }
  });
}

test("collapsed rail shows tooltips on keyboard focus and Escape dismisses them", async ({ page }) => {
  await prefs(page, { theme: "light", sidebarCollapsed: true });
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/app");
  await settle(page);
  const link = page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Risk prediction" });
  await link.focus();
  await expect(page.getByTestId("nav-tooltip")).toHaveText("Risk prediction");
  const outline = await link.evaluate((el) => getComputedStyle(el).outlineStyle);
  expect(outline).not.toBe("none"); // visible focus indicator
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("nav-tooltip")).toBeHidden();
});

test("an Overview error recovers on retry and leaves no lingering state", async ({ page, allowFailures }) => {
  allowFailures(/dashboard\/summary|500|Internal Server Error/i);
  await page.setViewportSize({ width: 1280, height: 900 });
  let fail = true;
  await page.route("**/api/v1/dashboard/summary*", (route) =>
    fail ? route.fulfill({ status: 500, contentType: "application/json", body: JSON.stringify({ error: { code: "internal_error", message: "test failure" } }) }) : route.continue(),
  );
  await page.goto("/app");
  await expect(page.getByRole("alert").first()).toBeVisible({ timeout: 30_000 });
  const retry = page.getByRole("button", { name: /retry/i });
  await expect(retry).toBeVisible();
  fail = false; // only now, so a background poll cannot recover the page before the click
  await retry.click();
  await expect(page.getByRole("region", { name: "Key figures" })).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.unrouteAll({ behavior: "ignoreErrors" });
  // A fresh load is unaffected by the earlier failure.
  await page.goto("/app");
  await settle(page);
  await expect(page.getByRole("region", { name: "Key figures" })).toBeVisible();
});

test("overview onboarding layout at 1024 and below (captures)", async ({ page }) => {
  const req = page.request;
  for (const s of (await (await req.get("/api/v1/simulations?limit=50")).json()).items) await req.delete(`/api/v1/simulations/${s.session_id}`);
  for (const theme of ["light", "dark"] as const) {
    await prefs(page, { theme, sidebarCollapsed: false });
    for (const w of [360, 768, 1024, 1280]) {
      await page.setViewportSize({ width: w, height: 900 });
      await page.goto("/app");
      await settle(page);
      const create = page.getByTestId("qs-create");
      await expect(create).toBeVisible();
      expect(await overflowX(page)).toBeLessThanOrEqual(0);
      // The cohort select is wide enough to show its full label at 768 px and up.
      if (w >= 768) {
        const sel = page.getByTestId("qs-cohort");
        const fits = await sel.evaluate((el) => {
          const s = el as HTMLSelectElement;
          const cs = getComputedStyle(s);
          const ctx = document.createElement("canvas").getContext("2d")!;
          ctx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
          const text = ctx.measureText(s.options[s.selectedIndex]!.text).width;
          const room = s.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight) - 24; // native arrow
          return { text: Math.round(text), room: Math.round(room) };
        });
        expect(fits.text, `cohort label at ${w}px`).toBeLessThanOrEqual(fits.room);
      }
      await page.screenshot({ path: `${DIR}/overview-empty-${w}-${theme}.png` });
      if (w === 1024) {
        // The header action brings the form into view and focuses its first field.
        await page.getByTestId("ov-start-session").click();
        await expect(page.getByTestId("qs-cohort")).toBeFocused();
        await expect(page.getByTestId("qs-create")).toBeInViewport();
      }
    }
  }
});

test("the mobile drawer closes when the window grows to the desktop layout", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 800 });
  await page.goto("/app");
  await settle(page);
  await page.getByTestId("mobile-nav-button").click();
  const drawer = page.getByRole("dialog", { name: "Navigation" });
  await expect(drawer).toBeVisible();
  await page.setViewportSize({ width: 1280, height: 800 });
  await expect(drawer).toBeHidden();
  await expect(page.getByRole("complementary", { name: "Sidebar" })).toBeVisible();
});
