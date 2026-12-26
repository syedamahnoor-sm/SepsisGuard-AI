/** Landing redesign captures: before/after at five widths, light and dark. */
import { expect, settle, test } from "./fixtures";

const PHASE = process.env.SG_REDESIGN_PHASE ?? "after";
const DIR = `../docs/screenshots/redesign/${PHASE}`;
const WIDTHS = [1920, 1440, 1024, 768, 390] as const;

for (const theme of ["light", "dark"] as const) {
  test(`landing ${theme} at all widths`, async ({ page }) => {
    test.setTimeout(180_000);
    await page.addInitScript((t) => {
      const k = "sepsisguard.prefs.v1";
      const p = JSON.parse(window.localStorage.getItem(k) ?? "{}");
      window.localStorage.setItem(k, JSON.stringify({ ...p, theme: t }));
    }, theme);
    for (const w of WIDTHS) {
      await page.setViewportSize({ width: w, height: w <= 390 ? 844 : 900 });
      await page.goto("/");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      await settle(page);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(overflow, `overflow at ${w}px ${theme}`).toBeLessThanOrEqual(0);
      await page.screenshot({ path: `${DIR}/landing-${w}-${theme}.png`, fullPage: true });
      if (w === 1440) await page.screenshot({ path: `${DIR}/landing-${w}-${theme}-fold.png` });
    }
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/app");
    await settle(page);
    await page.screenshot({ path: `${DIR}/app-shell-1440-${theme}.png` });
  });
}

test("landing: reduced motion, keyboard path and working calls to action", async ({ page }) => {
  // Config default is reduced motion: the waveform must be drawn fully with no animation.
  await page.goto("/");
  await settle(page);
  const anim = await page.locator(".sg-draw").first().evaluate((el) => getComputedStyle(el).animationName);
  expect(anim).toBe("none");
  // Keyboard: skip link first, then the brand link.
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "Skip to content" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "SepsisGuard AI home" })).toBeFocused();
  // In-page anchors and the primary action.
  await page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name: "How it works", exact: true }).click();
  await expect(page).toHaveURL(/#workflow$/);
  await expect(page.getByRole("heading", { level: 2, name: /from a synthetic heartbeat/i })).toBeInViewport();
  await page.getByTestId("launch-dashboard").click();
  await expect(page).toHaveURL(/\/app$/);
});

test("landing: motion runs when reduced motion is not requested", async ({ browser }) => {
  const ctx = await browser.newContext({ reducedMotion: "no-preference", viewport: { width: 1440, height: 900 } });
  const page = await ctx.newPage();
  await page.goto("/");
  const anim = await page.locator(".sg-draw").first().evaluate((el) => getComputedStyle(el).animationName);
  expect(anim).toBe("sg-draw");
  await ctx.close();
});

test("brand assets: favicon sizes and collapsed sidebar", async ({ page }) => {
  await page.goto("/");
  const icon = (size: number) => `<img src="/favicon.svg" width="${size}" height="${size}" alt="">`;
  await page.setContent(
    `<link rel="icon" type="image/svg+xml" href="/favicon.svg"><div style="display:flex;gap:24px;padding:16px;font:12px sans-serif">
      ${["#ffffff", "#dee1e6", "#202124", "#35363a"].map((bg) => `<div style="background:${bg};padding:12px;display:flex;gap:12px;align-items:center">${icon(16)}${icon(32)}${icon(48)}</div>`).join("")}
    </div>`,
  );
  await page.locator("img").evaluateAll((images) =>
    Promise.all(images.map((image) => (image as HTMLImageElement).decode())),
  );
  await page.screenshot({ path: `${DIR}/favicon-sizes.png`, clip: { x: 0, y: 0, width: 760, height: 110 } });
  for (const theme of ["light", "dark"] as const) {
    await page.addInitScript((t) => localStorage.setItem("sepsisguard.prefs.v1", JSON.stringify({ theme: t, sidebarCollapsed: true })), theme);
    await page.goto("/app");
    await settle(page);
    await expect(page.getByRole("complementary", { name: "Sidebar" })).toBeVisible();
    await page.screenshot({ path: `${DIR}/app-shell-collapsed-${theme}.png`, clip: { x: 0, y: 0, width: 480, height: 300 } });
  }
});
