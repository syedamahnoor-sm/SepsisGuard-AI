/** Real screenshots at the required breakpoints, light and dark. */
import { expect, settle, SHOTS, test } from "./fixtures";

const WIDTHS = [1920, 1440, 1024, 768] as const;
const PAGES = [
  ["landing", "/"],
  ["dashboard", "/app"],
  ["models", "/app/models"],
  ["explain", "/app/explain"],
  ["unsupervised", "/app/unsupervised"],
  ["patient", "/app/patients/SYN-00001"],
] as const;

for (const w of WIDTHS) {
  test(`breakpoint ${w}px`, async ({ page }) => {
    test.setTimeout(240_000);
    await page.setViewportSize({ width: w, height: 900 });
    const list = w === 1440 ? PAGES : PAGES.slice(0, 3);
    for (const [name, path] of list) {
      await page.goto(path);
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      await settle(page);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(overflow, `${path} at ${w}px`).toBeLessThanOrEqual(0);
      await page.screenshot({ path: `${SHOTS}/${w}-${name}.png`, fullPage: true });
    }
  });
}

test("dark mode screens", async ({ page }) => {
  await page.addInitScript(() => {
    const k = "sepsisguard.prefs.v1";
    const p = JSON.parse(window.localStorage.getItem(k) ?? "{}");
    window.localStorage.setItem(k, JSON.stringify({ ...p, theme: "dark" }));
  });
  for (const [name, path] of [["dashboard", "/app"], ["models", "/app/models"], ["patient", "/app/patients/SYN-00001"], ["landing", "/"]] as const) {
    await page.goto(path);
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    await settle(page);
    await page.screenshot({ path: `${SHOTS}/1440-dark-${name}.png`, fullPage: true });
  }
});
