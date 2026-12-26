/** Shared browser-test fixture: fails a test on any console error or failed request. */
import { test as base, expect, type Page } from "@playwright/test";

type Problems = { console: string[]; failed: string[] };

export const test = base.extend<{ problems: Problems; allowFailures: (pattern: RegExp) => void }>({
  problems: async ({ page }, use) => {
    const p: Problems = { console: [], failed: [] };
    page.on("console", (m) => {
      if (m.type() === "error") p.console.push(m.text());
    });
    page.on("pageerror", (e) => p.console.push(`pageerror: ${e.message}`));
    page.on("requestfailed", (r) => {
      const why = r.failure()?.errorText ?? "";
      // Navigations away from a page abort in-flight polls; that is not a failure.
      if (why.includes("ERR_ABORTED")) return;
      p.failed.push(`${r.method()} ${r.url()} ${why}`);
    });
    page.on("response", (r) => {
      if (r.status() >= 500) p.failed.push(`${r.status()} ${r.request().method()} ${r.url()}`);
    });
    await use(p);
  },
  // Auto fixture: every test fails on unexpected console errors or failed requests.
  allowFailures: [
    async ({ problems }, use) => {
      const allowed: RegExp[] = [];
      await use((re) => {
        allowed.push(re);
      });
      const bad = (xs: string[]) => xs.filter((x) => !allowed.some((re) => re.test(x)));
      expect.soft(bad(problems.console), "console errors").toEqual([]);
      expect.soft(bad(problems.failed), "failed requests").toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };

export const SHOTS = "../docs/screenshots";

/** Wait until skeletons and pending queries have settled. */
export async function settle(page: Page) {
  await page.waitForLoadState("networkidle").catch(() => undefined);
  await expect(page.locator('[aria-busy="true"]')).toHaveCount(0, { timeout: 20_000 });
}
