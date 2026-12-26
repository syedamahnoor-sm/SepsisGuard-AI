/** Every route renders against the real backend without console errors or failed requests. */
import { expect, settle, test } from "./fixtures";

const ROUTES = [
  ["/", "Understand risk. Explore the signals."],
  ["/app", "Overview"],
  ["/app/monitoring", "Patient monitoring"],
  ["/app/alerts", "Alerts"],
  ["/app/patients", "Synthetic patients"],
  ["/app/patients/SYN-00001", "SYN-00001"],
  ["/app/predict", "Risk prediction"],
  ["/app/explain", "Explainability"],
  ["/app/models", "Model evaluation"],
  ["/app/unsupervised", "Clustering & PCA"],
  ["/app/anomalies", "Anomaly detection"],
  ["/app/nlp", "Clinical NLP"],
  ["/app/methodology", "Methodology"],
  ["/app/settings", "Settings"],
  ["/app/about", "About SepsisGuard AI"],
  ["/app/does-not-exist", "Page not found"],
] as const;

for (const [path, heading] of ROUTES) {
  test(`renders ${path}`, async ({ page }) => {
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1, name: heading })).toBeVisible();
    await settle(page);
    if (process.env.SG_SHOT_DIR) {
      await page.screenshot({ path: `${process.env.SG_SHOT_DIR}/${path.replace(/\//g, "_") || "root"}.png`, fullPage: true });
    }
    // No unintended horizontal overflow.
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBeLessThanOrEqual(0);
  });
}
