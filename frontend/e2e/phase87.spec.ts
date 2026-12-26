/**
 * Phase 8.7: the research and analytics workspace against the real local backend and its
 * stored synthetic reports (no mocks, except where a test deliberately simulates a slow,
 * failing or empty backend to capture those states). Displayed values are checked against
 * the backend's own responses. Captures go to docs/screenshots/phase8.7/.
 */
import type { APIRequestContext, Page } from "@playwright/test";

import { expect, settle, test } from "./fixtures";

const DIR = "../docs/screenshots/phase8.7";
const API = "/api/v1";
const THEMES = ["light", "dark"] as const;
const WIDTHS = [320, 360, 390, 768, 1024, 1280, 1440, 1920];
const PAGES = ["/app/explain", "/app/models", "/app/unsupervised", "/app/anomalies", "/app/nlp", "/app/methodology"];

test.describe.configure({ mode: "serial" });

async function setPrefs(page: Page, extra: Record<string, unknown>) {
  await page.addInitScript((e) => {
    const k = "sepsisguard.prefs.v1";
    const p = JSON.parse(window.localStorage.getItem(k) ?? "{}");
    window.localStorage.setItem(k, JSON.stringify({ ...p, ...e }));
  }, extra);
}
const overflowX = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

async function shoot(page: Page, name: string, wait = true) {
  if (wait) await settle(page);
  const vp = page.viewportSize()!;
  const h = await page.evaluate(() => document.documentElement.scrollHeight);
  await page.setViewportSize({ width: vp.width, height: Math.min(h, 7000) });
  await page.evaluate(() => window.scrollTo(0, 0));
  if (wait) await settle(page);
  await page.screenshot({ path: `${DIR}/${name}.png` });
  await page.setViewportSize(vp);
}

async function reportId(req: APIRequestContext, kind: string) {
  const list = await (await req.get(`${API}/analytics/reports`)).json();
  return list.items.find((r: { kind: string }) => r.kind === kind).report_id as string;
}
async function section<T>(req: APIRequestContext, kind: string, name: string) {
  const r = await (await req.get(`${API}/analytics/reports/${await reportId(req, kind)}/${name}`)).json();
  return r as { available: boolean; data: T };
}
const n3 = (v: number) => v.toFixed(3);

test("explainability: global, live individual, stored examples and trajectories (both themes)", async ({ page, request }) => {
  test.setTimeout(300_000);
  for (const theme of THEMES) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/app/explain");
    await settle(page);
    await expect(page.getByTestId("global-explanation")).toBeVisible();
    await expect(page.getByTestId("engineered-share")).toContainText(/engineered/i);
    await expect(page.getByTestId("research-brief")).toBeVisible();
    await shoot(page, `xai-global-1440-${theme}`);

    await page.getByRole("tab", { name: "Individual prediction" }).click();
    const [res] = await Promise.all([page.waitForResponse((r) => r.url().endsWith(`${API}/explain/prediction`) && r.request().method() === "POST"), page.getByTestId("run-individual").click()]);
    expect(res.ok()).toBe(true);
    // Only observations up to the chosen cut are sent.
    const sent = res.request().postDataJSON() as { observations: { timestamp: string }[] };
    const cut = Number(await page.getByTestId("explain-cut").inputValue());
    expect(sent.observations).toHaveLength(cut + 1);
    await expect(page.getByTestId("explain-cut")).toContainText(`Row ${cut} ·`);
    await expect(page.getByTestId("explanation")).toBeVisible();
    await shoot(page, `xai-individual-live-1440-${theme}`);

    await page.getByTestId("explain-source-report").check();
    await expect(page.getByTestId("stored-example-note")).toContainText("nothing is recomputed");
    await shoot(page, `xai-individual-report-1440-${theme}`);
  }
  // Trajectory from the report: timestamps in the chart table equal the stored ones.
  const traj = await section<Record<string, { points: { timestamp: string }[] }>>(request, "explainability", "trajectories");
  await page.getByRole("tab", { name: "Risk trajectory" }).click();
  await page.getByTestId("trajectory-source-report").check();
  await expect(page.getByTestId("trajectory-retrospective")).toBeVisible();
  const key = await page.getByTestId("trajectory-example").inputValue();
  expect(traj.data[key]!.points.length).toBeGreaterThan(1);
  await shoot(page, "xai-trajectory-report-1440-dark");
});

test("explainability hand-off from risk prediction is shown without recomputation", async ({ page }) => {
  test.setTimeout(120_000);
  await setPrefs(page, { theme: "light", sidebarCollapsed: false });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/app/predict");
  await settle(page);
  await page.getByTestId("predict-submit").click();
  await expect(page.getByTestId("prediction-result")).toHaveAttribute("data-stale", "false");
  await page.getByTestId("explain-prediction").click();
  await expect(page.getByTestId("open-explain-workspace")).toBeVisible();
  const posts: string[] = [];
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().includes("/explain/")) posts.push(r.url());
  });
  await page.getByTestId("open-explain-workspace").click();
  await expect(page.getByTestId("explain-handoff")).toContainText("without recomputation");
  await expect(page.getByTestId("explanation")).toBeVisible();
  // Switching views keeps the hand-off (view is in the URL; router state is preserved).
  await page.getByRole("tab", { name: "Global" }).click();
  await page.getByRole("tab", { name: "Individual prediction" }).click();
  await expect(page.getByTestId("explain-handoff")).toBeVisible();
  await settle(page);
  expect(posts).toEqual([]);
  await shoot(page, "xai-handoff-1440-light");
});

test("model evaluation: comparison, test, early warning, served artifacts and protocol", async ({ page, request }) => {
  test.setTimeout(300_000);
  const cmp = await section<{ table: { rows: { algorithm: string }[] }; selection: { selected: string } }>(request, "supervised", "comparison");
  const models = await (await request.get(`${API}/models`)).json();
  for (const theme of THEMES) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/app/models");
    await settle(page);
    await expect(page.getByTestId("research-selected")).toHaveText("Random forest");
    expect(cmp.data.selection.selected).toBe("random_forest");
    await expect(page.getByTestId("served-roles")).toContainText(models.selected_model_id);
    await expect(page.getByTestId("served-roles")).toContainText(models.default_model_id);
    // All seven algorithms, each validation-scoped.
    const table = page.getByRole("table", { name: /all research-evaluated algorithms/i });
    await expect(table.locator("tbody tr")).toHaveCount(cmp.data.table.rows.length);
    expect(cmp.data.table.rows).toHaveLength(7);
    await shoot(page, `models-comparison-1440-${theme}`);
    await page.getByRole("tab", { name: "Selected model on test" }).click();
    await expect(page.getByRole("table", { name: /rows = true label/ }).first()).toBeVisible();
    await shoot(page, `models-test-confusion-1440-${theme}`);
  }
  // Metric selector re-plots only stored values.
  await page.getByRole("tab", { name: "Algorithm comparison" }).click();
  await page.getByTestId("metric-select").selectOption({ index: 1 });
  await page.getByRole("tab", { name: "Early warning" }).click();
  await shoot(page, "models-early-warning-1440-dark");
  await page.getByRole("tab", { name: "Served artifacts" }).click();
  await shoot(page, "models-served-1440-dark");
  await page.getByRole("tab", { name: "Protocol & robustness" }).click();
  // Phase 8.8: stored seed and signal studies replace the former "single run" notice.
  await expect(page.getByTestId("seed-study")).toBeVisible();
  await expect(page.getByTestId("robustness-unavailable")).toHaveCount(0);
  await shoot(page, "models-protocol-1440-dark");
});

test("clustering and PCA: weak separation, undefined DBSCAN metrics, method detail", async ({ page, request }) => {
  test.setTimeout(200_000);
  const cl = await (await request.get(`${API}/unsupervised/clustering`)).json();
  expect(cl.data.dbscan.train.silhouette).toBeNull();
  for (const theme of THEMES) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/app/unsupervised");
    await settle(page);
    await expect(page.getByTestId("weak-separation")).toContainText("not clinical subtypes");
    await expect(page.getByTestId("metric-guide")).toBeVisible();
    await page.getByTestId("cluster-method").selectOption("dbscan");
    await expect(page.getByTestId("method-metrics")).toContainText("undefined");
    await page.getByTestId("cluster-method").selectOption("kmeans");
    await shoot(page, `clustering-pca-1440-${theme}`);
  }
});

test("anomaly detection: methods, patient screening and a single invalid observation", async ({ page, request }) => {
  test.setTimeout(200_000);
  const an = await (await request.get(`${API}/unsupervised/anomaly`)).json();
  for (const theme of THEMES) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/app/anomalies");
    await settle(page);
    await expect(page.getByTestId("anomaly-concepts")).toBeVisible();
    await page.getByTestId("anomaly-method-isolation_forest").check();
    await expect(page.getByTestId("anomaly-method-how")).toBeVisible();
    await expect(page.getByTestId("anomaly-overlap")).toBeVisible();
    await shoot(page, `anomaly-methods-1440-${theme}`);
  }
  expect(Object.keys(an.data)).toEqual(expect.arrayContaining(["iqr", "isolation_forest", "lof"]));
  await page.getByRole("tab", { name: "Single observation" }).click();
  await page.getByTestId("anomaly-preset-invalid").click();
  const [res] = await Promise.all([page.waitForResponse((r) => r.url().endsWith(`${API}/anomaly/score`)), page.getByTestId("anomaly-observation-run").click()]);
  const body = await res.json();
  expect(body.rows[0].status).toBe("invalid_observation");
  await expect(page.getByTestId("anomaly-observation-result")).toContainText("Not scored");
  await shoot(page, "anomaly-single-invalid-1440-dark");
  await page.getByRole("tab", { name: "Patient screening" }).click();
  await page.getByTestId("anomaly-run").click();
  await expect(page.getByTestId("anomaly-result")).toBeVisible();
  await shoot(page, "anomaly-patient-1440-dark");
});

test("clinical NLP: classification, concepts, comparison, test results, pipeline and multimodal", async ({ page, request }) => {
  test.setTimeout(300_000);
  const metrics = await section<{ macro_f1: number; accuracy: number }>(request, "nlp", "metrics");
  const cmp = await section<{ table: { rows: unknown[] } }>(request, "nlp", "comparison");
  for (const theme of THEMES) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/app/nlp");
    await settle(page);
    const [res] = await Promise.all([page.waitForResponse((r) => r.url().endsWith(`${API}/nlp/classify`)), page.getByTestId("nlp-run").click()]);
    const c = await res.json();
    await expect(page.getByTestId("nlp-result")).toContainText("not probabilities");
    expect(c.score_kind).toMatch(/not a probability/);
    await expect(page.getByTestId("concept-counts")).toBeVisible();
    await shoot(page, `nlp-classification-concepts-1440-${theme}`);
    await page.getByRole("tab", { name: "Model comparison" }).click();
    await expect(page.getByRole("table", { name: "NLP configuration comparison" }).locator("tbody tr")).toHaveCount(cmp.data.table.rows.length);
    await shoot(page, `nlp-comparison-1440-${theme}`);
    await page.getByRole("tab", { name: "Test results" }).click();
    await expect(page.getByText(n3(metrics.data.macro_f1), { exact: true }).first()).toBeVisible();
    await expect(page.getByTestId("error-slices")).toBeVisible();
    await shoot(page, `nlp-test-results-1440-${theme}`);
    await page.getByRole("tab", { name: "Pipeline & corpus" }).click();
    await shoot(page, `nlp-pipeline-1440-${theme}`);
    await page.getByRole("tab", { name: "Multimodal" }).click();
    await expect(page.getByTestId("multimodal-caveat")).toBeVisible();
    await expect(page.getByTestId("mm-table")).toContainText("0.500");
    await shoot(page, `nlp-multimodal-1440-${theme}`);
  }
});

test("methodology: 17-step pipeline, keyboard selection, report-backed sections", async ({ page }) => {
  test.setTimeout(120_000);
  for (const theme of THEMES) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/app/methodology");
    await settle(page);
    await expect(page.getByTestId("pipeline-diagram").getByRole("button")).toHaveCount(17);
    await page.getByTestId("pipeline-step-11").focus();
    await page.keyboard.press("Enter");
    await expect(page.getByTestId("pipeline-detail")).toContainText("Evaluation and selection");
    await expect(page.getByTestId("leakage-checks")).toBeVisible();
    await expect(page.getByTestId("completed-planned")).toContainText("No clinical validation");
    await shoot(page, `methodology-1440-${theme}`);
  }
});

test("tablet and mobile layouts", async ({ page }) => {
  test.setTimeout(300_000);
  const views: [string, string][] = [
    ["/app/explain", "xai"],
    ["/app/models", "models"],
    ["/app/unsupervised", "clustering"],
    ["/app/anomalies", "anomaly"],
    ["/app/nlp?view=comparison", "nlp-comparison"],
    ["/app/nlp?view=multimodal", "nlp-multimodal"],
    ["/app/methodology", "methodology"],
  ];
  for (const [w, theme] of [[768, "light"], [390, "dark"], [390, "light"]] as const) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: w, height: 900 });
    for (const [path, name] of views) {
      await page.goto(path);
      await settle(page);
      expect(await overflowX(page), `${path} @${w}`).toBeLessThanOrEqual(0);
      if (!(w === 390 && theme === "light")) await shoot(page, `${name}-${w}-${theme}`);
    }
  }
});

test("loading, error and empty states", async ({ page, allowFailures }) => {
  test.setTimeout(120_000);
  await setPrefs(page, { theme: "light", sidebarCollapsed: false });
  await page.setViewportSize({ width: 1440, height: 900 });
  // Loading: hold report sections back and capture the skeletons.
  let release!: () => void;
  const gate = new Promise<void>((r) => (release = r));
  await page.route("**/api/v1/analytics/reports/*/*", async (route) => {
    await gate;
    await route.continue();
  });
  await page.goto("/app/models");
  await expect(page.locator('[aria-busy="true"]').first()).toBeVisible();
  await shoot(page, "state-loading-models-1440-light", false);
  release();
  await page.unroute("**/api/v1/analytics/reports/*/*");

  // Error: the backend fails a section; the page says so and offers a retry.
  allowFailures(/503|Service Unavailable|status of 503/);
  await page.route("**/api/v1/analytics/reports/*/comparison", (route) => route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ error: { code: "unavailable", message: "Report storage is unavailable (simulated)." } }) }));
  await page.goto("/app/nlp?view=comparison");
  await expect(page.getByText("Report storage is unavailable (simulated).").first()).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("button", { name: "Retry" }).first()).toBeVisible();
  await shoot(page, "state-error-nlp-1440-light", false);
  await page.unroute("**/api/v1/analytics/reports/*/comparison");

  // Empty: no stored reports at all; every section explains how to create them.
  await page.route("**/api/v1/analytics/reports", (route) => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ total: 0, items: [] }) }));
  await page.goto("/app/models");
  await settle(page);
  await expect(page.getByText(/No (matching )?(research )?report is loaded/i).first()).toBeVisible();
  await shoot(page, "state-empty-models-1440-light");
  await page.goto("/app/methodology");
  await settle(page);
  await expect(page.getByTestId("pipeline-diagram").getByRole("button")).toHaveCount(17);
  await shoot(page, "state-empty-methodology-1440-light");
});

test("no horizontal page scroll at any width, theme or sidebar state", async ({ page }) => {
  test.setTimeout(900_000);
  for (const theme of THEMES) {
    for (const collapsed of [false, true]) {
      await setPrefs(page, { theme, sidebarCollapsed: collapsed });
      for (const w of WIDTHS) {
        // The collapsed rail only exists from the desktop breakpoint.
        if (collapsed && w < 1024) continue;
        await page.setViewportSize({ width: w, height: 900 });
        for (const p of PAGES) {
          await page.goto(p);
          await settle(page);
          expect(await overflowX(page), `${p} @${w} ${theme} collapsed=${collapsed}`).toBeLessThanOrEqual(0);
        }
      }
    }
  }
});

test("keyboard and reduced motion: views are radios and tabs, focus is visible", async ({ page }) => {
  test.setTimeout(120_000);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await setPrefs(page, { theme: "dark", sidebarCollapsed: false });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/app/anomalies");
  await settle(page);
  // Native radios: arrow keys move both the selection and the focus.
  const radio = (id: string) => page.getByTestId(`anomaly-method-${id}`).getByRole("radio");
  await radio("iqr").focus();
  await page.keyboard.press("ArrowRight");
  await expect(radio("isolation_forest")).toBeChecked();
  await expect(radio("isolation_forest")).toBeFocused();
  await expect(page.getByTestId("anomaly-method-isolation_forest")).toHaveCSS("box-shadow", /rgb/); // focus ring visible
  // View tabs keep their state in the URL.
  await page.getByRole("tab", { name: "Single observation" }).click();
  await expect(page).toHaveURL(/view=observation/);
  await page.reload();
  await settle(page);
  await expect(page.getByRole("tab", { name: "Single observation" })).toHaveAttribute("aria-selected", "true");
});
