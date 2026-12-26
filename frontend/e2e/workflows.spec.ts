/** End-to-end workflows against the real local backend (synthetic data only). */
import { expect, settle, SHOTS, test } from "./fixtures";

const shot = (name: string) => ({ path: `${SHOTS}/${name}.png`, fullPage: true });

test("1 landing → dashboard and 2 readiness", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("launch-dashboard").first().click();
  await expect(page).toHaveURL(/\/app$/);
  await expect(page.getByRole("heading", { level: 1, name: "Overview" })).toBeVisible();
  await expect(page.getByTestId("connection-indicator")).toHaveAttribute("data-status", "ready");
  await settle(page);
  await expect(page.getByRole("region", { name: "Key figures" })).toBeVisible();
  // Readiness reported by the real /ready endpoint.
  const ready = await page.request.get("/api/v1/ready");
  expect(ready.ok()).toBe(true);
  expect((await ready.json()).status).toBe("ready");
});

test("3 cohort creation and 4 patient selection", async ({ page }) => {
  await page.goto("/app/patients");
  await settle(page);
  await page.getByTestId("open-generate").click();
  const name = `e2e cohort ${Date.now() % 100000}`;
  await page.getByLabel("Name", { exact: true }).fill(name);
  await page.getByLabel("Patients", { exact: true }).fill("8");
  await page.getByLabel("Hours per patient").fill("24");
  await page.getByTestId("generate-cohort").click();
  await expect(page.getByText("Cohort generated")).toBeVisible();
  await expect(page.getByTestId("cohort-filter")).toContainText(name);
  await settle(page);
  await page.getByTestId("patient-search").fill("00003");
  await page.getByRole("button", { name: "Apply" }).click();
  const row = page.getByRole("row", { name: /SYN-00003/ });
  await expect(row).toBeVisible();
  await row.click();
  await expect(page).toHaveURL(/\/app\/patients\/SYN-00003/);
  await expect(page.getByRole("heading", { level: 1, name: "SYN-00003" })).toBeVisible();
  await settle(page);
  // Retrospective outcome stays collapsed until asked for.
  await expect(page.getByTestId("retro-toggle")).toHaveAttribute("aria-expanded", "false");
});

test("5–8 simulation: start, pause/resume, manual step, alert and acknowledgement", async ({ page }) => {
  await page.goto("/app/monitoring");
  await settle(page);
  await page.getByTestId("new-session").click();
  // The spin button, not the roster region (also named "Patients" once a session exists).
  await page.getByRole("spinbutton", { name: "Patients", exact: true }).fill("10");
  await page.getByLabel("Alert threshold").fill("0.05"); // low threshold so the replay raises alerts
  await page.getByTestId("create-session").click();
  const status = page.getByTestId("sim-status");
  await expect(status).toBeVisible();
  await expect(page.getByTestId("sim-time")).toHaveText("not started");

  await test.step("5 start", async () => {
    await page.getByTestId("sim-start").click();
    await expect(status).toHaveAttribute("data-status", "running");
    await expect(page.getByTestId("sim-time")).not.toHaveText("not started");
  });

  await test.step("6 pause and resume", async () => {
    await page.getByTestId("sim-pause").click();
    await expect(status).toHaveAttribute("data-status", "paused");
    const t1 = await page.getByTestId("sim-time").textContent();
    await page.waitForTimeout(2500);
    expect(await page.getByTestId("sim-time").textContent()).toBe(t1); // paused clock does not move
    await page.getByTestId("sim-resume").click();
    await expect(status).toHaveAttribute("data-status", "running");
    await page.getByTestId("sim-pause").click();
    await expect(status).toHaveAttribute("data-status", "paused");
  });

  await test.step("7 manual step", async () => {
    const before = await page.getByTestId("sim-time").textContent();
    await page.getByLabel("Steps to advance").fill("6");
    await page.getByTestId("sim-step").click();
    await expect(page.getByTestId("sim-time")).not.toHaveText(before ?? "");
  });

  await test.step("8 alert generation and acknowledgement", async () => {
    for (let i = 0; i < 3 && (await page.getByTestId("ack-button").count()) === 0; i++) {
      await page.getByLabel("Steps to advance").fill("12");
      await page.getByTestId("sim-step").click();
      await settle(page);
    }
    const ack = page.getByTestId("ack-button").first();
    await expect(ack).toBeVisible();
    const before = await page.getByTestId("ack-button").count();
    await page.getByRole("row", { name: /Show SYN-/ }).first().click();
    await expect(page.getByTestId("patient-panel")).toBeVisible();
    await settle(page);
    await page.screenshot(shot("desktop-monitoring-session"));
    await ack.click();
    await page.getByLabel(/note/i).fill("Reviewed in e2e test");
    await page.getByTestId("ack-confirm").click();
    await expect(page.getByText(/Alert #\d+ acknowledged/)).toBeVisible();
    await expect(page.getByTestId("ack-button")).toHaveCount(before - 1);
  });
});

test("9 prediction and 10 SHAP explanation", async ({ page }) => {
  test.setTimeout(180_000);
  await page.goto("/app/predict");
  await settle(page);
  await page.getByTestId("source-custom").click(); // the visible card (label) users click
  await page.getByRole("button", { name: "Fill synthetic example" }).click();
  await page.getByTestId("predict-submit").click();
  await expect(page.getByTestId("prediction-result")).toBeVisible();
  await expect(page.getByTestId("prediction-probability")).toHaveText(/^\d+(\.\d)?%$/);
  await expect(page.getByText("Limited historical context")).toBeVisible();
  await page.getByTestId("explain-prediction").click();
  const ex = page.getByTestId("explanation");
  await expect(ex).toBeVisible({ timeout: 120_000 });
  await expect(ex).toContainText("Base value");
  await expect(ex).not.toContainText(/percentage points? (higher|lower|increase)/i);
  await settle(page);
  await page.screenshot(shot("desktop-prediction-explanation"));

  await page.goto("/app/explain");
  await expect(page.getByTestId("global-explanation")).toBeVisible({ timeout: 120_000 });
  await settle(page);
});

test("11 clinical NLP", async ({ page }) => {
  await page.goto("/app/nlp");
  await settle(page);
  await page.getByTestId("nlp-text").fill("Patient febrile and tachycardic. Denies chest pain. History of pneumonia.");
  await page.getByTestId("nlp-run").click();
  const res = page.getByTestId("nlp-result");
  await expect(res).toBeVisible();
  await expect(res).toContainText(/not probabilities/i);
  await expect(page.getByText("negated", { exact: false }).first()).toBeVisible();
  await settle(page);
  await page.screenshot(shot("desktop-nlp"));
});

test("12 model comparison", async ({ page }) => {
  await page.goto("/app/models");
  await settle(page);
  for (const name of ["Logistic regression", "K-nearest neighbours", "Decision tree", "SVM (RBF)", "Random forest", "Histogram gradient boosting", "XGBoost"]) {
    await expect(page.getByRole("cell", { name, exact: true }).first()).toBeVisible();
  }
  await page.getByRole("columnheader", { name: /AUROC/ }).first().click(); // sortable
  await page.getByRole("tab", { name: "Selected model on test" }).click(); // renamed in Phase 8.7
  await settle(page);
  await expect(page.getByRole("figure").first()).toBeVisible();
  await page.getByRole("tab", { name: "Served artifacts" }).click(); // renamed in Phase 8.7
  await settle(page);
  await expect(page.getByText(/verified/i).first()).toBeVisible();
});

test("13 clustering and PCA", async ({ page }) => {
  await page.goto("/app/unsupervised");
  await settle(page);
  await page.getByTestId("cluster-method").selectOption({ label: "Gaussian mixture" });
  await expect(page.getByText(/Gaussian mixture · cluster sizes/i)).toBeVisible();
  await expect(page.getByText("Explained variance (training patients)")).toBeVisible();
  // Phase 8.8: the report stores per-patient coordinates, so the scatter is drawn (coloured by the chosen method).
  await expect(page.getByTestId("pca-scatter")).toContainText(/Gaussian mixture clusters/);
  await expect(page.getByText(/cannot be drawn without fabricating points/i)).toHaveCount(0);
});

test("14 anomaly detection", async ({ page }) => {
  await page.goto("/app/anomalies");
  await settle(page);
  // Phase 8.7: patient screening moved to its own view.
  await page.getByRole("tab", { name: "Patient screening" }).click();
  await page.getByTestId("anomaly-pid").fill("SYN-00002");
  await page.getByTestId("anomaly-run").click();
  await expect(page.getByTestId("anomaly-result")).toBeVisible();
  await expect(page.getByText(/not a sign of sepsis/i).first()).toBeVisible();
  await settle(page);
});

test("15 theme persists across reloads", async ({ page }) => {
  await page.goto("/app");
  await settle(page);
  const html = page.locator("html");
  const start = await html.getAttribute("data-theme");
  await page.getByTestId("theme-toggle").click();
  const next = await html.getAttribute("data-theme");
  expect(next).not.toBe(start);
  await page.reload();
  await expect(html).toHaveAttribute("data-theme", next!);
  if (next === "dark") await page.screenshot(shot("desktop-dashboard-dark"));
});

test("17 backend-unavailable state", async ({ page, allowFailures }) => {
  // Point the UI at a closed loopback port; the resulting connection failures are expected.
  allowFailures(/127\.0\.0\.1:9\//);
  allowFailures(/Failed to load resource/);
  await page.goto("/app/settings");
  await settle(page);
  await page.getByTestId("api-base").fill("http://127.0.0.1:9/api/v1");
  await page.getByTestId("api-base-save").click();
  await expect(page.getByTestId("connection-indicator")).toHaveAttribute("data-status", "offline", { timeout: 30_000 });
  await page.goto("/app");
  await expect(page.getByText("Backend unreachable").first()).toBeVisible({ timeout: 30_000 });
  await page.screenshot(shot("desktop-backend-unavailable"));
  // Restore the default so later tests use the real backend.
  await page.goto("/app/settings");
  await page.getByTestId("api-base").fill("/api/v1");
  await page.getByTestId("api-base-save").click();
  await expect(page.getByTestId("connection-indicator")).toHaveAttribute("data-status", "ready", { timeout: 30_000 });
});
