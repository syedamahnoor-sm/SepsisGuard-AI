/**
 * Phase 8.8: final audit against the real local backend (a fresh copy of outputs/app, so
 * nothing here touches the user's data or sessions). Covers the 17-step demonstration,
 * side-effect-free monitoring reads, the new research evidence (checked against the
 * backend's own responses), every route at every audited width and theme, accessibility
 * basics and invalid links. Captures go to docs/screenshots/phase8.8/.
 */
import type { APIRequestContext, Page } from "@playwright/test";

import { expect, settle, test } from "./fixtures";

const DIR = "../docs/screenshots/phase8.8";
const API = "/api/v1";
const THEMES = ["light", "dark"] as const;
const WIDTHS = [320, 360, 390, 768, 1024, 1280, 1440, 1920];
const ROUTES: [string, string][] = [
  ["home", "/"],
  ["overview", "/app"],
  ["monitoring", "/app/monitoring"],
  ["patients", "/app/patients"],
  ["alerts", "/app/alerts"],
  ["predict", "/app/predict"],
  ["explain", "/app/explain"],
  ["models", "/app/models"],
  ["clustering", "/app/unsupervised"],
  ["anomaly", "/app/anomalies"],
  ["nlp", "/app/nlp"],
  ["methodology", "/app/methodology"],
  ["settings", "/app/settings"],
  ["about", "/app/about"],
];

test.describe.configure({ mode: "serial" });

async function setPrefs(page: Page, extra: Record<string, unknown>) {
  await page.addInitScript((e) => {
    const k = "sepsisguard.prefs.v1";
    const p = JSON.parse(window.localStorage.getItem(k) ?? "{}");
    window.localStorage.setItem(k, JSON.stringify({ ...p, ...e }));
  }, extra);
}
const overflowX = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

async function shoot(page: Page, name: string) {
  await settle(page);
  const vp = page.viewportSize()!;
  const h = await page.evaluate(() => document.documentElement.scrollHeight);
  await page.setViewportSize({ width: vp.width, height: Math.min(h, 7000) });
  await page.evaluate(() => window.scrollTo(0, 0));
  await settle(page);
  await page.screenshot({ path: `${DIR}/${name}.png` });
  await page.setViewportSize(vp);
}
/** Viewport-only capture, for pages whose content keeps changing (a running replay). */
const shootViewport = (page: Page, name: string) => page.screenshot({ path: `${DIR}/${name}.png` });

/** Newest report of a kind, as the app and the backend choose it. */
async function reportId(req: APIRequestContext, kind: string) {
  const list = await (await req.get(`${API}/analytics/reports`)).json();
  const items = (list.items as { kind: string; report_id: string; created_at?: string }[]).filter((r) => r.kind === kind);
  items.sort((a, b) => String(b.created_at ?? "").localeCompare(String(a.created_at ?? "")));
  return items[0]!.report_id;
}
const n3 = (v: number) => v.toFixed(3);

test("17-step demonstration on the real backend", async ({ page, request }) => {
  test.setTimeout(600_000);
  await setPrefs(page, { theme: "light", sidebarCollapsed: false });
  await page.setViewportSize({ width: 1440, height: 900 });

  await test.step("1 project home", async () => {
    await page.goto("/");
    await settle(page);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    // Captured as home-1440-light by the route screenshot test (no duplicate).
  });
  await test.step("2 overview", async () => {
    await page.getByTestId("launch-dashboard").first().click();
    await expect(page.getByRole("heading", { level: 1, name: "Overview" })).toBeVisible();
    await expect(page.getByTestId("connection-indicator")).toHaveAttribute("data-status", "ready");
    // Every stored report is counted, including the seed and signal studies.
    const n = (await (await request.get(`${API}/analytics/reports`)).json()).total as number;
    await expect(page.getByTestId("metric-reports")).toContainText(String(n));
  });
  await test.step("3 synthetic patients", async () => {
    await page.goto("/app/patients");
    await settle(page);
    await expect(page.getByRole("row", { name: /SYN-00001/ })).toBeVisible();
  });

  let sid = "";
  await test.step("4 create a monitoring session", async () => {
    await page.goto("/app/monitoring");
    await settle(page);
    await page.getByTestId("new-session").click();
    await page.getByRole("spinbutton", { name: "Patients", exact: true }).fill("8");
    await page.getByLabel("Alert threshold").fill("0.05"); // low threshold so the replay raises alerts
    await page.getByTestId("create-session").click();
    await expect(page.getByTestId("sim-time")).toHaveText("not started");
    sid = new URL(page.url()).searchParams.get("session") ?? "";
    expect(sid).toMatch(/^sim-/);
  });
  await test.step("5 start and control the replay (the UI syncs; reads never move the clock)", async () => {
    const syncs: string[] = [];
    page.on("request", (r) => {
      if (r.method() === "POST" && r.url().endsWith(`/simulations/${sid}/sync`)) syncs.push(r.url());
    });
    await page.getByTestId("sim-start").click();
    await expect(page.getByTestId("sim-status")).toHaveAttribute("data-status", "running");
    await expect(page.getByTestId("sim-time")).not.toHaveText("not started", { timeout: 15_000 });
    await expect.poll(() => syncs.length, { timeout: 15_000 }).toBeGreaterThan(0);
    await page.getByTestId("sim-pause").click();
    await expect(page.getByTestId("sim-status")).toHaveAttribute("data-status", "paused");
    // Repeated GETs of a paused session return the same state.
    const a = await (await request.get(`${API}/simulations/${sid}`)).json();
    const b = await (await request.get(`${API}/simulations/${sid}`)).json();
    expect(b.current_time).toBe(a.current_time);
    expect(b.clock).toEqual({ pending_steps: 0, sync_required: false });
    await page.getByLabel("Steps to advance").fill("12");
    await page.getByTestId("sim-step").click();
    await settle(page);
  });
  await test.step("6 patient risk and observations", async () => {
    for (let i = 0; i < 3 && (await page.getByTestId("ack-button").count()) === 0; i++) {
      await page.getByLabel("Steps to advance").fill("12");
      await page.getByTestId("sim-step").click();
      await settle(page);
    }
    await page.getByRole("row", { name: /Show SYN-/ }).first().click();
    await expect(page.getByTestId("patient-panel")).toBeVisible();
    await settle(page);
    await shoot(page, "demo-06-monitoring-patient-1440-light");
  });
  await test.step("7 review and acknowledge an alert", async () => {
    const before = await page.getByTestId("ack-button").count();
    expect(before).toBeGreaterThan(0);
    const opener = page.getByTestId("ack-button").first();
    await opener.click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toBeVisible();
    await page.getByLabel(/note/i).fill("Reviewed in the Phase 8.8 demo test");
    await shootViewport(page, "demo-07-acknowledge-dialog-1440-light");
    await page.getByTestId("ack-confirm").click();
    await expect(page.getByText(/Alert #\d+ acknowledged/)).toBeVisible();
    await expect(page.getByTestId("ack-button")).toHaveCount(before - 1);
    // The acknowledgement is stored by the backend.
    const acked = await (await request.get(`${API}/alerts?session_id=${sid}&acknowledged=true&limit=50`)).json();
    expect(acked.total).toBeGreaterThanOrEqual(1);
  });
  await test.step("8 interactive risk prediction", async () => {
    await page.goto("/app/predict");
    await settle(page);
    await page.getByTestId("source-custom").click();
    await page.getByRole("button", { name: "Fill synthetic example" }).click();
    await page.getByTestId("predict-submit").click();
    await expect(page.getByTestId("prediction-probability")).toHaveText(/^\d+(\.\d)?%$/);
  });
  await test.step("9 generate an explanation", async () => {
    await page.getByTestId("explain-prediction").click();
    await expect(page.getByTestId("explanation")).toBeVisible({ timeout: 60_000 });
    await settle(page);
    await shoot(page, "demo-09-prediction-explanation-1440-light");
  });
  await test.step("10 explainability workspace", async () => {
    await page.goto("/app/explain");
    await expect(page.getByTestId("global-explanation")).toBeVisible({ timeout: 120_000 });
  });
  await test.step("11 compare supervised models", async () => {
    await page.goto("/app/models");
    await settle(page);
    await expect(page.getByTestId("research-selected")).not.toHaveText("…");
    await page.getByRole("tab", { name: "Protocol & robustness" }).click();
    await expect(page.getByTestId("tuning-table")).toBeVisible();
  });
  await test.step("12 clustering and PCA", async () => {
    await page.goto("/app/unsupervised");
    await settle(page);
    await expect(page.getByTestId("pca-scatter")).toBeVisible();
  });
  await test.step("13 investigate an anomaly", async () => {
    await page.goto("/app/anomalies");
    await settle(page);
    await expect(page.getByTestId("anomaly-score-distribution")).toBeVisible();
    await page.getByRole("tab", { name: "Patient screening" }).click();
    await page.getByTestId("anomaly-pid").fill("SYN-00002");
    await page.getByTestId("anomaly-run").click();
    await expect(page.getByTestId("anomaly-result")).toBeVisible();
    await settle(page);
    await shoot(page, "demo-13-anomaly-screening-1440-light");
  });
  await test.step("14–15 classify a synthetic note and inspect its concepts", async () => {
    await page.goto("/app/nlp");
    await settle(page);
    await page.getByTestId("nlp-text").fill("Patient febrile and tachycardic. Denies chest pain. History of pneumonia.");
    await page.getByTestId("nlp-run").click();
    await expect(page.getByTestId("nlp-result")).toBeVisible();
    await expect(page.getByTestId("concept-counts")).toBeVisible();
    await settle(page);
    await shoot(page, "demo-15-nlp-concepts-1440-light");
  });
  await test.step("16 multimodal results", async () => {
    await page.goto("/app/nlp?view=multimodal");
    await settle(page);
    await expect(page.getByTestId("multimodal-caveat")).toBeVisible();
  });
  await test.step("17 research methodology", async () => {
    await page.goto("/app/methodology");
    await settle(page);
    await expect(page.getByRole("heading", { level: 1, name: /Methodology/ })).toBeVisible();
    const seed = await reportId(request, "seed_study");
    const report = await (await request.get(`${API}/analytics/reports/${seed}/summary`)).json();
    const seedCount = report.data.n_seeds ?? report.data.seeds?.length;
    expect(seedCount).toBeGreaterThan(1);
    await expect(page.getByText(`A stored seed study repeats the supervised experiment over ${seedCount} seeds`, { exact: false })).toBeVisible();
  });
});

test("research evidence matches the stored reports", async ({ page, request }) => {
  test.setTimeout(240_000);
  await setPrefs(page, { theme: "light", sidebarCollapsed: false });
  await page.setViewportSize({ width: 1440, height: 900 });

  // PCA: as many points as stored patients, from the newest unsupervised report.
  const pca = (await (await request.get(`${API}/unsupervised/pca`)).json()).data;
  await page.goto("/app/unsupervised");
  await settle(page);
  const scatter = page.getByTestId("pca-scatter");
  await expect(scatter).toContainText(`${pca.scores.patients.length} patients on the first two principal components`);
  await scatter.getByRole("button", { name: /table/i }).first().click();
  await expect(scatter.getByRole("row")).toHaveCount(pca.scores.patients.length + 1);
  await shoot(page, "research-pca-table-1440-light");

  // Anomaly histogram: stored group sizes and threshold.
  const an = (await (await request.get(`${API}/unsupervised/anomaly`)).json()).data;
  const iqr = an.iqr.score_distribution;
  await page.goto("/app/anomalies");
  await settle(page);
  const hist = page.getByTestId("anomaly-score-distribution");
  await expect(hist).toContainText(`Injected artifact (ground truth) ${iqr.groups.injected_artifact.n} rows`);
  await expect(hist).toContainText(`Other rows (incl. unusual but valid) ${iqr.groups.other_rows.n} rows`);
  await page.getByTestId("anomaly-method-isolation_forest").click();
  await expect(page.getByText(`Score distribution · Isolation Forest`)).toBeVisible();

  // Tuning and studies.
  const sup = await reportId(request, "supervised");
  const tuning = (await (await request.get(`${API}/analytics/reports/${sup}/tuning`)).json()).data;
  const seed = await reportId(request, "seed_study");
  const seedTest = (await (await request.get(`${API}/analytics/reports/${seed}/selected_model_test`)).json()).data;
  const signal = await reportId(request, "signal_study");
  const results = (await (await request.get(`${API}/analytics/reports/${signal}/results`)).json()).data;
  await page.goto("/app/models?view=protocol");
  await settle(page);
  const t = page.getByTestId("tuning-table");
  const xgb = tuning.per_model.xgboost;
  await expect(t.getByRole("row", { name: /XGBoost/ })).toContainText(`${n3(xgb.best_cv_score)} ± ${n3(xgb.cv_score_std)}`);
  await expect(page.getByTestId("seed-study")).toContainText(`${n3(seedTest.auprc.mean)} ± ${n3(seedTest.auprc.sd)}`);
  const sig = page.getByTestId("signal-study");
  for (const arm of ["absent", "weak", "strong"]) {
    await expect(sig.getByRole("row", { name: new RegExp(`^${arm}`, "i") })).toContainText(`${n3(results[arm].selected_model_test.auprc.mean)} ± ${n3(results[arm].selected_model_test.auprc.sd)}`);
  }
  await expect(page.getByTestId("selection-seed-dependence")).toBeVisible();
  for (const theme of THEMES) {
    await setPrefs(page, { theme });
    await page.goto("/app/models?view=protocol");
    await shoot(page, `research-protocol-1440-${theme}`);
  }
});

test("route screenshots: desktop both themes, tablet and mobile", async ({ page }) => {
  test.setTimeout(900_000);
  for (const theme of THEMES) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: 1440, height: 900 });
    for (const [name, path] of ROUTES) {
      await page.goto(path);
      await settle(page);
      await expect(page.getByRole("heading", { level: 1 })).toHaveCount(1);
      await shoot(page, `${name}-1440-${theme}`);
    }
  }
  // Tablet in light and mobile in dark: each layout once per route, both themes covered.
  for (const [w, theme] of [
    [768, "light"],
    [390, "dark"],
  ] as const) {
    await setPrefs(page, { theme, sidebarCollapsed: false });
    await page.setViewportSize({ width: w, height: w === 768 ? 1024 : 844 });
    for (const [name, path] of ROUTES) {
      await page.goto(path);
      await settle(page);
      expect(await overflowX(page), `${path} at ${w}`).toBeLessThanOrEqual(0);
      await shoot(page, `${name}-${w}-${theme}`);
    }
  }
});

test("no horizontal scroll on any route, width, theme or sidebar state", async ({ page }) => {
  test.setTimeout(1_200_000);
  const bad: string[] = [];
  for (const theme of THEMES) {
    for (const collapsed of [false, true]) {
      await setPrefs(page, { theme, sidebarCollapsed: collapsed });
      for (const w of WIDTHS) {
        // The collapsed sidebar only exists on desktop layouts; skip duplicate mobile runs.
        if (collapsed && w < 1024) continue;
        await page.setViewportSize({ width: w, height: 900 });
        for (const [, path] of ROUTES) {
          await page.goto(path);
          await settle(page);
          const o = await overflowX(page);
          if (o > 0) bad.push(`${path} ${w} ${theme} ${collapsed ? "collapsed" : "expanded"}: ${o}px`);
        }
      }
    }
  }
  expect(bad).toEqual([]);
});

test("accessibility basics on every route", async ({ page }) => {
  test.setTimeout(300_000);
  await setPrefs(page, { theme: "light", sidebarCollapsed: false });
  for (const [w, h] of [
    [1440, 900],
    [390, 844],
  ] as const) {
    await page.setViewportSize({ width: w, height: h });
    for (const [, path] of ROUTES) {
      await page.goto(path);
      await settle(page);
      await expect(page.getByRole("heading", { level: 1 }), path).toHaveCount(1);
      await expect(page.getByRole("main"), path).toHaveCount(1);
      // Every button and link has an accessible name; every form control has a label.
      const unnamed = await page.evaluate(() => {
        const out: string[] = [];
        for (const el of Array.from(document.querySelectorAll("button, a[href], input:not([type=hidden]), select, textarea"))) {
          const e = el as HTMLElement;
          if (e.closest("[aria-hidden=true]") || e.offsetParent === null) continue;
          const name = (e.getAttribute("aria-label") ?? "") + (e.getAttribute("aria-labelledby") ? "x" : "") + (e.textContent ?? "").trim() + (e.getAttribute("title") ?? "");
          const labelled = (e as HTMLInputElement).labels?.length ? "x" : "";
          if (!name && !labelled) out.push(`${e.tagName.toLowerCase()} ${e.outerHTML.slice(0, 80)}`);
        }
        return out;
      });
      expect(unnamed, `${path} at ${w}`).toEqual([]);
      if (w === 390) {
        // Touch targets: interactive controls are at least 24 px in both dimensions (WCAG 2.2 AA).
        const small = await page.evaluate(() =>
          Array.from(document.querySelectorAll("button, [role=tab], [role=radio], select, input:not([type=hidden]):not([type=radio]):not([type=checkbox])"))
            .map((el) => el as HTMLElement)
            .filter((e) => e.offsetParent !== null && !e.closest("[aria-hidden=true]") && !e.closest(".recharts-wrapper"))
            .map((e) => ({ e, r: e.getBoundingClientRect() }))
            .filter(({ r }) => r.width > 0 && (r.width < 24 || r.height < 24))
            .map(({ e, r }) => `${e.tagName.toLowerCase()} "${(e.textContent ?? e.getAttribute("aria-label") ?? "").trim().slice(0, 30)}" ${Math.round(r.width)}x${Math.round(r.height)}`),
        );
        expect(small, `${path} touch targets`).toEqual([]);
      }
    }
  }
});

test("invalid links and missing data are explained, never shown as data", async ({ page, allowFailures }) => {
  // The missing patient and session are real 404s from the backend, shown as such.
  allowFailures(/status of 404/);
  await setPrefs(page, { theme: "light", sidebarCollapsed: false });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/app/patients/SYN-00001?cohort=coh-bogus");
  await expect(page.getByRole("heading", { level: 1, name: "Patient link not valid" })).toBeVisible();
  await shoot(page, "state-invalid-patient-link-1440-light");
  await page.goto("/app/patients/SYN-09999");
  await expect(page.getByText("Patient not found")).toBeVisible();
  await page.goto("/app/monitoring?session=sim-0123456789abcdef");
  await settle(page);
  // With other sessions the error offers the most recent one; with none, the empty state names the link.
  await expect(page.getByRole("button", { name: "Show the most recent session instead" }).or(page.getByTestId("missing-session"))).toBeVisible();
  await page.goto("/app/does-not-exist");
  await expect(page.getByRole("heading", { level: 1 })).toContainText(/not found/i);
});
