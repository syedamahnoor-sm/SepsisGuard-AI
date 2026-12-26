import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

import { defineConfig, devices } from "@playwright/test";

const here = path.dirname(fileURLToPath(import.meta.url));
const isWindows = process.platform === "win32";
const windowsPython = path.join(here, "..", ".venv-windows", "Scripts", "python.exe");
const API_PORT = Number(process.env.SG_E2E_API_PORT ?? 8765);
const WEB_PORT = Number(process.env.SG_E2E_WEB_PORT ?? 5174);

// Project-local copies of libnss3 / libnspr4 / libasound (scripts/setup-browser.sh) are
// exposed to Chromium only, never to the rest of the system.
const syslibs = path.join(here, ".tools/syslibs/root/usr/lib/x86_64-linux-gnu");
const browserEnv: Record<string, string> = Object.fromEntries(
  Object.entries(process.env).filter((e): e is [string, string] => typeof e[1] === "string"),
);
if (!isWindows && existsSync(syslibs)) {
  browserEnv.LD_LIBRARY_PATH = [syslibs, process.env.LD_LIBRARY_PATH].filter(Boolean).join(":");
}

export default defineConfig({
  testDir: "./e2e",
  outputDir: "./test-results",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 90_000,
  expect: { timeout: 15_000 },
  reporter: [["list"], ["html", { open: "never", outputFolder: "playwright-report" }]],
  use: {
    baseURL: `http://127.0.0.1:${WEB_PORT}`,
    headless: true,
    trace: "retain-on-failure",
    launchOptions: { env: browserEnv, executablePath: process.env.SG_E2E_BROWSER_EXECUTABLE },
    // Charts skip animation under reduced motion, so screenshots show final states.
    contextOptions: { reducedMotion: "reduce" },
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } }, testIgnore: /mobile\.spec\.ts/ },
    { name: "mobile", use: { ...devices["Desktop Chrome"], viewport: { width: 390, height: 844 }, isMobile: false, hasTouch: true }, testMatch: /mobile\.spec\.ts$/ },
  ],
  webServer: process.env.SG_E2E_EXTERNAL === "1" ? undefined : [
    {
      command: isWindows ? `"${windowsPython}" e2e/start_backend.py` : "bash e2e/start-backend.sh",
      url: `http://127.0.0.1:${API_PORT}/api/v1/health`,
      timeout: 120_000,
      reuseExistingServer: false,
      stdout: "ignore",
      stderr: "pipe",
      env: { SG_E2E_API_PORT: String(API_PORT), MPLBACKEND: "Agg", OMP_NUM_THREADS: "2", OPENBLAS_NUM_THREADS: "2" },
    },
    {
      // Its own mode, so a developer's `vite` dev server for this project can keep running
      // (Vite refuses a second dev process with the same command, root, config and mode).
      command: `node node_modules/vite/bin/vite.js --port ${WEB_PORT} --strictPort --mode e2e`,
      url: `http://127.0.0.1:${WEB_PORT}/`,
      timeout: 60_000,
      reuseExistingServer: false,
      env: { SG_API_TARGET: `http://127.0.0.1:${API_PORT}` },
    },
  ],
});
