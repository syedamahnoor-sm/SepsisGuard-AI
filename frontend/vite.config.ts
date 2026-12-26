/// <reference types="vitest/config" />
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { readFileSync } from "node:fs";
import { defineConfig, type Plugin } from "vite";

const pkg = JSON.parse(readFileSync(new URL("./package.json", import.meta.url), "utf8")) as { version: string };

// Production builds get a strict Content-Security-Policy (no inline or remote scripts,
// no third-party origins). The dev server is left without it because Vite's hot
// reload injects inline scripts.
const CSP = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data:",
  "font-src 'self'",
  "connect-src 'self' http://127.0.0.1:* http://localhost:*",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
].join("; ");
const cspPlugin = (): Plugin => ({
  name: "sepsisguard-csp",
  apply: "build",
  transformIndexHtml: (html) =>
    html.replace(
      "<meta charset=\"UTF-8\" />",
      `<meta charset="UTF-8" />\n    <meta http-equiv="Content-Security-Policy" content="${CSP}" />`,
    ),
});

// The browser talks to the Vite server only (same origin); Vite forwards /api to the
// FastAPI backend on loopback. changeOrigin stays false so the backend sees a loopback
// Host header (it rejects anything else), and its CORS/Host rules are left unchanged.
const apiTarget = process.env.SG_API_TARGET ?? "http://127.0.0.1:8000";
if (!/^http:\/\/(127\.0\.0\.1|localhost|\[::1\]):\d+$/.test(apiTarget)) {
  throw new Error(`SG_API_TARGET must be a loopback http URL, got ${apiTarget}`);
}
const proxy = { "/api": { target: apiTarget, changeOrigin: false } };

export default defineConfig({
  plugins: [react(), tailwindcss(), cspPlugin()],
  define: { __APP_VERSION__: JSON.stringify(pkg.version) },
  server: { host: "127.0.0.1", port: 5173, strictPort: true, proxy },
  preview: { host: "127.0.0.1", port: 4173, strictPort: true, proxy },
  build: {
    sourcemap: false,
    chunkSizeWarningLimit: 700,
    // No manual chunks: the bundler splits at the lazy route boundaries, so Recharts is
    // loaded only by pages that draw charts (the landing page and shell never fetch it).
  },
  test: {
    environment: "jsdom",
    globals: false,
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    css: false,
    restoreMocks: true,
  },
});
