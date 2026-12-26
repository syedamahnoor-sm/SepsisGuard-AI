/** Mocked-backend helpers for unit/component tests (no network). */
import { QueryClient } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { createMemoryRouter, RouterProvider, type RouteObject } from "react-router";
import { vi } from "vitest";

import { Providers } from "../App";
import { api } from "../api/client";

import dashboard from "./fixtures/dashboard.json";
import health from "./fixtures/health.json";
import models from "./fixtures/models.json";
import preferences from "./fixtures/preferences.json";
import ready from "./fixtures/ready.json";
import reports from "./fixtures/reports.json";
import cohorts from "./fixtures/cohorts.json";
import sessions from "./fixtures/sessions.json";

export type Call = { method: string; path: string; query: URLSearchParams; body: unknown; headers: Headers };
export type Reply = { status?: number; body?: unknown } | ((call: Call) => { status?: number; body?: unknown } | Promise<{ status?: number; body?: unknown }>);
export type Routes = Record<string, Reply>;

export const LIMITS = {
  limits: {
    max_request_bytes: 1000000, max_history_rows: 500, max_batch_patients: 50, max_batch_rows: 5000, max_page_size: 200,
    max_cohort_patients: 200, max_cohort_hours: 96, max_sessions: 50, max_session_patients: 20, max_steps_per_request: 24,
    max_text_chars: 2000, job_queue_size: 8, job_timeout_seconds: 300,
  },
  valid_ranges: {
    age: [0, 120], heart_rate: [20, 250], oxygen_saturation: [50, 100], temperature: [30, 43], systolic_bp: [50, 250],
    diastolic_bp: [20, 150], mean_arterial_pressure: [30, 200], respiratory_rate: [4, 60], wbc_count: [0.1, 100], lactate: [0.1, 20],
  },
};

export const BASE_ROUTES: Routes = {
  "GET /health": { body: health },
  "GET /ready": { body: ready },
  "GET /models": { body: models },
  "GET /limits": { body: LIMITS },
  "GET /preferences": { body: preferences },
  "GET /dashboard/summary": { body: dashboard },
  "GET /analytics/reports": { body: reports },
  "GET /cohorts": { body: cohorts },
  "GET /simulations": { body: sessions },
  "GET /alerts": { body: { total: 0, limit: 25, offset: 0, items: [] } },
};

/** Stub fetch with a route table ("METHOD /path" relative to /api/v1). Returns recorded calls. */
export function mockApi(routes: Routes = {}) {
  const table = { ...BASE_ROUTES, ...routes };
  const calls: Call[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), "http://127.0.0.1:5173");
    const path = url.pathname.replace(/^\/api\/v1/, "");
    const method = (init?.method ?? "GET").toUpperCase();
    const body = typeof init?.body === "string" ? JSON.parse(init.body) : undefined;
    const call: Call = { method, path, query: url.searchParams, body, headers: new Headers(init?.headers) };
    calls.push(call);
    if (init?.signal?.aborted) throw new DOMException("aborted", "AbortError");
    const key = Object.keys(table).find((k) => {
      const [m, p] = k.split(" ");
      if (m !== method) return false;
      const re = new RegExp("^" + p!.replace(/:[a-z_]+/gi, "[^/]+") + "$");
      return re.test(path);
    });
    if (!key) return new Response(JSON.stringify({ error: { code: "not_found", message: `no mock for ${method} ${path}` } }), { status: 404 });
    const r = table[key]!;
    const res = typeof r === "function" ? await r(call) : r;
    return new Response(res.body === undefined ? null : JSON.stringify(res.body), {
      status: res.status ?? 200,
      headers: { "content-type": "application/json", "x-request-id": "srv-test" },
    });
  });
  vi.stubGlobal("fetch", fetchMock);
  api.setBaseUrl("/api/v1");
  return { calls, fetchMock };
}

export function testClient() {
  return new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 0 }, mutations: { retry: false } } });
}

/** Render an element inside the app providers and a memory router. */
export function renderWithApp(ui: ReactElement, { path = "/app", route = "/app", state }: { path?: string; route?: string; state?: unknown } = {}) {
  const routes: RouteObject[] = [{ path: route, element: ui }];
  const router = createMemoryRouter(routes, { initialEntries: [state === undefined ? path : { pathname: path, state }] });
  const client = testClient();
  const utils = render(
    <Providers client={client}>
      <RouterProvider router={router} />
    </Providers>,
  );
  return { ...utils, client, router };
}
