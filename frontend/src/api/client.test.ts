import { describe, expect, it, vi } from "vitest";

import { ApiClient, ApiError, describeError, shouldRetry, validateApiBase } from "./client";

function stubFetch(status: number, body: unknown) {
  const f = vi.fn(async () => new Response(body === undefined ? null : JSON.stringify(body), { status, headers: { "x-request-id": "srv-1" } }));
  vi.stubGlobal("fetch", f);
  return f;
}

describe("ApiClient", () => {
  it("sends a request ID, omits credentials and encodes query parameters", async () => {
    const f = stubFetch(200, { ok: true });
    const c = new ApiClient("/api/v1");
    await c.get("/patients", { query: { q: "SYN 1", limit: 20, offset: undefined } });
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/v1/patients?q=SYN+1&limit=20");
    const h = init.headers as Record<string, string>;
    expect(h["X-Request-ID"]).toMatch(/^ui-[0-9a-f]{16}$/);
    expect(init.credentials).toBe("omit");
  });

  it.each([400, 404, 409, 413, 422, 429, 500, 503])("turns HTTP %i into a typed ApiError", async (status) => {
    stubFetch(status, { error: { code: "some_code", message: "backend says no", details: [{ loc: ["body", "x"], msg: "bad" }] } });
    const err = await new ApiClient("/api/v1").get<never>("/x").catch((e: unknown) => e as ApiError);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(status);
    expect(err.code).toBe("some_code");
    expect(err.message).toBe("backend says no");
    expect(err.requestId).toBe("srv-1");
    expect(describeError(err).title).not.toMatch(/^Error /); // every status has a specific title
  });

  it("reports an unreachable backend as status 0", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    const err = await new ApiClient("/api/v1").get<never>("/health").catch((e: unknown) => e as ApiError);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.isUnreachable).toBe(true);
    expect(describeError(err).title).toBe("Backend unreachable");
  });

  it("times out and distinguishes timeouts from caller cancellation", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((_u: string, init: RequestInit) => new Promise((_r, reject) => init.signal!.addEventListener("abort", () => reject(new DOMException("a", "AbortError"))))),
    );
    const c = new ApiClient("/api/v1");
    const t = await c.get<never>("/slow", { timeoutMs: 20 }).catch((e: unknown) => e as ApiError);
    expect(t).toBeInstanceOf(ApiError);
    expect(t.code).toBe("timeout");
    const ctl = new AbortController();
    const p = c.get<never>("/slow", { signal: ctl.signal }).catch((e: unknown) => e as ApiError);
    ctl.abort();
    const cancelled = await p;
    expect(cancelled).toBeInstanceOf(DOMException);
    expect(cancelled.name).toBe("AbortError");
  });

  it("rejects non-JSON responses", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>", { status: 200 })));
    const err = await new ApiClient("/api/v1").get<never>("/x").catch((e: unknown) => e as ApiError);
    expect(err.code).toBe("invalid_response");
  });
});

describe("retry policy", () => {
  it("retries transient failures at most twice and never client errors", () => {
    expect(shouldRetry(0, new ApiError(503, "x", "x"))).toBe(true);
    expect(shouldRetry(0, new ApiError(0, "network_error", "x"))).toBe(true);
    expect(shouldRetry(2, new ApiError(503, "x", "x"))).toBe(false);
    for (const s of [400, 404, 409, 413, 422]) expect(shouldRetry(0, new ApiError(s, "x", "x"))).toBe(false);
    expect(shouldRetry(0, new Error("other"))).toBe(false);
  });
});

describe("validateApiBase", () => {
  it("accepts same-origin paths and loopback URLs only", () => {
    expect(validateApiBase("/api/v1/")).toBe("/api/v1");
    expect(validateApiBase("http://127.0.0.1:8000/api/v1")).toBe("http://127.0.0.1:8000/api/v1");
    expect(validateApiBase("http://localhost:8000")).toBe("http://localhost:8000");
    expect(validateApiBase("http://[::1]:8000/api/v1")).toBe("http://[::1]:8000/api/v1");
    for (const bad of ["https://example.com/api", "http://10.0.0.5:8000", "javascript:alert(1)", "//evil.test/api", "http://127.0.0.1.evil.test", ""]) {
      expect(validateApiBase(bad)).toBeNull();
    }
    expect(() => new ApiClient("/api/v1").setBaseUrl("https://example.com")).toThrow();
  });
});
