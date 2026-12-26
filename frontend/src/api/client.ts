/**
 * The single HTTP client for the SepsisGuard backend.
 *
 * - Base URL: same-origin "/api/v1" by default (the Vite dev/preview server proxies it to
 *   the loopback backend). An absolute override is accepted only for loopback hosts.
 * - Every request carries an X-Request-ID; the server echoes it and it is attached to
 *   errors so a failure can be matched with the server log.
 * - Requests time out, can be cancelled with an AbortSignal, and errors are parsed into
 *   a typed ApiError from the backend's {"error": {...}} envelope.
 * - Retries are the caller's (TanStack Query) decision: see shouldRetry().
 */

export const DEFAULT_API_BASE = "/api/v1";
export const DEFAULT_TIMEOUT_MS = 30_000;

export type ErrorDetail = {
  loc?: (string | number)[];
  msg?: string;
  type?: string;
  severity?: string;
  check?: string;
  message?: string;
  column?: string | null;
  count?: number | null;
};

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: ErrorDetail[];
  readonly requestId: string | null;

  constructor(
    status: number,
    code: string,
    message: string,
    details: ErrorDetail[] = [],
    requestId: string | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
  }

  /** Network failure or timeout: the backend could not be reached. */
  get isUnreachable(): boolean {
    return this.status === 0;
  }
}

/** Human-readable explanation for each status the backend uses. */
export function describeError(err: unknown): { title: string; message: string; hint?: string } {
  if (!(err instanceof ApiError)) {
    return { title: "Unexpected error", message: err instanceof Error ? err.message : String(err) };
  }
  const hints: Record<number, { title: string; hint?: string }> = {
    0: {
      title: "Backend unreachable",
      hint: "Start it with `uv run sepsis-synth serve --data-dir outputs/app` and retry.",
    },
    400: { title: "Request rejected" },
    404: { title: "Not found" },
    409: { title: "Not possible in the current state" },
    413: { title: "Limit exceeded", hint: "Reduce the size of the request." },
    422: { title: "Invalid input" },
    429: { title: "Server busy", hint: "Capacity is bounded; wait a moment and retry." },
    500: { title: "Server error", hint: "The server logged the details under the request ID." },
    503: { title: "Unavailable", hint: "A model, report or artifact is not available." },
  };
  const h = hints[err.status] ?? { title: `Error ${err.status}` };
  return { title: h.title, message: err.message, hint: h.hint };
}

/** Retry policy: only idempotent reads, only for transient failures, at most twice. */
export function shouldRetry(failureCount: number, err: unknown): boolean {
  if (failureCount >= 2) return false;
  if (!(err instanceof ApiError)) return false;
  return err.status === 0 || err.status === 429 || err.status === 503 || err.status >= 500;
}

// http only: the local backend serves plain HTTP on loopback, and the production CSP
// allows exactly these origins (connect-src).
const LOOPBACK = /^http:\/\/(127\.0\.0\.1|localhost|\[::1\])(?::(\d{1,5}))?(\/[A-Za-z0-9/_.-]*)?$/;

/** Accepts "/api/v1"-style same-origin paths or absolute loopback URLs only. */
export function validateApiBase(value: string): string | null {
  const v = value.trim().replace(/\/+$/, "");
  if (v === "") return null;
  // Same-origin path: one leading slash. "//host/..." is protocol-relative (another
  // origin) and is rejected, as is any backslash.
  if (/^\/(?!\/)[A-Za-z0-9/_.-]*$/.test(v)) return v;
  const m = LOOPBACK.exec(v);
  if (m && (m[2] === undefined || (Number(m[2]) >= 1 && Number(m[2]) <= 65535))) return v;
  return null;
}

function newRequestId(): string {
  const bytes = new Uint8Array(8);
  crypto.getRandomValues(bytes);
  return "ui-" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

export type Query = Record<string, string | number | boolean | null | undefined>;

export type RequestOptions = {
  query?: Query;
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
  /** Non-2xx statuses whose body is a normal response (e.g. 503 from /ready). */
  okStatuses?: number[];
};

export type RawResponse<T> = { status: number; data: T; requestId: string | null };

export class ApiClient {
  private base: string;

  constructor(base: string = DEFAULT_API_BASE) {
    this.base = validateApiBase(base) ?? DEFAULT_API_BASE;
  }

  get baseUrl(): string {
    return this.base;
  }

  setBaseUrl(base: string): void {
    const ok = validateApiBase(base);
    if (!ok) throw new Error("API base must be a same-origin path or a loopback URL");
    this.base = ok;
  }

  url(path: string, query?: Query): string {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(query ?? {})) {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    }
    const s = qs.toString();
    return `${this.base}${path}${s ? `?${s}` : ""}`;
  }

  async raw<T>(method: string, path: string, opts: RequestOptions = {}): Promise<RawResponse<T>> {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort("timeout"), opts.timeoutMs ?? DEFAULT_TIMEOUT_MS);
    const onAbort = () => controller.abort(opts.signal?.reason ?? "cancelled");
    if (opts.signal) {
      if (opts.signal.aborted) onAbort();
      else opts.signal.addEventListener("abort", onAbort, { once: true });
    }
    const requestId = newRequestId();
    const headers: Record<string, string> = { Accept: "application/json", "X-Request-ID": requestId };
    let body: string | undefined;
    if (opts.body !== undefined) {
      headers["Content-Type"] = "application/json";
      body = JSON.stringify(opts.body);
    }
    const cleanup = () => {
      clearTimeout(timeout);
      opts.signal?.removeEventListener("abort", onAbort);
    };
    const failure = (): never => {
      if (controller.signal.aborted && controller.signal.reason === "timeout") {
        throw new ApiError(0, "timeout", "The request timed out.", [], requestId);
      }
      if (opts.signal?.aborted) {
        // Cancelled by the caller (e.g. a newer selection superseded this request).
        throw new DOMException("Request cancelled", "AbortError");
      }
      throw new ApiError(0, "network_error", "The backend could not be reached.", [], requestId);
    };
    let res: Response;
    let text: string;
    try {
      res = await fetch(this.url(path, opts.query), {
        method,
        headers,
        body,
        signal: controller.signal,
        credentials: "omit",
        cache: "no-store",
        referrerPolicy: "no-referrer",
      });
      // The timeout and caller cancellation also cover reading the body.
      text = await res.text();
    } catch {
      return failure();
    } finally {
      cleanup();
    }
    const rid = res.headers.get("x-request-id") ?? requestId;
    let data: unknown = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        throw new ApiError(res.status || 502, "invalid_response", "The server returned non-JSON content.", [], rid);
      }
    }
    if (!res.ok && !opts.okStatuses?.includes(res.status)) {
      const env = (data as { error?: { code?: string; message?: string; details?: ErrorDetail[] } })?.error;
      throw new ApiError(
        res.status,
        env?.code ?? `http_${res.status}`,
        env?.message ?? res.statusText ?? "Request failed",
        Array.isArray(env?.details) ? env.details : [],
        rid,
      );
    }
    return { status: res.status, data: data as T, requestId: rid };
  }

  async get<T>(path: string, opts?: RequestOptions): Promise<T> {
    return (await this.raw<T>("GET", path, opts)).data;
  }
  async post<T>(path: string, body?: unknown, opts?: RequestOptions): Promise<T> {
    return (await this.raw<T>("POST", path, { ...opts, body })).data;
  }
  async put<T>(path: string, body?: unknown, opts?: RequestOptions): Promise<T> {
    return (await this.raw<T>("PUT", path, { ...opts, body })).data;
  }
  async delete<T>(path: string, opts?: RequestOptions): Promise<T> {
    return (await this.raw<T>("DELETE", path, opts)).data;
  }
}

export const api = new ApiClient();
