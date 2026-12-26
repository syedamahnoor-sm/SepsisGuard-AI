/**
 * Local, non-sensitive UI preferences, persisted in localStorage under one key.
 * Only display/behaviour settings live here: no patient data, histories, notes,
 * credentials or server responses are ever written to browser storage.
 * Server-side preferences (selected model, default cohort) live in the backend.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

import { api, validateApiBase } from "../api/client";

export const PREFS_KEY = "sepsisguard.prefs.v1";

export type ThemePref = "light" | "dark" | "system";

export type Prefs = {
  theme: ThemePref;
  /** Simulation/alert polling interval while a simulation is running. */
  pollIntervalMs: number;
  /** Same-origin path ("/api/v1") or loopback URL. */
  apiBase: string;
  chartGrid: boolean;
  chartAnimation: boolean;
  /** Defaults for new simulation sessions. */
  simPatients: number;
  simSpeed: number;
  simStepHours: number;
  simCooldownHours: number;
  sidebarCollapsed: boolean;
};

export const DEFAULT_PREFS: Prefs = {
  theme: "light", // light is the default presentation; a saved choice (incl. "system") is respected
  pollIntervalMs: 2_000,
  apiBase: "/api/v1",
  chartGrid: true,
  chartAnimation: true,
  simPatients: 6,
  simSpeed: 1,
  simStepHours: 1,
  simCooldownHours: 6,
  sidebarCollapsed: false,
};

const clamp = (v: unknown, lo: number, hi: number, d: number) =>
  typeof v === "number" && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d;

/** Parses stored JSON defensively: unknown keys are dropped and values are clamped. */
export function sanitizePrefs(raw: unknown): Prefs {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const d = DEFAULT_PREFS;
  return {
    theme: r.theme === "light" || r.theme === "dark" || r.theme === "system" ? r.theme : d.theme,
    pollIntervalMs: clamp(r.pollIntervalMs, 1_000, 10_000, d.pollIntervalMs),
    apiBase: typeof r.apiBase === "string" && validateApiBase(r.apiBase) ? (validateApiBase(r.apiBase) as string) : d.apiBase,
    chartGrid: typeof r.chartGrid === "boolean" ? r.chartGrid : d.chartGrid,
    chartAnimation: typeof r.chartAnimation === "boolean" ? r.chartAnimation : d.chartAnimation,
    simPatients: Math.round(clamp(r.simPatients, 1, 20, d.simPatients)),
    simSpeed: clamp(r.simSpeed, 0.25, 60, d.simSpeed),
    simStepHours: Math.round(clamp(r.simStepHours, 1, 6, d.simStepHours)),
    simCooldownHours: clamp(r.simCooldownHours, 0, 48, d.simCooldownHours),
    sidebarCollapsed: typeof r.sidebarCollapsed === "boolean" ? r.sidebarCollapsed : d.sidebarCollapsed,
  };
}

function load(): Prefs {
  try {
    return sanitizePrefs(JSON.parse(window.localStorage.getItem(PREFS_KEY) ?? "{}"));
  } catch {
    return DEFAULT_PREFS;
  }
}

type Ctx = { prefs: Prefs; setPrefs: (patch: Partial<Prefs>) => void; resetPrefs: () => void };
const PrefsContext = createContext<Ctx | null>(null);

export function PrefsProvider({ children }: { children: ReactNode }) {
  const [prefs, setState] = useState<Prefs>(() => {
    const p = load();
    // Set the base before children render: their queries start fetching in their own
    // effects, which run before this provider's effects.
    api.setBaseUrl(p.apiBase);
    return p;
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
    } catch {
      /* storage full or disabled: preferences stay in memory */
    }
    api.setBaseUrl(prefs.apiBase);
  }, [prefs]);

  const setPrefs = useCallback(
    (patch: Partial<Prefs>) =>
      setState((p) => {
        const next = sanitizePrefs({ ...p, ...patch });
        api.setBaseUrl(next.apiBase); // before any refetch triggered by this change
        return next;
      }),
    [],
  );
  const resetPrefs = useCallback(() => {
    api.setBaseUrl(DEFAULT_PREFS.apiBase);
    setState(DEFAULT_PREFS);
  }, []);
  const value = useMemo(() => ({ prefs, setPrefs, resetPrefs }), [prefs, setPrefs, resetPrefs]);
  return <PrefsContext.Provider value={value}>{children}</PrefsContext.Provider>;
}

export function usePrefs(): Ctx {
  const ctx = useContext(PrefsContext);
  if (!ctx) throw new Error("usePrefs must be used inside PrefsProvider");
  return ctx;
}

/** Resolved light/dark theme, applied to <html data-theme>. */
export function useResolvedTheme(): "light" | "dark" {
  const { prefs } = usePrefs();
  const [system, setSystem] = useState<"light" | "dark">(() =>
    typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light",
  );
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    if (!mq) return;
    const on = () => setSystem(mq.matches ? "dark" : "light");
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  const theme = prefs.theme === "system" ? system : prefs.theme;
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  return theme;
}

/** True when the user asked the OS for reduced motion (charts then skip animation). */
export function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(
    () => typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches,
  );
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return;
    const on = () => setReduced(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduced;
}
