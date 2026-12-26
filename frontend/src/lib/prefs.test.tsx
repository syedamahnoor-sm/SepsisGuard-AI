import { act, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { DEFAULT_PREFS, PREFS_KEY, PrefsProvider, sanitizePrefs, usePrefs, useResolvedTheme } from "./prefs";

describe("preferences", () => {
  it("sanitises stored values: unknown keys dropped, ranges clamped, unsafe API bases rejected", () => {
    const p = sanitizePrefs({ theme: "neon", pollIntervalMs: 10, apiBase: "https://tracker.example", token: "secret", simPatients: 999 });
    expect(p.theme).toBe(DEFAULT_PREFS.theme);
    expect(p.pollIntervalMs).toBe(1000);
    expect(p.apiBase).toBe("/api/v1");
    expect(p.simPatients).toBe(20);
    expect(p).not.toHaveProperty("token");
  });

  it("persists only display preferences under one key and applies the theme", () => {
    function Probe() {
      const { setPrefs } = usePrefs();
      const theme = useResolvedTheme();
      return (
        <button type="button" onClick={() => setPrefs({ theme: "dark" })}>
          {theme}
        </button>
      );
    }
    render(
      <PrefsProvider>
        <Probe />
      </PrefsProvider>,
    );
    act(() => screen.getByRole("button").click());
    expect(screen.getByRole("button")).toHaveTextContent("dark");
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(Object.keys(window.localStorage)).toEqual([PREFS_KEY]);
    const stored = JSON.parse(window.localStorage.getItem(PREFS_KEY)!);
    expect(Object.keys(stored).sort()).toEqual(Object.keys(DEFAULT_PREFS).sort());
  });
});
