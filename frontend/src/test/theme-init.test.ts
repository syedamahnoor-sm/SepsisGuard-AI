/// <reference types="node" />
/** public/theme-init.js runs before the app: light by default, saved choices respected. */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { runInNewContext } from "node:vm";
import { describe, expect, it } from "vitest";

const code = readFileSync(resolve(process.cwd(), "public/theme-init.js"), "utf8");

function run(saved: string | null, osDark: boolean) {
  const dataset: Record<string, string> = {};
  const window = {
    localStorage: { getItem: () => saved },
    matchMedia: () => ({ matches: osDark }),
  };
  runInNewContext(code, { window, document: { documentElement: { dataset } } });
  return dataset.theme;
}

describe("theme-init.js", () => {
  it("defaults to light even when the OS prefers dark", () => {
    expect(run(null, true)).toBe("light");
    expect(run("{}", true)).toBe("light");
  });
  it("respects a saved light or dark choice", () => {
    expect(run(JSON.stringify({ theme: "dark" }), false)).toBe("dark");
    expect(run(JSON.stringify({ theme: "light" }), true)).toBe("light");
  });
  it("follows the OS only when 'system' was saved", () => {
    expect(run(JSON.stringify({ theme: "system" }), true)).toBe("dark");
    expect(run(JSON.stringify({ theme: "system" }), false)).toBe("light");
  });
  it("falls back to light on unreadable storage", () => {
    expect(run("{not json", true)).toBe("light");
  });
});
