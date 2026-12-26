/**
 * Readable names for the model's engineered features. A raw measurement keeps its signal
 * name and unit; an engineered feature names the signal and what was computed from it, so
 * its value is never mistaken for a measurement (a count, a 6 h trend, a carried-forward
 * value…). Unknown names are humanised, never guessed.
 */
import { humanize } from "./format";
import { SIGNALS } from "./signals";

const SUFFIX: Record<string, string> = {
  last: "latest value, carried forward",
  count: "number of measurements so far",
  missing: "missing indicator",
  delta: "change since previous value",
  time_since: "hours since last measurement",
  time_since_last: "hours since last measurement",
};

function describeSuffix(suffix: string): string {
  if (SUFFIX[suffix]) return SUFFIX[suffix]!;
  const m = /^(mean|min|max|std|trend)_(\d+)h$/.exec(suffix);
  if (m) {
    const stat = { mean: "mean", min: "minimum", max: "maximum", std: "standard deviation", trend: "trend (slope)" }[m[1] as "mean"];
    return `${stat} over ${m[2]} h`;
  }
  // Patient-level aggregates from the unsupervised report use "signal__stat".
  return humanize(suffix).toLowerCase();
}

const WINDOW_STAT: Record<string, string> = {
  mean: "mean over the window",
  min: "minimum over the window",
  max: "maximum over the window",
  std: "standard deviation over the window",
  last: "last value in the window",
  missing_frac: "share of readings missing",
};
const WINDOW_SHORT: Record<string, string> = { mean: "mean", min: "min", max: "max", std: "SD", last: "last in window", missing_frac: "missing share" };

export type FeatureName = { name: string; signal: string | null; derived: boolean };

export function featureName(feature: string): FeatureName {
  if (feature === "age") return { name: "Age (years)", signal: "Age", derived: false };
  if (feature === "hours_since_admission") return { name: "Hours since admission", signal: null, derived: true };
  const s = SIGNALS.find((x) => feature === x.key || feature.startsWith(`${x.key}_`));
  if (!s) return { name: humanize(feature), signal: null, derived: true };
  if (feature === s.key) return { name: `${s.label} (${s.unit})`, signal: s.label, derived: false };
  // Patient-level window aggregates from the unsupervised report: "signal__stat".
  if (feature.startsWith(`${s.key}__`)) return { name: `${s.label} · ${WINDOW_STAT[feature.slice(s.key.length + 2)] ?? humanize(feature.slice(s.key.length + 2)).toLowerCase()}`, signal: s.label, derived: true };
  const suffix = feature.slice(s.key.length).replace(/^_+/, "");
  return { name: `${s.label} · ${describeSuffix(suffix)}`, signal: s.label, derived: true };
}

/** Short label for chart axes: the readable name, with the raw identifier kept for tables. */
export const featureLabel = (feature: string) => featureName(feature).name;

const SHORT_SUFFIX: Record<string, string> = {
  last: "last (carried fwd)",
  count: "count so far",
  missing: "missing flag",
  delta: "change",
  time_since: "h since measured",
  time_since_last: "h since measured",
};

/** Compact chart label, e.g. "Temp · max 3 h"; the full name goes in the tooltip and tables. */
export function featureShort(feature: string): string {
  if (feature === "age") return "Age";
  if (feature === "hours_since_admission") return "Hours since admission";
  const s = SIGNALS.find((x) => feature === x.key || feature.startsWith(`${x.key}_`));
  if (!s) return humanize(feature);
  if (feature === s.key) return s.short;
  if (feature.startsWith(`${s.key}__`)) return `${s.short} · ${WINDOW_SHORT[feature.slice(s.key.length + 2)] ?? humanize(feature.slice(s.key.length + 2)).toLowerCase()}`;
  const suffix = feature.slice(s.key.length).replace(/^_+/, "");
  if (SHORT_SUFFIX[suffix]) return `${s.short} · ${SHORT_SUFFIX[suffix]}`;
  const m = /^(mean|min|max|std|trend)_(\d+)h$/.exec(suffix);
  if (m) return `${s.short} · ${{ mean: "mean", min: "min", max: "max", std: "SD", trend: "trend" }[m[1] as "mean"]} ${m[2]} h`;
  return `${s.short} · ${humanize(suffix).toLowerCase()}`;
}
