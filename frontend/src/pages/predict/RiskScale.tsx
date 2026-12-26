/**
 * Linear 0–100 % probability scale. Band edges and the threshold marker come from the
 * model's own risk_bands and threshold; nothing is rescaled, so a 17.7 % threshold sits
 * 17.7 % of the way along. The figure has a full text equivalent.
 */
import type { RiskBand } from "../../api/types";
import { pct } from "../../lib/format";
import { riskStyle } from "../../lib/risk";
import { cx } from "../../components/ui/primitives";

const TICKS = [0, 0.25, 0.5, 0.75, 1];
const BAND_FILL: Record<string, string> = { low: "bg-risk-low/25", moderate: "bg-risk-moderate/30", high: "bg-risk-high/25" };

export function bandRanges(bands: RiskBand[]): { category: string; from: number; to: number }[] {
  let from = 0;
  return bands.map((b) => {
    const to = b.upper ?? 1;
    const r = { category: b.category, from, to };
    from = to;
    return r;
  });
}

export function RiskScale({ probability, threshold, bands, dim = false }: { probability: number; threshold: number | null; bands: RiskBand[]; dim?: boolean }) {
  const ranges = bandRanges(bands);
  const label = `Probability ${pct(probability)} on a 0 to 100% scale. ${threshold != null ? `Alert threshold ${pct(threshold)}. ` : ""}${ranges
    .map((r) => `${riskStyle(r.category).label} from ${pct(r.from)}${r.to < 1 ? ` to below ${pct(r.to)}` : ""}`)
    .join("; ")}.`;
  const x = (v: number) => `${Math.min(1, Math.max(0, v)) * 100}%`;
  return (
    <figure className={cx("m-0", dim && "opacity-60")} data-testid="risk-scale">
      <div role="img" aria-label={label} className="relative pt-7 pb-6">
        {/* Probability marker: the arrow sits exactly at the value; the label is kept inside the figure. */}
        <span
          className="absolute top-0 w-14 rounded bg-ink py-0.5 text-center text-[11px] font-semibold text-surface tabular"
          style={{ left: `clamp(0%, calc(${x(probability)} - 1.75rem), calc(100% - 3.5rem))` }}
          aria-hidden
        >
          {pct(probability)}
        </span>
        <span
          className="absolute top-[1.15rem] h-0 w-0 -translate-x-1/2 border-x-[5px] border-t-[6px] border-x-transparent border-t-ink"
          style={{ left: x(probability) }}
          data-testid="risk-scale-marker"
          data-value={probability}
        />
        <div className="relative h-3 overflow-hidden rounded-full bg-surface-2 ring-1 ring-inset ring-line">
          {ranges.map((r) => (
            <span key={r.category} className={cx("absolute inset-y-0", BAND_FILL[r.category] ?? "bg-surface-2")} style={{ left: x(r.from), width: `${(r.to - r.from) * 100}%` }} />
          ))}
        </div>
        {threshold != null && (
          <div className="absolute top-5 bottom-5 w-0 border-l-2 border-dashed border-ink" style={{ left: x(threshold) }} data-testid="risk-scale-threshold" data-value={threshold} />
        )}
        <div className="absolute inset-x-0 bottom-0 h-5 text-[10.5px] text-ink-3 tabular">
          {TICKS.map((t, i) => (
            <span key={t} className={cx("absolute", i === 0 ? "" : i === TICKS.length - 1 ? "-translate-x-full" : "-translate-x-1/2")} style={{ left: x(t) }}>
              {t * 100}%
            </span>
          ))}
        </div>
      </div>
      <figcaption className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-[11.5px] text-ink-2">
        {ranges.map((r) => {
          const s = riskStyle(r.category);
          const Icon = s.icon;
          return (
            <span key={r.category} className="inline-flex items-center gap-1">
              <span className={cx("inline-block size-2.5 rounded-sm", BAND_FILL[r.category])} aria-hidden />
              <Icon className="size-3.5 text-ink-3" aria-hidden />
              {s.label} {r.to < 1 ? `${pct(r.from)}–<${pct(r.to)}` : `≥${pct(r.from)}`}
            </span>
          );
        })}
        {threshold != null && (
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-3 border-l-2 border-dashed border-ink" aria-hidden />
            Alert threshold {pct(threshold)}
          </span>
        )}
      </figcaption>
    </figure>
  );
}
