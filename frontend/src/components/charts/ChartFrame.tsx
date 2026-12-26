/** Shared chart chrome: title, accessible summary, legend slot and a table view toggle,
 *  so no chart is the only way to read its numbers (dataviz accessibility rule). */
import { Table2 } from "lucide-react";
import { useId, useState, type ReactNode } from "react";

import { usePrefersReducedMotion, usePrefs } from "../../lib/prefs";
import { Button, cx } from "../ui/primitives";

export function useChartAnimation(): boolean {
  const { prefs } = usePrefs();
  const reduced = usePrefersReducedMotion();
  return prefs.chartAnimation && !reduced;
}

export function useChartGrid(): boolean {
  return usePrefs().prefs.chartGrid;
}

export const AXIS = {
  stroke: "var(--viz-axis)",
  tickLine: false,
  tick: { fill: "var(--viz-ink-2)", fontSize: 11 },
} as const;

export const GRID = { stroke: "var(--viz-grid)", strokeDasharray: undefined, vertical: false } as const;

export const SERIES = Array.from({ length: 8 }, (_, i) => `var(--viz-series-${i + 1})`);

export function LegendItem({ color, label, dashed }: { color: string; label: ReactNode; dashed?: boolean }) {
  return (
    <span className="inline-flex items-center gap-1.5 text-[12px] text-ink-2">
      <span
        aria-hidden
        className="inline-block h-0 w-4 border-t-2"
        style={{ borderColor: color, borderTopStyle: dashed ? "dashed" : "solid" }}
      />
      {label}
    </span>
  );
}

export function ChartFrame({
  title,
  summary,
  legend,
  children,
  table,
  className,
  height = 240,
  actions,
  empty,
}: {
  title: ReactNode;
  /** One-sentence plain-language description read by screen readers. */
  summary: string;
  legend?: ReactNode;
  children: ReactNode;
  /** Table view of the same data. */
  table?: ReactNode;
  className?: string;
  height?: number;
  actions?: ReactNode;
  /** Replaces the plot (and its table toggle) when there is nothing to draw. */
  empty?: ReactNode;
}) {
  const [showTable, setShowTable] = useState(false);
  const id = useId();
  return (
    <figure className={cx("min-w-0", className)} aria-labelledby={`${id}-t`} aria-describedby={`${id}-s`}>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <figcaption id={`${id}-t`} className="text-[12.5px] font-semibold text-ink">
          {title}
        </figcaption>
        <div className="flex items-center gap-2">
          {actions}
          {table && !empty && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => setShowTable((v) => !v)}
              aria-pressed={showTable}
              icon={<Table2 className="size-3.5" aria-hidden />}
            >
              {showTable ? "Chart" : "Table"}
            </Button>
          )}
        </div>
      </div>
      <p id={`${id}-s`} className="sr-only">
        {summary}
      </p>
      {legend && <div className="mb-2 flex flex-wrap gap-x-4 gap-y-1">{legend}</div>}
      {empty ? (
        empty
      ) : showTable && table ? (
        <div className="relative max-h-[360px] overflow-auto">{table}</div>
      ) : (
        <div style={{ height }} className="w-full">
          {children}
        </div>
      )}
    </figure>
  );
}

/** Tooltip body in the app's own style (text uses text tokens, marks carry colour). */
export function TooltipBox({ title, rows }: { title: ReactNode; rows: { color?: string; label: ReactNode; value: ReactNode }[] }) {
  return (
    <div className="rounded-md border border-line bg-surface px-2.5 py-2 text-[12px] shadow-lg">
      <p className="mb-1 font-semibold text-ink">{title}</p>
      <ul className="space-y-0.5">
        {rows.map((r, i) => (
          <li key={i} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-ink-2">
              {r.color && <span className="inline-block size-2 rounded-full" style={{ background: r.color }} aria-hidden />}
              {r.label}
            </span>
            <span className="font-medium text-ink tabular">{r.value}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Minimal table used for chart table views. */
export function MiniTable({ head, rows, caption }: { head: ReactNode[]; rows: ReactNode[][]; caption: string }) {
  return (
    <table className="w-full text-[12.5px]">
      <caption className="sr-only">{caption}</caption>
      <thead>
        <tr className="text-left text-ink-3">
          {head.map((h, i) => (
            <th key={i} scope="col" className={cx("border-b border-line px-2 py-1 font-medium", i > 0 && "text-right")}>
              {h}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={i} className="border-b border-line last:border-0">
            {r.map((c, j) => (
              <td key={j} className={cx("px-2 py-1 text-ink", j > 0 && "text-right tabular")}>
                {c}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
