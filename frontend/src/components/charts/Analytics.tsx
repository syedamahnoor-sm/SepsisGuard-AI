/** Evaluation and research charts: ROC/PR curves, reliability diagram, confusion
 *  matrix, contribution heatmap, PCA variance and generic x/y lines. Every chart
 *  renders only data the backend returned. */
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";

import { int, num, pct, signed, simTime } from "../../lib/format";
import { cx } from "../ui/primitives";
import { AXIS, ChartFrame, GRID, LegendItem, MiniTable, SERIES, TooltipBox, useChartAnimation, useChartGrid } from "./ChartFrame";

export function CurveChart({
  title,
  x,
  y,
  xLabel,
  yLabel,
  diagonal,
  baseline,
  area,
}: {
  title: string;
  x: number[];
  y: number[];
  xLabel: string;
  yLabel: string;
  /** Draw the chance diagonal (ROC). */
  diagonal?: boolean;
  /** Horizontal no-skill line (PR: prevalence). */
  baseline?: { value: number; label: string };
  area?: { label: string; value: number };
}) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const data = x.map((xv, i) => ({ x: xv, y: y[i] ?? null }));
  const summary = `${title}: ${data.length} points${area ? `, ${area.label} ${num(area.value, 3)}` : ""}.`;
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={260}
      legend={
        <>
          <LegendItem color={SERIES[0]!} label={area ? `${area.label} ${num(area.value, 3)}` : "Model"} />
          {diagonal && <LegendItem color="var(--viz-threshold)" label="Chance" dashed />}
          {baseline && <LegendItem color="var(--viz-threshold)" label={baseline.label} dashed />}
        </>
      }
      table={<MiniTable caption={title} head={[xLabel, yLabel]} rows={data.filter((_, i) => i % Math.ceil(data.length / 40) === 0).map((d) => [num(d.x, 3), num(d.y, 3)])} />}
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 6, right: 12, bottom: 16, left: 0 }}>
          {grid && <CartesianGrid {...GRID} vertical />}
          <XAxis dataKey="x" type="number" domain={[0, 1]} {...AXIS} tickCount={6} label={{ value: xLabel, position: "insideBottom", dy: 14, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <YAxis type="number" domain={[0, 1]} {...AXIS} width={54} tickCount={6} label={{ value: yLabel, angle: -90, position: "insideLeft", dx: 0, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <Tooltip content={({ active, payload }) => (active && payload?.length ? <TooltipBox title={`${xLabel} ${num(Number((payload[0]!.payload as { x: number }).x), 3)}`} rows={[{ color: SERIES[0], label: yLabel, value: num(Number(payload[0]!.value), 3) }]} /> : null)} />
          {diagonal && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--viz-threshold)" strokeDasharray="6 4" />}
          {baseline && <ReferenceLine y={baseline.value} stroke="var(--viz-threshold)" strokeDasharray="6 4" />}
          <Line dataKey="y" type="linear" stroke={SERIES[0]} strokeWidth={2} dot={false} isAnimationActive={anim} />
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

export type CalibrationBin = { lower: number; upper: number; count: number; mean_predicted: number | null; observed_rate: number | null };

export function CalibrationChart({ title, series }: { title: string; series: { label: string; bins: CalibrationBin[] }[] }) {
  const grid = useChartGrid();
  const summary = `${title}: ` + series.map((s) => `${s.label}, ${s.bins.filter((b) => b.count > 0).length} non-empty bins`).join("; ") + ". Points on the diagonal are perfectly calibrated.";
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={260}
      legend={
        <>
          {series.map((s, i) => (
            <LegendItem key={s.label} color={SERIES[i]!} label={s.label} />
          ))}
          <LegendItem color="var(--viz-threshold)" label="Perfect calibration" dashed />
        </>
      }
      table={
        <MiniTable
          caption={title}
          head={["Series", "Bin", "Rows", "Mean predicted", "Observed rate"]}
          rows={series.flatMap((s) => s.bins.map((b) => [s.label, `${num(b.lower, 1)}–${num(b.upper, 1)}`, b.count, num(b.mean_predicted, 3), num(b.observed_rate, 3)]))}
        />
      }
    >
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 6, right: 12, bottom: 16, left: 0 }}>
          {grid && <CartesianGrid {...GRID} vertical />}
          <XAxis dataKey="x" type="number" domain={[0, 1]} {...AXIS} name="Mean predicted" label={{ value: "Mean predicted probability", position: "insideBottom", dy: 14, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <YAxis dataKey="y" type="number" domain={[0, 1]} {...AXIS} width={54} name="Observed" label={{ value: "Observed rate", angle: -90, position: "insideLeft", dx: 0, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <ZAxis dataKey="n" range={[40, 220]} name="Rows" />
          <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--viz-threshold)" strokeDasharray="6 4" />
          <Tooltip
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const p = payload[0]!.payload as { x: number; y: number; n: number; s: string };
              return <TooltipBox title={p.s} rows={[{ label: "Mean predicted", value: num(p.x, 3) }, { label: "Observed rate", value: num(p.y, 3) }, { label: "Rows", value: String(p.n) }]} />;
            }}
          />
          {series.map((s, i) => (
            <Scatter
              key={s.label}
              name={s.label}
              data={s.bins.filter((b) => b.count > 0 && b.mean_predicted != null && b.observed_rate != null).map((b) => ({ x: b.mean_predicted, y: b.observed_rate, n: b.count, s: s.label }))}
              fill={SERIES[i]}
              stroke="var(--viz-surface)"
              strokeWidth={2}
              line={{ stroke: SERIES[i], strokeWidth: 1.5 }}
              isAnimationActive={false}
            />
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Confusion matrix as an HTML table (rows = true label, columns = predicted). */
export function ConfusionMatrix({ labels, matrix, caption }: { labels: string[]; matrix: number[][]; caption: string }) {
  const max = Math.max(1, ...matrix.flat());
  const rowTotals = matrix.map((r) => r.reduce((a, b) => a + b, 0));
  return (
    <div className="relative overflow-x-auto">
      <table className="border-separate border-spacing-1 text-[12.5px]">
        <caption className="mb-1 text-left text-xs text-ink-3">{caption}</caption>
        <thead>
          <tr>
            <th scope="col" className="px-2 py-1 text-left text-[11px] font-medium text-ink-3">
              True ↓ / Predicted →
            </th>
            {labels.map((l) => (
              <th key={l} scope="col" className="px-2 py-1 text-center text-[11.5px] font-medium text-ink-2">
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={i}>
              <th scope="row" className="px-2 py-1 text-left text-[11.5px] font-medium text-ink-2">
                {labels[i]}
              </th>
              {row.map((v, j) => {
                const share = v / max;
                const dark = share > 0.55;
                return (
                  <td
                    key={j}
                    className={cx("min-w-[76px] rounded px-3 py-2.5 text-center tabular", i === j && "ring-1 ring-inset ring-ink/20")}
                    style={{
                      background: `color-mix(in oklab, var(--viz-series-1) ${Math.round(8 + share * 72)}%, var(--viz-surface))`,
                      color: dark ? "#ffffff" : "var(--viz-ink)",
                    }}
                  >
                    <span className="block font-semibold">{int(v)}</span>
                    <span className="block text-[10.5px] opacity-80">{rowTotals[i] ? pct(v / rowTotals[i]!, 0) : "—"} of row</span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Diverging heatmap (features x time). Values are in the explained output space. */
export function Heatmap({
  rows,
  columns,
  values,
  unit,
  caption,
  columnLabel = simTime,
}: {
  rows: string[];
  columns: string[];
  values: number[][];
  unit: string;
  caption: string;
  columnLabel?: (c: string) => string;
}) {
  const maxAbs = Math.max(1e-9, ...values.flat().map((v) => Math.abs(v)));
  const step = Math.max(1, Math.ceil(columns.length / 12));
  return (
    <div className="relative overflow-x-auto" role="region" aria-label={caption} tabIndex={0}>
      <table className="border-separate border-spacing-[2px] text-[11px]">
        <caption className="mb-1 text-left text-xs text-ink-3">{caption}</caption>
        <thead>
          <tr>
            <th scope="col" className="sr-only">
              Feature
            </th>
            {columns.map((c, j) => (
              <th key={c} scope="col" className="h-6 min-w-[22px] px-0 align-bottom font-normal text-ink-3">
                <span className={cx(j % step !== 0 && "sr-only")}>{columnLabel(c)}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r}>
              <th scope="row" className="max-w-[220px] truncate pr-2 text-left font-normal whitespace-nowrap text-ink-2" title={r}>
                {r}
              </th>
              {columns.map((c, j) => {
                const v = values[i]?.[j] ?? 0;
                const s = Math.min(1, Math.abs(v) / maxAbs);
                const pole = v >= 0 ? "var(--viz-pos)" : "var(--viz-neg)";
                return (
                  <td
                    key={c}
                    title={`${r} at ${columnLabel(c)}: ${signed(v)} ${unit}`}
                    className="h-5 min-w-[22px] rounded-[3px]"
                    style={{ background: `color-mix(in oklab, ${pole} ${Math.round(s * 85)}%, var(--viz-mid))` }}
                  >
                    <span className="sr-only">{signed(v)}</span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-2 flex items-center gap-2 text-[11px] text-ink-3" aria-hidden>
        <span>lowers score</span>
        <span className="h-2 w-28 rounded" style={{ background: "linear-gradient(90deg, var(--viz-neg), var(--viz-mid), var(--viz-pos))" }} />
        <span>raises score</span>
        <span className="ml-2">(max |value| {num(maxAbs, 3)} {unit})</span>
      </div>
    </div>
  );
}

export function VarianceChart({ ratios, cumulative }: { ratios: number[]; cumulative: number[] }) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const data = ratios.map((r, i) => ({ pc: `PC${i + 1}`, r, c: cumulative[i] ?? null }));
  const summary = `Explained variance for ${ratios.length} principal components; cumulative ${pct(cumulative[cumulative.length - 1])} after PC${ratios.length}.`;
  return (
    <ChartFrame
      title="Explained variance (training patients)"
      summary={summary}
      height={240}
      legend={
        <>
          <LegendItem color={SERIES[0]!} label="Per component" />
          <LegendItem color={SERIES[1]!} label="Cumulative" />
        </>
      }
      table={<MiniTable caption="Explained variance" head={["Component", "Explained", "Cumulative"]} rows={data.map((d) => [d.pc, pct(d.r), pct(d.c)])} />}
    >
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
          {grid && <CartesianGrid {...GRID} />}
          <XAxis dataKey="pc" {...AXIS} />
          <YAxis {...AXIS} width={40} domain={[0, 1]} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
          <Tooltip content={({ active, payload, label }) => (active && payload?.length ? <TooltipBox title={String(label)} rows={payload.map((p) => ({ color: p.color, label: p.name === "r" ? "Explained" : "Cumulative", value: pct(Number(p.value)) }))} /> : null)} />
          <Bar dataKey="r" name="r" fill={SERIES[0]} maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={anim} />
          <Line dataKey="c" name="c" stroke={SERIES[1]} strokeWidth={2} dot={{ r: 3, fill: SERIES[1], strokeWidth: 0 }} isAnimationActive={anim} />
        </ComposedChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Generic multi-series line over a numeric x (e.g. silhouette vs K). One y-axis only. */
export function XYLines({
  title,
  data,
  x,
  series,
  xLabel,
  yLabel,
  markers = [],
  digits = 3,
}: {
  title: string;
  data: Record<string, number | null>[];
  x: string;
  series: { key: string; label: string }[];
  xLabel: string;
  yLabel: string;
  markers?: { x: number; label: string }[];
  digits?: number;
}) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const summary = `${title}: ` + series.map((s) => `${s.label} over ${data.length} values of ${xLabel}`).join("; ") + (markers.length ? `. Marked: ${markers.map((m) => `${m.label} at ${m.x}`).join(", ")}.` : ".");
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={230}
      legend={series.length > 1 ? series.map((s, i) => <LegendItem key={s.key} color={SERIES[i]!} label={s.label} />) : undefined}
      table={<MiniTable caption={title} head={[xLabel, ...series.map((s) => s.label)]} rows={data.map((d) => [String(d[x]), ...series.map((s) => num(d[s.key] ?? null, digits))])} />}
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 6, right: 12, bottom: 16, left: 0 }}>
          {grid && <CartesianGrid {...GRID} />}
          <XAxis dataKey={x} type="number" domain={["dataMin", "dataMax"]} allowDecimals={false} {...AXIS} label={{ value: xLabel, position: "insideBottom", dy: 14, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <YAxis {...AXIS} width={62} domain={["auto", "auto"]} label={{ value: yLabel, angle: -90, position: "insideLeft", dx: 0, fill: "var(--viz-ink-2)", fontSize: 11 }} tickFormatter={(v: number) => num(v, Math.min(digits, 3))} />
          <Tooltip content={({ active, payload, label }) => (active && payload?.length ? <TooltipBox title={`${xLabel} ${label}`} rows={payload.map((p, i) => ({ color: SERIES[i], label: String(p.name), value: num(Number(p.value), digits) }))} /> : null)} />
          {markers.map((m) => (
            <ReferenceLine key={m.label} x={m.x} stroke="var(--viz-threshold)" strokeDasharray="6 4" label={{ value: m.label, position: "insideTopLeft", offset: 6, dx: 4, dy: 10, fill: "var(--viz-ink-2)", fontSize: 10 }} />
          ))}
          {series.map((s, i) => (
            <Line key={s.key} dataKey={s.key} name={s.label} stroke={SERIES[i]} strokeWidth={2} dot={{ r: 3.5, fill: SERIES[i], stroke: "var(--viz-surface)", strokeWidth: 2 }} isAnimationActive={anim} />
          ))}
          {series.length > 1 && <Legend content={() => null} />}
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
