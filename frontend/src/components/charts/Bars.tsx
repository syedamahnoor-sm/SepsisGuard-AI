/** Bar-type charts: category counts, horizontal importances, signed contributions,
 *  waterfall. Bars are <= 24 px thick with a rounded data end (dataviz mark spec). */
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { num, signed } from "../../lib/format";
import { AXIS, ChartFrame, GRID, LegendItem, MiniTable, SERIES, TooltipBox, useChartAnimation, useChartGrid } from "./ChartFrame";

export function CategoryBars({
  title,
  data,
  colorFor,
  valueLabel = "Count",
  height = 200,
  summaryPrefix,
}: {
  title: string;
  data: { key: string; label: string; value: number }[];
  colorFor?: (key: string, i: number) => string;
  valueLabel?: string;
  height?: number;
  summaryPrefix?: string;
}) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const total = data.reduce((a, d) => a + d.value, 0);
  const summary = `${summaryPrefix ?? title}: ` + data.map((d) => `${d.label} ${d.value}`).join(", ") + ` (total ${total}).`;
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={height}
      table={<MiniTable caption={title} head={["Category", valueLabel, "Share"]} rows={data.map((d) => [d.label, d.value, total ? `${((d.value / total) * 100).toFixed(0)}%` : "—"])} />}
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 18, right: 8, bottom: 0, left: 0 }}>
          {grid && <CartesianGrid {...GRID} />}
          <XAxis dataKey="label" {...AXIS} />
          <YAxis {...AXIS} width={36} allowDecimals={false} />
          <Tooltip
            cursor={{ fill: "var(--sg-surface-2)" }}
            content={({ active, payload }) =>
              active && payload?.length ? (
                <TooltipBox
                  title={String((payload[0]!.payload as { label: string }).label)}
                  rows={[{ label: valueLabel, value: String(payload[0]!.value) }]}
                />
              ) : null
            }
          />
          <Bar dataKey="value" maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={anim}>
            {data.map((d, i) => (
              <Cell key={d.key} fill={colorFor ? colorFor(d.key, i) : SERIES[0]} />
            ))}
            <LabelList dataKey="value" position="top" fill="var(--viz-ink)" fontSize={11} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Horizontal bars for a ranked list (feature importance, group importance). */
export function RankedBars({
  title,
  data,
  unit,
  max = 15,
  color = SERIES[0],
  summaryNote,
  errorKey,
  valueDigits = 3,
  highlight,
  highlightLabel = "highlighted",
  keepOrder = false,
}: {
  title: string;
  data: { name: string; value: number; sd?: number | null; note?: string }[];
  unit: string;
  max?: number;
  color?: string;
  summaryNote?: string;
  errorKey?: boolean;
  valueDigits?: number;
  /** Name of one bar drawn in the second series colour and marked in the legend and table. */
  highlight?: string;
  highlightLabel?: string;
  /** Keep the given order (e.g. an ordinal factor) instead of ranking by value. */
  keepOrder?: boolean;
}) {
  const anim = useChartAnimation();
  const rows = (keepOrder ? [...data] : [...data].sort((a, b) => b.value - a.value)).slice(0, max);
  const height = Math.max(120, rows.length * 26 + 30);
  const summary = `${title} (${unit}). Top: ` + rows.slice(0, 5).map((r) => `${r.name} ${num(r.value, valueDigits)}`).join(", ") + (summaryNote ? `. ${summaryNote}` : ".");
  return (
    <ChartFrame
      title={title}
      summary={summary + (highlight ? ` ${highlight} is ${highlightLabel}.` : "")}
      height={height}
      legend={
        highlight && rows.some((r) => r.name === highlight) ? (
          <>
            <LegendItem color={color ?? SERIES[0]!} label="Other" />
            <LegendItem color={SERIES[1]!} label={`${highlight} (${highlightLabel})`} />
          </>
        ) : undefined
      }
      table={
        <MiniTable
          caption={title}
          head={["Name", `Value (${unit})`, ...(errorKey ? ["SD"] : [])]}
          rows={rows.map((r) => [r.name + (r.name === highlight ? ` (${highlightLabel})` : ""), num(r.value, valueDigits), ...(errorKey ? [num(r.sd ?? null, valueDigits)] : [])])}
        />
      }
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 0, right: 56, bottom: 0, left: 0 }}>
          <XAxis type="number" {...AXIS} hide />
          <YAxis type="category" dataKey="name" {...AXIS} width={170} interval={0} tick={{ fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <Tooltip
            cursor={{ fill: "var(--sg-surface-2)" }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const r = payload[0]!.payload as { name: string; value: number; sd?: number | null; note?: string };
              return (
                <TooltipBox
                  title={r.name}
                  rows={[
                    { color, label: unit, value: num(r.value, valueDigits) },
                    ...(r.sd != null ? [{ label: "SD across repeats", value: num(r.sd, valueDigits) }] : []),
                    ...(r.note ? [{ label: "Note", value: r.note }] : []),
                  ]}
                />
              );
            }}
          />
          <Bar dataKey="value" fill={color} maxBarSize={18} radius={[0, 4, 4, 0]} isAnimationActive={anim}>
            {highlight && rows.map((r) => <Cell key={r.name} fill={r.name === highlight ? SERIES[1] : color} />)}
            <LabelList dataKey="value" position="right" formatter={(v: unknown) => num(Number(v), valueDigits)} fill="var(--viz-ink)" fontSize={11} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Signed contributions: warm pole raises the model score, cool pole lowers it. */
export function SignedBars({
  title,
  data,
  unit,
  max = 16,
  posLabel = "Raises the model score",
  negLabel = "Lowers the model score",
}: {
  title: string;
  data: { name: string; value: number; detail?: string }[];
  unit: string;
  max?: number;
  /** Legend wording for the two poles (defaults describe model contributions). */
  posLabel?: string;
  negLabel?: string;
}) {
  const anim = useChartAnimation();
  const rows = [...data].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, max);
  const height = Math.max(120, rows.length * 26 + 30);
  // Room for value labels on both sides, proportional to the full data range.
  const lo = Math.min(0, ...rows.map((r) => r.value));
  const hi = Math.max(0, ...rows.map((r) => r.value));
  const pad = (hi - lo || 1) * 0.3;
  const domain: [number, number] = [lo < 0 ? lo - pad : 0, hi > 0 ? hi + pad * 0.75 : 0];
  const summary = `${title}, in ${unit}. ` + rows.slice(0, 6).map((r) => `${r.name} ${signed(r.value)}`).join(", ") + ".";
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={height}
      legend={
        <>
          <LegendItem color="var(--viz-pos)" label={posLabel} />
          <LegendItem color="var(--viz-neg)" label={negLabel} />
        </>
      }
      table={<MiniTable caption={title} head={["Feature", `Contribution (${unit})`, "Detail"]} rows={rows.map((r) => [r.name, signed(r.value), r.detail ?? ""])} />}
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 0, right: 64, bottom: 0, left: 0 }}>
          {/* Extra room on each side so value labels never sit on the category labels. */}
          <XAxis type="number" {...AXIS} hide domain={domain} />
          <YAxis type="category" dataKey="name" {...AXIS} width={190} interval={0} />
          <ReferenceLine x={0} stroke="var(--viz-axis)" />
          <Tooltip
            cursor={{ fill: "var(--sg-surface-2)" }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const r = payload[0]!.payload as { name: string; value: number; detail?: string };
              return (
                <TooltipBox
                  title={r.name}
                  rows={[
                    { color: r.value >= 0 ? "var(--viz-pos)" : "var(--viz-neg)", label: unit, value: signed(r.value) },
                    ...(r.detail ? [{ label: "Value", value: r.detail }] : []),
                  ]}
                />
              );
            }}
          />
          <Bar dataKey="value" maxBarSize={18} isAnimationActive={anim}>
            {rows.map((r) => (
              <Cell key={r.name} fill={r.value >= 0 ? "var(--viz-pos)" : "var(--viz-neg)"} />
            ))}
            <LabelList dataKey="value" position="right" formatter={(v: unknown) => signed(Number(v))} fill="var(--viz-ink)" fontSize={11} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/**
 * Additive waterfall: base value -> each contribution -> "other features" -> model output,
 * all in the explained output space. Invisible offset bars + visible delta bars.
 */
export function Waterfall({
  title,
  base,
  output,
  contributions,
  unit,
}: {
  title: string;
  base: number;
  output: number;
  contributions: { name: string; value: number }[];
  unit: string;
}) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const shown = contributions.reduce((a, c) => a + c.value, 0);
  const rest = output - base - shown;
  type Row = { name: string; start: number; delta: number; kind: "base" | "pos" | "neg" | "out" | "rest" };
  const rows: Row[] = [{ name: "Base value", start: 0, delta: base, kind: "base" }];
  let run = base;
  for (const c of contributions) {
    rows.push({ name: c.name, start: run, delta: c.value, kind: c.value >= 0 ? "pos" : "neg" });
    run += c.value;
  }
  if (Math.abs(rest) > 1e-9) {
    rows.push({ name: "All other features", start: run, delta: rest, kind: "rest" });
  }
  rows.push({ name: "Model output", start: 0, delta: output, kind: "out" });
  const data = rows.map((r) => {
    const lo = Math.min(r.start, r.start + r.delta);
    return { ...r, offset: lo, size: Math.abs(r.delta) };
  });
  const color = (k: Row["kind"]) =>
    k === "pos" ? "var(--viz-pos)" : k === "neg" ? "var(--viz-neg)" : k === "rest" ? "var(--viz-axis)" : "var(--viz-ink-2)";
  const lo = Math.min(0, ...data.map((d) => d.offset));
  const hi = Math.max(0, ...data.map((d) => d.offset + d.size));
  const summary = `${title}. Starts at base value ${signed(base)} ${unit}, ${contributions.length} largest contributions shown, ends at model output ${signed(output)} ${unit}.`;
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={Math.max(200, data.length * 26 + 40)}
      legend={
        <>
          <LegendItem color="var(--viz-pos)" label="Raises the score" />
          <LegendItem color="var(--viz-neg)" label="Lowers the score" />
          <LegendItem color="var(--viz-ink-2)" label="Base / output" />
        </>
      }
      table={<MiniTable caption={title} head={["Step", `Change (${unit})`, `Running total (${unit})`]} rows={rows.map((r) => [r.name, r.kind === "base" || r.kind === "out" ? signed(r.delta) : signed(r.delta), signed(r.kind === "out" ? r.delta : r.start + r.delta)])} />}
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 64, bottom: 0, left: 0 }} barCategoryGap={4}>
          {grid && <CartesianGrid stroke="var(--viz-grid)" horizontal={false} />}
          <XAxis type="number" {...AXIS} domain={[lo - (hi - lo) * 0.05, hi + (hi - lo) * 0.05]} tickFormatter={(v: number) => num(v, 1)} />
          <YAxis type="category" dataKey="name" {...AXIS} width={190} interval={0} />
          <ReferenceLine x={0} stroke="var(--viz-axis)" />
          <Tooltip
            cursor={{ fill: "var(--sg-surface-2)" }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const r = payload[0]!.payload as Row;
              return (
                <TooltipBox
                  title={r.name}
                  rows={[
                    { color: color(r.kind), label: r.kind === "base" || r.kind === "out" ? "Value" : "Change", value: `${signed(r.delta)} ${unit}` },
                    ...(r.kind !== "base" && r.kind !== "out" ? [{ label: "Running total", value: signed(r.start + r.delta) }] : []),
                  ]}
                />
              );
            }}
          />
          <Bar dataKey="offset" stackId="w" fill="transparent" isAnimationActive={false} />
          <Bar dataKey="size" stackId="w" maxBarSize={18} radius={[0, 3, 3, 0]} isAnimationActive={anim}>
            {data.map((d, i) => (
              <Cell key={i} fill={color(d.kind)} />
            ))}
            <LabelList dataKey="delta" position="right" formatter={(v: unknown) => signed(Number(v), 2)} fill="var(--viz-ink)" fontSize={11} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
