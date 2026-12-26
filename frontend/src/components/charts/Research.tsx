/**
 * Research charts added in Phase 8.7: overlaid curves for several models on one shared
 * axis, and a labelled scatter for operating points. Both draw only the points they are
 * given (no smoothing or interpolation beyond the straight segments between stored
 * points), carry a legend and a table view, and keep colour attached to the entity.
 */
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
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

import { num } from "../../lib/format";
import { AXIS, ChartFrame, GRID, LegendItem, MiniTable, SERIES, TooltipBox, useChartAnimation, useChartGrid } from "./ChartFrame";

export type CurveSeries = { key: string; label: string; x: number[]; y: number[]; summary?: string; color?: string };

/** Several stored curves on one [0, 1] × [0, 1] plot (ROC or precision-recall). */
export function MultiCurveChart({
  title,
  series,
  xLabel,
  yLabel,
  diagonal,
  baselines = [],
  height = 280,
}: {
  title: string;
  series: CurveSeries[];
  xLabel: string;
  yLabel: string;
  diagonal?: boolean;
  /** Horizontal reference lines (e.g. each model's test prevalence, which is the PR no-skill line). */
  baselines?: { value: number; label: string }[];
  height?: number;
}) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const color = (s: CurveSeries, i: number) => s.color ?? SERIES[i % SERIES.length]!;
  const summary = `${title}: ${series.map((s) => `${s.label}${s.summary ? ` (${s.summary})` : ""}`).join("; ")}.`;
  const step = (n: number) => Math.max(1, Math.ceil(n / 25));
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={height}
      legend={
        <>
          {series.map((s, i) => (
            <LegendItem key={s.key} color={color(s, i)} label={`${s.label}${s.summary ? ` · ${s.summary}` : ""}`} />
          ))}
          {diagonal && <LegendItem color="var(--viz-threshold)" label="Chance" dashed />}
          {baselines.map((b) => (
            <LegendItem key={b.label} color="var(--viz-threshold)" label={b.label} dashed />
          ))}
        </>
      }
      table={
        <MiniTable
          caption={`${title} (sampled stored points)`}
          head={["Model", xLabel, yLabel]}
          rows={series.flatMap((s) => s.x.filter((_, i) => i % step(s.x.length) === 0).map((xv, j) => [s.label, num(xv, 3), num(s.y[j * step(s.x.length)] ?? null, 3)]))}
        />
      }
      empty={series.length === 0 ? <p className="text-[12.5px] text-ink-3">No stored curves to draw.</p> : undefined}
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart margin={{ top: 6, right: 12, bottom: 18, left: 0 }}>
          {grid && <CartesianGrid {...GRID} vertical />}
          <XAxis dataKey="x" type="number" domain={[0, 1]} {...AXIS} tickCount={6} allowDuplicatedCategory={false} label={{ value: xLabel, position: "insideBottom", dy: 14, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <YAxis type="number" domain={[0, 1]} {...AXIS} width={54} tickCount={6} label={{ value: yLabel, angle: -90, position: "insideLeft", dx: 0, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <Tooltip
            content={({ active, payload }) =>
              active && payload?.length ? (
                <TooltipBox
                  title={`${xLabel} ${num(Number((payload[0]!.payload as { x: number }).x), 3)}`}
                  rows={payload.map((p) => ({ color: String(p.color), label: String(p.name), value: num(Number(p.value), 3) }))}
                />
              ) : null
            }
          />
          {diagonal && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--viz-threshold)" strokeDasharray="6 4" />}
          {baselines.map((b) => (
            <ReferenceLine key={b.label} y={b.value} stroke="var(--viz-threshold)" strokeDasharray="6 4" />
          ))}
          {series.map((s, i) => (
            <Line
              key={s.key}
              name={s.label}
              data={s.x.map((xv, j) => ({ x: xv, y: s.y[j] ?? null }))}
              dataKey="y"
              type="linear"
              stroke={color(s, i)}
              strokeWidth={2}
              dot={false}
              isAnimationActive={anim}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

export type ScatterPoint = { key: string; label: string; x: number; y: number; emphasis?: boolean; detail?: string; /** Direct label for an emphasised point (defaults to label). */ short?: string };

/** Points far enough from every other point (in axis-normalised units) to carry a direct
 *  label without colliding; crowded points rely on the tooltip and the table. */
function isolated(points: ScatterPoint[], xd: [number, number], yd: [number, number], min = 0.1): Set<string> {
  const nx = (v: number) => (v - xd[0]) / (xd[1] - xd[0] || 1);
  const ny = (v: number) => (v - yd[0]) / (yd[1] - yd[0] || 1);
  const out = new Set<string>();
  for (const p of points) {
    const far = points.every((q) => q === p || Math.hypot(nx(p.x) - nx(q.x), (ny(p.y) - ny(q.y)) * 1.6) >= min);
    if (far) out.add(p.key);
  }
  return out;
}

/**
 * Operating points (e.g. validation precision vs recall per algorithm). Emphasised points
 * are always direct-labelled; other points are labelled when isolated enough not to
 * collide. Every point is in the tooltip and the table.
 */
export function LabelledScatter({
  title,
  points,
  xLabel,
  yLabel,
  xDomain = [0, 1],
  yDomain = [0, 1],
  format = (v: number) => num(v, 3),
  xFormat,
  refX,
  refY,
  note,
  height = 260,
  pointLabel = "Algorithm",
}: {
  title: string;
  points: ScatterPoint[];
  xLabel: string;
  yLabel: string;
  xDomain?: [number, number];
  yDomain?: [number, number];
  format?: (v: number) => string;
  xFormat?: (v: number) => string;
  refX?: { value: number; label: string };
  refY?: { value: number; label: string };
  note?: string;
  height?: number;
  /** Legend name for the points (what each point is). */
  pointLabel?: string;
}) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const fx = xFormat ?? format;
  const direct = isolated(points, xDomain, yDomain);
  const plain = points.filter((p) => !p.emphasis);
  const strong = points.filter((p) => p.emphasis);
  const summary = `${title}: ` + points.map((p) => `${p.label} ${xLabel} ${fx(p.x)}, ${yLabel} ${format(p.y)}`).join("; ") + (note ? `. ${note}` : ".");
  const tip = ({ active, payload }: { active?: boolean; payload?: readonly { payload?: unknown }[] }) => {
    if (!active || !payload?.length) return null;
    const p = payload[0]!.payload as ScatterPoint;
    return (
      <TooltipBox
        title={p.label}
        rows={[
          { label: xLabel, value: fx(p.x) },
          { label: yLabel, value: format(p.y) },
          ...(p.detail ? [{ label: "Note", value: p.detail }] : []),
        ]}
      />
    );
  };
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={height}
      legend={
        <>
          <LegendItem color={SERIES[0]!} label={pointLabel} />
          {strong.length > 0 && <LegendItem color={SERIES[1]!} label={strong.map((p) => p.label).join(", ") + " (highlighted)"} />}
          {refX && <LegendItem color="var(--viz-threshold)" label={refX.label} dashed />}
          {refY && <LegendItem color="var(--viz-threshold)" label={refY.label} dashed />}
        </>
      }
      table={<MiniTable caption={title} head={["Name", xLabel, yLabel]} rows={points.map((p) => [p.label + (p.emphasis ? " (highlighted)" : ""), fx(p.x), format(p.y)])} />}
    >
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 14, right: 18, bottom: 18, left: 0 }}>
          {grid && <CartesianGrid {...GRID} vertical />}
          <XAxis dataKey="x" type="number" domain={xDomain} {...AXIS} tickCount={6} tickFormatter={(v: number) => fx(v)} label={{ value: xLabel, position: "insideBottom", dy: 14, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <YAxis dataKey="y" type="number" domain={yDomain} {...AXIS} width={62} tickCount={6} tickFormatter={(v: number) => format(v)} label={{ value: yLabel, angle: -90, position: "insideLeft", dx: 0, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <ZAxis range={[90, 90]} />
          <Tooltip cursor={{ strokeDasharray: "3 3" }} content={tip} />
          {refX && <ReferenceLine x={refX.value} stroke="var(--viz-threshold)" strokeDasharray="6 4" />}
          {refY && <ReferenceLine y={refY.value} stroke="var(--viz-threshold)" strokeDasharray="6 4" />}
          <Scatter name={pointLabel} data={plain} fill={SERIES[0]} stroke="var(--viz-surface)" strokeWidth={2} isAnimationActive={anim}>
            <LabelList dataKey={(p: ScatterPoint) => (direct.has(p.key) ? (p.short ?? p.label) : "")} position="top" offset={8} fill="var(--viz-ink-2)" fontSize={10.5} />
          </Scatter>
          <Scatter name="Highlighted" data={strong} fill={SERIES[1]} stroke="var(--viz-surface)" strokeWidth={2} isAnimationActive={anim}>
            <LabelList dataKey={(p: ScatterPoint) => p.short ?? p.label} position="top" offset={8} fill="var(--viz-ink)" fontSize={11} />
          </Scatter>
        </ScatterChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/* ---------------- PCA scatter (Phase 8.8) ---------------- */

export type PcaPoint = { patient_id: string; split: "train" | "test"; pc1: number; pc2: number; cluster: number | null };

/**
 * Stored per-patient coordinates on PC1 and PC2. Colour = the selected method's cluster
 * label (grey for DBSCAN noise, hollow for held-out patients the method cannot assign);
 * shape = split (circle: training patients the PCA was fitted on; triangle: held-out
 * patients projected with that fit). Nothing is computed here.
 */
export function PcaScatter({ title, points, evr, height = 340 }: { title: string; points: PcaPoint[]; evr: [number, number]; height?: number }) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const clusters = [...new Set(points.map((p) => p.cluster).filter((c): c is number => c != null && c >= 0))].sort((a, b) => a - b);
  const color = (c: number | null) => (c == null ? "var(--viz-axis)" : c < 0 ? "var(--viz-axis)" : SERIES[clusters.indexOf(c) % 8]!);
  const name = (c: number | null) => (c == null ? "not assigned" : c < 0 ? "noise" : `C${c}`);
  const groups: { key: string; label: string; data: PcaPoint[]; fill: string; shape: "circle" | "triangle"; hollow: boolean }[] = [];
  for (const split of ["train", "test"] as const) {
    for (const c of [...clusters, -1, null]) {
      const data = points.filter((p) => p.split === split && (c === null ? p.cluster == null : p.cluster === c));
      if (data.length) groups.push({ key: `${split}-${String(c)}`, label: `${name(c)} · ${split === "train" ? "training" : "held-out"}`, data, fill: color(c), shape: split === "train" ? "circle" : "triangle", hollow: c === null });
    }
  }
  const pad = (vals: number[]) => {
    const lo = Math.min(...vals), hi = Math.max(...vals), m = (hi - lo || 1) * 0.06;
    return [Math.floor(lo - m), Math.ceil(hi + m)] as [number, number];
  };
  const xd = pad(points.map((p) => p.pc1));
  const yd = pad(points.map((p) => p.pc2));
  const counts = groups.map((g) => `${g.label} ${g.data.length}`).join(", ");
  const summary = `${title}: ${points.length} patients on the first two principal components (${num(evr[0] * 100, 1)}% and ${num(evr[1] * 100, 1)}% of training variance). ${counts}.`;
  const tip = ({ active, payload }: { active?: boolean; payload?: readonly { payload?: unknown }[] }) => {
    if (!active || !payload?.length) return null;
    const p = payload[0]!.payload as PcaPoint;
    return (
      <TooltipBox
        title={p.patient_id}
        rows={[
          { label: "Split", value: p.split === "train" ? "training (PCA fitted here)" : "held-out (projected)" },
          { label: "Cluster", value: name(p.cluster) },
          { label: "PC1", value: num(p.pc1, 2) },
          { label: "PC2", value: num(p.pc2, 2) },
        ]}
      />
    );
  };
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={height}
      legend={
        <>
          {clusters.map((c) => (
            <LegendItem key={c} color={color(c)} label={`C${c}`} />
          ))}
          {points.some((p) => p.cluster != null && p.cluster < 0) && <LegendItem color="var(--viz-axis)" label="Noise (DBSCAN)" />}
          {points.some((p) => p.cluster == null) && <LegendItem color="var(--viz-axis)" label="Held-out, not assigned" />}
          <span className="text-[12px] text-ink-2">● training · ▲ held-out</span>
        </>
      }
      table={
        <div className="max-h-72 overflow-y-auto">
          <MiniTable caption={title} head={["Patient", "Split", "Cluster", "PC1", "PC2"]} rows={points.map((p) => [p.patient_id, p.split === "train" ? "training" : "held-out", name(p.cluster), num(p.pc1, 2), num(p.pc2, 2)])} />
        </div>
      }
    >
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 10, right: 18, bottom: 18, left: 0 }}>
          {grid && <CartesianGrid {...GRID} vertical />}
          <XAxis dataKey="pc1" type="number" domain={xd} {...AXIS} tickCount={7} allowDecimals={false} tickFormatter={(v: number) => num(v, 0)} label={{ value: `PC1 (${num(evr[0] * 100, 1)}% of variance)`, position: "insideBottom", dy: 14, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <YAxis dataKey="pc2" type="number" domain={yd} {...AXIS} width={54} tickCount={7} allowDecimals={false} tickFormatter={(v: number) => num(v, 0)} label={{ value: `PC2 (${num(evr[1] * 100, 1)}%)`, angle: -90, position: "insideLeft", dx: 0, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <ZAxis range={[46, 46]} />
          <ReferenceLine x={0} stroke="var(--viz-grid)" />
          <ReferenceLine y={0} stroke="var(--viz-grid)" />
          <Tooltip cursor={{ strokeDasharray: "3 3" }} content={tip} />
          {groups.map((g) => (
            <Scatter key={g.key} name={g.label} data={g.data} shape={g.shape} fill={g.hollow ? "var(--viz-surface)" : g.fill} stroke={g.hollow ? "var(--viz-axis)" : "var(--viz-surface)"} strokeWidth={g.hollow ? 1.5 : 1} fillOpacity={0.9} isAnimationActive={anim} />
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/* ---------------- anomaly score histogram (Phase 8.8) ---------------- */

export type ScoreHistogramData = {
  bin_edges: number[];
  threshold: number;
  groups: Record<string, { counts: number[]; overflow: number; n: number }>;
};

const GROUP_LABEL: Record<string, string> = { injected_artifact: "Injected artifact (ground truth)", other_rows: "Other rows (incl. unusual but valid)", all_rows: "All rows" };

/** Stored histogram of held-out anomaly scores, stacked by injected-artifact truth. */
export function ScoreHistogram({ title, data, unit, scale = "linear", height = 240 }: { title: string; data: ScoreHistogramData; unit: string; scale?: "linear" | "sqrt"; height?: number }) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const keys = ["other_rows", "injected_artifact", "all_rows"].filter((k) => k in data.groups);
  const e = data.bin_edges;
  const fmt = (v: number) => num(v, Math.abs(e[e.length - 1]! - e[0]!) < 2 ? 3 : 2);
  const rows = e.slice(0, -1).map((lo, i) => ({ bin: `${fmt(lo)}–${fmt(e[i + 1]!)}`, lo, hi: e[i + 1]!, mid: (lo + e[i + 1]!) / 2, ...Object.fromEntries(keys.map((k) => [k, data.groups[k]!.counts[i] ?? 0])) }));
  const inside = data.threshold >= e[0]! && data.threshold <= e[e.length - 1]!;
  const overflow = keys.map((k) => `${GROUP_LABEL[k] ?? k}: ${data.groups[k]!.overflow}`).join(", ");
  const color = (k: string) => (k === "injected_artifact" ? SERIES[1]! : SERIES[0]!);
  const summary = `${title}. ${keys.map((k) => `${GROUP_LABEL[k] ?? k} ${data.groups[k]!.n} rows`).join("; ")}. Flag threshold ${fmt(data.threshold)} ${unit}. Above the last bin: ${overflow}.`;
  const tip = ({ active, payload, label }: { active?: boolean; payload?: readonly { dataKey?: unknown; value?: unknown }[]; label?: unknown }) => {
    if (!active || !payload?.length) return null;
    const r = rows.find((x) => x.mid === Number(label));
    return <TooltipBox title={`${unit} ${r?.bin ?? String(label)}`} rows={payload.map((p) => ({ color: color(String(p.dataKey)), label: GROUP_LABEL[String(p.dataKey)] ?? String(p.dataKey), value: String(p.value) }))} />;
  };
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={height}
      legend={
        <>
          {keys.map((k) => (
            <LegendItem key={k} color={color(k)} label={GROUP_LABEL[k] ?? k} />
          ))}
          <LegendItem color="var(--viz-threshold)" label={`Flag threshold ${fmt(data.threshold)}`} dashed />
        </>
      }
      table={<MiniTable caption={title} head={[`${unit} bin`, ...keys.map((k) => GROUP_LABEL[k] ?? k)]} rows={[...rows.map((r) => [r.bin, ...keys.map((k) => String((r as Record<string, unknown>)[k]))]), [`above ${fmt(e[e.length - 1]!)}`, ...keys.map((k) => String(data.groups[k]!.overflow))]]} />}
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 10, right: 12, bottom: 18, left: 0 }} barCategoryGap={1}>
          {grid && <CartesianGrid {...GRID} />}
          {/* Numeric axis, so the threshold line sits at its exact value, not at a bin centre. */}
          <XAxis dataKey="mid" type="number" domain={[e[0]!, e[e.length - 1]!]} padding={{ left: 0, right: 0 }} {...AXIS} tickCount={7} tickFormatter={(v: number) => fmt(v)} label={{ value: unit, position: "insideBottom", dy: 14, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <YAxis {...AXIS} width={54} scale={scale} domain={[0, "auto"]} allowDecimals={false} label={{ value: scale === "sqrt" ? "Rows (√ scale)" : "Rows", angle: -90, position: "insideLeft", dx: 0, fill: "var(--viz-ink-2)", fontSize: 11 }} />
          <Tooltip cursor={{ fill: "var(--viz-grid)", opacity: 0.4 }} content={tip} />
          {inside && <ReferenceLine x={data.threshold} stroke="var(--viz-threshold)" strokeDasharray="6 4" ifOverflow="extendDomain" />}
          {keys.map((k, i) => (
            <Bar key={k} dataKey={k} stackId="s" fill={color(k)} stroke="var(--viz-surface)" strokeWidth={1} radius={i === keys.length - 1 ? [3, 3, 0, 0] : 0} isAnimationActive={anim} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
