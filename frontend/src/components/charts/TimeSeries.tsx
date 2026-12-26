/**
 * Time-series charts for monitoring: vitals (gaps where a value was not measured, never
 * interpolated), model risk with its threshold line, alert markers and the current
 * simulation time. Callers pass only revealed data, so nothing after "now" can appear.
 */
import type React from "react";
import {
  Brush,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { num, pct, simTime, simTimeLong } from "../../lib/format";
import { ChartFrame, AXIS, GRID, LegendItem, MiniTable, SERIES, TooltipBox, useChartAnimation, useChartGrid } from "./ChartFrame";

export const toMs = (iso: string) => Date.parse(iso.endsWith("Z") || /[+-]\d\d:\d\d$/.test(iso) ? iso : `${iso}Z`);
const fromMs = (ms: number) => new Date(ms).toISOString().slice(0, 19);
const tickTime = (ms: number) => simTime(fromMs(ms));

export type SeriesDef = { key: string; label: string; unit?: string; color?: string; dashed?: boolean };

/** Fixed x window in epoch ms (e.g. [window start, simulated now]); defaults to the data extent. */
export type TimeWindow = [number, number];

/** Shown instead of an empty plot, so "nothing measured" is never mistaken for a flat line. */
function NoData({ height, children }: { height: number; children: React.ReactNode }) {
  return (
    <div
      style={{ height }}
      className="flex items-center justify-center rounded-md border border-dashed border-line-strong bg-surface-2/50 px-4 text-center text-[12.5px] text-ink-3"
      data-testid="chart-no-data"
    >
      {children}
    </div>
  );
}

export function VitalsChart({
  title,
  rows,
  series,
  alertTimes = [],
  now,
  height = 220,
  brush = false,
  domain,
  window: win,
  showLatest = false,
  emptyText,
}: {
  title: string;
  rows: ({ timestamp: string } & Record<string, unknown>)[];
  series: SeriesDef[];
  alertTimes?: string[];
  now?: string | null;
  height?: number;
  brush?: boolean;
  domain?: [number | "auto", number | "auto"];
  window?: TimeWindow;
  /** Print each series' most recent measured value and its simulated time under the title. */
  showLatest?: boolean;
  emptyText?: string;
}) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const data = rows.map((r) => {
    const o: Record<string, number | null> = { t: toMs(r.timestamp) };
    for (const s of series) {
      const v = r[s.key];
      o[s.key] = typeof v === "number" && Number.isFinite(v) ? v : null;
    }
    return o;
  });
  const measured = series.map((s) => data.filter((d) => d[s.key] !== null).length);
  const nothing = measured.every((m) => m === 0);
  const latest = series.map((s) => {
    for (let i = rows.length - 1; i >= 0; i--) {
      const v = rows[i]![s.key];
      if (typeof v === "number" && Number.isFinite(v)) return { v, t: rows[i]!.timestamp };
    }
    return null;
  });
  const unit = series[0]?.unit;
  const summary =
    `${title}: ${rows.length} time points` +
    (now ? ` up to ${simTimeLong(now)}` : "") +
    ". " +
    series.map((s, i) => `${s.label} measured at ${measured[i]} of them`).join("; ") +
    (alertTimes.length ? `. ${alertTimes.length} alert(s) marked.` : ".");
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={height}
      legend={
        nothing ? undefined : series.length > 1 || alertTimes.length || showLatest ? (
          <>
            {/* One series: "Latest 93 beats/min at 02/01 05:00". Several: each legend item carries
                its own latest value, so the legend stays one row of swatches. */}
            {showLatest && series.length === 1 && (
              <span className="text-[12px] text-ink-2" data-testid="chart-latest">
                {latest[0] ? (
                  <>
                    Latest{" "}
                    <strong className="font-semibold text-ink tabular">
                      {num(latest[0].v, 1)}
                      {series[0]!.unit ? `\u00a0${series[0]!.unit}` : ""}
                    </strong>{" "}
                    <span className="text-ink-3 tabular">at {simTime(latest[0].t)}</span>
                  </>
                ) : (
                  <span className="text-ink-3">Not measured in this window</span>
                )}
              </span>
            )}
            {series.length > 1 &&
              series.map((s, i) => (
                <LegendItem
                  key={s.key}
                  color={s.color ?? SERIES[i]!}
                  dashed={s.dashed}
                  label={
                    showLatest ? (
                      <span data-testid="chart-latest">
                        {s.label}{" "}
                        {latest[i] ? (
                          <>
                            <strong className="font-semibold text-ink tabular">{num(latest[i]!.v, 1)}</strong>
                            <span className="text-ink-3 tabular"> at {simTime(latest[i]!.t)}</span>
                          </>
                        ) : (
                          <span className="text-ink-3">not measured</span>
                        )}
                      </span>
                    ) : (
                      s.label
                    )
                  }
                />
              ))}
            {showLatest && series.length > 1 && series[0]?.unit && <span className="text-[12px] text-ink-3">({series[0].unit})</span>}
            {alertTimes.length > 0 && <LegendItem color="var(--viz-alert)" label="Alert" dashed />}
          </>
        ) : undefined
      }
      table={
        <MiniTable
          caption={title}
          head={["Time", ...series.map((s) => `${s.label}${s.unit ? ` (${s.unit})` : ""}`)]}
          rows={rows.map((r) => [simTimeLong(r.timestamp), ...series.map((s) => (typeof r[s.key] === "number" ? num(r[s.key] as number, 1) : "not measured"))])}
        />
      }
      empty={nothing ? <NoData height={height}>{emptyText ?? `No ${title.toLowerCase()} measurement revealed in this window.`}</NoData> : undefined}
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
          {grid && <CartesianGrid {...GRID} />}
          <XAxis dataKey="t" type="number" scale="time" domain={win ?? ["dataMin", "dataMax"]} allowDataOverflow={!!win} tickFormatter={tickTime} {...AXIS} minTickGap={28} />
          <YAxis {...AXIS} width={44} domain={domain ?? ["auto", "auto"]} label={unit ? { value: unit, angle: -90, position: "insideLeft", fill: "var(--viz-ink-2)", fontSize: 11, dx: 6 } : undefined} />
          <Tooltip
            cursor={{ stroke: "var(--viz-axis)" }}
            content={({ active, payload, label }) =>
              active && payload?.length ? (
                <TooltipBox
                  title={simTimeLong(fromMs(Number(label)))}
                  rows={series.map((s, i) => {
                    const p = payload.find((x) => x.dataKey === s.key);
                    const v = p?.value;
                    return {
                      color: s.color ?? SERIES[i],
                      label: s.label,
                      value: typeof v === "number" ? `${num(v, 1)}${s.unit ? ` ${s.unit}` : ""}` : "not measured",
                    };
                  })}
                />
              ) : null
            }
          />
          {alertTimes.map((t) => (
            <ReferenceLine key={t} x={toMs(t)} stroke="var(--viz-alert)" strokeDasharray="4 3" strokeWidth={1.25} ifOverflow={win ? "hidden" : "extendDomain"} />
          ))}
          {now && <ReferenceLine x={toMs(now)} stroke="var(--viz-now)" strokeWidth={1.5} label={{ value: "now", position: "insideTopRight", fill: "var(--viz-ink-2)", fontSize: 10 }} />}
          {series.map((s, i) => (
            <Line
              key={s.key}
              dataKey={s.key}
              name={s.label}
              type="linear"
              stroke={s.color ?? SERIES[i]}
              strokeWidth={2}
              strokeDasharray={s.dashed ? "5 3" : undefined}
              dot={data.length < 40 ? { r: 2.5, strokeWidth: 0, fill: s.color ?? SERIES[i] } : false}
              activeDot={{ r: 4.5, stroke: "var(--viz-surface)", strokeWidth: 2 }}
              connectNulls={false}
              isAnimationActive={anim}
            />
          ))}
          {brush && data.length > 12 && <Brush dataKey="t" height={22} travellerWidth={8} stroke="var(--viz-axis)" fill="var(--viz-surface)" tickFormatter={tickTime} />}
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

export function RiskTrendChart({
  points,
  threshold,
  alertTimes = [],
  now,
  height = 220,
  title = "Model risk over time",
  brush = false,
  window: win,
  emptyText = "No model prediction in this time window.",
}: {
  points: { timestamp: string; probability: number | null; risk_category?: string }[];
  threshold: number;
  alertTimes?: string[];
  now?: string | null;
  height?: number;
  title?: string;
  brush?: boolean;
  window?: TimeWindow;
  emptyText?: string;
}) {
  const anim = useChartAnimation();
  const grid = useChartGrid();
  const data = points.map((p) => ({ t: toMs(p.timestamp), p: p.probability, cat: p.risk_category }));
  const alertSet = new Set(alertTimes.map(toMs));
  const last = points[points.length - 1];
  const summary =
    `${title}: ${points.length} predictions` +
    (last ? `, latest ${pct(last.probability)} (${last.risk_category ?? "unknown"}) at ${simTimeLong(last.timestamp)}` : "") +
    `. Alert threshold ${pct(threshold)}. ${alertTimes.length} alert(s).`;
  return (
    <ChartFrame
      title={title}
      summary={summary}
      height={height}
      empty={points.length === 0 ? <NoData height={height}>{emptyText}</NoData> : undefined}
      legend={
        <>
          <LegendItem color={SERIES[0]!} label="Calibrated probability" />
          <LegendItem color="var(--viz-threshold)" label={`Threshold ${pct(threshold)}`} dashed />
          {alertTimes.length > 0 && <LegendItem color="var(--viz-alert)" label="Alert" />}
          {now && <LegendItem color="var(--viz-now)" label="Simulated now" />}
        </>
      }
      table={
        <MiniTable
          caption={title}
          head={["Time", "Probability", "Category", "Alert"]}
          rows={points.map((p) => [simTimeLong(p.timestamp), pct(p.probability), p.risk_category ?? "—", alertSet.has(toMs(p.timestamp)) ? "yes" : ""])}
        />
      }
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
          {grid && <CartesianGrid {...GRID} />}
          <XAxis dataKey="t" type="number" scale="time" domain={win ?? ["dataMin", "dataMax"]} allowDataOverflow={!!win} tickFormatter={tickTime} {...AXIS} minTickGap={28} />
          <YAxis {...AXIS} width={44} domain={[0, (max: number) => Math.min(1, Math.max(threshold * 1.6, max * 1.15, 0.1))]} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
          <Tooltip
            cursor={{ stroke: "var(--viz-axis)" }}
            content={({ active, payload, label }) =>
              active && payload?.length ? (
                <TooltipBox
                  title={simTimeLong(fromMs(Number(label)))}
                  rows={[
                    { color: SERIES[0], label: "Probability", value: pct(payload[0]?.value as number) },
                    { label: "Category", value: String((payload[0]?.payload as { cat?: string })?.cat ?? "—") },
                    { label: "Threshold", value: pct(threshold) },
                    ...(alertSet.has(Number(label)) ? [{ color: "var(--viz-alert)", label: "Alert", value: "raised" }] : []),
                  ]}
                />
              ) : null
            }
          />
          <ReferenceLine
            y={threshold}
            stroke="var(--viz-threshold)"
            strokeDasharray="6 4"
            strokeWidth={1.5}
            label={{ value: `threshold ${pct(threshold)}`, position: "insideTopLeft", fill: "var(--viz-ink-2)", fontSize: 10 }}
          />
          {now && <ReferenceLine x={toMs(now)} stroke="var(--viz-now)" strokeWidth={1.5} />}
          <Line dataKey="p" type="linear" stroke={SERIES[0]} strokeWidth={2} dot={false} activeDot={{ r: 4.5, stroke: "var(--viz-surface)", strokeWidth: 2 }} connectNulls={false} isAnimationActive={anim} />
          {data
            .filter((d) => alertSet.has(d.t) && d.p !== null)
            .map((d) => (
              <ReferenceDot key={d.t} x={d.t} y={d.p as number} r={5} fill="var(--viz-alert)" stroke="var(--viz-surface)" strokeWidth={2} ifOverflow="extendDomain" />
            ))}
          {brush && data.length > 12 && <Brush dataKey="t" height={22} travellerWidth={8} stroke="var(--viz-axis)" fill="var(--viz-surface)" tickFormatter={tickTime} />}
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
