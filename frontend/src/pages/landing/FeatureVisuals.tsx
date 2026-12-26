/**
 * Small, distinct illustrations for the landing feature showcase. All values are
 * invented for illustration and generated deterministically here; each visual is
 * marked as an illustration for screen readers and never shows model metrics.
 */

/** Monitoring: revealed observations up to "now", the future withheld, one alert. */
export function MonitoringVisual() {
  const W = 560;
  const H = 220;
  const now = 15;
  const pts = Array.from({ length: 24 }, (_, i) => ({ h: i, v: 0.42 + 0.12 * Math.sin(i * 0.8) + (i > 9 ? (i - 9) * 0.03 : 0) }));
  const X = (h: number) => 12 + (h / 23) * (W - 24);
  const Y = (v: number) => H - 30 - v * (H - 80);
  const revealed = pts.filter((p) => p.h <= now);
  const line = `M${revealed.map((p) => `${X(p.h).toFixed(1)},${Y(p.v).toFixed(1)}`).join(" L")}`;
  const pct = (h: number) => `${((X(h) / W) * 100).toFixed(2)}%`;
  return (
    <div className="relative mb-9 pb-7" role="img" aria-label="Illustration: a patient timeline revealed hour by hour up to the simulated clock, with later hours withheld and one alert marker.">
      <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" aria-hidden focusable="false">
        <defs>
          <pattern id="sg-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="7" stroke="#FFFFFF" strokeOpacity="0.12" strokeWidth="2" />
          </pattern>
        </defs>
        <rect x={X(now) + 6} y={14} width={W - X(now) - 18} height={H - 34} rx={6} fill="url(#sg-hatch)" />
        {[0.25, 0.5, 0.75].map((t) => (
          <line key={t} x1={12} x2={X(now)} y1={14 + (H - 34) * t} y2={14 + (H - 34) * t} stroke="#FFFFFF" strokeOpacity="0.06" />
        ))}
        <path d={line} fill="none" stroke="#55E6C1" strokeWidth="2.4" strokeLinejoin="round" strokeLinecap="round" />
        {revealed.map((p) => (
          <circle key={p.h} cx={X(p.h)} cy={Y(p.v)} r="3" fill="var(--sg-navy)" stroke="#55E6C1" strokeWidth="1.6" />
        ))}
        <line x1={X(12)} x2={X(12)} y1={14} y2={H - 20} stroke="#FF8F7E" strokeWidth="1.6" strokeDasharray="3 3" />
        <line x1={X(now)} x2={X(now)} y1={8} y2={H - 14} stroke="#F3F7FB" strokeWidth="1.6" />
        <circle className="sg-pulse" cx={X(now)} cy={Y(revealed[revealed.length - 1]!.v)} r="6" fill="#55E6C1" />
      </svg>
      {/* Labels in HTML so they stay legible when the SVG scales down on mobile. */}
      <span className="absolute top-3 text-[12.5px] font-medium text-navy-ink-2" style={{ left: `calc(${pct(now)} + 1rem)` }}>
        Not yet revealed
      </span>
      <span className="absolute bottom-0 -translate-x-full pr-2 text-[12px] font-semibold text-[#FFB3A7]" style={{ left: pct(12) }}>
        alert
      </span>
      <span className="absolute bottom-0 -translate-x-1/2 text-[12px] font-semibold text-navy-ink" style={{ left: pct(now) }}>
        now
      </span>
      <ul className="absolute right-0 -bottom-9 left-0 flex flex-wrap gap-x-5 gap-y-1 text-[12px] text-navy-ink-2" aria-hidden>
        <li className="inline-flex items-center gap-1.5">
          <span className="size-2 rounded-full border-[1.5px] border-mint" /> revealed observation
        </li>
        <li className="inline-flex items-center gap-1.5">
          <span className="h-3 w-0 border-l-[1.5px] border-dashed border-[#FF8F7E]" /> alert
        </li>
        <li className="inline-flex items-center gap-1.5">
          <span className="sg-hatch-dark h-2.5 w-4 rounded-[2px]" /> withheld future
        </li>
      </ul>
    </div>
  );
}

/** Prediction: a calibrated probability on a scale, with a threshold marker. */
export function PredictionVisual() {
  return (
    <div role="img" aria-label="Illustration: a calibrated probability of 24 percent on a 0 to 100 percent scale, below a 30 percent threshold." className="select-none">
      <div className="flex items-end justify-between">
        <span className="font-display text-[44px] leading-none font-bold tracking-[-0.03em] text-ink tabular">24%</span>
        <span className="mb-1 text-[12.5px] text-ink-3">calibrated probability</span>
      </div>
      <div className="relative mt-4 h-2 rounded-full bg-surface-2">
        <span className="absolute inset-y-0 left-0 w-[24%] rounded-full bg-brand" />
        <span className="absolute -top-1.5 -bottom-1.5 left-[30%] w-0.5 rounded bg-ink" />
      </div>
      <div className="relative mt-2 h-4 text-[12px] text-ink-3 tabular">
        <span className="absolute left-0">0%</span>
        <span className="absolute left-[30%] -translate-x-1/2 whitespace-nowrap">threshold 30%</span>
        <span className="absolute right-0">100%</span>
      </div>
    </div>
  );
}

/** Explainability: a compact waterfall from base value to output. */
export function ExplainVisual() {
  const rows = [
    { label: "Base value", start: 0, end: 34, kind: "base" },
    { label: "Heart-rate trend", start: 34, end: 58, kind: "pos" },
    { label: "Lactate", start: 58, end: 70, kind: "pos" },
    { label: "Blood pressure", start: 70, end: 52, kind: "neg" },
    { label: "Output", start: 0, end: 52, kind: "out" },
  ] as const;
  return (
    <div role="img" aria-label="Illustration: a waterfall from the base value, with two signals raising the score and one lowering it, to the output." className="space-y-1.5">
      {rows.map((r) => {
        const lo = Math.min(r.start, r.end);
        const w = Math.abs(r.end - r.start);
        const color = r.kind === "pos" ? "bg-[var(--viz-pos)]" : r.kind === "neg" ? "bg-[var(--viz-neg)]" : "bg-ink-3";
        return (
          <div key={r.label} className="grid grid-cols-[7.5rem_minmax(0,1fr)_2.2rem] items-center gap-2 text-[12.5px]">
            <span className={r.kind === "out" || r.kind === "base" ? "font-semibold text-ink" : "text-ink-2"}>{r.label}</span>
            <span className="relative h-3">
              <span className={`absolute inset-y-0 rounded-[3px] ${color}`} style={{ left: `${lo}%`, width: `${w}%` }} />
            </span>
            <span className="text-right text-ink-3 tabular">{r.kind === "pos" ? "+" : r.kind === "neg" ? "−" : ""}{r.kind === "base" || r.kind === "out" ? r.end : w}</span>
          </div>
        );
      })}
    </div>
  );
}

/** NLP: a synthetic note with affirmed, negated and historical concepts (not colour alone). */
export function NlpVisual() {
  return (
    <div role="img" aria-label="Illustration: the synthetic note 'Overnight: patient febrile and tachycardic. Denies chest pain. History of pneumonia.' Fever and tachycardia are affirmed, chest pain is negated and pneumonia is historical.">
      <p className="font-mono text-[13.5px] leading-[1.9] text-ink">
        Overnight: pt <span className="rounded-[3px] bg-risk-high-soft px-1 font-semibold text-risk-high">febrile</span> and{" "}
        <span className="rounded-[3px] bg-risk-high-soft px-1 font-semibold text-risk-high">tachycardic</span>.{" "}
        <span className="text-ink-3 line-through decoration-ink-3">Denies chest pain</span>.{" "}
        <span className="underline decoration-info decoration-dotted decoration-2 underline-offset-4">Hx of pneumonia</span>.
      </p>
      <dl className="mt-4 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 border-t border-line pt-3 text-[13px]">
        {[
          ["Fever", "affirmed", "rounded-[3px] bg-risk-high-soft px-1 font-semibold text-risk-high"],
          ["Tachycardia", "affirmed", "rounded-[3px] bg-risk-high-soft px-1 font-semibold text-risk-high"],
          ["Chest pain", "negated", "text-ink-3 line-through"],
          ["Pneumonia", "historical", "underline decoration-info decoration-dotted decoration-2 underline-offset-4"],
        ].map(([concept, status, cls]) => (
          <div key={concept} className="contents">
            <dt className="text-ink-2">{concept}</dt>
            <dd>
              <span className={cls}>{status}</span>
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

/** Clustering and anomalies: three groups (distinct shapes) and two ringed outliers. */
export function ClusterVisual() {
  // Deterministic pseudo-random points (no Math.random, so renders are stable).
  const rnd = (i: number) => {
    const s = Math.sin(i * 12.9898) * 43758.5453;
    return s - Math.floor(s);
  };
  const groups = [
    { cx: 70, cy: 62, shape: "circle" as const },
    { cx: 170, cy: 46, shape: "square" as const },
    { cx: 140, cy: 118, shape: "triangle" as const },
  ];
  const pts = groups.flatMap((g, gi) =>
    Array.from({ length: 13 }, (_, i) => ({ x: g.cx + (rnd(gi * 50 + i) - 0.5) * 54, y: g.cy + (rnd(gi * 50 + i + 17) - 0.5) * 40, shape: g.shape })),
  );
  const outliers = [
    { x: 236, y: 132 },
    { x: 26, y: 132 },
  ];
  return (
    <svg viewBox="0 0 260 160" className="block h-auto w-full" role="img" aria-label="Illustration: points forming three groups, drawn as circles, squares and triangles, with two ringed outliers away from every group.">
      {pts.map((p, i) =>
        p.shape === "circle" ? (
          <circle key={i} cx={p.x} cy={p.y} r="3.6" fill="var(--viz-series-1)" />
        ) : p.shape === "square" ? (
          <rect key={i} x={p.x - 3.3} y={p.y - 3.3} width="6.6" height="6.6" rx="1" fill="var(--viz-series-6)" />
        ) : (
          <path key={i} d={`M${p.x} ${p.y - 4.2} l4 7 h-8z`} fill="var(--viz-series-7)" />
        ),
      )}
      {outliers.map((o) => (
        <g key={o.x}>
          <circle cx={o.x} cy={o.y} r="9" fill="none" stroke="var(--sg-ink-2)" strokeWidth="1.3" strokeDasharray="2.5 2.5" />
          <circle cx={o.x} cy={o.y} r="3.4" fill="var(--sg-ink)" />
        </g>
      ))}
    </svg>
  );
}

/** The seven supervised algorithms, grouped by family (names only, no metrics). */
export const ALGORITHM_FAMILIES = [
  { family: "Linear and kernel", items: ["Logistic regression", "SVM (RBF kernel)"] },
  { family: "Instance-based", items: ["K-nearest neighbours"] },
  { family: "Tree", items: ["Decision tree"] },
  { family: "Ensembles", items: ["Random forest", "Histogram gradient boosting", "XGBoost"] },
] as const;
