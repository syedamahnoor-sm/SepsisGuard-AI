/**
 * Hero composition: an ILLUSTRATIVE synthetic patient. Signals are drawn from fixed
 * formulas below (not from any model or dataset) and the panel says so on screen.
 * Choosing an hour moves the "now" line: earlier hours are drawn, later hours stay
 * unrevealed (dashed), mirroring how the monitoring simulation never shows the future.
 */
import { useId, useState } from "react";

const HOURS = Array.from({ length: 25 }, (_, h) => h);
const STOPS = [6, 12, 18, 24] as const;
type Stop = (typeof STOPS)[number];

const sig = (x: number) => 1 / (1 + Math.exp(-x));
// Illustrative formulas only: a stable start, then a drift after hour ~10.
const heartRate = (h: number) => 78 + 2.4 * Math.sin(h * 0.9) + (h > 10 ? (h - 10) * 2.1 : 0);
const respRate = (h: number) => 15 + 0.9 * Math.sin(h * 0.7 + 1) + (h > 12 ? (h - 12) * 0.55 : 0);
const risk = (h: number) => 0.03 + 0.6 * sig((h - 15) / 2.6);
const ILLUSTRATIVE_THRESHOLD = 0.3;

/** Signed contributions in arbitrary illustrative units (positive raises the score). */
function contributions(h: number) {
  const d = sig((h - 13) / 2.5);
  return [
    { label: "Heart-rate trend", value: -0.15 + 1.05 * d },
    { label: "Respiratory rate", value: -0.1 + 0.7 * d },
    { label: "Lactate (last value)", value: 0.05 + 0.45 * d },
    { label: "Mean arterial pressure", value: -0.35 + 0.15 * d },
  ];
}

const W = 520;
const TRACK_H = 64;
const PAD_X = 6;
const x = (h: number) => PAD_X + (h / 24) * (W - PAD_X * 2);

function trackPath(f: (h: number) => number, lo: number, hi: number, from: number, to: number) {
  const pts = HOURS.filter((h) => h >= from && h <= to).map((h) => {
    const y = TRACK_H - 8 - ((f(h) - lo) / (hi - lo)) * (TRACK_H - 16);
    return `${x(h).toFixed(1)},${y.toFixed(1)}`;
  });
  return pts.length > 1 ? `M${pts.join(" L")}` : "";
}

function Track({ label, unit, f, lo, hi, now, color }: { label: string; unit: string; f: (h: number) => number; lo: number; hi: number; now: number; color: string }) {
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between text-[12px]">
        <span className="font-medium text-navy-ink-2">{label}</span>
        <span className="tabular text-navy-ink">
          {f(now).toFixed(0)} <span className="text-navy-ink-2">{unit}</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${TRACK_H}`} className="block h-14 w-full xl:h-16" aria-hidden focusable="false" preserveAspectRatio="none">
        {[0.25, 0.5, 0.75].map((t) => (
          <line key={t} x1={0} x2={W} y1={TRACK_H * t} y2={TRACK_H * t} stroke="#FFFFFF" strokeOpacity="0.06" />
        ))}
        {/* Unrevealed future (after the selected hour): dashed and faint. */}
        <path d={trackPath(f, lo, hi, now, 24)} fill="none" stroke={color} strokeOpacity="0.28" strokeWidth="1.6" strokeDasharray="3 5" vectorEffect="non-scaling-stroke" />
        <path key={now} d={trackPath(f, lo, hi, 0, now)} pathLength={1} className="sg-draw" fill="none" stroke={color} strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
      </svg>
    </div>
  );
}

function RiskRing({ value }: { value: number }) {
  const r = 38;
  const c = 2 * Math.PI * r;
  const arc = 0.75; // 270° gauge
  const filled = c * arc * value;
  const thrAngle = ((135 + 270 * ILLUSTRATIVE_THRESHOLD) * Math.PI) / 180;
  const tick = (d: number) => [48 + d * Math.cos(thrAngle), 48 + d * Math.sin(thrAngle)] as const;
  const [t1x, t1y] = tick(r - 8);
  const [t2x, t2y] = tick(r + 8);
  const above = value >= ILLUSTRATIVE_THRESHOLD;
  return (
    <div className="flex items-center gap-3">
      <svg viewBox="0 0 96 96" className="size-[88px] shrink-0" aria-hidden focusable="false">
        <circle cx="48" cy="48" r={r} fill="none" stroke="#FFFFFF" strokeOpacity="0.1" strokeWidth="8" strokeDasharray={`${c * arc} ${c}`} transform="rotate(135 48 48)" strokeLinecap="round" />
        <circle
          className="sg-ease"
          cx="48"
          cy="48"
          r={r}
          fill="none"
          stroke={above ? "#FFB38A" : "#55E6C1"}
          strokeWidth="8"
          strokeDasharray={`${filled} ${c}`}
          transform="rotate(135 48 48)"
          strokeLinecap="round"
        />
        <line x1={t1x} y1={t1y} x2={t2x} y2={t2y} stroke="#FFFFFF" strokeWidth="2.5" strokeLinecap="round" />
        <text x="48" y="52" textAnchor="middle" className="font-display" fontSize="20" fontWeight="700" fill="#F3F7FB">
          {Math.round(value * 100)}%
        </text>
      </svg>
      <div className="text-[12.5px] leading-snug">
        <p className="font-display text-[15px] font-semibold text-navy-ink">{above ? "Above threshold" : "Below threshold"}</p>
        <p className="mt-0.5 text-[12.5px] text-navy-ink-2">
          Threshold {Math.round(ILLUSTRATIVE_THRESHOLD * 100)}%, marked on the dial
        </p>
        <span className="sr-only">Illustrative score {Math.round(value * 100)} percent.</span>
      </div>
    </div>
  );
}

function Contributions({ hour }: { hour: number }) {
  const items = contributions(hour);
  const max = 1;
  return (
    <ul className="space-y-2" aria-label="Illustrative contributions">
      {items.map((it) => {
        const w = (Math.min(Math.abs(it.value), max) / max) * 50;
        const pos = it.value >= 0;
        return (
          <li key={it.label} className="grid grid-cols-[minmax(0,8.5rem)_minmax(0,1fr)] items-center gap-3 text-[12px]">
            <span className="truncate text-navy-ink-2">{it.label}</span>
            <span className="relative h-2.5 rounded-full bg-white/[0.06]">
              <span className="absolute inset-y-[-3px] left-1/2 w-px bg-white/25" aria-hidden />
              <span
                className="sg-ease absolute inset-y-0 rounded-full"
                style={{ left: pos ? "50%" : `${50 - w}%`, width: `${w}%`, background: pos ? "#FF8F7E" : "#6FA8FF" }}
                aria-hidden
              />
              <span className="sr-only">{pos ? "raises" : "lowers"} the illustrative score</span>
            </span>
          </li>
        );
      })}
    </ul>
  );
}

export function HeroVisual() {
  const [hour, setHour] = useState<Stop>(18);
  const live = useId();
  const r = risk(hour);
  return (
    <figure className="relative overflow-hidden rounded-xl bg-navy p-5 text-navy-ink shadow-lg ring-1 ring-white/5 sm:p-6" aria-labelledby={`${live}-cap`}>
      {/* faint measurement grid */}
      <div
        className="pointer-events-none absolute inset-0 opacity-50"
        style={{ backgroundImage: "radial-gradient(rgb(255 255 255 / 0.07) 1px, transparent 1px)", backgroundSize: "18px 18px" }}
        aria-hidden
      />
      <div className="relative">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-[11.5px] font-semibold tracking-[0.14em] text-mint uppercase">Illustrative synthetic patient</p>
          <p className="rounded-sm border border-white/20 px-2 py-0.5 text-[12px] font-medium text-navy-ink">Not model output</p>
        </div>

        <div className="mt-4 space-y-3">
          <Track label="Heart rate" unit="bpm" f={heartRate} lo={70} hi={110} now={hour} color="#55E6C1" />
          <Track label="Respiratory rate" unit="/min" f={respRate} lo={12} hi={24} now={hour} color="#8FC1FF" />
          <div className="flex justify-between text-[11.5px] text-navy-ink-2 tabular" aria-hidden>
            <span>0 h</span>
            <span>6 h</span>
            <span>12 h</span>
            <span>18 h</span>
            <span>24 h</span>
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-5 border-t border-white/10 pt-5 sm:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)] sm:items-center">
          <div aria-live="polite" id={live}>
            <RiskRing value={r} />
          </div>
          <div>
            <p className="mb-2 text-[11.5px] font-semibold tracking-[0.12em] text-navy-ink-2 uppercase">What moves the score</p>
            <Contributions hour={hour} />
            <p className="mt-2 flex gap-3 text-[12px] text-navy-ink-2">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-1.5 w-3 rounded-full bg-[#FF8F7E]" aria-hidden /> raises
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-1.5 w-3 rounded-full bg-[#6FA8FF]" aria-hidden /> lowers
              </span>
            </p>
          </div>
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-3 border-t border-white/10 pt-4">
          <span className="text-[12px] text-navy-ink-2" id={`${live}-lbl`}>
            Reveal up to
          </span>
          <div role="group" aria-labelledby={`${live}-lbl`} className="flex rounded-md bg-white/[0.06] p-0.5">
            {STOPS.map((s) => (
              <button
                key={s}
                type="button"
                aria-pressed={hour === s}
                onClick={() => setHour(s)}
                className={`rounded-[5px] px-3 py-1.5 text-[12.5px] font-medium tabular transition-colors focus-visible:outline-mint ${
                  hour === s ? "bg-mint text-navy" : "text-navy-ink-2 hover:text-navy-ink"
                }`}
              >
                {s} h
              </button>
            ))}
          </div>
        </div>
      </div>
      <figcaption id={`${live}-cap`} className="sr-only">
        Illustrative example with invented values, not a model result: heart rate and respiratory rate for a synthetic
        patient revealed up to hour {hour}, an illustrative risk score of {Math.round(r * 100)} percent, and the
        signals that raise or lower it.
      </figcaption>
    </figure>
  );
}
