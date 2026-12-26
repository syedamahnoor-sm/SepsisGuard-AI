/**
 * SepsisGuard AI brand mark (original SVG).
 * A physiological waveform rises through a sharp excursion and resolves into a ringed
 * node: a signal detected and analysed. Deliberately not a shield or medical symbol.
 * The navy tile keeps the mark legible on light and dark surfaces alike.
 */
export function LogoMark({ className = "size-8", title, tile = "#102A43" }: { className?: string; title?: string; tile?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} role={title ? "img" : undefined} aria-hidden={title ? undefined : true} focusable="false">
      {title && <title>{title}</title>}
      <rect width="32" height="32" rx="9" fill={tile} />
      <rect x="0.5" y="0.5" width="31" height="31" rx="8.5" fill="none" stroke="#FFFFFF" strokeOpacity="0.1" />
      <path d="M5.5 19.5h4.3l2.1-4.2 2.9 8.6 3.4-15.4 2.5 11h1.6" fill="none" stroke="#55E6C1" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="25.2" cy="19.5" r="4.4" fill="none" stroke="#55E6C1" strokeOpacity="0.38" strokeWidth="1.2" />
      <circle cx="25.2" cy="19.5" r="2.2" fill="#55E6C1" />
    </svg>
  );
}

type Tone = "nav" | "surface";

/** Mark + "SepsisGuard AI". `tone="nav"` on navy navigation, `"surface"` on canvas/surfaces. */
export function Wordmark({ collapsed = false, tone = "nav", subtitle = true }: { collapsed?: boolean; tone?: Tone; subtitle?: boolean }) {
  const ink = tone === "nav" ? "text-nav-ink" : "text-ink";
  const ai = tone === "nav" ? "text-mint" : "text-accent";
  const sub = tone === "nav" ? "text-nav-ink-2" : "text-ink-3";
  return (
    <span className="flex items-center gap-2.5">
      {/* On the navy sidebar the tile is lifted one step so the mark keeps its edge. */}
      <LogoMark tile={tone === "nav" ? "#1B3D60" : "#102A43"} />
      {!collapsed && (
        <span className="leading-none">
          <span className={`block font-display text-[16px] font-bold tracking-[-0.02em] ${ink}`}>
            SepsisGuard<span className={`ml-[0.28em] font-extrabold ${ai}`}>AI</span>
          </span>
          {subtitle && <span className={`mt-1 block text-[11px] font-semibold tracking-[0.12em] uppercase ${sub}`}>Research prototype</span>}
        </span>
      )}
    </span>
  );
}
