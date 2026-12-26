import { riskStyle } from "../../lib/risk";
import { cx } from "./primitives";

/** Risk category with icon + text (never colour alone). */
export function RiskBadge({ category, className, suffix }: { category: string | null | undefined; className?: string; suffix?: string }) {
  const s = riskStyle(category);
  const Icon = s.icon;
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11.5px] font-semibold ring-1 ring-inset whitespace-nowrap",
        s.badge,
        className,
      )}
    >
      <Icon className="size-3.5" aria-hidden />
      {s.label}
      {suffix ? <span className="font-normal">{suffix}</span> : null}
      <span className="sr-only"> model risk</span>
    </span>
  );
}
