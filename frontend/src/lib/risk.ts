import { AlertOctagon, AlertTriangle, CircleDot, HelpCircle, type LucideIcon } from "lucide-react";

/** Risk categories come from the model's risk bands. Colour is never the only cue: each
 *  category has an icon and a text label. "Low" is neutral (low model risk is not a
 *  statement about health), amber and red are reserved for moderate/high. */
export type RiskStyle = { label: string; icon: LucideIcon; badge: string; dot: string };

const STYLES: Record<string, RiskStyle> = {
  low: { label: "Low", icon: CircleDot, badge: "bg-risk-low-soft text-risk-low ring-risk-low/25", dot: "bg-risk-low" },
  moderate: {
    label: "Moderate",
    icon: AlertTriangle,
    badge: "bg-risk-moderate-soft text-risk-moderate ring-risk-moderate/30",
    dot: "bg-risk-moderate",
  },
  high: {
    label: "High",
    icon: AlertOctagon,
    badge: "bg-risk-high-soft text-risk-high ring-risk-high/30",
    dot: "bg-risk-high",
  },
};

const UNKNOWN: RiskStyle = {
  label: "Unknown",
  icon: HelpCircle,
  badge: "bg-surface-2 text-ink-2 ring-line-strong",
  dot: "bg-ink-3",
};

export function riskStyle(category: string | null | undefined): RiskStyle {
  if (!category) return UNKNOWN;
  return STYLES[category] ?? { ...UNKNOWN, label: category.charAt(0).toUpperCase() + category.slice(1) };
}

export const RISK_ORDER = ["low", "moderate", "high"];

/** Chart colour per risk category (CSS variable names from styles/index.css). */
export const RISK_CHART_COLOR: Record<string, string> = {
  low: "var(--sg-risk-low)",
  moderate: "var(--sg-risk-moderate)",
  high: "var(--sg-risk-high)",
};
