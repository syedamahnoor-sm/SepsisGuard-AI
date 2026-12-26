import {
  Activity,
  BarChart3,
  Bell,
  BookOpen,
  Boxes,
  BrainCircuit,
  Gauge,
  FileText,
  Info,
  LayoutDashboard,
  ScanSearch,
  Settings,
  Users,
  type LucideIcon,
} from "lucide-react";

export type NavItem = { to: string; label: string; icon: LucideIcon; end?: boolean };
export type NavGroup = { label: string; items: NavItem[] };

export const NAV: NavGroup[] = [
  {
    label: "Workspace",
    items: [
      { to: "/app", label: "Overview", icon: LayoutDashboard, end: true },
      { to: "/app/monitoring", label: "Patient monitoring", icon: Activity },
      { to: "/app/patients", label: "Synthetic patients", icon: Users },
      { to: "/app/alerts", label: "Alerts", icon: Bell },
    ],
  },
  {
    label: "AI & analytics",
    items: [
      { to: "/app/predict", label: "Risk prediction", icon: Gauge },
      { to: "/app/explain", label: "Explainability", icon: BrainCircuit },
      { to: "/app/models", label: "Model evaluation", icon: BarChart3 },
    ],
  },
  {
    label: "Research",
    items: [
      { to: "/app/unsupervised", label: "Clustering & PCA", icon: Boxes },
      { to: "/app/anomalies", label: "Anomaly detection", icon: ScanSearch },
      { to: "/app/nlp", label: "Clinical NLP", icon: FileText },
      { to: "/app/methodology", label: "Methodology", icon: BookOpen },
    ],
  },
  {
    label: "Preferences",
    items: [
      { to: "/app/settings", label: "Settings", icon: Settings },
      { to: "/app/about", label: "About", icon: Info },
    ],
  },
];

export const ALL_NAV_ITEMS = NAV.flatMap((g) => g.items);

/** Breadcrumb trail for a pathname (detail pages add their own last crumb). */
export function crumbsFor(pathname: string): { to: string; label: string }[] {
  const out = [{ to: "/app", label: "SepsisGuard AI" }];
  const match = [...ALL_NAV_ITEMS]
    .filter((i) => i.to !== "/app")
    .sort((a, b) => b.to.length - a.to.length)
    .find((i) => pathname === i.to || pathname.startsWith(i.to + "/"));
  if (match) out.push({ to: match.to, label: match.label });
  else if (pathname === "/app" || pathname === "/app/") out.push({ to: "/app", label: "Overview" });
  return out;
}
