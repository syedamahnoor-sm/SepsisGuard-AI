/** Header status: backend connectivity and the selected model. The only place the app
 *  shows backend status globally; pages show model detail only where it matters. */
import { Cpu } from "lucide-react";
import { Link } from "react-router";

import { useHealth, useModels, useReady } from "../../api/hooks";
import { cx, StatusDot } from "../ui/primitives";

export function ConnectionIndicator() {
  const health = useHealth();
  const ready = useReady();
  const offline = !!health.error;
  const status = offline ? "offline" : health.isPending ? "checking" : (ready.data?.status ?? "checking");
  const label =
    {
      offline: "Backend offline",
      checking: "Connecting…",
      ready: "Backend ready",
      degraded: "Backend degraded",
      not_ready: "Backend not ready",
    }[status] ?? `Backend ${status}`;
  const tone = status === "ready" ? "ok" : status === "degraded" ? "warn" : status === "checking" ? "neutral" : "danger";
  return (
    <>
    <Link
      to="/app/settings#connection"
      className="inline-flex h-9 min-w-9 shrink-0 items-center justify-center rounded-md px-2.5 text-[12.5px] font-medium whitespace-nowrap text-ink-2 hover:bg-hover hover:text-ink"
      aria-label={`${label}. Open connection settings`}
      data-testid="connection-indicator"
      data-status={status}
    >
      <StatusDot tone={tone} pulse={status === "checking"}>
        <span className="hidden xl:inline">{label}</span>
      </StatusDot>
    </Link>
    {/* Live status kept outside the link so the link's name stays stable. */}
    <span role="status" className="sr-only">
      {label}
    </span>
    </>
  );
}

export function ModelIndicator() {
  const models = useModels();
  if (models.isPending || models.error || !models.data) return null;
  const available = models.data.items.filter((m) => m.status === "available").length;
  const total = models.data.total;
  const selected = models.data.selected_model_id ?? models.data.default_model_id;
  const tone = available === 0 ? "text-risk-high" : available < total ? "text-risk-moderate" : "text-accent";
  return (
    <Link
      to="/app/models"
      className="hidden h-8 shrink-0 items-center gap-1.5 rounded-md px-2.5 text-[12.5px] font-medium whitespace-nowrap text-ink-2 hover:bg-hover hover:text-ink sm:inline-flex"
      aria-label={`${available} of ${total} models available${selected ? `, selected ${selected}` : ""}`}
    >
      <Cpu className={cx("size-4", tone)} aria-hidden />
      {selected && <span className="font-mono text-[12px] text-ink">{selected}</span>}
      <span className="hidden text-ink-3 tabular 2xl:inline">
        · {available}/{total} available
      </span>
    </Link>
  );
}
