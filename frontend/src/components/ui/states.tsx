/** Loading, empty, error and "unavailable" states, used by every page. */
import { AlertCircle, Ban, Inbox, RefreshCw, ServerOff } from "lucide-react";
import type { ReactNode } from "react";

import { ApiError, describeError } from "../../api/client";
import { Button, cx, Mono } from "./primitives";

export function EmptyState({
  title,
  children,
  action,
  icon,
  className,
}: {
  title: string;
  children?: ReactNode;
  action?: ReactNode;
  icon?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cx("flex flex-col items-center justify-center rounded-md bg-surface-2/60 px-6 py-8 text-center", className)}>
      <div className="mb-3 rounded-full bg-surface p-2.5 text-ink-3 shadow-xs" aria-hidden>
        {icon ?? <Inbox className="size-5" />}
      </div>
      <p className="font-display text-[15px] font-bold text-ink">{title}</p>
      {children && <div className="mt-1 max-w-md text-[13px] leading-relaxed text-ink-3">{children}</div>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorState({
  error,
  onRetry,
  className,
  compact,
}: {
  error: unknown;
  onRetry?: () => void;
  className?: string;
  compact?: boolean;
}) {
  const d = describeError(error);
  const e = error instanceof ApiError ? error : null;
  const Icon = e?.isUnreachable ? ServerOff : AlertCircle;
  return (
    <div
      role="alert"
      className={cx(
        "rounded-lg border border-risk-high/30 bg-risk-high-soft text-ink",
        compact ? "px-3 py-2.5" : "px-4 py-4",
        className,
      )}
    >
      <div className="flex gap-2.5">
        <Icon className="mt-0.5 size-4 shrink-0 text-risk-high" aria-hidden />
        <div className="min-w-0 text-[13px]">
          <p className="font-semibold">{d.title}</p>
          <p className="mt-0.5 text-ink-2">{d.message}</p>
          {e && e.details.length > 0 && (
            <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-ink-2">
              {e.details.slice(0, 6).map((x, i) => (
                <li key={i}>
                  {x.loc ? <Mono>{x.loc.filter((p) => p !== "body").join(" › ")}</Mono> : null} {x.msg ?? x.message}
                  {x.column ? (
                    <>
                      {" "}
                      (<Mono>{x.column}</Mono>)
                    </>
                  ) : null}
                </li>
              ))}
            </ul>
          )}
          {d.hint && <p className="mt-1.5 text-ink-3">{d.hint}</p>}
          {e?.requestId && (
            <p className="mt-1.5 text-[11.5px] text-ink-3">
              {e.code} · request <Mono className="text-[11px]">{e.requestId}</Mono>
            </p>
          )}
          {onRetry && (
            <Button size="sm" className="mt-2.5" onClick={onRetry} icon={<RefreshCw className="size-3.5" aria-hidden />}>
              Retry
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}

/** For analytics envelopes and models: the backend's own reason, never a zero-filled chart. */
export function Unavailable({ reason, title = "Not available", className }: { reason?: string | null; title?: string; className?: string }) {
  return (
    <div className={cx("flex gap-2.5 rounded-md border border-line bg-surface-2 px-3 py-3 text-[13px]", className)}>
      <Ban className="mt-0.5 size-4 shrink-0 text-ink-3" aria-hidden />
      <div>
        <p className="font-medium text-ink">{title}</p>
        <p className="mt-0.5 text-ink-2">{reason ?? "The backend did not provide this data."}</p>
      </div>
    </div>
  );
}

/** Generic query wrapper: skeleton → error (with retry) → content. */
export function QueryView<T>({
  query,
  children,
  skeleton,
  empty,
}: {
  query: { data?: T; error: unknown; isPending: boolean; refetch: () => unknown };
  children: (data: T) => ReactNode;
  skeleton?: ReactNode;
  empty?: (data: T) => ReactNode | null;
}) {
  if (query.isPending) return <>{skeleton ?? <div className="h-24 animate-pulse rounded-md bg-surface-2" role="status" aria-label="Loading" />}</>;
  if (query.error) return <ErrorState error={query.error} onRetry={() => void query.refetch()} />;
  if (query.data === undefined) return null;
  const e = empty?.(query.data);
  if (e) return <>{e}</>;
  return <>{children(query.data)}</>;
}

export function RefreshHint({ fetching }: { fetching: boolean }) {
  return (
    <span aria-hidden className={cx("inline-flex items-center gap-1 text-[11.5px] text-ink-3", !fetching && "invisible")}>
      <RefreshCw className="size-3 animate-spin" aria-hidden /> updating
    </span>
  );
}
