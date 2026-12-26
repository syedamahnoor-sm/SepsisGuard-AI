/**
 * Shared building blocks for the research pages. Every number they show comes from a
 * stored research report or a backend endpoint; a missing section is shown as unavailable
 * with the backend's reason, never filled in.
 */
import { BookOpen, ChevronDown, Database, FlaskConical, MousePointerClick, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import { useLocation, useSearchParams } from "react-router";

import { useReportSection, useReports } from "../../api/hooks";
import type { ReportInfo } from "../../api/types";
import { wallTime } from "../../lib/format";
import { Badge, cx, Skeleton } from "../ui/primitives";
import { ErrorState, Unavailable } from "../ui/states";

/* ---------------- report lookup ---------------- */

export function useReport(kind: string): { info: ReportInfo | undefined; id: string | undefined; loading: boolean; error: unknown } {
  const reports = useReports();
  // Newest of the kind, matching the backend's choice for /unsupervised/* (latest by created_at).
  const info = reports.data?.items.filter((r) => r.kind === kind).sort((a, b) => String(b.created_at ?? "").localeCompare(String(a.created_at ?? "")))[0];
  return { info, id: info?.report_id, loading: reports.isPending, error: reports.error };
}

/** Loads one report section and renders it, or the reason it is unavailable. */
export function ReportSection<T>({
  rid,
  name,
  children,
  missing = "No matching research report is loaded. Run the bootstrap to create the demonstration reports.",
  skeleton = "h-40",
}: {
  rid: string | undefined;
  name: string;
  children: (d: T, notes: string[]) => ReactNode;
  missing?: string;
  skeleton?: string;
}) {
  const s = useReportSection<T>(rid, name);
  const reports = useReports();
  if (!rid) return reports.isPending ? <Skeleton className={skeleton} /> : reports.error ? <ErrorState error={reports.error} compact onRetry={() => void reports.refetch()} /> : <Unavailable reason={missing} />;
  if (s.isPending) return <Skeleton className={skeleton} />;
  if (s.error) return <ErrorState error={s.error} compact onRetry={() => void s.refetch()} />;
  if (!s.data.available || s.data.data == null) return <Unavailable reason={s.data.reason} />;
  if (Array.isArray(s.data.data) && s.data.data.length === 0) return <Unavailable reason="This report section is empty." />;
  return <>{children(s.data.data, s.data.notes)}</>;
}

/* ---------------- page brief ---------------- */

export type Brief = { technique: ReactNode; data: ReactNode; use: ReactNode; read: ReactNode };

/**
 * The four things a research page must say up front: the technique, the data, how to
 * interact, and how to read the results. Limitations come from the report itself.
 */
export function ResearchBrief({ brief, limitations, report }: { brief: Brief; limitations?: string[]; report?: ReportInfo }) {
  const items: [string, ReactNode, ReactNode][] = [
    ["Technique", <FlaskConical key="t" className="size-4" />, brief.technique],
    ["Data", <Database key="d" className="size-4" />, brief.data],
    ["How to use", <MousePointerClick key="u" className="size-4" />, brief.use],
    ["Reading the results", <BookOpen key="r" className="size-4" />, brief.read],
  ];
  return (
    <section aria-label="About this analysis" className="rounded-lg border border-line bg-surface shadow-xs" data-testid="research-brief">
      <dl className="grid grid-cols-1 divide-y divide-line sm:grid-cols-2 sm:divide-y-0 xl:grid-cols-4">
        {items.map(([label, icon, body], i) => (
          <div key={label} className={cx("min-w-0 px-4 py-3.5 sm:px-5", i % 2 === 1 && "sm:border-l sm:border-line", i >= 2 && "sm:border-t xl:border-t-0", i === 2 && "xl:border-l")}>
            <dt className="mb-1 flex items-center gap-1.5 text-[11.5px] font-semibold tracking-wide text-accent-strong uppercase">
              <span aria-hidden>{icon}</span>
              {label}
            </dt>
            <dd className="text-[13px] leading-relaxed text-ink-2">{body}</dd>
          </div>
        ))}
      </dl>
      {(limitations?.length || report) && (
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-t border-line px-4 py-2.5 sm:px-5">
          {limitations && limitations.length > 0 ? (
            <details className="group min-w-0 flex-1" data-testid="research-limitations">
              <summary className="flex cursor-pointer list-none items-center gap-1.5 text-[12.5px] font-medium text-ink-2 [&::-webkit-details-marker]:hidden">
                <TriangleAlert className="size-3.5 text-risk-moderate" aria-hidden />
                Limitations recorded in the report ({limitations.length})
                <ChevronDown className="size-3.5 transition-transform group-open:rotate-180 motion-reduce:transition-none" aria-hidden />
              </summary>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-[12.5px] text-ink-2">
                {limitations.map((l) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
            </details>
          ) : (
            <span />
          )}
          {report && <ReportSource report={report} />}
        </div>
      )}
    </section>
  );
}

export function ReportSource({ report }: { report: ReportInfo }) {
  return (
    <p className="text-[11.5px] text-ink-3" data-testid="report-source">
      Source: report <span className="font-mono">{report.report_id}</span> · schema {report.schema_version}
      {report.created_at ? ` · created ${wallTime(report.created_at)}` : ""}
    </p>
  );
}

/* ---------------- scope labels ---------------- */

const SCOPES = {
  cv: { label: "Training CV", title: "Cross-validation inside the training split (patient-grouped folds)", tone: "neutral" },
  train: { label: "Training split", title: "Fitted and measured on training patients", tone: "neutral" },
  validation: { label: "Validation split", title: "Held-out validation patients, used for thresholds and model selection", tone: "info" },
  test: { label: "Held-out test", title: "Untouched test patients, evaluated once", tone: "accent" },
  retrospective: { label: "Retrospective", title: "Compared with labels after the fact; labels were not used for fitting", tone: "warn" },
  report: { label: "Stored report", title: "Read from the stored research report", tone: "neutral" },
  live: { label: "Live backend", title: "Computed now by the local backend", tone: "ok" },
} as const;
export type Scope = keyof typeof SCOPES;

/** Which data a number comes from; every metric block on a research page carries one. */
export function ScopeTag({ scope, children }: { scope: Scope; children?: ReactNode }) {
  const s = SCOPES[scope];
  return (
    <Badge tone={s.tone} title={s.title}>
      <span data-scope={scope}>{children ?? s.label}</span>
    </Badge>
  );
}

/* ---------------- metric values ---------------- */

/** A metric that may be undefined; undefined is said, never shown as 0. */
export function MetricValue({ value, digits = 3, reason, percent = false }: { value: number | null | undefined; digits?: number; reason?: string; percent?: boolean }) {
  if (value == null || !Number.isFinite(value)) {
    return (
      <span className="text-ink-3" title={reason ?? "Not defined for this result"}>
        undefined
        {reason && <span className="sr-only"> ({reason})</span>}
      </span>
    );
  }
  return <span className="tabular">{percent ? `${(value * 100).toFixed(1)}%` : value.toFixed(digits)}</span>;
}

/* ---------------- section heading ---------------- */

export function ResearchHeading({ id, title, children, aside }: { id: string; title: string; children?: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-3 flex flex-wrap items-end justify-between gap-2">
      <div className="min-w-0 max-w-3xl">
        <h2 id={id} className="font-display text-[18px] font-bold tracking-tight text-ink">
          {title}
        </h2>
        {children && <p className="mt-0.5 text-[13px] text-ink-2">{children}</p>}
      </div>
      {aside && <div className="flex flex-wrap items-center gap-1.5">{aside}</div>}
    </div>
  );
}

/* ---------------- tab state in the URL ---------------- */

/** Keeps a page's view in `?view=` so research views can be linked and reloaded. */
export function useViewParam<T extends string>(values: readonly T[], fallback: T): [T, (v: T) => void] {
  const [params, setParams] = useSearchParams();
  const location = useLocation();
  const raw = params.get("view");
  const value = values.includes(raw as T) ? (raw as T) : fallback;
  const set = (v: T) =>
    setParams(
      (p) => {
        const next = new URLSearchParams(p);
        if (v === fallback) next.delete("view");
        else next.set("view", v);
        return next;
      },
      // Keep navigation state (the Risk Prediction hand-off travels in it).
      { replace: true, preventScrollReset: true, state: location.state },
    );
  return [value, set];
}

/* ---------------- segmented choice ---------------- */

/** A small radio group drawn as a segmented control (native radios, so arrow keys work). */
export function Segmented<T extends string>({ label, value, onChange, options, name }: { label: string; value: T; onChange: (v: T) => void; options: { value: T; label: ReactNode; testId?: string }[]; name: string }) {
  return (
    <fieldset className="min-w-0">
      <legend className="mb-1.5 text-[12.5px] font-medium text-ink-2">{label}</legend>
      <div className="inline-flex max-w-full flex-wrap gap-1 rounded-lg border border-line bg-surface-2/60 p-1">
        {options.map((o) => (
          <label
            key={o.value}
            data-testid={o.testId}
            className={cx(
              "relative inline-flex min-h-9 cursor-pointer items-center rounded-md px-3 text-[13px] font-medium transition-colors motion-reduce:transition-none has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-accent",
              value === o.value ? "bg-surface text-ink shadow-xs ring-1 ring-line" : "text-ink-2 hover:text-ink",
            )}
          >
            <input type="radio" className="sr-only" name={name} value={o.value} checked={value === o.value} onChange={() => onChange(o.value)} />
            {o.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}
