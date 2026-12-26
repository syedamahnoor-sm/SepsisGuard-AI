/**
 * Model choice. Each card is one served artifact, named by its algorithm; the artifact ID
 * is secondary. Metrics are the artifact's own validation metrics recorded at training
 * (GET /models/{id}); the research comparison report is listed separately and its numbers
 * are not mixed in, because those come from a different experiment.
 */
import { CheckCircle2 } from "lucide-react";
import { Link } from "react-router";

import { useModel, useModels, useReportSection, useReports } from "../../api/hooks";
import type { ModelSummary } from "../../api/types";
import { ProvenanceBadge } from "../../components/domain/models";
import { Badge, cx, Skeleton } from "../../components/ui/primitives";
import { ErrorState } from "../../components/ui/states";
import { algorithmLabel, num, pct } from "../../lib/format";
import { modelName } from "./shared";

function ModelOption({ m, checked, isDefault, onSelect, name }: { m: ModelSummary; checked: boolean; isDefault: boolean; onSelect: () => void; name: string }) {
  const detail = useModel(m.model_id);
  const vm = detail.data?.evaluation_summary?.validation_metrics;
  const available = m.status === "available";
  const cal = (m.calibration as { method?: string } | null)?.method;
  return (
    <label
      className={cx(
        "relative flex min-w-0 cursor-pointer flex-col gap-1 rounded-md border p-3 transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-focus",
        checked ? "border-accent bg-accent-soft/50 ring-1 ring-accent" : "border-line hover:border-line-strong hover:bg-hover",
        !available && "cursor-not-allowed opacity-70",
      )}
      data-testid={`model-option-${m.model_id}`}
    >
      <input type="radio" name={name} value={m.model_id} checked={checked} disabled={!available} onChange={onSelect} className="sr-only" />
      <span className="flex items-start justify-between gap-2">
        <span className="min-w-0">
          <span className="block text-[13.5px] font-semibold text-ink">{modelName(m)}</span>
          <span className="block truncate font-mono text-[11px] text-ink-3" title={`${m.model_id} · version ${m.version}`}>
            {m.model_id}
          </span>
        </span>
        {checked ? <CheckCircle2 className="size-4.5 shrink-0 text-accent-strong" aria-hidden /> : <span className="size-4 shrink-0 rounded-full border border-control" aria-hidden />}
      </span>
      <span className="text-[12px] text-ink-2">
        Threshold <span className="font-medium text-ink tabular">{pct(m.threshold)}</span>
        {cal ? ` · ${cal === "sigmoid" ? "Platt" : cal}-calibrated` : " · uncalibrated"}
      </span>
      <span className="text-[12px] text-ink-2 tabular" data-testid="model-metrics">
        {vm ? (
          <>
            Validation AUROC <span className="font-medium text-ink">{num(vm.auroc, 3)}</span> · AUPRC <span className="font-medium text-ink">{num(vm.auprc, 3)}</span>
          </>
        ) : detail.isPending ? (
          <Skeleton className="h-3.5 w-40" />
        ) : (
          "Validation metrics not recorded"
        )}
      </span>
      <span className="mt-0.5 flex flex-wrap gap-1">
        {!available && <Badge tone="danger">{m.status === "integrity_failed" ? "Integrity failed" : "Unavailable"}</Badge>}
        {isDefault && (
          <Badge tone="neutral" title="Used when no model is chosen; change it in Settings">
            Default
          </Badge>
        )}
        {available && <ProvenanceBadge status={m.provenance_status} compact />}
      </span>
      {!available && m.status_reason && <span className="text-[11.5px] text-ink-3">{m.status_reason}</span>}
    </label>
  );
}

function ResearchNote({ served }: { served: ModelSummary[] }) {
  const reports = useReports();
  const rid = reports.data?.items.find((r) => r.kind === "supervised")?.report_id;
  const cmp = useReportSection<{ table: { rows: { algorithm: string; display_name?: string }[] } }>(rid, "comparison");
  const rows = cmp.data?.available ? (cmp.data.data?.table.rows ?? []) : [];
  if (!rows.length) return null;
  const servedAlgos = new Set(served.map((m) => m.algorithm));
  return (
    <p className="text-[12px] text-ink-3" data-testid="research-algorithms">
      <span className="font-medium text-ink-2">Evaluated during research:</span> {rows.length} algorithms (
      {rows.map((r, i) => (
        <span key={r.algorithm}>
          {i > 0 && ", "}
          <span className={servedAlgos.has(r.algorithm) ? "text-ink-2" : undefined}>{r.display_name ?? algorithmLabel(r.algorithm)}</span>
        </span>
      ))}
      ). {served.length} are served as trained artifacts for interactive prediction.{" "}
      <Link to="/app/models" className="font-medium text-accent-strong underline-offset-2 hover:underline">
        Compare them in Model evaluation
      </Link>
    </p>
  );
}

export function ModelPicker({ value, onChange }: { value: string | null; onChange: (id: string) => void }) {
  const models = useModels();
  if (models.error) return <ErrorState error={models.error} compact onRetry={() => void models.refetch()} />;
  if (models.isPending) return <Skeleton className="h-28" />;
  const items = models.data.items;
  // The same rule as useActiveModelId: the Settings choice if it is available, else the server default.
  const availableIds = new Set(items.filter((m) => m.status === "available").map((m) => m.model_id));
  const sel = models.data.selected_model_id;
  const defaultId = sel && availableIds.has(sel) ? sel : models.data.default_model_id;
  if (!items.length) return <p className="text-[13px] text-ink-2">No trained models are available. Run the bootstrap to train the demonstration models.</p>;
  return (
    <div className="space-y-2.5">
      <fieldset className="min-w-0">
        <legend className="sr-only">Model for interactive prediction</legend>
        <div className="grid grid-cols-1 gap-2 @md:grid-cols-2" data-testid="model-picker">
          {items.map((m) => (
            <ModelOption key={m.model_id} m={m} name="predict-model" checked={m.model_id === value} isDefault={m.model_id === defaultId} onSelect={() => onChange(m.model_id)} />
          ))}
        </div>
      </fieldset>
      <ResearchNote served={items} />
    </div>
  );
}
