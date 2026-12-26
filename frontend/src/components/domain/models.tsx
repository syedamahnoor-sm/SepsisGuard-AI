import { ShieldCheck, ShieldOff, ShieldQuestion } from "lucide-react";

import { useModels } from "../../api/hooks";
import type { ModelSummary } from "../../api/types";
import { algorithmLabel } from "../../lib/format";
import { Field, Select } from "../ui/forms";
import { Badge } from "../ui/primitives";

const PROVENANCE = {
  verified: { tone: "ok", Icon: ShieldCheck, label: "Provenance verified", title: "Training split and explanation background verified from the stored provenance record" },
  failed: { tone: "danger", Icon: ShieldOff, label: "Provenance failed", title: "Provenance files failed verification" },
  unverifiable: { tone: "neutral", Icon: ShieldQuestion, label: "Provenance unverifiable", title: "Legacy artifact without a provenance record" },
} as const;

/** Provenance status; `compact` shows the icon and a short word (for dense tables). */
export function ProvenanceBadge({ status, compact = false }: { status: string | null | undefined; compact?: boolean }) {
  const p = status === "verified" ? PROVENANCE.verified : status === "failed" ? PROVENANCE.failed : PROVENANCE.unverifiable;
  return (
    <Badge tone={p.tone} title={p.title}>
      <p.Icon className="size-3.5" aria-hidden />
      {compact ? <>{p.label.replace("Provenance ", "")}<span className="sr-only"> provenance</span></> : p.label}
    </Badge>
  );
}

export function ModelStatusBadge({ m }: { m: Pick<ModelSummary, "status" | "status_reason"> }) {
  if (m.status === "available") return <Badge tone="ok">Available</Badge>;
  return (
    <Badge tone="danger" title={m.status_reason ?? undefined}>
      {m.status === "integrity_failed" ? "Integrity failed" : "Unavailable"}
    </Badge>
  );
}

/** Model picker listing every registry model; unavailable models are disabled with reason. */
export function ModelSelect({
  value,
  onChange,
  label = "Model",
  hint,
  className,
}: {
  value: string | null;
  onChange: (id: string) => void;
  label?: string;
  hint?: string;
  className?: string;
}) {
  const models = useModels();
  const items = models.data?.items ?? [];
  return (
    <Field label={label} hint={hint} className={className} error={models.error ? "Could not load models" : null}>
      {({ id, describedBy, invalid }) => (
        <Select
          id={id}
          aria-describedby={describedBy}
          aria-invalid={invalid}
          value={value ?? ""}
          onChange={(e) => onChange(e.target.value)}
          disabled={models.isPending || items.length === 0}
          data-testid="model-select"
        >
          {models.isPending && <option value="">Loading models…</option>}
          {!models.isPending && items.length === 0 && <option value="">No trained models — run the bootstrap</option>}
          {items.map((m) => (
            <option key={m.model_id} value={m.model_id} disabled={m.status !== "available"}>
              {m.model_id} · {algorithmLabel(m.algorithm)}
              {m.status !== "available" ? ` (${m.status})` : ""}
              {m.model_id === models.data?.selected_model_id ? " · selected" : ""}
            </option>
          ))}
        </Select>
      )}
    </Field>
  );
}
