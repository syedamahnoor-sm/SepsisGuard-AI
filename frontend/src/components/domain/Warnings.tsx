import { AlertTriangle, Info } from "lucide-react";

import type { ValidationIssue } from "../../api/types";
import { signalLabel } from "../../lib/signals";
import { Notice } from "../ui/primitives";

/** Validator warnings and prediction caveats returned with a prediction. */
export function PredictionWarnings({ issues = [], warnings = [] }: { issues?: ValidationIssue[]; warnings?: string[] }) {
  if (!issues.length && !warnings.length) return null;
  return (
    <div className="space-y-2" data-testid="prediction-warnings">
      {warnings.map((w) => (
        <Notice key={w} tone="warn" icon={<AlertTriangle className="size-4 text-risk-moderate" />}>
          {w}
        </Notice>
      ))}
      {issues.length > 0 && (
        <Notice tone="neutral" icon={<Info className="size-4 text-ink-3" />} title="Input validation notes">
          <ul className="list-disc space-y-0.5 pl-4">
            {issues.map((i, k) => (
              <li key={k}>
                {i.column ? <strong className="font-medium text-ink">{signalLabel(i.column)}: </strong> : null}
                {i.message}
              </li>
            ))}
          </ul>
        </Notice>
      )}
    </div>
  );
}
