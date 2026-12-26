/** Background job status. Shows the server's real state only: no invented progress. */
import { CheckCircle2, Clock, Loader2, StopCircle, XCircle } from "lucide-react";
import { useEffect, type ReactNode } from "react";

import { isTerminal, useCancelJob, useJob } from "../../api/hooks";
import type { Job } from "../../api/types";
import { wallTime } from "../../lib/format";
import { ErrorState } from "../ui/states";
import { Button, Mono } from "../ui/primitives";

const LABEL: Record<string, { text: string; icon: ReactNode }> = {
  pending: { text: "Queued — waiting for a worker", icon: <Clock className="size-4 text-ink-3" aria-hidden /> },
  running: { text: "Running on the server", icon: <Loader2 className="size-4 animate-spin text-accent" aria-hidden /> },
  completed: { text: "Completed", icon: <CheckCircle2 className="size-4 text-ok" aria-hidden /> },
  failed: { text: "Failed", icon: <XCircle className="size-4 text-risk-high" aria-hidden /> },
  cancelled: { text: "Cancelled", icon: <StopCircle className="size-4 text-ink-3" aria-hidden /> },
};

export function JobPanel<T>({
  jobId,
  onResult,
  description,
  onRestart,
}: {
  jobId: string;
  /** Offered when the job failed, was cancelled or has expired: start a new one. */
  onRestart?: () => void;
  /** Called once with the result when the job completes. */
  onResult: (result: T) => void;
  description?: ReactNode;
}) {
  const job = useJob(jobId);
  const cancel = useCancelJob();
  const j: Job | undefined = job.data;

  useEffect(() => {
    if (j?.status === "completed" && j.result != null) onResult(j.result as T);
  }, [j?.status, j?.result, onResult]);

  if (job.error) return <ErrorState error={job.error} compact onRetry={onRestart} />;
  if (!j) return <div className="h-14 animate-pulse rounded-md bg-surface-2" role="status" aria-label="Loading job" />;
  const l = LABEL[j.status] ?? { text: j.status, icon: null };
  return (
    <div className="rounded-md border border-line bg-surface-2 px-3 py-3 text-[13px]" data-testid="job-panel" data-status={j.status}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="flex items-center gap-2 font-medium text-ink" role="status" aria-live="polite">
          {l.icon}
          {l.text}
        </p>
        {!isTerminal(j) && (
          <Button size="sm" variant="secondary" onClick={() => cancel.mutate(j.job_id)} loading={cancel.isPending}>
            Cancel job
          </Button>
        )}
      </div>
      {description && <p className="mt-1 text-ink-3">{description}</p>}
      <p className="mt-1.5 text-[11.5px] text-ink-3">
        Job <Mono className="text-[11px]">{j.job_id}</Mono> · created {wallTime(j.created_at)}
        {j.started_at && <> · started {wallTime(j.started_at)}</>}
        {j.finished_at && <> · finished {wallTime(j.finished_at)}</>}
      </p>
      {j.status === "failed" && j.error && <p className="mt-1.5 text-risk-high">{j.error}</p>}
      {j.still_executing && (
        <p className="mt-1.5 text-ink-3">
          The computation is still finishing on the server and keeps its job slot until it returns; its result will be
          discarded.
        </p>
      )}
      {onRestart && (j.status === "failed" || j.status === "cancelled") && (
        <Button size="sm" variant="secondary" className="mt-2" onClick={onRestart} disabled={j.still_executing}>
          Start again
        </Button>
      )}
      {cancel.error && <ErrorState error={cancel.error} compact className="mt-2" />}
    </div>
  );
}
