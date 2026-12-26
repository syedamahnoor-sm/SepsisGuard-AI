import { useState } from "react";

import { useAcknowledge } from "../../api/hooks";
import type { Alert } from "../../api/types";
import { pct, simTimeLong } from "../../lib/format";
import { Field, Textarea } from "../ui/forms";
import { Dialog, useToast } from "../ui/overlay";
import { Button, KeyValues } from "../ui/primitives";
import { RiskBadge } from "../ui/RiskBadge";
import { ErrorState } from "../ui/states";

const MAX_NOTE = 500;

/** Acknowledge a model risk alert with an optional note. Not retried automatically. */
export function AckDialog({ alert, onClose }: { alert: Alert | null; onClose: () => void }) {
  const [note, setNote] = useState("");
  const ack = useAcknowledge();
  const { notify } = useToast();
  const close = () => {
    setNote("");
    ack.reset();
    onClose();
  };
  const submit = () => {
    if (!alert) return;
    ack.mutate(
      { id: alert.alert_id, note: note.trim() || undefined },
      {
        onSuccess: () => {
          notify({ tone: "ok", title: `Alert #${alert.alert_id} acknowledged` });
          close();
        },
      },
    );
  };
  return (
    <Dialog
      open={!!alert}
      onClose={close}
      title="Acknowledge alert"
      description="Records that the alert was reviewed. This is a simulation: no notification is sent and no action is taken."
      footer={
        <>
          <Button variant="ghost" onClick={close}>
            Cancel
          </Button>
          <Button onClick={submit} loading={ack.isPending} data-testid="ack-confirm">
            Acknowledge
          </Button>
        </>
      }
    >
      {alert && (
        <div className="space-y-3">
          <KeyValues
            items={[
              ["Alert", `#${alert.alert_id}`],
              ["Patient", alert.patient_id],
              ["Observation time", simTimeLong(alert.observation_time)],
              ["Probability / threshold", `${pct(alert.probability)} / ${pct(alert.threshold)}`],
              ["Category", <RiskBadge key="r" category={alert.risk_category} />],
              ["Model", `${alert.model_id} · ${alert.model_version}`],
            ]}
          />
          <Field label="Note" optional hint={`${note.length}/${MAX_NOTE} characters. Do not enter real patient information.`}>
            {({ id, describedBy }) => (
              <Textarea
                id={id}
                aria-describedby={describedBy}
                rows={3}
                maxLength={MAX_NOTE}
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="e.g. reviewed during class demo"
              />
            )}
          </Field>
          {ack.error && <ErrorState error={ack.error} compact />}
        </div>
      )}
    </Dialog>
  );
}
