import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";

import { api } from "../../api/client";

import type { components } from "../../api/schema";

type Summary = components["schemas"]["PhysioNetSummary"];

const format = (value: number | null | undefined) => value?.toFixed(3) ?? "—";

export function PhysioNetLink() {
  return (
    <Link className="text-sm font-semibold text-accent underline" to="/app/models#physionet">
      PhysioNet research results
    </Link>
  );
}

export function PhysioNetResearch({ section }: { section: "validation" | "clusters" | "anomalies" | "importance" }) {
  const [open, setOpen] = useState(() => window.location.hash === "#physionet");
  const query = useQuery({
    queryKey: ["physionet-research"],
    queryFn: ({ signal }) => api.get<Summary>("/research/physionet", { signal }),
    enabled: open,
  });
  const report = query.data;
  let headings: string[] = [];
  let rows: string[][] = [];
  let context = "";
  if (report) {
    switch (section) {
      case "validation":
        headings = ["Model", "Status", "Average precision", "AUROC", "F1"];
        rows = report.validation.map((row) => [
          row.model, row.status === "blocked" ? "Dependency unavailable" : "Evaluated",
          format(row.auprc), format(row.auroc), format(row.f1),
        ]);
        context = "Validation on sampled patient-hours. Interactive predictions still use synthetic models.";
        break;
      case "clusters":
        headings = ["Method", "Clusters", "Silhouette", "Davies–Bouldin"];
        rows = report.clusters.map((row) => [
          row.method, String(row.n_clusters), format(row.silhouette), format(row.davies_bouldin),
        ]);
        context = `First two PCA components explain ${report.pca_explained_variance_ratio.map(
          (value) => `${(value * 100).toFixed(1)}%`,
        ).join(" and ")} of variance. Clusters are exploratory.`;
        break;
      case "anomalies":
        headings = ["Method", "Validation hours flagged"];
        rows = report.anomalies.map((row) => [
          row.method, `${(row.validation_flag_fraction * 100).toFixed(1)}%`,
        ]);
        context = "The real observations have no verified anomaly labels.";
        break;
      case "importance":
        headings = ["Feature", "Mean decrease in average precision"];
        rows = report.importance.map((row) => [row.feature, format(row.mean_ap_decrease)]);
        context = `Validation permutation importance for ${report.explanation_model ?? "the validation leader"}.`;
        break;
    }
  }
  return (
    <details id="physionet" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}
      className="rounded-lg border border-line bg-surface p-4 text-sm text-ink">
      <summary className="cursor-pointer font-semibold">PhysioNet research · aggregate results</summary>
      {open && (
        <div className="mt-3 space-y-3">
          {query.isPending && <p>Loading research results…</p>}
          {query.isError && <p>Research results are unavailable. <button type="button" className="underline" onClick={() => void query.refetch()}>Retry</button></p>}
          {section === "validation" && report?.test && (
            <div className="space-y-2 border-b border-line pb-3">
              <p className="font-semibold">Held-out test · {report.selected_model}</p>
              <p>
                {report.test.n.toLocaleString()} hours · Average precision {format(report.test.average_precision)} ·
                AUROC {format(report.test.auroc)} · Recall {format(report.test.recall)} ·
                Specificity {format(report.test.specificity)} · Brier {format(report.test.brier)}
              </p>
              {report.early_warning && (
                <p>
                  First alarm 6–12 hours before the challenge onset proxy for
                  {" "}{report.early_warning.first_alarm_in_6_to_12_hour_window_before_onset_proxy} of
                  {" "}{report.early_warning.observed_label_transitions} patients with an observed label transition.
                  Any alarm in {report.early_warning.negative_patients_with_any_alarm} of
                  {" "}{report.early_warning.negative_patients} label-negative patients.
                </p>
             )}
            </div>
         )}
          {section === "importance" && !!report?.shap?.length && (
            <p>Leading mean absolute SHAP contributions on the probability scale:
              {" "}{report.shap.slice(0, 3).map((row) =>
                `${row.feature} (${format(row.mean_absolute_contribution)})`,
              ).join(", ")}.
            </p>
         )}
          {report && (rows.length ? (
            <>
              <p className="text-ink-2">{context}</p>
              <div className="overflow-x-auto">
                <table className="w-full text-left">
                  <thead><tr>{headings.map((heading) => <th scope="col" key={heading} className="p-2">{heading}</th>)}</tr></thead>
                  <tbody>{rows.map(([label, ...values]) => (
                    <tr key={label} className="border-t border-line">
                      <th scope="row" className="p-2 font-medium">{label}</th>
                      {values.map((value, index) => <td key={headings[index + 1]} className="p-2">{value}</td>)}
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            </>
          ) : <p>This research report is unavailable.</p>)}
        </div>
     )}
    </details>
  );
}
