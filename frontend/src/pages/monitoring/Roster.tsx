/**
 * Patient roster: search by synthetic ID, filter by the model's risk category, sort by
 * column. Selection is keyed by patient ID and lives in the URL, so sorting and filtering
 * never change which patient is selected; a selected patient hidden by the filters is
 * called out instead of being silently replaced.
 */
import { BellRing, ChevronRight, Search } from "lucide-react";

import { DataTable } from "../../components/ui/DataTable";
import { Field, Input, Select } from "../../components/ui/forms";
import { Badge, Button } from "../../components/ui/primitives";
import { RiskBadge } from "../../components/ui/RiskBadge";
import { EmptyState } from "../../components/ui/states";
import { humanize, int, pct } from "../../lib/format";
import { filterPatients, NOT_SCORED, type RiskFilter, type SimPatient } from "./shared";

const FILTERS: { value: RiskFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "high", label: "High" },
  { value: "moderate", label: "Moderate" },
  { value: "low", label: "Low" },
  { value: NOT_SCORED, label: "Not yet scored" },
];

export function Roster({
  patients,
  counts,
  selected,
  onSelect,
  query,
  onQuery,
  risk,
  onRisk,
}: {
  patients: SimPatient[];
  counts: Record<string, number>;
  selected: string | null;
  onSelect: (pid: string) => void;
  query: string;
  onQuery: (q: string) => void;
  risk: RiskFilter;
  onRisk: (r: RiskFilter) => void;
}) {
  const rows = filterPatients(patients, query, risk);
  const filtered = query.trim() !== "" || risk !== "all";
  const hiddenSelection = selected && !rows.some((p) => p.patient_id === selected);
  const clear = () => {
    onQuery("");
    onRisk("all");
  };
  const riskLabel = FILTERS.find((f) => f.value === risk)?.label ?? risk;

  return (
    <section aria-labelledby="roster-title" className="@container min-w-0 rounded-lg border border-line bg-surface shadow-xs" data-testid="roster">
      <header className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 px-3 pt-4 sm:px-5">
        <h2 id="roster-title" className="font-display text-[15px] font-bold tracking-[-0.01em] text-ink">
          Patients
        </h2>
        <p className="text-[12.5px] text-ink-3" aria-live="polite" data-testid="roster-count">
          {filtered ? `${rows.length} of ${patients.length} shown` : `${patients.length} in session`}
        </p>
      </header>
      <div className="grid grid-cols-1 gap-2 px-3 pt-3 sm:px-5 @xs:grid-cols-[minmax(0,1fr)_minmax(0,11rem)]">
        <Field label="Search patient ID">
          {({ id }) => (
            <div className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-ink-3" aria-hidden />
              <Input
                id={id}
                type="search"
                value={query}
                onChange={(e) => onQuery(e.target.value)}
                placeholder="e.g. 00004"
                autoComplete="off"
                spellCheck={false}
                className="pl-8"
                data-testid="roster-search"
              />
            </div>
          )}
        </Field>
        <Field label="Risk category">
          {({ id }) => (
            <Select id={id} value={risk} onChange={(e) => onRisk(e.target.value as RiskFilter)} data-testid="roster-filter">
              {FILTERS.map((f) => (
                <option key={f.value} value={f.value}>
                  {f.label} ({f.value === "all" ? patients.length : (counts[f.value] ?? 0)})
                </option>
              ))}
            </Select>
          )}
        </Field>
      </div>

      <div className="px-3 pt-3 pb-4 sm:px-5">
        {hiddenSelection && (
          <div
            className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-md bg-surface-2 px-3 py-2 text-[12.5px] text-ink-2"
            role="status"
            data-testid="selection-hidden"
          >
            <span>
              Selected <span className="font-mono font-semibold text-ink">{selected}</span> is hidden by the current filters.
            </span>
            <Button size="sm" variant="ghost" onClick={clear}>
              Clear filters
            </Button>
          </div>
        )}
        <DataTable
          caption="Patients in session"
          dense
          rows={rows}
          rowKey={(p) => p.patient_id}
          selectedKey={selected}
          onRowClick={(p) => onSelect(p.patient_id)}
          rowLabel={(p) =>
            `Show ${p.patient_id}, ${p.latest_prediction ? `${humanize(p.latest_prediction.risk_category)} model risk ${pct(p.latest_prediction.probability)}` : "not yet scored"}` +
            (p.n_unacknowledged_alerts ? `, ${p.n_unacknowledged_alerts} open alert${p.n_unacknowledged_alerts > 1 ? "s" : ""}` : "") +
            (p.patient_id === selected ? ", selected" : "")
          }
          initialSort={{ key: "p", dir: "desc" }}
          empty={
            <EmptyState
              title="No patients match"
              action={
                <Button size="sm" variant="secondary" onClick={clear}>
                  Clear filters
                </Button>
              }
            >
              {query.trim() ? `No patient ID contains “${query.trim()}”` : "No patient"}
              {risk !== "all" ? ` in the ${riskLabel.toLowerCase()} category` : ""} at the current simulated time.
            </EmptyState>
          }
          columns={[
            {
              key: "id",
              header: "Patient",
              sort: (p) => p.patient_id,
              cell: (p) => (
                <span className="flex min-w-0 items-center gap-1">
                  {/* Selection is marked by shape and weight as well as the row tint. */}
                  {p.patient_id === selected && <ChevronRight className="-ml-1 size-3.5 shrink-0 text-accent" aria-hidden />}
                  <span className="min-w-0">
                    <span className={p.patient_id === selected ? "block font-mono text-[12.5px] font-bold whitespace-nowrap" : "block font-mono text-[12.5px] whitespace-nowrap"}>{p.patient_id}</span>
                    {p.status !== "active" && <span className="block text-[11.5px] text-ink-3">{p.status === "record_ended" ? "record ended" : "not started"}</span>}
                  </span>
                </span>
              ),
            },
            {
              key: "p",
              header: "Risk",
              sort: (p) => p.latest_prediction?.probability,
              cell: (p) =>
                p.latest_prediction ? (
                  <RiskBadge category={p.latest_prediction.risk_category} suffix={pct(p.latest_prediction.probability)} />
                ) : (
                  <span className="text-[12px] text-ink-3">Not yet scored</span>
                ),
            },
            {
              key: "a",
              header: "Alerts",
              headerTitle: "Open alerts (acknowledged ones are counted in the patient view)",
              align: "right",
              sort: (p) => p.n_unacknowledged_alerts * 1000 + p.n_alerts,
              cell: (p) =>
                p.n_unacknowledged_alerts ? (
                  <Badge tone="danger" title={`${p.n_unacknowledged_alerts} open of ${p.n_alerts}`}>
                    <BellRing className="size-3" aria-hidden />
                    {p.n_unacknowledged_alerts}
                    <span className="sr-only"> open</span>
                  </Badge>
                ) : (
                  <span className="text-ink-3" title={p.n_alerts ? `${int(p.n_alerts)} acknowledged` : "No alerts"}>
                    0<span className="sr-only"> open{p.n_alerts ? `, ${int(p.n_alerts)} acknowledged` : ""}</span>
                  </span>
                ),
            },
          ]}
        />
      </div>
    </section>
  );
}
