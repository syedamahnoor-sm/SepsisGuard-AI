/** Sortable, horizontally scrollable data table with an accessible caption. */
import { ArrowDown, ArrowUp, ArrowUpDown, ChevronLeft, ChevronRight } from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";

import { Button, cx } from "./primitives";

export type Column<T> = {
  key: string;
  header: ReactNode;
  cell: (row: T) => ReactNode;
  /** Sort value; omit to make the column unsortable. null/undefined sort last. */
  sort?: (row: T) => number | string | null | undefined;
  align?: "left" | "right" | "center";
  className?: string;
  headerTitle?: string;
};

export function DataTable<T>({
  columns,
  rows,
  rowKey,
  caption,
  captionHidden = true,
  initialSort,
  onRowClick,
  rowLabel,
  empty,
  dense,
  selectedKey,
}: {
  columns: Column<T>[];
  rows: T[];
  rowKey: (row: T) => string;
  caption: string;
  captionHidden?: boolean;
  initialSort?: { key: string; dir: "asc" | "desc" };
  onRowClick?: (row: T) => void;
  rowLabel?: (row: T) => string;
  empty?: ReactNode;
  dense?: boolean;
  selectedKey?: string | null;
}) {
  const [sort, setSort] = useState(initialSort ?? null);
  const sorted = useMemo(() => {
    if (!sort) return rows;
    const col = columns.find((c) => c.key === sort.key);
    if (!col?.sort) return rows;
    const f = col.sort;
    const out = [...rows].sort((a, b) => {
      const va = f(a);
      const vb = f(b);
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      const c = typeof va === "number" && typeof vb === "number" ? va - vb : String(va).localeCompare(String(vb));
      return sort.dir === "asc" ? c : -c;
    });
    return out;
  }, [rows, sort, columns]);

  const toggle = (key: string) =>
    setSort((s) => (s?.key === key ? { key, dir: s.dir === "asc" ? "desc" : "asc" } : { key, dir: "desc" }));

  if (rows.length === 0 && empty) return <>{empty}</>;

  return (
    // `relative`: absolutely positioned descendants (sr-only sort labels) must be clipped by
    // this scroller; otherwise they escape it and widen the whole page on narrow screens.
    <div className="relative overflow-x-auto rounded-md border border-line" role="region" aria-label={caption} tabIndex={0}>
      <table className="w-full border-collapse text-left text-[13px]">
        <caption className={captionHidden ? "sr-only" : "px-3 py-2 text-left text-xs text-ink-3"}>{caption}</caption>
        <thead className="bg-surface-2 text-[11.5px] font-semibold tracking-wide text-ink-3 uppercase">
          <tr>
            {columns.map((c) => {
              const active = sort?.key === c.key;
              const ariaSort = active ? (sort!.dir === "asc" ? "ascending" : "descending") : c.sort ? "none" : undefined;
              return (
                <th
                  key={c.key}
                  scope="col"
                  aria-sort={ariaSort}
                  title={c.headerTitle}
                  className={cx(
                    "border-b border-line font-semibold whitespace-nowrap",
                    dense ? "px-2.5 py-1.5" : "px-3 py-2",
                    c.align === "right" && "text-right",
                    c.align === "center" && "text-center",
                  )}
                >
                  {c.sort ? (
                    <button
                      type="button"
                      onClick={() => toggle(c.key)}
                      className={cx("-my-1 inline-flex min-h-6 min-w-6 items-center gap-1 uppercase hover:text-ink", c.align === "right" && "flex-row-reverse")}
                    >
                      {c.header}
                      {active ? (
                        sort!.dir === "asc" ? (
                          <ArrowUp className="size-3" aria-hidden />
                        ) : (
                          <ArrowDown className="size-3" aria-hidden />
                        )
                      ) : (
                        <ArrowUpDown className="size-3 opacity-50" aria-hidden />
                      )}
                    </button>
                  ) : (
                    c.header
                  )}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {sorted.map((r) => {
            const k = rowKey(r);
            const selected = selectedKey === k;
            return (
              <tr
                key={k}
                className={cx(
                  "border-b border-line last:border-b-0",
                  onRowClick && "cursor-pointer hover:bg-surface-2",
                  selected && "bg-accent-soft hover:bg-accent-soft",
                )}
                onClick={onRowClick ? () => onRowClick(r) : undefined}
                onKeyDown={
                  onRowClick
                    ? (e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          onRowClick(r);
                        }
                      }
                    : undefined
                }
                tabIndex={onRowClick ? 0 : undefined}
                aria-label={onRowClick && rowLabel ? rowLabel(r) : undefined}
                aria-current={selected ? "true" : undefined}
              >
                {columns.map((c) => (
                  <td
                    key={c.key}
                    className={cx(
                      "align-middle text-ink",
                      dense ? "px-2.5 py-1.5" : "px-3 py-2",
                      c.align === "right" && "text-right tabular",
                      c.align === "center" && "text-center",
                      c.className,
                    )}
                  >
                    {c.cell(r)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function Pagination({
  total,
  limit,
  offset,
  onChange,
  label = "items",
}: {
  total: number;
  limit: number;
  offset: number;
  onChange: (offset: number) => void;
  label?: string;
}) {
  const from = total === 0 ? 0 : offset + 1;
  const to = Math.min(offset + limit, total);
  return (
    <nav className="mt-3 flex items-center justify-between gap-3 text-[12.5px] text-ink-3" aria-label={`${label} pagination`}>
      <span aria-live="polite">
        {from}–{to} of {total} {label}
      </span>
      <div className="flex gap-1.5">
        <Button
          size="sm"
          variant="secondary"
          disabled={offset === 0}
          onClick={() => onChange(Math.max(0, offset - limit))}
          icon={<ChevronLeft className="size-3.5" aria-hidden />}
        >
          Previous
        </Button>
        <Button size="sm" variant="secondary" disabled={offset + limit >= total} onClick={() => onChange(offset + limit)}>
          Next
          <ChevronRight className="size-3.5" aria-hidden />
        </Button>
      </div>
    </nav>
  );
}
