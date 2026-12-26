/** Tabs, modal dialog (native <dialog>: focus trap, Escape, focus return) and toasts. */
import { CheckCircle2, Info, X, XCircle } from "lucide-react";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
} from "react";

import { cx } from "./primitives";

/* ---------------- tabs (WAI-ARIA tabs pattern, roving focus) ---------------- */

export function Tabs<T extends string>({
  tabs,
  value,
  onChange,
  label,
  children,
}: {
  tabs: { value: T; label: ReactNode }[];
  value: T;
  onChange: (v: T) => void;
  label: string;
  children: ReactNode;
}) {
  const base = useId();
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});
  const onKey = (e: KeyboardEvent) => {
    const i = tabs.findIndex((t) => t.value === value);
    let n = -1;
    if (e.key === "ArrowRight") n = (i + 1) % tabs.length;
    else if (e.key === "ArrowLeft") n = (i - 1 + tabs.length) % tabs.length;
    else if (e.key === "Home") n = 0;
    else if (e.key === "End") n = tabs.length - 1;
    if (n >= 0) {
      e.preventDefault();
      const t = tabs[n]!;
      onChange(t.value);
      refs.current[t.value]?.focus();
    }
  };
  return (
    <div>
      <div role="tablist" aria-label={label} className="relative mb-4 flex gap-1 overflow-x-auto border-b border-line" onKeyDown={onKey}>
        {tabs.map((t) => {
          const sel = t.value === value;
          return (
            <button
              key={t.value}
              ref={(el) => {
                refs.current[t.value] = el;
              }}
              role="tab"
              type="button"
              id={`${base}-tab-${t.value}`}
              aria-selected={sel}
              aria-controls={`${base}-panel`}
              tabIndex={sel ? 0 : -1}
              onClick={() => onChange(t.value)}
              className={cx(
                "-mb-px border-b-2 px-3 py-2 text-[13px] font-medium whitespace-nowrap transition-colors",
                sel ? "border-accent text-ink" : "border-transparent text-ink-3 hover:text-ink",
              )}
            >
              {t.label}
            </button>
          );
        })}
      </div>
      <div role="tabpanel" id={`${base}-panel`} aria-labelledby={`${base}-tab-${value}`} tabIndex={0} className="rounded-sm focus-visible:outline-offset-4">
        {children}
      </div>
    </div>
  );
}

/* ---------------- dialog ---------------- */

export function Dialog({
  open,
  onClose,
  title,
  description,
  children,
  footer,
  side = false,
  wide = false,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  description?: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
  /** Slide-in drawer from the left (mobile navigation). */
  side?: boolean;
  /** Wider dialog for charts and explanations. */
  wide?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) {
      if (typeof d.showModal === "function") d.showModal();
      else d.setAttribute("open", "");
    } else if (!open && d.open) {
      if (typeof d.close === "function") d.close();
      else d.removeAttribute("open");
    }
  }, [open]);
  return (
    <dialog
      ref={ref}
      aria-labelledby={titleId}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === ref.current) onClose(); // backdrop click
      }}
      // Colour classes are chosen per mode, never combined: with both bg-surface and bg-nav
      // present, stylesheet order (not intent) decided the drawer colour.
      className={cx(
        "backdrop:bg-[#0b1626]/55",
        side
          ? "m-0 h-full max-h-none w-[min(19rem,86vw)] max-w-none bg-nav p-0 text-nav-ink"
          : cx("m-auto rounded-lg border border-line bg-surface p-0 text-ink shadow-xl", wide ? "w-[min(72rem,calc(100vw-2rem))]" : "w-[min(32rem,calc(100vw-2rem))]"),
      )}
    >
      {open && side && (
        // Drawer: the content supplies its own brand header; the title stays for screen readers.
        <div className="relative flex h-full flex-col">
          <h2 id={titleId} className="sr-only">
            {title}
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="absolute top-4 right-3 z-10 inline-flex size-9 items-center justify-center rounded-md text-nav-ink-2 hover:bg-white/10 hover:text-nav-ink focus-visible:outline-mint"
            aria-label="Close"
          >
            <X className="size-5" aria-hidden />
          </button>
          {children}
        </div>
      )}
      {open && !side && (
        <div className="flex max-h-[85vh] flex-col">
          <div className="flex items-start justify-between gap-3 border-b border-line px-4 py-3">
            <div>
              <h2 id={titleId} className="text-sm font-semibold">
                {title}
              </h2>
              {description && <p className="mt-0.5 text-xs text-ink-3">{description}</p>}
            </div>
            <button type="button" onClick={onClose} className="rounded p-1 text-ink-3 hover:bg-surface-2 hover:text-ink" aria-label="Close">
              <X className="size-4" aria-hidden />
            </button>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3">{children}</div>
          {footer && <div className="flex justify-end gap-2 border-t border-line px-4 py-3">{footer}</div>}
        </div>
      )}
    </dialog>
  );
}

/* ---------------- toasts (polite live region; errors are assertive) ---------------- */

type Toast = { id: number; tone: "ok" | "error" | "info"; title: string; body?: string };
type ToastCtx = { notify: (t: Omit<Toast, "id">) => void };
const Ctx = createContext<ToastCtx | null>(null);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const next = useRef(1);
  const dismiss = useCallback((id: number) => setToasts((ts) => ts.filter((t) => t.id !== id)), []);
  const notify = useCallback(
    (t: Omit<Toast, "id">) => {
      const id = next.current++;
      setToasts((ts) => [...ts.slice(-3), { ...t, id }]);
      window.setTimeout(() => dismiss(id), t.tone === "error" ? 8_000 : 4_500);
    },
    [dismiss],
  );
  const value = useMemo(() => ({ notify }), [notify]);
  const icons = { ok: CheckCircle2, error: XCircle, info: Info };
  const tones = { ok: "text-ok", error: "text-risk-high", info: "text-info" };
  return (
    <Ctx.Provider value={value}>
      {children}
      <div className="pointer-events-none fixed right-3 bottom-3 z-50 flex w-[min(22rem,calc(100vw-1.5rem))] flex-col gap-2">
        <div aria-live="polite" className="contents">
          {toasts
            .filter((t) => t.tone !== "error")
            .map((t) => {
              const I = icons[t.tone];
              return (
                <ToastCard key={t.id} toast={t} onClose={() => dismiss(t.id)} icon={<I className={cx("size-4", tones[t.tone])} aria-hidden />} />
              );
            })}
        </div>
        <div aria-live="assertive" className="contents">
          {toasts
            .filter((t) => t.tone === "error")
            .map((t) => (
              <ToastCard key={t.id} toast={t} onClose={() => dismiss(t.id)} icon={<XCircle className="size-4 text-risk-high" aria-hidden />} />
            ))}
        </div>
      </div>
    </Ctx.Provider>
  );
}

function ToastCard({ toast, onClose, icon }: { toast: Toast; onClose: () => void; icon: ReactNode }) {
  return (
    <div role="status" className="pointer-events-auto flex gap-2.5 rounded-lg border border-control bg-surface px-3 py-2.5 text-[13px] shadow-lg">
      <span className="mt-0.5">{icon}</span>
      <div className="min-w-0 flex-1">
        <p className="font-medium text-ink">{toast.title}</p>
        {toast.body && <p className="mt-0.5 text-ink-2">{toast.body}</p>}
      </div>
      <button type="button" onClick={onClose} className="-m-1 self-start rounded p-1.5 text-ink-3 hover:text-ink" aria-label="Dismiss notification">
        <X className="size-3.5" aria-hidden />
      </button>
    </div>
  );
}

export function useToast(): ToastCtx {
  const c = useContext(Ctx);
  if (!c) throw new Error("useToast must be used inside ToastProvider");
  return c;
}
