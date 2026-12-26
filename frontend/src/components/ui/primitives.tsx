/** Small, reusable building blocks. Styling uses the semantic tokens from index.css. */
import { Loader2 } from "lucide-react";
import { forwardRef, type ButtonHTMLAttributes, type HTMLAttributes, type ReactNode } from "react";

/** Joins class names. It does not resolve conflicts: when two utilities set the same
 *  property, stylesheet order wins, so choose classes per state instead of overriding. */
export const cx = (...c: unknown[]) => c.filter((v): v is string => typeof v === "string" && v.length > 0).join(" ");

type Variant = "primary" | "secondary" | "ghost" | "danger";
type Size = "sm" | "md";

const VARIANTS: Record<Variant, string> = {
  primary: "bg-brand text-on-brand shadow-xs hover:bg-brand-hover active:brightness-95",
  secondary: "bg-surface text-ink ring-1 ring-inset ring-line-strong hover:bg-hover active:bg-pressed",
  ghost: "text-ink-2 hover:bg-hover hover:text-ink active:bg-pressed",
  danger: "bg-surface text-risk-high ring-1 ring-inset ring-risk-high/40 hover:bg-risk-high-soft",
};

/** The same visual language for links that look like buttons (router <Link> or <a>). */
export function buttonClass(variant: Variant = "secondary", size: Size = "md", className?: string) {
  return cx(
    "inline-flex items-center justify-center gap-1.5 rounded-md font-semibold whitespace-nowrap transition-colors",
    size === "sm" ? "h-8 px-2.5 text-[13px]" : "h-9 px-3.5 text-sm",
    VARIANTS[variant],
    className,
  );
}

export type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: Variant;
  size?: Size;
  loading?: boolean;
  icon?: ReactNode;
};

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = "secondary", size = "md", loading, icon, className, children, disabled, type = "button", ...rest },
  ref,
) {
  return (
    <button
      ref={ref}
      type={type}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      className={cx(buttonClass(variant, size), "disabled:cursor-not-allowed disabled:opacity-55", className)}
      {...rest}
    >
      {loading ? <Loader2 className="size-4 animate-spin" aria-hidden /> : icon}
      {children}
    </button>
  );
});

export function Card({
  title,
  description,
  actions,
  children,
  className,
  bodyClassName,
  id,
}: {
  title?: ReactNode;
  description?: ReactNode;
  actions?: ReactNode;
  children?: ReactNode;
  className?: string;
  bodyClassName?: string;
  id?: string;
}) {
  const headingId = id ? `${id}-title` : undefined;
  return (
    <section
      id={id}
      aria-labelledby={title ? headingId : undefined}
      className={cx("rounded-lg border border-line bg-surface shadow-xs", className)}
    >
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-2 px-4 pt-4 sm:px-5">
          <div className="min-w-0">
            {title && (
              <h2 id={headingId} className="font-display text-[15px] font-bold tracking-[-0.01em] text-ink">
                {title}
              </h2>
            )}
            {description && <p className="mt-0.5 text-[12.5px] text-ink-3">{description}</p>}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={cx("p-4 sm:px-5", (title || actions) && "pt-3", bodyClassName)}>{children}</div>
    </section>
  );
}

export function Badge({
  children,
  tone = "neutral",
  className,
  title,
}: {
  children: ReactNode;
  tone?: "neutral" | "accent" | "ok" | "warn" | "danger" | "info";
  className?: string;
  title?: string;
}) {
  const tones = {
    neutral: "bg-surface-2 text-ink-2 ring-line-strong",
    accent: "bg-accent-soft text-accent-strong ring-accent/30",
    ok: "bg-ok-soft text-ok ring-ok/30",
    warn: "bg-risk-moderate-soft text-risk-moderate ring-risk-moderate/30",
    danger: "bg-risk-high-soft text-risk-high ring-risk-high/30",
    info: "bg-info-soft text-info ring-info/30",
  } as const;
  return (
    <span
      title={title}
      className={cx(
        "inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11.5px] font-medium ring-1 ring-inset whitespace-nowrap",
        tones[tone],
        className,
      )}
    >
      {children}
    </span>
  );
}

export function Skeleton({ className, label = "Loading" }: { className?: string; label?: string }) {
  return <div role="status" aria-label={label} className={cx("animate-pulse rounded-md bg-surface-2", className)} />;
}

export function SkeletonRows({ rows = 4 }: { rows?: number }) {
  return (
    <div role="status" aria-label="Loading" className="space-y-2">
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="h-8 animate-pulse rounded bg-surface-2" />
      ))}
    </div>
  );
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return (
    <span role="status" className="inline-flex items-center gap-2 text-sm text-ink-3">
      <Loader2 className="size-4 animate-spin" aria-hidden />
      {label}
    </span>
  );
}

export function Stat({
  label,
  value,
  hint,
  icon,
  className,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  icon?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cx("rounded-lg border border-line bg-surface px-4 py-3", className)}>
      <div className="flex items-center justify-between gap-2 text-xs font-medium text-ink-3">
        <span>{label}</span>
        {icon && <span aria-hidden className="text-ink-3">{icon}</span>}
      </div>
      <div className="mt-1 text-2xl font-semibold tracking-tight text-ink">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-ink-3">{hint}</div>}
    </div>
  );
}

export function KeyValues({ items, className }: { items: [ReactNode, ReactNode][]; className?: string }) {
  return (
    <dl className={cx("grid grid-cols-[fit-content(45%)_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-[13px]", className)}>
      {items.map(([k, v], i) => (
        <div key={i} className="contents">
          <dt className="min-w-0 break-words text-ink-3">{k}</dt>
          <dd className="min-w-0 break-words text-ink">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Notice({
  tone = "info",
  title,
  children,
  icon,
  className,
}: {
  tone?: "info" | "warn" | "danger" | "neutral" | "ok";
  title?: ReactNode;
  children?: ReactNode;
  icon?: ReactNode;
  className?: string;
}) {
  const tones = {
    info: "border-info/25 bg-info-soft text-ink",
    warn: "border-risk-moderate/30 bg-risk-moderate-soft text-ink",
    danger: "border-risk-high/30 bg-risk-high-soft text-ink",
    neutral: "border-line bg-surface-2 text-ink",
    ok: "border-ok/25 bg-ok-soft text-ink",
  } as const;
  return (
    <div className={cx("flex gap-2.5 rounded-md border px-3 py-2.5 text-[13px]", tones[tone], className)}>
      {icon && <span className="mt-0.5 shrink-0" aria-hidden>{icon}</span>}
      <div className="min-w-0">
        {title && <p className="font-semibold">{title}</p>}
        {children && <div className={cx(title && "mt-0.5", "text-ink-2")}>{children}</div>}
      </div>
    </div>
  );
}

export function PageHeader({
  title,
  description,
  actions,
  eyebrow,
  className,
}: {
  title: string;
  description?: ReactNode;
  actions?: ReactNode;
  eyebrow?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cx("mb-6 flex flex-wrap items-end justify-between gap-x-6 gap-y-4", className)}>
      <div className="min-w-0 max-w-3xl">
        {eyebrow && <div className="mb-2 text-[12px] font-semibold tracking-[0.08em] text-accent uppercase">{eyebrow}</div>}
        <h1 className="font-display text-[26px] leading-tight font-extrabold tracking-[-0.025em] text-ink sm:text-[30px]">{title}</h1>
        {description && <p className="mt-2 text-[14.5px] leading-relaxed text-ink-2">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Mono({ children, className }: { children: ReactNode; className?: string }) {
  return <code className={cx("font-mono text-[12px] text-ink-2", className)}>{children}</code>;
}

export const VisuallyHidden = ({ children, ...rest }: HTMLAttributes<HTMLSpanElement>) => (
  <span className="sr-only" {...rest}>
    {children}
  </span>
);

/** Section title used inside pages: Manrope, optional supporting line and trailing actions. */
export function SectionHeading({
  id,
  title,
  description,
  actions,
  as: H = "h2",
  className,
}: {
  id?: string;
  title: ReactNode;
  description?: ReactNode;
  actions?: ReactNode;
  as?: "h2" | "h3";
  className?: string;
}) {
  return (
    <div className={cx("mb-3 flex flex-wrap items-end justify-between gap-x-4 gap-y-1", className)}>
      <div className="min-w-0">
        <H id={id} className="font-display text-[16px] font-bold tracking-[-0.01em] text-ink">
          {title}
        </H>
        {description && <p className="mt-0.5 text-[13px] text-ink-3">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-3">{actions}</div>}
    </div>
  );
}

export type Metric = { label: string; value: ReactNode; hint?: ReactNode; testId?: string };

/** A compact row of key figures separated by hairlines (not a grid of cards). */
export function MetricStrip({ label, items, className }: { label: string; items: Metric[]; className?: string }) {
  return (
    <section aria-label={label} className={cx("rounded-lg border border-line bg-surface shadow-xs", className)}>
      <dl className="grid grid-cols-2 lg:grid-cols-4">
        {items.map((m, i) => (
          <div
            key={m.label}
            data-testid={m.testId}
            className={cx(
              "flex min-w-0 flex-col px-4 py-4 sm:px-5",
              i % 2 === 1 && "border-l border-line",
              i >= 2 && "border-t border-line lg:border-t-0",
              i === 2 && "lg:border-l",
            )}
          >
            <dt className="order-2 mt-1 text-[13px] font-medium text-ink-2">{m.label}</dt>
            <dd className="order-1 font-display text-[28px] leading-none font-extrabold tracking-[-0.02em] text-ink tabular">{m.value}</dd>
            {m.hint && <dd className="order-3 mt-0.5 text-[12.5px] text-ink-3">{m.hint}</dd>}
          </div>
        ))}
      </dl>
    </section>
  );
}

/** Coloured dot + text. Tone is never the only signal: the text always states the status. */
export function StatusDot({
  tone,
  children,
  pulse,
  className,
}: {
  tone: "ok" | "warn" | "danger" | "neutral" | "accent";
  children: ReactNode;
  pulse?: boolean;
  className?: string;
}) {
  const colour = { ok: "bg-ok", warn: "bg-risk-moderate", danger: "bg-risk-high", neutral: "bg-ink-3", accent: "bg-accent" }[tone];
  return (
    <span className={cx("inline-flex items-center gap-1.5", className)}>
      <span className="relative inline-flex size-2 shrink-0" aria-hidden>
        {pulse && <span className={cx("absolute inset-0 rounded-full opacity-60 motion-safe:animate-ping", colour)} />}
        <span className={cx("relative inline-flex size-2 rounded-full", colour)} />
      </span>
      {children}
    </span>
  );
}
