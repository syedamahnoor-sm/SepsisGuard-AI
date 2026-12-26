/** Application frame: collapsible navy sidebar (desktop), drawer (mobile), a quiet top bar
 *  with breadcrumbs and status, an always-visible educational-use note, routed content. */
import { ChevronRight, FlaskConical, House, Menu, PanelLeftClose, PanelLeftOpen } from "lucide-react";
import { useEffect, useRef, useState, type FocusEvent, type MouseEvent, type ReactNode } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router";

import { usePrefs, useResolvedTheme } from "../../lib/prefs";
import { Dialog } from "../ui/overlay";
import { cx } from "../ui/primitives";
import { Wordmark } from "./Logo";
import { crumbsFor, NAV } from "./nav";
import { ConnectionIndicator, ModelIndicator } from "./StatusIndicators";
import { ThemeToggle } from "./ThemeToggle";

export const DISCLAIMER =
  "Educational prototype using synthetic data only. Not a medical device and not clinically validated — do not use for diagnosis, treatment or triage.";

type Tip = { label: string; top: number } | null;

const itemClass = (active: boolean, collapsed: boolean) =>
  cx(
    "group relative flex h-9 items-center gap-3 rounded-md text-[13.5px] font-medium transition-colors duration-150",
    "focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-mint",
    collapsed ? "w-10 justify-center self-center" : "px-3",
    active ? "bg-white/[0.09] text-nav-ink" : "text-nav-ink-2 hover:bg-white/[0.05] hover:text-nav-ink",
  );

function NavList({ collapsed, onNavigate, footer }: { collapsed: boolean; onNavigate?: () => void; footer?: ReactNode }) {
  // Collapsed rail: a visual tooltip on hover and keyboard focus. The link's accessible
  // name already carries the label, so the tooltip itself is hidden from assistive tech.
  const [tip, setTip] = useState<Tip>(null);
  const show = (label: string) => (e: MouseEvent<HTMLElement> | FocusEvent<HTMLElement>) => {
    if (!collapsed) return;
    const r = e.currentTarget.getBoundingClientRect();
    setTip({ label, top: r.top + r.height / 2 });
  };
  const hide = () => setTip(null);
  return (
    <nav aria-label="Main" className="flex-1 overflow-x-hidden overflow-y-auto px-3 py-4" onScroll={hide}>
      {NAV.map((g, gi) => (
        <div key={g.label} className={cx(gi > 0 && "mt-4")}>
          {collapsed ? (
            gi > 0 && <div className="mx-auto mb-3 h-px w-6 bg-white/10" aria-hidden />
          ) : (
            <p className="mb-1.5 px-3 text-[11px] font-semibold tracking-[0.12em] text-nav-ink-2/75 uppercase">{g.label}</p>
          )}
          <ul className="flex flex-col gap-0.5">
            {g.items.map((it) => (
              <li key={it.to} className="flex flex-col">
                <NavLink
                  to={it.to}
                  end={it.end}
                  onClick={() => {
                    hide();
                    onNavigate?.();
                  }}
                  onMouseEnter={show(it.label)}
                  onMouseLeave={hide}
                  onFocus={show(it.label)}
                  onBlur={hide}
                  onKeyDown={(e) => e.key === "Escape" && hide()}
                  className={({ isActive }) => itemClass(isActive, collapsed)}
                >
                  {({ isActive }) => (
                    <>
                      {isActive && <span className="absolute top-2 bottom-2 left-0 w-[3px] rounded-r-full bg-mint" aria-hidden />}
                      <it.icon className={cx("size-[18px] shrink-0", isActive ? "text-mint" : "text-nav-ink-2 group-hover:text-nav-ink")} aria-hidden />
                      {collapsed ? <span className="sr-only">{it.label}</span> : <span className="truncate">{it.label}</span>}
                    </>
                  )}
                </NavLink>
              </li>
            ))}
          </ul>
        </div>
      ))}
      {footer}
      {collapsed && tip && (
        <span
          aria-hidden
          data-testid="nav-tooltip"
          className="pointer-events-none fixed z-50 -translate-y-1/2 rounded-md bg-ink px-2.5 py-1.5 text-[12.5px] font-medium whitespace-nowrap text-canvas shadow-md"
          style={{ top: tip.top, left: 80 }}
        >
          {tip.label}
        </span>
      )}
    </nav>
  );
}

/** Compact educational-use note for the sidebar foot. */
function SidebarNote() {
  return (
    <div className="mt-6 rounded-md bg-white/[0.05] px-3 py-2.5 text-[12px] leading-snug text-nav-ink-2" role="note">
      <p className="font-semibold text-nav-ink">Educational use only</p>
      <p className="mt-0.5">Synthetic data · not for clinical use</p>
    </div>
  );
}

function HomeLink({ collapsed, onNavigate }: { collapsed: boolean; onNavigate?: () => void }) {
  return (
    <Link to="/" onClick={onNavigate} className={itemClass(false, collapsed)} aria-label={collapsed ? "Project home page" : undefined}>
      <House className="size-[18px] shrink-0" aria-hidden />
      {!collapsed && "Project home"}
    </Link>
  );
}

export function Breadcrumbs({ extra }: { extra?: string | null }) {
  const { pathname } = useLocation();
  const crumbs = crumbsFor(pathname);
  if (extra) crumbs.push({ to: pathname, label: extra });
  return (
    <nav aria-label="Breadcrumb" className="min-w-0">
      <ol className="flex min-w-0 items-center gap-1.5 text-[13px] text-ink-3">
        {crumbs.map((c, i) => {
          const last = i === crumbs.length - 1;
          return (
            <li key={`${c.to}-${i}`} className={cx("flex min-w-0 items-center gap-1.5", i === 0 && "hidden xl:flex")}>
              {i > 0 && <ChevronRight className={cx("size-3.5 shrink-0 text-ink-3/70", i === 1 && "hidden xl:block")} aria-hidden />}
              {last ? (
                <span aria-current="page" className="truncate font-semibold text-ink">
                  {c.label}
                </span>
              ) : (
                <Link to={c.to} className="truncate rounded-sm underline-offset-4 hover:text-ink hover:underline">
                  {c.label}
                </Link>
              )}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

/** Always-visible educational-use note in the top bar (full text for screen readers). */
function EducationalNote() {
  return (
    <span
      role="note"
      data-testid="disclaimer"
      className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-full bg-accent-soft px-2.5 text-[12px] font-semibold whitespace-nowrap text-accent sm:px-3"
    >
      <FlaskConical className="size-3.5 shrink-0" aria-hidden />
      <span aria-hidden className="hidden xl:inline">Educational prototype · synthetic data only</span>
      <span aria-hidden className="max-[379px]:sr-only sm:hidden">Synthetic</span>
      <span aria-hidden className="hidden sm:inline xl:hidden">Synthetic data only</span>
      <span className="sr-only">{DISCLAIMER}</span>
    </span>
  );
}

export function AppShell() {
  const { prefs, setPrefs } = usePrefs();
  useResolvedTheme();
  const collapsed = prefs.sidebarCollapsed;
  const [drawer, setDrawer] = useState(false);
  const location = useLocation();
  const mainRef = useRef<HTMLElement>(null);
  const first = useRef(true);

  // The drawer is a mobile control: close it when the window grows into the desktop layout.
  // Only on a change: the button that opens it is hidden at desktop widths anyway.
  useEffect(() => {
    if (!drawer || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(min-width: 64rem)");
    const onChange = () => mq.matches && setDrawer(false);
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, [drawer]);

  // Move focus to the main region on navigation (screen readers announce the new page).
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    mainRef.current?.focus({ preventScroll: true });
    window.scrollTo({ top: 0 });
  }, [location.pathname]);

  return (
    <div className="flex min-h-full">
      <a href="#main" className="sr-only z-50 rounded bg-brand px-3 py-2 text-on-brand focus:not-sr-only focus:fixed focus:top-2 focus:left-2">
        Skip to content
      </a>

      <div className="hidden shrink-0 bg-nav lg:block">
        <aside
          className={cx(
            "sticky top-0 flex h-screen flex-col motion-safe:transition-[width] motion-safe:duration-200 motion-safe:ease-out",
            collapsed ? "w-[72px]" : "w-[256px]",
          )}
          aria-label="Sidebar"
          data-collapsed={collapsed}
        >
          <div className={cx("flex h-16 shrink-0 items-center", collapsed ? "justify-center" : "px-5")}>
            <Link to="/" aria-label="SepsisGuard AI home" className="rounded-md focus-visible:outline-mint">
              <Wordmark collapsed={collapsed} />
            </Link>
          </div>
          <NavList collapsed={collapsed} footer={!collapsed && <SidebarNote />} />
          <div className="flex flex-col gap-0.5 border-t border-white/[0.07] px-3 py-3">
            <HomeLink collapsed={collapsed} />
            <button
              type="button"
              onClick={() => setPrefs({ sidebarCollapsed: !collapsed })}
              className={itemClass(false, collapsed)}
              aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
              aria-expanded={!collapsed}
            >
              {collapsed ? <PanelLeftOpen className="size-[18px]" aria-hidden /> : <PanelLeftClose className="size-[18px]" aria-hidden />}
              {!collapsed && <span>Collapse</span>}
            </button>
          </div>
        </aside>
      </div>

      <Dialog open={drawer} onClose={() => setDrawer(false)} title="Navigation" side>
        <div className="flex h-16 shrink-0 items-center px-5">
          <Link to="/" aria-label="SepsisGuard AI home" onClick={() => setDrawer(false)} className="rounded-md focus-visible:outline-mint">
            <Wordmark />
          </Link>
        </div>
        <NavList collapsed={false} onNavigate={() => setDrawer(false)} footer={<SidebarNote />} />
        <div className="border-t border-white/[0.07] px-3 py-3">
          <HomeLink collapsed={false} onNavigate={() => setDrawer(false)} />
        </div>
      </Dialog>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center gap-2 border-b border-line bg-surface px-3 sm:gap-3 sm:px-6">
          <button
            type="button"
            className="inline-flex size-9 items-center justify-center rounded-md text-ink-2 hover:bg-hover hover:text-ink lg:hidden"
            onClick={() => setDrawer(true)}
            aria-label="Open navigation"
            aria-haspopup="dialog"
            data-testid="mobile-nav-button"
          >
            <Menu className="size-5" aria-hidden />
          </button>
          <Breadcrumbs />
          <div className="ml-auto flex shrink-0 items-center gap-1 sm:gap-2">
            <EducationalNote />
            <span className="mx-1 hidden h-5 w-px bg-line sm:block" aria-hidden />
            <ModelIndicator />
            <ConnectionIndicator />
            <ThemeToggle />
          </div>
        </header>
        <main
          id="main"
          ref={mainRef}
          tabIndex={-1}
          className="mx-auto w-full max-w-[1480px] flex-1 px-4 py-6 focus:outline-none sm:px-6 lg:px-8 lg:py-8"
        >
          <Outlet />
        </main>
        <footer className="border-t border-line px-4 py-4 text-[12.5px] leading-relaxed text-ink-3 sm:px-6 lg:px-8">
          <p data-testid="footer-disclaimer">
            <span className="font-semibold text-ink-2">Educational use only.</span> Synthetic data only. Not a medical device and not
            clinically validated; do not use for diagnosis, treatment or triage.
          </p>
          <p className="mt-1 tabular">SepsisGuard AI {__APP_VERSION__} · runs locally · no tracking</p>
        </footer>
      </div>
    </div>
  );
}
