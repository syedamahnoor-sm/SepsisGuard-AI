import { ArrowRight, ArrowUpRight, Info, Menu, TriangleAlert, X } from "lucide-react";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router";

import { Wordmark } from "../components/layout/Logo";
import { ThemeToggle } from "../components/layout/ThemeToggle";
import { useResolvedTheme } from "../lib/prefs";
import { ALGORITHM_FAMILIES, ClusterVisual, ExplainVisual, MonitoringVisual, NlpVisual, PredictionVisual } from "./landing/FeatureVisuals";
import { HeroVisual } from "./landing/HeroVisual";

const NAV = [
  { href: "#platform", label: "Platform" },
  { href: "#workflow", label: "How it works" },
  { href: "#methodology", label: "Methodology" },
] as const;

/* ------------------------------------------------------------------ navigation */

function LandingNav() {
  const [open, setOpen] = useState(false);
  const menuId = useId();
  const toggleRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!open) return;
    // Move focus into the menu; Escape closes it and returns focus to the toggle.
    menuRef.current?.querySelector<HTMLElement>("a")?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      toggleRef.current?.focus();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-canvas">
      <div className="sg-container flex h-[72px] items-center justify-between gap-4">
        <Link to="/" className="rounded-md" aria-label="SepsisGuard AI home">
          <Wordmark tone="surface" />
        </Link>
        <nav aria-label="Primary" className="hidden items-center gap-1 lg:flex">
          {NAV.map((n) => (
            <a key={n.href} href={n.href} className="rounded-md px-3.5 py-2 text-[14.5px] font-medium whitespace-nowrap text-ink-2 transition-colors hover:bg-hover hover:text-ink">
              {n.label}
            </a>
          ))}
          <Link to="/app/about" className="rounded-md px-3.5 py-2 text-[14.5px] font-medium text-ink-2 transition-colors hover:bg-hover hover:text-ink">
            About
          </Link>
        </nav>
        <div className="flex items-center gap-1.5">
          <ThemeToggle />
          <Link
            to="/app"
            data-testid="nav-launch"
            className="hidden items-center gap-1.5 rounded-md bg-brand px-4 py-2.5 text-[14px] font-semibold whitespace-nowrap text-on-brand shadow-xs hover:bg-brand-hover sm:inline-flex"
          >
            Launch workspace <ArrowRight className="size-4" aria-hidden />
          </Link>
          <button
            ref={toggleRef}
            type="button"
            className="inline-flex size-9 items-center justify-center rounded-md text-ink hover:bg-hover lg:hidden"
            aria-expanded={open}
            aria-controls={menuId}
            aria-label={open ? "Close menu" : "Open menu"}
            onClick={() => setOpen((v) => !v)}
            data-testid="landing-menu"
          >
            {open ? <X className="size-5" aria-hidden /> : <Menu className="size-5" aria-hidden />}
          </button>
        </div>
      </div>
      {open && (
        <nav ref={menuRef} id={menuId} aria-label="Mobile" className="border-t border-line bg-surface lg:hidden">
          <ul className="sg-container flex flex-col py-2">
            {NAV.map((n) => (
              <li key={n.href}>
                <a href={n.href} onClick={() => setOpen(false)} className="block rounded-md px-2 py-3 text-[15px] font-medium text-ink hover:bg-hover">
                  {n.label}
                </a>
              </li>
            ))}
            <li>
              <Link to="/app/about" className="block rounded-md px-2 py-3 text-[15px] font-medium text-ink hover:bg-hover">
                About
              </Link>
            </li>
            <li className="py-2">
              <Link to="/app" className="flex items-center justify-center gap-1.5 rounded-md bg-brand px-4 py-3 text-[15px] font-semibold text-on-brand">
                Launch workspace <ArrowRight className="size-4" aria-hidden />
              </Link>
            </li>
          </ul>
        </nav>
      )}
    </header>
  );
}

/* ------------------------------------------------------------------ shared bits */

function SectionHeading({ eyebrow, title, children, id }: { eyebrow: string; title: ReactNode; children?: ReactNode; id: string }) {
  return (
    <div className="max-w-2xl">
      <p className="sg-eyebrow">{eyebrow}</p>
      <h2 id={id} className="mt-3 font-display text-display-lg font-bold text-ink">
        {title}
      </h2>
      {children && <p className="mt-4 text-lead text-ink-2">{children}</p>}
    </div>
  );
}

function TileLink({ to, children, onDark = false }: { to: string; children: ReactNode; onDark?: boolean }) {
  return (
    <Link
      to={to}
      className={`group -mx-2.5 inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-[14.5px] font-semibold underline-offset-4 transition-colors hover:underline ${
        onDark ? "text-mint hover:bg-white/10 focus-visible:outline-mint" : "text-accent hover:bg-accent-soft"
      }`}
    >
      {children}
      <ArrowUpRight
        className="size-4 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 motion-reduce:transition-none"
        aria-hidden
      />
    </Link>
  );
}

/* ------------------------------------------------------------------ sections */

function Hero() {
  return (
    <section aria-labelledby="hero-title" className="relative overflow-hidden">
      <div className="sg-container grid grid-cols-1 items-center gap-12 pt-12 pb-16 sm:pt-14 lg:grid-cols-[minmax(0,0.92fr)_minmax(0,1.08fr)] lg:gap-14 lg:pt-12 lg:pb-20 xl:gap-20">
        <div className="sg-rise">
          <p className="sg-eyebrow">Explainable AI · early sepsis research</p>
          {/* A deliberate three-line break is fine here; the two lines stay distinct. */}
          <h1 id="hero-title" className="mt-5 font-display text-display-xl font-extrabold text-ink">
            <span className="block">Understand risk.</span>
            <span className="block text-accent">Explore the signals.</span>
          </h1>
          <p className="mt-6 max-w-[34rem] text-lead text-ink-2">
            An explainable AI research platform for exploring early sepsis prediction with machine learning, synthetic physiological data and
            transparent analysis.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Link
              to="/app"
              data-testid="launch-dashboard"
              className="inline-flex items-center gap-2 rounded-md bg-brand px-5 py-3 text-[15px] font-semibold text-on-brand shadow-sm hover:bg-brand-hover"
            >
              Launch workspace <ArrowRight className="size-4" aria-hidden />
            </Link>
            <a href="#workflow" className="inline-flex items-center gap-2 rounded-md px-5 py-3 text-[15px] font-semibold text-ink ring-1 ring-ink/25 hover:bg-hover">
              See how it works
            </a>
          </div>
          <p className="mt-8 flex max-w-[34rem] items-start gap-2 text-[13px] leading-relaxed text-ink-3">
            <Info className="mt-0.5 size-4 shrink-0 text-accent" aria-hidden />
            <span>
              Educational research prototype on <strong className="font-semibold text-ink-2">synthetic data only</strong>. Not a medical device and
              not clinically validated.
            </span>
          </p>
        </div>
        <div className="sg-rise [animation-delay:120ms]">
          <HeroVisual />
        </div>
      </div>
    </section>
  );
}

const CAPABILITIES = [
  { value: "7", label: "supervised machine-learning algorithms", detail: "tuned, calibrated and compared" },
  { value: "4", label: "NLP classifiers", detail: "on template-generated notes" },
  { value: "4", label: "clustering methods", detail: "plus PCA and three anomaly detectors" },
  { value: "SHAP", label: "explainability", detail: "for every supervised algorithm" },
] as const;

function Capabilities() {
  return (
    <section aria-label="Research capabilities" className="border-y border-line bg-surface">
      <dl className="sg-container grid grid-cols-2 lg:grid-cols-4">
        {CAPABILITIES.map((c, i) => (
          <div
            key={c.label}
            className={`flex flex-col gap-1 py-8 lg:py-10 ${i % 2 === 1 ? "pl-6 border-l border-line" : "pr-6"} ${i >= 2 ? "border-t border-line lg:border-t-0" : ""} ${i > 0 ? "lg:border-l lg:pl-8" : ""}`}
          >
            <dt className="order-2 text-[15px] font-semibold text-ink">{c.label}</dt>
            <dd className="order-1 font-display text-[clamp(2.25rem,1.6rem+2vw,3.25rem)] leading-none font-extrabold tracking-[-0.03em] text-accent">{c.value}</dd>
            <dd className="order-3 text-[13px] text-ink-3">{c.detail}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

function Showcase() {
  return (
    <section id="platform" aria-labelledby="platform-title" className="scroll-mt-20 py-[var(--spacing-section)]">
      <div className="sg-container">
        <SectionHeading eyebrow="The platform" title="One workspace, six ways into the data." id="platform-title">
          Follow a synthetic patient hour by hour, query the models, open up their reasoning and compare how different
          methods behave.
        </SectionHeading>

        <div className="mt-12 grid grid-cols-1 gap-4 lg:grid-cols-6 lg:gap-5">
          {/* Monitoring: dark anchor tile */}
          <article className="relative flex flex-col overflow-hidden rounded-lg bg-navy p-6 text-navy-ink shadow-md ring-1 ring-mint/10 sm:p-8 lg:col-span-4 lg:row-span-2">
            <p className="text-[11px] font-semibold tracking-[0.14em] text-mint uppercase">Patient monitoring</p>
            <h3 className="mt-3 max-w-md font-display text-display-md font-bold">Replay a ward shift without ever seeing the future.</h3>
            <p className="mt-3 max-w-lg text-[15px] leading-relaxed text-navy-ink-2">
              The backend owns a simulated clock. Observations are revealed hour by hour, the model scores only what has
              been revealed, and alerts follow a threshold with a cooldown.
            </p>
            <div className="mt-auto pt-6">
              <MonitoringVisual />
            </div>
            <div className="mt-6">
              <TileLink to="/app/monitoring" onDark>
                Open monitoring
              </TileLink>
            </div>
          </article>

          <article className="flex flex-col rounded-lg bg-surface p-6 shadow-sm dark:ring-1 dark:ring-line lg:col-span-2">
            <p className="sg-eyebrow">Risk prediction</p>
            <h3 className="mt-2 font-display text-[20px] font-bold tracking-[-0.015em] text-ink">Calibrated, with its limits stated.</h3>
            <div className="mt-5">
              <PredictionVisual />
            </div>
            <p className="mt-5 text-[14px] leading-relaxed text-ink-2">Single readings, histories or batches. Missing values stay missing.</p>
            <div className="mt-4">
              <TileLink to="/app/predict">Try a prediction</TileLink>
            </div>
          </article>

          <article className="flex flex-col rounded-lg bg-surface p-6 shadow-sm dark:ring-1 dark:ring-line lg:col-span-2">
            <p className="sg-eyebrow">Explainable AI</p>
            <h3 className="mt-2 font-display text-[20px] font-bold tracking-[-0.015em] text-ink">See what moved the score.</h3>
            <div className="mt-5">
              <ExplainVisual />
            </div>
            <p className="mt-5 text-[14px] leading-relaxed text-ink-2">SHAP in each model’s own output space: associations, not causes.</p>
            <div className="mt-4">
              <TileLink to="/app/explain">Explore explanations</TileLink>
            </div>
          </article>

          {/* NLP: tinted tile, text-led */}
          <article className="flex flex-col rounded-lg bg-surface-2 p-6 sm:p-8 lg:col-span-3">
            <p className="sg-eyebrow">Clinical-style NLP</p>
            <h3 className="mt-2 font-display text-[22px] font-bold tracking-[-0.015em] text-ink">Classify notes, and see what is negated.</h3>
            <div className="mt-5 rounded-md bg-surface p-4 shadow-xs">
              <NlpVisual />
            </div>
            <p className="mt-5 text-[14px] leading-relaxed text-ink-2">
              Bag-of-words and TF-IDF classifiers with concept extraction for negation and history, on template-generated
              notes only.
            </p>
            <div className="mt-4">
              <TileLink to="/app/nlp">Analyse a note</TileLink>
            </div>
          </article>

          <article className="flex flex-col rounded-lg bg-surface p-6 shadow-sm dark:ring-1 dark:ring-line sm:p-8 lg:col-span-3">
            <p className="sg-eyebrow">Clustering &amp; anomaly detection</p>
            <h3 className="mt-2 font-display text-[22px] font-bold tracking-[-0.015em] text-ink">Find structure, flag the unusual.</h3>
            <div className="mt-4 max-w-sm">
              <ClusterVisual />
            </div>
            <p className="mt-4 text-[14px] leading-relaxed text-ink-2">
              K-Means, agglomerative, DBSCAN and Gaussian mixtures, plus IQR, Isolation Forest and LOF. Groups are not
              diagnoses, and an anomaly is not sepsis.
            </p>
            <div className="mt-4 flex flex-wrap gap-x-6 gap-y-2">
              <TileLink to="/app/unsupervised">View clusters</TileLink>
              <TileLink to="/app/anomalies">Screen anomalies</TileLink>
            </div>
          </article>

          {/* Comparative ML: full-width typographic band */}
          <article className="mt-6 grid grid-cols-1 gap-6 border-t border-line-strong pt-8 lg:col-span-6 lg:mt-8 lg:grid-cols-[minmax(0,0.8fr)_minmax(0,1.6fr)] lg:items-start lg:gap-10 lg:pt-10">
            <div>
              <p className="sg-eyebrow">Comparative machine learning</p>
              <h3 className="mt-2 font-display text-[22px] font-bold tracking-[-0.015em] text-ink">Seven algorithms, one fair protocol.</h3>
              <p className="mt-3 text-[14px] leading-relaxed text-ink-2">
                Tuned with patient-grouped cross-validation, calibrated, selected on validation data and tested once on
                held-out patients.
              </p>
              <div className="mt-4">
                <TileLink to="/app/models">Compare models</TileLink>
              </div>
            </div>
            <ul className="grid grid-cols-1 gap-x-6 gap-y-5 sm:grid-cols-2 xl:grid-cols-4" aria-label="Supervised algorithms by family">
              {ALGORITHM_FAMILIES.map((f) => (
                <li key={f.family} className="border-t-2 border-brand pt-3">
                  <p className="text-[11.5px] font-semibold tracking-[0.12em] text-ink-3 uppercase">{f.family}</p>
                  <ul className="mt-2 space-y-1">
                    {f.items.map((a) => (
                      <li key={a} className="font-display text-[15.5px] font-semibold text-ink">
                        {a}
                      </li>
                    ))}
                  </ul>
                </li>
              ))}
            </ul>
          </article>
        </div>
      </div>
    </section>
  );
}

const STEPS = [
  { title: "Synthetic observations", body: "Hourly vitals and sparse labs from a seeded generator. No real patients." },
  { title: "Preprocessing", body: "Validation checks, then imputation and scaling fitted on training patients only." },
  { title: "Feature engineering", body: "Causal windows, trends and missingness indicators from the past only." },
  { title: "Machine learning", body: "Seven algorithms tuned with patient-grouped cross-validation." },
  { title: "Risk prediction", body: "Calibrated probabilities against a threshold chosen on validation data." },
  { title: "Explainability", body: "SHAP, feature groups and trajectories, in the model’s own output space." },
] as const;

function Workflow() {
  return (
    <section id="workflow" aria-labelledby="workflow-title" className="scroll-mt-20 border-y border-line bg-surface py-[var(--spacing-section)]">
      <div className="sg-container">
        <SectionHeading eyebrow="How it works" title="From a synthetic heartbeat to an explained score." id="workflow-title">
          Data only ever flows forward in time. Every stage runs locally, and the workspace shows its results.
        </SectionHeading>

        <div className="relative mt-14">
          {/* The signal path: one continuous waveform behind the stations (desktop). */}
          <svg viewBox="0 0 1200 60" preserveAspectRatio="none" className="absolute top-0 left-0 hidden h-[60px] w-full lg:block" aria-hidden focusable="false">
            <path
              d="M0 30 H150 l14 -18 l14 36 l12 -26 l8 8 H350 l14 -18 l14 36 l12 -26 l8 8 H550 l14 -18 l14 36 l12 -26 l8 8 H750 l14 -18 l14 36 l12 -26 l8 8 H950 l14 -18 l14 36 l12 -26 l8 8 H1200"
              fill="none"
              stroke="var(--sg-brand)"
              strokeOpacity="0.35"
              strokeWidth="2"
              vectorEffect="non-scaling-stroke"
            />
          </svg>
          <ol className="relative grid grid-cols-1 gap-0 sm:grid-cols-2 lg:grid-cols-6 lg:gap-6">
            {STEPS.map((s, i) => (
              <li key={s.title} className="relative flex gap-4 pb-8 lg:block lg:pb-0">
                {/* vertical connector (mobile / tablet single column) */}
                {i < STEPS.length - 1 && <span className="absolute top-12 bottom-0 left-[23px] w-px bg-line-strong sm:hidden" aria-hidden />}
                <span className="relative z-10 flex size-12 shrink-0 items-center justify-center rounded-full border border-line-strong bg-surface font-display text-[15px] font-bold text-accent shadow-xs lg:mt-1.5">
                  {String(i + 1).padStart(2, "0")}
                </span>
                <div className="lg:mt-6">
                  <h3 className="font-display text-[17px] font-bold tracking-[-0.01em] text-ink">{s.title}</h3>
                  <p className="mt-1.5 text-[14px] leading-relaxed text-ink-2">{s.body}</p>
                </div>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </section>
  );
}

const PRINCIPLES = [
  { title: "Patient-level splitting", body: "Each synthetic patient sits in exactly one of train, validation or test, so no patient leaks across splits." },
  { title: "Temporal leakage prevention", body: "Features use only past observations; truncation and future-corruption tests check it." },
  { title: "Comparative evaluation", body: "Every algorithm gets the same patient splits and selection rule, and the test set is used only once." },
  { title: "Explainability", body: "Explanations are stated in each model’s output space and are never presented as causes." },
  { title: "Model calibration", body: "Probabilities are calibrated out-of-fold and reported with Brier score and calibration error." },
] as const;

function Methodology() {
  return (
    <section id="methodology" aria-labelledby="method-title" className="scroll-mt-20 py-[var(--spacing-section)]">
      <div className="sg-container grid grid-cols-1 gap-8 sm:gap-12 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.3fr)] lg:gap-20">
        <div className="lg:sticky lg:top-28 lg:self-start">
          <SectionHeading eyebrow="Research methodology" title="Built to be checked, not just believed." id="method-title">
            The workflow is designed to avoid the shortcuts that make early-warning models look better than they are.
          </SectionHeading>
          <div className="mt-6">
            <TileLink to="/app/methodology">Read the full methodology</TileLink>
          </div>
        </div>
        <ol className="divide-y divide-line border-y border-line">
          {PRINCIPLES.map((p, i) => (
            <li key={p.title} className="grid grid-cols-[2rem_minmax(0,1fr)] gap-3 py-4 sm:grid-cols-[3rem_minmax(0,1fr)] sm:gap-4 sm:py-6">
              <span className="pt-0.5 font-display text-[14px] font-bold text-accent tabular sm:text-[15px]">{String(i + 1).padStart(2, "0")}</span>
              <div>
                <h3 className="font-display text-[17px] font-bold tracking-[-0.01em] text-ink sm:text-[19px]">{p.title}</h3>
                <p className="mt-1 text-[14px] leading-relaxed text-ink-2 sm:mt-1.5 sm:text-[15px]">{p.body}</p>
              </div>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}

const LIMITS = [
  "All patients, vital signs, labs and notes are fictional, produced by a hand-parameterised generator.",
  "Risk labels come from a simulated onset time, not a clinical sepsis definition.",
  "Metrics describe this synthetic data only and are not evidence of clinical effectiveness.",
  "The NLP models have only seen template-generated text and must not be given real notes.",
] as const;

function Limitations() {
  return (
    <section aria-labelledby="limits-title" className="sg-container">
      <div className="grid grid-cols-1 gap-6 rounded-lg bg-surface p-6 shadow-sm dark:ring-1 dark:ring-line sm:p-8 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.3fr)] lg:gap-12">
        <div className="flex gap-3.5">
          <TriangleAlert className="mt-1 size-5 shrink-0 text-risk-moderate" aria-hidden />
          <div>
            <h2 id="limits-title" className="font-display text-[22px] font-bold tracking-[-0.015em] text-ink">
              Educational use only
            </h2>
            <p className="mt-2 text-[15px] leading-relaxed font-semibold text-ink">
              SepsisGuard AI is not a medical device and is not clinically validated. Do not use it for diagnosis,
              treatment or triage.
            </p>
          </div>
        </div>
        <ul className="grid grid-cols-1 gap-x-8 gap-y-3 text-[14px] leading-relaxed text-ink-2 sm:grid-cols-2">
          {LIMITS.map((l) => (
            <li key={l} className="flex gap-2.5">
              <span className="mt-[0.6em] size-1.5 shrink-0 rounded-full bg-risk-moderate" aria-hidden />
              {l}
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

function FinalCta() {
  return (
    <section aria-labelledby="cta-title" className="sg-container py-[var(--spacing-section)]">
      <div className="relative overflow-hidden rounded-lg bg-navy px-6 py-14 text-center shadow-lg ring-1 ring-mint/10 sm:px-12 sm:py-20">
        <svg viewBox="0 0 1200 120" preserveAspectRatio="none" className="pointer-events-none absolute inset-x-0 bottom-3 hidden h-16 w-full sm:block" aria-hidden focusable="false">
          <path d="M0 70 H930 l18 -30 l20 60 l18 -48 l12 18 H1200" fill="none" stroke="#55E6C1" strokeOpacity="0.22" strokeWidth="2" vectorEffect="non-scaling-stroke" />
        </svg>
        <div className="relative mx-auto max-w-2xl">
          <h2 id="cta-title" className="font-display text-display-lg font-bold text-navy-ink">
            Step into the research workspace.
          </h2>
          <p className="mx-auto mt-4 max-w-xl text-lead text-navy-ink-2">
            Start a monitoring replay, query a model, or open an explanation. Everything runs on this machine.
          </p>
          <div className="mt-8 flex flex-wrap justify-center gap-3">
            <Link to="/app" className="inline-flex items-center gap-2 rounded-md bg-mint px-5 py-3 text-[15px] font-semibold text-navy hover:brightness-105 focus-visible:outline-mint">
              Launch workspace <ArrowRight className="size-4" aria-hidden />
            </Link>
            <Link to="/app/methodology" className="inline-flex items-center gap-2 rounded-md px-5 py-3 text-[15px] font-semibold text-navy-ink ring-1 ring-white/30 hover:bg-white/10 focus-visible:outline-mint">
              Read the methodology
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
}

const FOOTER_COLUMNS = [
  {
    title: "Workspace",
    links: [
      ["Overview", "/app"],
      ["Monitoring", "/app/monitoring"],
      ["Risk prediction", "/app/predict"],
      ["Alerts", "/app/alerts"],
    ],
  },
  {
    title: "Research",
    links: [
      ["Explainability", "/app/explain"],
      ["Model evaluation", "/app/models"],
      ["Clustering & PCA", "/app/unsupervised"],
      ["Clinical NLP", "/app/nlp"],
    ],
  },
  {
    title: "Project",
    links: [
      ["Methodology", "/app/methodology"],
      ["About", "/app/about"],
      ["Settings", "/app/settings"],
    ],
  },
] as const;

function Footer() {
  return (
    <footer className="border-t border-line bg-surface">
      <div className="sg-container grid grid-cols-1 gap-8 py-10 md:grid-cols-[minmax(0,1.3fr)_minmax(0,2fr)] md:gap-12 md:py-14">
        <div className="max-w-sm">
          <Wordmark tone="surface" />
          <p className="mt-4 text-[14px] leading-relaxed text-ink-2">
            An educational research prototype for exploring early sepsis prediction on synthetic data.
          </p>
        </div>
        <div className="grid grid-cols-3 gap-4 sm:gap-8">
          {FOOTER_COLUMNS.map((c) => (
            <nav key={c.title} aria-label={`${c.title} links`} className="min-w-0">
              <p className="text-[12px] font-semibold tracking-[0.12em] text-ink-3 uppercase">{c.title}</p>
              <ul className="mt-3 space-y-2 sm:mt-4 sm:space-y-2.5">
                {c.links.map(([label, to]) => (
                  <li key={to}>
                    <Link to={to} className="text-[13.5px] text-ink-2 underline-offset-4 hover:text-ink hover:underline sm:text-[14px]">
                      {label}
                    </Link>
                  </li>
                ))}
              </ul>
            </nav>
          ))}
        </div>
      </div>
      <div className="border-t border-line">
        <div className="sg-container flex flex-col gap-1.5 py-5 text-[13px] text-ink-3 md:flex-row md:items-center md:justify-between md:py-6">
          <p>Synthetic data only. Not a medical device. Not for diagnosis, treatment or triage.</p>
          <p className="tabular whitespace-nowrap">
            Version {__APP_VERSION__} · runs locally · no tracking
          </p>
        </div>
      </div>
    </footer>
  );
}

export default function Landing() {
  useResolvedTheme();
  return (
    <div className="min-h-full bg-canvas text-[15px]">
      <a href="#landing-main" className="sr-only z-50 rounded-md bg-surface px-3 py-2 focus:not-sr-only focus:fixed focus:top-3 focus:left-3">
        Skip to content
      </a>
      <LandingNav />
      <main id="landing-main">
        <Hero />
        <Capabilities />
        <Showcase />
        <Workflow />
        <Methodology />
        <Limitations />
        <FinalCta />
      </main>
      <Footer />
    </div>
  );
}
