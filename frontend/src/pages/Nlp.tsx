/**
 * Clinical NLP. Live analysis uses the served text model (/nlp/classify, /concepts,
 * /explain); everything else is read from the stored NLP and multimodal reports. Notes
 * are template-generated from synthetic observations; categories are note types, not
 * diagnoses, and linear-model outputs are decision scores, not probabilities.
 */
import { ArrowRight, FileText, Info } from "lucide-react";
import { Fragment, useState } from "react";

import { useClassify, useConcepts, useLimits, useNlpExplain, useReportSection, useTextModels } from "../api/hooks";
import type { ConceptMention } from "../api/types";
import { ConfusionMatrix } from "../components/charts/Analytics";
import { RankedBars, SignedBars } from "../components/charts/Bars";
import { LabelledScatter } from "../components/charts/Research";
import { MetricValue, ReportSection, ResearchBrief, ScopeTag, Segmented, useReport, useViewParam } from "../components/research/Research";
import { DataTable } from "../components/ui/DataTable";
import { Field, Select, Textarea } from "../components/ui/forms";
import { Tabs } from "../components/ui/overlay";
import { Badge, Button, Card, cx, KeyValues, Notice, PageHeader, Stat } from "../components/ui/primitives";
import { EmptyState, ErrorState } from "../components/ui/states";
import { humanize, int, num, pct, signed } from "../lib/format";

/** Original synthetic example notes, written in the style of the generator's templates. */
const EXAMPLES = [
  "Pt febrile overnight 38.9, rigors, tachycardic. Suspected chest source, cultures sent.",
  "No fever. Denies chest pain. Hx of pneumonia last year. Mobilising well, eating and drinking.",
  "Bilateral leg swelling, fluid balance positive, likely cardiac cause rather than infection.",
  "Routine obs stable overnight, slept well, no new concerns raised by nursing staff.",
];

const NLP_ALGO: Record<string, string> = {
  multinomial_nb: "Multinomial naive Bayes",
  complement_nb: "Complement naive Bayes",
  logistic_regression: "Logistic regression",
  linear_svm: "Linear SVM",
};
const REPR: Record<string, string> = { bow_unigram: "Bag of words · unigrams", bow_bigram: "Bag of words · uni+bigrams", tfidf_unigram: "TF-IDF · unigrams", tfidf_bigram: "TF-IDF · uni+bigrams" };
const nlpAlgo = (a: string) => NLP_ALGO[a] ?? humanize(a);
const repr = (r: string) => REPR[r] ?? humanize(r);
const config = (c: string) => {
  const [a, r] = c.split("|");
  return `${nlpAlgo(a!)} · ${repr(r ?? "")}`;
};

const STATUS_TONE: Record<string, "danger" | "neutral" | "info"> = { affirmed: "danger", negated: "neutral", historical: "info" };
const VIEWS = ["analyze", "comparison", "evaluation", "pipeline", "multimodal"] as const;

/** Render the note with concept spans highlighted (text nodes only; no HTML injection). */
function Highlighted({ text, mentions }: { text: string; mentions: ConceptMention[] }) {
  const parts: React.ReactNode[] = [];
  let pos = 0;
  [...mentions]
    .sort((a, b) => a.start - b.start)
    .forEach((m, i) => {
      if (m.start < pos) return;
      parts.push(text.slice(pos, m.start));
      parts.push(
        <mark
          key={i}
          className={`rounded px-0.5 ${m.status === "affirmed" ? "bg-risk-high-soft text-ink" : m.status === "negated" ? "bg-surface-2 text-ink-2 line-through decoration-ink-3" : "bg-info-soft text-ink"}`}
          title={`${humanize(m.concept)} · ${m.status}`}
        >
          {text.slice(m.start, m.end)}
          <span className="sr-only"> ({m.status} {humanize(m.concept)})</span>
        </mark>,
      );
      pos = m.end;
    });
  parts.push(text.slice(pos));
  return <p className="rounded-md border border-line bg-surface-2 p-3 text-[13.5px] leading-relaxed whitespace-pre-wrap text-ink">{parts}</p>;
}

/** Tokens as chips; used for the live note and the report's preprocessing examples. */
function Tokens({ items, tone = "neutral" }: { items: string[]; tone?: "neutral" | "accent" }) {
  if (!items.length) return <span className="text-[12px] text-ink-3">none</span>;
  return (
    <span className="flex flex-wrap gap-1">
      {items.map((t, i) => (
        <span key={`${t}-${i}`} className={cx("rounded px-1.5 py-0.5 font-mono text-[11.5px]", tone === "accent" ? "bg-accent-soft text-accent-strong" : "bg-surface-2 text-ink-2")}>
          {t}
        </span>
      ))}
    </span>
  );
}

function PipelineSteps({ steps }: { steps: [string, React.ReactNode][] }) {
  return (
    <ol className="space-y-2.5" aria-label="Text processing steps">
      {steps.map(([t, body], i) => (
        <li key={t} className="grid grid-cols-[1.5rem_minmax(0,1fr)] gap-2">
          <span className="mt-0.5 flex size-6 items-center justify-center rounded-full bg-accent-soft text-[11.5px] font-semibold text-accent-strong">{i + 1}</span>
          <div className="min-w-0">
            <p className="text-[12.5px] font-medium text-ink">{t}</p>
            <div className="mt-0.5 text-[12.5px] text-ink-2">{body}</div>
          </div>
        </li>
      ))}
    </ol>
  );
}

/* ---------------- live analysis ---------------- */

function Analyze({ onOpen }: { onOpen: (v: (typeof VIEWS)[number]) => void }) {
  const models = useTextModels();
  const limits = useLimits();
  const maxChars = limits.data?.limits.max_text_chars ?? 2000;
  const [modelId, setModelId] = useState("");
  const [text, setText] = useState(EXAMPLES[0]!);
  const [analysed, setAnalysed] = useState("");
  const classify = useClassify();
  const concepts = useConcepts();
  const explain = useNlpExplain();
  const items = models.data?.items ?? [];
  const mid = modelId || items.find((m) => m.status === "available")?.model_id || "";
  const model = items.find((m) => m.model_id === mid);
  const tooLong = text.length > maxChars;
  const busy = classify.isPending || concepts.isPending || explain.isPending;
  const run = () => {
    const body = { text, model_id: mid || null, top_k: 12 };
    setAnalysed(text);
    classify.mutate(body);
    concepts.mutate(body);
    explain.mutate(body);
  };
  const err = classify.error ?? concepts.error ?? explain.error;
  const c = classify.data;
  const isProb = c?.score_kind === "probability";
  const x = explain.data;
  const stale = !!c && analysed !== text;
  const statusCounts = concepts.data ? concepts.data.mentions.reduce<Record<string, number>>((a, m) => ((a[m.status] = (a[m.status] ?? 0) + 1), a), {}) : {};

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <Card title="Synthetic note" description="Type or choose a synthetic example. Never paste real clinical notes; text is not stored.">
          <form
            className="space-y-3"
            onSubmit={(e) => {
              e.preventDefault();
              if (!tooLong && text.trim()) run();
            }}
          >
            <Field label="Text model" hint={model ? `Trained on ${model.trained_on}; held-out test macro-F1 ${num(model.test_macro_f1 ?? null, 3)}` : undefined}>
              {({ id, describedBy }) => (
                <Select id={id} aria-describedby={describedBy} value={mid} onChange={(e) => setModelId(e.target.value)} disabled={!items.length}>
                  {!items.length && <option value="">No text model — run the bootstrap</option>}
                  {items.map((m) => (
                    <option key={m.model_id} value={m.model_id} disabled={m.status !== "available"}>
                      {m.model_id} · {config(m.configuration)}
                    </option>
                  ))}
                </Select>
              )}
            </Field>
            <Field label="Note text" hint={`${text.length}/${maxChars} characters`} error={tooLong ? `At most ${maxChars} characters` : null}>
              {({ id, describedBy, invalid }) => <Textarea id={id} aria-describedby={describedBy} aria-invalid={invalid} rows={5} value={text} onChange={(e) => setText(e.target.value)} data-testid="nlp-text" />}
            </Field>
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[12px] text-ink-3">Synthetic examples:</span>
              {EXAMPLES.map((ex, i) => (
                <Button key={ex} type="button" size="sm" variant="secondary" onClick={() => setText(ex)} aria-pressed={text === ex}>
                  {i + 1}
                </Button>
              ))}
            </div>
            <Button type="submit" disabled={!mid || tooLong || !text.trim()} loading={busy} icon={<FileText className="size-4" aria-hidden />} data-testid="nlp-run">
              Analyse note
            </Button>
          </form>
        </Card>
        <Card title="Note category" description={<span className="flex flex-wrap items-center gap-1.5">Predicted by the served text model <ScopeTag scope="live" /></span>}>
          {err ? (
            <ErrorState error={err} compact onRetry={run} />
          ) : c ? (
            <div className={cx("space-y-3", stale && "opacity-70")} data-testid="nlp-result">
              {stale && <p className="text-[12px] font-medium text-risk-moderate">The text has changed since this analysis. Analyse again to update.</p>}
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-[13px] text-ink-2">Predicted note category</span>
                <Badge tone="accent">{humanize(c.predicted_category)}</Badge>
              </div>
              {!c.scores ? (
                <p className="text-[13px] text-ink-3">This model returned no per-category scores.</p>
              ) : isProb ? (
                <RankedBars title="Model probability by category" unit="probability (uncalibrated)" data={Object.entries(c.scores).map(([k, v]) => ({ name: humanize(k), value: v }))} />
              ) : (
                <SignedBars title="Decision score by category" unit="decision score" posLabel="Positive decision score" negLabel="Negative decision score" data={Object.entries(c.scores).map(([k, v]) => ({ name: humanize(k), value: v }))} />
              )}
              <Notice tone="warn" icon={<Info className="size-4 text-risk-moderate" />}>
                {isProb
                  ? "Scores are the text model's class probabilities (uncalibrated). They sum to 1 across note categories and say nothing about the patient's risk."
                  : `Scores are ${c.score_kind ?? "unspecified"}. They rank categories for this note; they are not probabilities and do not sum to 1.`}{" "}
                {c.n_terms_in_vocabulary} terms matched the model vocabulary.
              </Notice>
              <p className="text-[12px] text-ink-3">{c.note} A note category describes the text, not the patient.</p>
              {c.warnings.map((w) => (
                <p key={w} className="text-[12px] text-ink-3">
                  {w}
                </p>
              ))}
            </div>
          ) : (
            <p className="text-[13px] text-ink-3">The predicted category, the score for each category and the extracted concepts appear here.</p>
          )}
        </Card>
      </div>

      {x && (
        <Card title="How this note was processed" description="The pipeline the served model applies before classification">
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <PipelineSteps
              steps={[
                ["Normalise", <q key="n" className="font-mono text-[12px]">{x.preprocessing.normalized}</q>],
                ["Tokenise, expand abbreviations, drop stopwords (negation words are kept)", <Tokens key="t" items={x.preprocessing.final} />],
                ["Add bigrams (word pairs)", <Tokens key="b" items={x.preprocessing.bigrams} />],
                ["Look up in the training vocabulary", <span key="v">{x.n_terms_in_vocabulary} terms found; not in vocabulary and ignored: {x.out_of_vocabulary_terms.join(", ") || "none"}</span>],
                ["Weight terms and score each category", `${model ? config(model.configuration) : "Text model"}: score = intercept + Σ weight × term value`],
              ]}
            />
            <div>
              <SignedBars
                title={`Term contributions to “${humanize(x.predicted_category)}”`}
                unit="decision-score contribution"
                posLabel="Supports the predicted category"
                negLabel="Opposes the predicted category"
                data={x.influential_terms.map((t) => ({ name: t.term, value: t.contribution_to_predicted, detail: `term value ${num(t.value, 3)}` }))}
              />
              <KeyValues
                items={[
                  ["Runner-up category", x.runner_up_category ? humanize(x.runner_up_category) : "—"],
                  ["Margin over runner-up", num(x.margin, 3)],
                  ["Intercept (predicted)", signed(x.intercepts[x.predicted_category] ?? null)],
                  ["Additivity error", num(x.additivity_error, 6)],
                ]}
              />
              <p className="mt-2 text-[12px] text-ink-3">{x.note}</p>
            </div>
          </div>
        </Card>
      )}

      {concepts.data && (
        <Card title="Extracted concepts" description={concepts.data.method}>
          <div className="space-y-3">
            <div className="flex flex-wrap gap-2" data-testid="concept-counts">
              {(["affirmed", "negated", "historical"] as const).map((s) => (
                <Badge key={s} tone={STATUS_TONE[s]}>
                  {s}: {statusCounts[s] ?? 0}
                </Badge>
              ))}
            </div>
            <Highlighted text={analysed} mentions={concepts.data.mentions} />
            <div className="flex flex-wrap gap-3 text-[12px] text-ink-2" aria-hidden>
              <span>
                <mark className="rounded bg-risk-high-soft px-1">affirmed</mark> present now
              </span>
              <span>
                <mark className="rounded bg-surface-2 px-1 line-through">negated</mark> stated absent
              </span>
              <span>
                <mark className="rounded bg-info-soft px-1">historical</mark> in the past
              </span>
            </div>
            {concepts.data.mentions.length === 0 ? (
              <EmptyState title="No concepts found">The rule-based lexicon found no concept terms in this note.</EmptyState>
            ) : (
              <DataTable
                caption="Concept mentions"
                dense
                rows={concepts.data.mentions}
                rowKey={(m) => `${m.start}-${m.end}`}
                columns={[
                  { key: "c", header: "Concept", cell: (m) => humanize(m.concept) },
                  { key: "s", header: "Status", cell: (m) => <Badge tone={STATUS_TONE[m.status] ?? "neutral"}>{m.status}</Badge> },
                  { key: "t", header: "Text span", cell: (m) => <q>{m.text}</q> },
                  { key: "p", header: "Characters", align: "right", cell: (m) => `${m.start}–${m.end}` },
                ]}
              />
            )}
            <p className="text-[12px] text-ink-3">
              {concepts.data.note} Concepts come from rules, separately from the classifier.{" "}
              <button type="button" className="inline-flex min-h-6 items-center gap-0.5 font-medium text-accent-strong hover:underline" onClick={() => onOpen("evaluation")}>
                See extraction accuracy <ArrowRight className="size-3" aria-hidden />
              </button>
            </p>
          </div>
        </Card>
      )}
    </div>
  );
}

/* ---------------- report: comparison ---------------- */

type NlpRow = { configuration: string; algorithm: string; representation: string; cv_family_grouped_macro_f1: number; cv_random_macro_f1: number; template_gap: number; validation_macro_f1: number; fit_seconds?: number; predict_ms_per_1000?: number };
type NlpSelection = { rule: string; selected: string; ranking: { algorithm: string; representation: string; val_macro_f1: number; cv_grouped: number }[] };

function Comparison({ rid }: { rid: string | undefined }) {
  const [rep, setRep] = useState<"all" | "bow" | "tfidf">("all");
  return (
    <ReportSection<{ table: { rows: NlpRow[] }; selection?: NlpSelection }> rid={rid} name="comparison" missing="No NLP report is loaded. Run the bootstrap.">
      {(d) => {
        const rows = d.table.rows.filter((r) => rep === "all" || r.representation.startsWith(rep));
        const sel = d.selection?.selected;
        return (
          <div className="space-y-4">
            <Card title="Selection" description={<span className="flex flex-wrap items-center gap-1.5">{d.table.rows.length} configurations: 4 classifiers × 4 text representations <ScopeTag scope="validation" /></span>}>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
                <div className="space-y-2 text-[13px] text-ink-2">
                  <p>
                    Selected: <strong className="text-ink">{sel ? config(sel) : "not recorded"}</strong>
                  </p>
                  <p>{d.selection?.rule}</p>
                </div>
                <ol className="space-y-1" aria-label="Top of the selection ranking">
                  {(d.selection?.ranking ?? []).slice(0, 5).map((r, i) => (
                    <li key={`${r.algorithm}|${r.representation}`} className="flex items-center gap-2 rounded-md border border-line px-2.5 py-1 text-[12.5px]">
                      <span className="w-4 text-right text-ink-3 tabular">{i + 1}</span>
                      <span className="min-w-0 flex-1 truncate text-ink">{config(`${r.algorithm}|${r.representation}`)}</span>
                      <span className="text-ink-2 tabular">val {num(r.val_macro_f1, 3)}</span>
                    </li>
                  ))}
                </ol>
              </div>
            </Card>
            <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
              <Card title="Seen versus unseen phrasing" description={<span className="flex flex-wrap items-center gap-1.5">Training cross-validation, macro-F1 <ScopeTag scope="cv" /></span>}>
                <LabelledScatter
                  title="Random CV against family-grouped CV"
                  xLabel="Random CV (seen templates)"
                  yLabel="Grouped CV (unseen templates)"
                  pointLabel="Configuration"
                  xDomain={[0.8, 1]}
                  yDomain={[0.3, 1]}
                  points={d.table.rows.map((r) => ({ key: r.configuration, label: config(r.configuration), x: r.cv_random_macro_f1, y: r.cv_family_grouped_macro_f1, emphasis: r.configuration === sel, short: "selected", detail: `gap ${num(r.template_gap, 3)}` }))}
                />
                <p className="mt-1 text-[12px] text-ink-3">Random CV puts notes from the same template family in both training and scoring folds, so it scores higher. Grouped CV holds whole families out; the drop is the template gap, which differs widely between configurations. Axes are zoomed and do not start at 0.</p>
              </Card>
              <Card
                title="Unseen-family macro-F1"
                actions={
                  <Field label={<span className="sr-only">Representation</span>}>
                    {({ id }) => (
                      <Select id={id} value={rep} onChange={(e) => setRep(e.target.value as typeof rep)} className="h-9 w-44">
                        <option value="all">All representations</option>
                        <option value="bow">Bag of words</option>
                        <option value="tfidf">TF-IDF</option>
                      </Select>
                    )}
                  </Field>
                }
              >
                <RankedBars title="Family-grouped CV macro-F1" unit="macro-F1" data={rows.map((r) => ({ name: config(r.configuration), value: r.cv_family_grouped_macro_f1 }))} max={16} highlight={sel ? config(sel) : undefined} highlightLabel="selected" />
              </Card>
            </div>
            <Card title="All configurations">
              <DataTable
                caption="NLP configuration comparison"
                dense
                rows={rows}
                rowKey={(r) => r.configuration}
                selectedKey={sel}
                initialSort={{ key: "val", dir: "desc" }}
                columns={[
                  { key: "a", header: "Classifier", cell: (r) => <span className="whitespace-nowrap">{nlpAlgo(r.algorithm)}</span>, sort: (r) => r.algorithm },
                  { key: "r", header: "Representation", cell: (r) => <span className="whitespace-nowrap">{repr(r.representation)}</span>, sort: (r) => r.representation },
                  { key: "fam", header: "Grouped CV", headerTitle: "Cross-validation holding out whole template families", align: "right", cell: (r) => num(r.cv_family_grouped_macro_f1, 3), sort: (r) => r.cv_family_grouped_macro_f1 },
                  { key: "rnd", header: "Random CV", align: "right", cell: (r) => num(r.cv_random_macro_f1, 3), sort: (r) => r.cv_random_macro_f1 },
                  { key: "gap", header: "Template gap", align: "right", cell: (r) => num(r.template_gap, 3), sort: (r) => r.template_gap },
                  { key: "val", header: "Validation", headerTitle: "Macro-F1 on the validation families", align: "right", cell: (r) => num(r.validation_macro_f1, 3), sort: (r) => r.validation_macro_f1 },
                  { key: "ms", header: "ms / 1,000 notes", align: "right", cell: (r) => num(r.predict_ms_per_1000 ?? null, 1), sort: (r) => r.predict_ms_per_1000 ?? null },
                ]}
              />
              <p className="mt-2 text-[12px] text-ink-3">Macro-F1 uses predicted labels, so it is comparable across all four classifiers whatever their score type: naive Bayes and logistic regression produce probabilities, the linear SVM decision scores. Seed-robustness runs are mentioned in the report's limitations, but their results are not stored here.</p>
            </Card>
          </div>
        );
      }}
    </ReportSection>
  );
}

/* ---------------- report: evaluation ---------------- */

type PerClass = Record<string, { precision: number; recall: number; f1: number; support: number }>;
type NlpMetrics = { configuration: string; n: number; accuracy: number; macro_f1: number; weighted_f1: number; macro_precision?: number; macro_recall?: number; per_class: PerClass };
type TemplateGen = { protocol: string; n_probe_notes: number; held_out_families_probe_macro_f1: number; familiar_templates_probe_macro_f1: number; gap: number };
type ErrorAnalysis = Record<string, unknown> & { confusions?: Record<string, number>; examples?: { text: string; true: string; predicted: string; family: string }[] };
type ConceptEval = { n_notes: number; evaluated_on?: string; micro: { precision: number; recall: number; f1: number; support: number }; by_status: PerClass; by_concept: PerClass };

const SLICES: [string, string][] = [
  ["negated_symptoms", "Notes with a negated symptom"],
  ["historical_symptoms", "Notes with a historical symptom"],
  ["abbreviations", "Notes with abbreviations"],
  ["misspellings", "Notes with misspellings"],
  ["unseen_vocabulary", "Notes with unseen words"],
  ["ambiguous_notes", "Ambiguous notes"],
];

function Evaluation({ rid }: { rid: string | undefined }) {
  const [cls, setCls] = useState("infection_concern");
  const missing = "No NLP report is loaded. Run the bootstrap.";
  return (
    <div className="space-y-4">
      <ReportSection<NlpMetrics> rid={rid} name="metrics" missing={missing}>
        {(m) => (
          <section aria-label="Held-out test metrics" className="space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-[12.5px]">
              <Badge tone="accent">{config(m.configuration)}</Badge>
              <ScopeTag scope="test">Held-out test families</ScopeTag>
              <Badge>{int(m.n)} notes</Badge>
            </div>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <Stat label="Accuracy" value={num(m.accuracy, 3)} />
              <Stat label="Macro-F1" value={num(m.macro_f1, 3)} hint="classes weighted equally" />
              <Stat label="Weighted F1" value={num(m.weighted_f1, 3)} hint="weighted by class size" />
              <Stat label="Macro recall" value={<MetricValue value={m.macro_recall} />} />
            </div>
          </section>
        )}
      </ReportSection>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Per-category results (test)">
          <ReportSection<NlpMetrics> rid={rid} name="metrics" missing={missing}>
            {(m) => (
              <DataTable
                caption="Per-class metrics"
                dense
                rows={Object.entries(m.per_class)}
                rowKey={([k]) => k}
                columns={[
                  { key: "c", header: "Category", cell: ([k]) => humanize(k) },
                  { key: "p", header: "Precision", align: "right", cell: ([, v]) => num(v.precision, 3), sort: ([, v]) => v.precision },
                  { key: "r", header: "Recall", align: "right", cell: ([, v]) => num(v.recall, 3), sort: ([, v]) => v.recall },
                  { key: "f", header: "F1", align: "right", cell: ([, v]) => num(v.f1, 3), sort: ([, v]) => v.f1 },
                  { key: "s", header: "Notes", align: "right", cell: ([, v]) => v.support },
                ]}
              />
            )}
          </ReportSection>
        </Card>
        <Card title="Confusion matrix (test)">
          <ReportSection<{ labels: string[]; matrix: number[][] }> rid={rid} name="confusion_matrix" missing={missing}>
            {(c) => <ConfusionMatrix labels={c.labels.map(humanize)} matrix={c.matrix} caption="rows = true category, columns = predicted category" />}
          </ReportSection>
        </Card>
      </div>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Template-family robustness" description="Does the model work on phrasings it never saw?">
          <ReportSection<TemplateGen> rid={rid} name="template_generalisation" missing={missing}>
            {(t) => (
              <>
                <KeyValues
                  items={[
                    ["Macro-F1, unseen template families", num(t.held_out_families_probe_macro_f1, 3)],
                    ["Macro-F1, same notes with familiar templates", num(t.familiar_templates_probe_macro_f1, 3)],
                    ["Gap", num(t.gap, 3)],
                    ["Probe notes", String(t.n_probe_notes)],
                  ]}
                />
                <p className="mt-2 text-[12px] text-ink-3">{t.protocol.charAt(0).toUpperCase() + t.protocol.slice(1)}. This probe gap is much smaller than the cross-validation gap on the Model comparison view. With two held-out families per category, it depends on which families happen to be held out.</p>
              </>
            )}
          </ReportSection>
        </Card>
        <Card title="Error analysis (test)" description="Accuracy on slices of the test notes">
          <ReportSection<ErrorAnalysis> rid={rid} name="error_analysis" missing={missing}>
            {(e) => (
              <div className="space-y-3">
                <table className="w-full text-[12.5px]" data-testid="error-slices">
                  <caption className="sr-only">Accuracy by note slice</caption>
                  <thead className="text-left text-ink-3">
                    <tr>
                      <th scope="col" className="border-b border-line py-1 font-medium">Slice</th>
                      <th scope="col" className="border-b border-line py-1 text-right font-medium">Notes</th>
                      <th scope="col" className="border-b border-line py-1 text-right font-medium">Accuracy</th>
                    </tr>
                  </thead>
                  <tbody>
                    {SLICES.map(([k, l]) => {
                      const s = e[k] as { n: number; accuracy: number | null } | undefined;
                      if (!s) return null;
                      return (
                        <tr key={k} className="border-b border-line last:border-0">
                          <th scope="row" className="py-1 text-left font-normal text-ink-2">
                            {l}
                          </th>
                          <td className="py-1 text-right tabular">{int(s.n)}</td>
                          <td className="py-1 text-right">
                            <MetricValue value={s.accuracy} reason={s.n === 0 ? "no notes in this slice" : undefined} />
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                {e.examples && e.examples.length > 0 && (
                  <div>
                    <p className="mb-1 text-[12px] font-medium text-ink-3">Misclassified examples</p>
                    <ul className="space-y-1.5">
                      {e.examples.slice(0, 3).map((x) => (
                        <li key={x.text} className="rounded-md bg-surface-2/70 p-2 text-[12.5px]">
                          <q className="text-ink">{x.text}</q>
                          <span className="mt-0.5 block text-[11.5px] text-ink-3">
                            true {humanize(x.true)} → predicted {humanize(x.predicted)} · template family {x.family}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}
          </ReportSection>
        </Card>
      </div>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card
          title="Most influential terms"
          description="Largest positive weights of the selected model, per category"
          actions={
            <Field label={<span className="sr-only">Category</span>}>
              {({ id }) => (
                <Select id={id} value={cls} onChange={(e) => setCls(e.target.value)} className="h-9 w-52" data-testid="nlp-term-class">
                  <option value="infection_concern">Infection concern</option>
                  <option value="non_infectious_concern">Non-infectious concern</option>
                  <option value="routine">Routine</option>
                </Select>
              )}
            </Field>
          }
        >
          <ReportSection<Record<string, [string, number][]>> rid={rid} name="influential_features" missing={missing}>
            {(f) => <RankedBars title={`Terms pushing towards “${humanize(cls)}”`} unit="model weight" data={(f[cls] ?? []).map(([t, w]) => ({ name: t, value: w }))} />}
          </ReportSection>
          <p className="mt-1 text-[12px] text-ink-3">Some top terms, such as “self” or “more”, carry template wording rather than clinical meaning.</p>
        </Card>
        <Card title="Concept extraction accuracy" description={<span className="flex flex-wrap items-center gap-1.5">Rule-based extractor against the generator's own annotations, on all notes (the rules are not trained) <ScopeTag scope="report">All notes</ScopeTag></span>}>
          <ReportSection<ConceptEval> rid={rid} name="concept_extraction" missing={missing}>
            {(c) => (
              <div className="space-y-3">
                <KeyValues
                  items={[
                    ["Micro precision / recall / F1", `${num(c.micro.precision, 3)} / ${num(c.micro.recall, 3)} / ${num(c.micro.f1, 3)}`],
                    ["Mentions scored", `${int(c.micro.support)} in ${int(c.n_notes)} notes`],
                  ]}
                />
                <DataTable
                  caption="Concept extraction by status"
                  dense
                  rows={Object.entries(c.by_status)}
                  rowKey={([k]) => k}
                  columns={[
                    { key: "s", header: "Status", cell: ([k]) => <Badge tone={STATUS_TONE[k] ?? "neutral"}>{k}</Badge> },
                    { key: "p", header: "Precision", align: "right", cell: ([, v]) => num(v.precision, 3) },
                    { key: "r", header: "Recall", align: "right", cell: ([, v]) => num(v.recall, 3) },
                    { key: "n", header: "Mentions", align: "right", cell: ([, v]) => int(v.support) },
                  ]}
                />
                <p className="text-[12px] text-ink-3">The lexicon and the generator share vocabulary, so these scores mostly test the negation and history rules, not coverage of real clinical language.</p>
              </div>
            )}
          </ReportSection>
        </Card>
      </div>
    </div>
  );
}

/* ---------------- report: pipeline and corpus ---------------- */

type PreExample = { raw: string; normalized: string; tokens: string[]; expanded: string[]; final: string[]; unigrams: string[]; bigrams: string[] };
type Repr = Record<string, { vocabulary_size: number; n_bigrams: number; sparsity: number; mean_nonzero_per_document: number; config: { kind: string; ngram_range: number[]; min_df: number; max_df: number; sublinear_tf?: boolean } }>;
type Exploratory = {
  corpus: { n_documents: number; n_tokens: number; vocabulary_size: number; n_bigram_types: number; mean_tokens_per_document: number; top_unigrams: [string, number][]; top_bigrams: [string, number][] };
  class_distribution: Record<string, number>;
  phenomena_rates: Record<string, number>;
  vocabulary_jaccard_overlap: Record<string, number>;
};

function Pipeline({ rid }: { rid: string | undefined }) {
  const [ex, setEx] = useState(0);
  const [gram, setGram] = useState<"uni" | "bi">("uni");
  const missing = "No NLP report is loaded. Run the bootstrap.";
  return (
    <div className="space-y-4">
      <Card title="Preprocessing, step by step" description={<span className="flex flex-wrap items-center gap-1.5">Worked examples stored in the NLP report <ScopeTag scope="report" /></span>}>
        <ReportSection<PreExample[]> rid={rid} name="preprocessing_examples" missing={missing}>
          {(list) => {
            const e = list[Math.min(ex, list.length - 1)]!;
            return (
              <div className="space-y-3">
                <Segmented label="Example" name="nlp-pre-example" value={String(ex)} onChange={(v) => setEx(Number(v))} options={list.map((_, i) => ({ value: String(i), label: `Example ${i + 1}` }))} />
                <PipelineSteps
                  steps={[
                    ["Raw note", <q key="r">{e.raw}</q>],
                    ["Normalised (lower case, whitespace)", <q key="n" className="font-mono text-[12px]">{e.normalized}</q>],
                    ["Tokenised", <Tokens key="t" items={e.tokens} />],
                    ["Abbreviations expanded (pt → patient, hx → history)", <Tokens key="x" items={e.expanded} />],
                    ["Stopwords and punctuation removed; negation words such as “denies” and “no” kept", <Tokens key="f" items={e.final} tone="accent" />],
                    ["Bigrams (pairs of neighbouring terms), used by the uni+bigram representations", <Tokens key="b" items={e.bigrams} />],
                  ]}
                />
              </div>
            );
          }}
        </ReportSection>
      </Card>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Text representations" description={<span className="flex flex-wrap items-center gap-1.5">Bag of words counts terms; TF-IDF down-weights terms that appear in many notes. Fitted on training notes only <ScopeTag scope="train">Training notes</ScopeTag></span>}>
          <ReportSection<Repr> rid={rid} name="representations" missing={missing}>
            {(r) => (
              <DataTable
                caption="Text representations"
                dense
                rows={Object.entries(r)}
                rowKey={([k]) => k}
                columns={[
                  { key: "r", header: "Representation", cell: ([k]) => <span className="whitespace-nowrap">{repr(k)}</span> },
                  { key: "v", header: "Vocabulary", align: "right", cell: ([, v]) => int(v.vocabulary_size) },
                  { key: "b", header: "Of which bigrams", align: "right", cell: ([, v]) => int(v.n_bigrams) },
                  { key: "s", header: "Sparsity", headerTitle: "Share of zero entries in the document-term matrix", align: "right", cell: ([, v]) => pct(v.sparsity) },
                  { key: "m", header: "Terms per note", align: "right", cell: ([, v]) => num(v.mean_nonzero_per_document, 1) },
                ]}
              />
            )}
          </ReportSection>
        </Card>
        <Card title="Corpus" description={<span className="flex flex-wrap items-center gap-1.5">All synthetic notes in the experiment, so its vocabulary is larger than the training vocabulary <ScopeTag scope="report">All notes</ScopeTag></span>}>
          <ReportSection<Exploratory> rid={rid} name="exploratory" missing={missing}>
            {(e) => (
              <div className="space-y-3">
                <KeyValues
                  items={[
                    ["Notes", `${int(e.corpus.n_documents)} (${Object.entries(e.class_distribution).map(([k, v]) => `${humanize(k).toLowerCase()} ${int(v)}`).join(", ")})`],
                    ["Tokens", `${int(e.corpus.n_tokens)}, about ${num(e.corpus.mean_tokens_per_document, 1)} per note`],
                    ["Vocabulary", `${int(e.corpus.vocabulary_size)} words, ${int(e.corpus.n_bigram_types)} bigram types`],
                    ["Notes with negation / history / abbreviation / misspelling", ["has_negation", "has_history", "has_abbreviation", "has_misspelling"].map((k) => pct(e.phenomena_rates[k])).join(" / ")],
                    ["Vocabulary overlap between categories (Jaccard)", Object.entries(e.vocabulary_jaccard_overlap).map(([k, v]) => `${k.split("|").map((x) => humanize(x).toLowerCase()).join(" vs ")} ${num(v, 2)}`).join("; ")],
                  ]}
                />
                <p className="text-[12px] text-ink-3">A real clinical corpus would have tens of thousands of words; this one has a few hundred, which is why simple linear models do so well.</p>
              </div>
            )}
          </ReportSection>
        </Card>
      </div>
      <Card
        title="Most frequent terms"
        actions={<Segmented label="Show" name="nlp-gram" value={gram} onChange={setGram} options={[{ value: "uni", label: "Words" }, { value: "bi", label: "Bigrams" }]} />}
      >
        <ReportSection<Exploratory> rid={rid} name="exploratory" missing={missing}>
          {(e) => <RankedBars title={gram === "uni" ? "Most frequent words" : "Most frequent bigrams"} unit="occurrences" valueDigits={0} data={(gram === "uni" ? e.corpus.top_unigrams : e.corpus.top_bigrams).map(([t, n]) => ({ name: t, value: n }))} />}
        </ReportSection>
      </Card>
    </div>
  );
}

/* ---------------- report: multimodal ---------------- */

type Split = { n: number; prevalence: number; auroc: number | null; auprc: number | null };
type MM = Record<string, Record<string, Split | number>>;
const MM_SPLITS = [
  ["validation", "Validation, all rows"],
  ["test", "Test, all rows"],
  ["test_rows_with_note", "Test, rows with a recent note"],
  ["test_rows_without_note", "Test, rows without a note"],
] as const;
const MM_INPUTS: Record<string, string> = { structured: "Structured (vital signs and labs)", text: "Text only (recent note)", combined: "Combined" };

function Multimodal({ rid }: { rid: string | undefined }) {
  const [split, setSplit] = useState<(typeof MM_SPLITS)[number][0]>("test");
  const [metric, setMetric] = useState<"auprc" | "auroc">("auprc");
  const summary = useReportSection<{ caveat?: string; data?: { n_notes?: number; n_patients?: number } }>(rid, "summary").data?.data;
  return (
    <div className="space-y-4">
      {summary?.caveat && (
        <Notice tone="warn" icon={<Info className="size-4 text-risk-moderate" />} title="Not independent evidence">
          <span data-testid="multimodal-caveat">{summary.caveat}</span>
        </Notice>
      )}
      <ReportSection<MM> rid={rid} name="results" missing="No multimodal report is loaded. Run the bootstrap.">
        {(d) => {
          const inputs = Object.entries(d).filter(([, v]) => typeof v === "object" && v && "validation" in v);
          const cur = (v: MM[string]) => v[split] as Split | undefined;
          const prev = inputs.map(([, v]) => cur(v)?.prevalence).find((p) => p != null);
          return (
            <div className="space-y-4">
              <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
                <Card title="Structured, text or both?" description={<span className="flex flex-wrap items-center gap-1.5">Same rows, same labels, three input sets <ScopeTag scope={split === "validation" ? "validation" : "test"} /></span>}>
                  <div className="mb-3 flex flex-wrap gap-3">
                    <Field label="Rows">
                      {({ id }) => (
                        <Select id={id} value={split} onChange={(e) => setSplit(e.target.value as typeof split)} className="h-9 w-64" data-testid="mm-split">
                          {MM_SPLITS.map(([k, l]) => (
                            <option key={k} value={k}>
                              {l}
                            </option>
                          ))}
                        </Select>
                      )}
                    </Field>
                    <Segmented label="Metric" name="mm-metric" value={metric} onChange={setMetric} options={[{ value: "auprc", label: "AUPRC" }, { value: "auroc", label: "AUROC" }]} />
                  </div>
                  <RankedBars title={`${metric.toUpperCase()} by input set`} unit={metric.toUpperCase()} data={inputs.filter(([, v]) => cur(v)?.[metric] != null).map(([k, v]) => ({ name: MM_INPUTS[k] ?? humanize(k), value: cur(v)![metric]! }))} />
                  <p className="mt-1 text-[12px] text-ink-3">
                    {metric === "auprc" ? `No-skill AUPRC equals the prevalence, ${pct(prev ?? null)} for these rows.` : "AUROC 0.5 is chance."} Rows without a note give the text-only model nothing to read, so its score there is at chance by construction.
                  </p>
                </Card>
                <Card title="All results">
                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[520px] text-[12.5px]" data-testid="mm-table">
                      <caption className="sr-only">Multimodal results by input set and rows</caption>
                      <thead className="text-left text-ink-3">
                        <tr>
                          <th scope="col" className="border-b border-line py-1 font-medium">Rows</th>
                          {inputs.map(([k]) => (
                            <th key={k} scope="col" colSpan={2} className="border-b border-line py-1 text-center font-medium">
                              {humanize(k)}
                            </th>
                          ))}
                        </tr>
                        <tr className="text-[11px]">
                          <th scope="col" className="border-b border-line py-1 font-normal">
                            (n, prevalence)
                          </th>
                          {inputs.map(([k]) => (
                            <Fragment key={k}>
                              <th scope="col" className="border-b border-line py-1 text-right font-normal">
                                AUPRC
                              </th>
                              <th scope="col" className="border-b border-line py-1 text-right font-normal">
                                AUROC
                              </th>
                            </Fragment>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {MM_SPLITS.map(([s, l]) => {
                          const ref = inputs.map(([, v]) => v[s] as Split | undefined).find(Boolean);
                          return (
                            <tr key={s} className={cx("border-b border-line last:border-0", s === split && "bg-accent-soft/40")}>
                              <th scope="row" className="py-1 pr-2 text-left font-normal text-ink-2">
                                {l}
                                {ref && <span className="block text-[11px] text-ink-3">n {int(ref.n)}, {pct(ref.prevalence)}</span>}
                              </th>
                              {inputs.map(([k, v]) => {
                                const x = v[s] as Split | undefined;
                                return (
                                  <Fragment key={k}>
                                    <td className="py-1 text-right">
                                      <MetricValue value={x?.auprc} reason="not recorded" />
                                    </td>
                                    <td className="py-1 text-right">
                                      <MetricValue value={x?.auroc} reason="not recorded" />
                                    </td>
                                  </Fragment>
                                );
                              })}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </Card>
              </div>
              <p className="text-[12px] text-ink-3">
                Notes are generated from the same synthetic observations as the structured features{summary?.data?.n_notes ? ` (${int(summary.data.n_notes)} notes for ${summary.data.n_patients} patients)` : ""}, so the text is a noisy, partly redundant view of the same patient state. Whatever the differences between input sets, they are not evidence about real clinical notes.
              </p>
            </div>
          );
        }}
      </ReportSection>
    </div>
  );
}

export default function Nlp() {
  const [view, setView] = useViewParam(VIEWS, "analyze");
  const nlp = useReport("nlp");
  const mm = useReport("multimodal");
  const summary = useReportSection<{ data?: { n_notes?: number; split_sizes?: Record<string, number> }; limitations?: string[] }>(nlp.id, "summary").data?.data;
  return (
    <div className="space-y-5">
      <PageHeader title="Clinical NLP" description="Classify generated notes and extract concepts with negation and history. The PhysioNet data used here contains structured measurements only." />
      <ResearchBrief
        report={nlp.info}
        limitations={summary?.limitations}
        brief={{
          technique: "Normalisation, tokenisation, abbreviation expansion and stopword removal; bag-of-words or TF-IDF features; naive Bayes, logistic regression and linear SVM classifiers; rule-based concepts with negation and history.",
          data: summary?.data?.n_notes
            ? `${int(summary.data.n_notes)} template-generated synthetic notes from 27 template families, split by family (${Object.entries(summary.data.split_sizes ?? {}).map(([k, v]) => `${k} ${v}`).join(", ")}).`
            : "Template-generated synthetic notes.",
          use: "Analyse a synthetic note live, then compare configurations, inspect test results and errors, follow the pipeline, or open the multimodal experiment.",
          read: "Categories are note types, not diagnoses. Linear-model outputs are decision scores, not probabilities. High scores mostly show the templates are learnable.",
        }}
      />
      <Notice tone="warn" icon={<Info className="size-4 text-risk-moderate" />} title="Template corpus limitation">
        Models were trained and tested on notes produced by templates. High scores here mean the templates are learnable, not that the model understands clinical writing. Categories are note types, not diagnoses. Do not enter real notes.
      </Notice>
      <Tabs
        label="NLP views"
        value={view}
        onChange={setView}
        tabs={[
          { value: "analyze", label: "Analyse a note" },
          { value: "comparison", label: "Model comparison" },
          { value: "evaluation", label: "Test results" },
          { value: "pipeline", label: "Pipeline & corpus" },
          { value: "multimodal", label: "Multimodal" },
        ]}
      >
        {view === "analyze" && <Analyze onOpen={setView} />}
        {view === "comparison" && <Comparison rid={nlp.id} />}
        {view === "evaluation" && <Evaluation rid={nlp.id} />}
        {view === "pipeline" && <Pipeline rid={nlp.id} />}
        {view === "multimodal" && <Multimodal rid={mm.id} />}
      </Tabs>
    </div>
  );
}
