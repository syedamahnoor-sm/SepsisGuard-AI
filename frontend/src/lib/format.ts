/** Formatting helpers. Missing values render as an explicit dash, never as 0. */

export const DASH = "—";

export function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/** A probability shown as a percentage of probability (e.g. 0.211 -> "21.1%"). */
export function pct(p: number | null | undefined, digits = 1): string {
  return isNum(p) ? `${(p * 100).toFixed(digits)}%` : DASH;
}

export function num(v: number | null | undefined, digits = 2): string {
  if (!isNum(v)) return DASH;
  return Math.abs(v) >= 1000 ? v.toLocaleString("en-GB", { maximumFractionDigits: 0 }) : v.toFixed(digits);
}

/** Signed value in the model's own units (log-odds, decision score or probability). */
export function signed(v: number | null | undefined, digits = 3): string {
  if (!isNum(v)) return DASH;
  return `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(digits)}`;
}

export function int(v: number | null | undefined): string {
  return isNum(v) ? Math.round(v).toLocaleString("en-GB") : DASH;
}

/** Simulation timestamps are naive (no time zone): show them exactly as given. */
export function simTime(iso: string | null | undefined): string {
  if (!iso) return DASH;
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(iso);
  if (!m) return iso;
  return `${m[3]}/${m[2]} ${m[4]}:${m[5]}`;
}

export function simTimeLong(iso: string | null | undefined): string {
  if (!iso) return DASH;
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(iso);
  return m ? `${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]}` : iso;
}

/** Wall-clock server timestamps (with offset) in the viewer's locale. */
export function wallTime(iso: string | null | undefined): string {
  if (!iso) return DASH;
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
}

export function hoursBetween(a: string, b: string): number {
  return (Date.parse(b + (b.endsWith("Z") ? "" : "Z")) - Date.parse(a + (a.endsWith("Z") ? "" : "Z"))) / 3_600_000;
}

const ACRONYMS: Record<string, string> = {
  nlp: "NLP", shap: "SHAP", pca: "PCA", iqr: "IQR", lof: "LOF", knn: "KNN", svm: "SVM", gmm: "GMM",
  auroc: "AUROC", auprc: "AUPRC", bow: "BoW", tfidf: "TF-IDF", nb: "NB", id: "ID", cv: "CV", wbc: "WBC", bp: "BP", ari: "ARI",
};

/** snake_case / identifier -> "Sentence case", keeping known acronyms upper-case. */
export function humanize(s: string | null | undefined): string {
  if (!s) return DASH;
  const words = s.replace(/[_|]+/g, " ").replace(/\s+/g, " ").trim().split(" ");
  const out = words.map((w) => ACRONYMS[w.toLowerCase()] ?? w).join(" ");
  return out.charAt(0).toUpperCase() + out.slice(1);
}

export const ALGORITHM_LABELS: Record<string, string> = {
  logistic_regression: "Logistic regression",
  knn: "K-nearest neighbours",
  decision_tree: "Decision tree",
  svm: "SVM (RBF)",
  random_forest: "Random forest",
  hist_gradient_boosting: "Histogram gradient boosting",
  xgboost: "XGBoost",
};

export const algorithmLabel = (a: string | null | undefined) => (a ? ALGORITHM_LABELS[a] ?? humanize(a) : DASH);

/** The output space a contribution is measured in, as a unit label (never "percentage points"). */
export function outputSpaceLabel(space: string | null | undefined): string {
  switch (space) {
    case "log_odds":
      return "log-odds";
    case "calibrated_log_odds":
      return "calibrated log-odds";
    case "decision_score":
      return "decision-score units";
    case "probability":
      return "probability units (0–1 scale)";
    default:
      return space ? humanize(space) : "model output units";
  }
}

export function shortHash(h: string | null | undefined, n = 12): string {
  return h ? h.slice(0, n) : DASH;
}
