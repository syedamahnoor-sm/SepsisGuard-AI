import { PhysioNetLink } from "../components/research/PhysioNet";

import { Link } from "react-router";

import { useHealth, useModels, useReports } from "../api/hooks";
import { Card, KeyValues, Notice, PageHeader } from "../components/ui/primitives";

const STACK: [string, string][] = [
  ["Simulation & ML", "Python 3.12 · NumPy · pandas · scikit-learn · XGBoost · SciPy"],
  ["Explainability", "SHAP (linear, tree and permutation explainers)"],
  ["Backend", "FastAPI · Pydantic · Uvicorn · SQLite (local file)"],
  ["Frontend", "React · TypeScript · Vite · Tailwind CSS · React Router · TanStack Query · Recharts · Lucide icons"],
  ["Testing", "pytest · Ruff · Vitest · Testing Library · Playwright (headless Chromium)"],
];

export default function About() {
  const health = useHealth();
  const models = useModels();
  const reports = useReports();
  return (
    <div className="space-y-5">
      <PageHeader title="About SepsisGuard AI" description="An educational research prototype for studying early-warning models using simulated patients and separate aggregate PhysioNet research." />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Overview">
          <div className="space-y-2 text-[13px] leading-relaxed text-ink-2">
            <p>
              SepsisGuard AI combines a synthetic patient simulator, leakage-safe feature engineering, seven supervised algorithms, calibration, early-warning evaluation, explainable AI, clinical-style NLP and unsupervised learning, served by a local API and explored through this interface.
            </p>
            <p>
              Its purpose is teaching and methodological experimentation: showing how design choices such as patient-level splitting, threshold selection or calibration change what a model appears to achieve.
            </p>
          </div>
        </Card>
        <Card title="Versions">
          <KeyValues
            items={[
              ["Frontend", __APP_VERSION__],
              ["Backend package", health.data?.version ?? (health.error ? "unreachable" : "…")],
              ["Served models", models.data ? `${models.data.items.filter((m) => m.status === "available").length} available of ${models.data.total}` : "—"],
              ["Experiment reports", reports.data ? String(reports.data.total) : "—"],
              ["Report schemas supported", reports.data?.supported_schema_versions.join(", ") ?? "—"],
            ]}
          />
        </Card>
      </div>
      <Card title="Technology">
        <KeyValues items={STACK} />
      </Card>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Provenance">
          <ul className="list-disc space-y-1.5 pl-5 text-[13px] text-ink-2">
            <li>All code is original to this project; interactive patient data is produced by the simulator. Structured PhysioNet research is shown as aggregate results.</li>
            <li><PhysioNetLink /></li>
            <li>Every served model artifact records its training configuration, random seeds, library versions and hashes of its training split and explanation background. See the model evaluation page for each artifact's provenance status.</li>
            <li>
              Methods are described on the <Link to="/app/methodology" className="text-accent hover:underline">methodology</Link> page.
            </li>
          </ul>
        </Card>
        <Card title="Local-only operation">
          <ul className="list-disc space-y-1.5 pl-5 text-[13px] text-ink-2">
            <li>The backend and this interface run on localhost only. The development server binds to 127.0.0.1.</li>
            <li>No analytics, tracking, remote fonts, CDNs or third-party requests. Everything is served from this machine.</li>
            <li>The browser stores only display preferences; patient data stays in the local backend database.</li>
          </ul>
        </Card>
      </div>
      <Notice tone="warn" title="Limitations">
        Not a medical device, not clinically validated, and not for diagnosis, treatment or triage. Interactive model results describe behaviour on a hand-parameterised generator. Notes are template-generated, and the NLP models must not be given real clinical text.
      </Notice>
    </div>
  );
}
