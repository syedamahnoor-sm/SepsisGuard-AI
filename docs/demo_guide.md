# SepsisGuard AI: university demo guide

A 10–15 minute walkthrough of the local prototype. Everything shown is **synthetic**:
the app is an educational research prototype, not a medical device, and nothing on
screen is clinical evidence.

## Before the session (once)

Run these from the repository root. You need `uv` and Python 3.12, plus network access
for the one-off dependency installs.

```bash
uv sync                                                   # Python dependencies
uv run sepsis-synth api-bootstrap --data-dir outputs/app  # demo models, cohorts, reports (~3 min)
bash frontend/scripts/setup-node.sh                       # project-local Node.js (checksum-verified)
cd frontend && source scripts/env.sh && npm ci            # frontend dependencies
```

## Start the app

```bash
cd frontend && source scripts/env.sh
bash scripts/dev.sh            # backend on 127.0.0.1:8000 + Vite on 127.0.0.1:5173
# or, for a production build:
npm run build && bash scripts/dev.sh --preview   # preview on 127.0.0.1:4173
```

Open http://127.0.0.1:5173 (or :4173 for the preview build). Press Ctrl+C in that terminal to stop
both servers. Nothing listens on anything other than loopback.

## Suggested route

| Step | Page | What to show | Point to make |
|---|---|---|---|
| 1 | Landing (`/`) | Purpose, the six areas, the synthetic-data limitations box | No clinical claims; everything comes from the local backend |
| 2 | Overview (`/app`) | Key figures, served models with provenance status, experiments | Every number comes from `/api/v1/dashboard/summary`; empty states instead of invented values |
| 3 | Monitoring | **New session**: 10 patients, threshold 0.05. **Start**, then **Pause**, then **Step** 6 h | The backend owns the clock; only data at or before the simulated time is ever requested or drawn |
| 4 | Monitoring, patient panel | Select the highest-risk patient: risk trend with threshold and alert dots, vitals with gaps and the "now" line | Gaps mean "not measured", never interpolated; alerts follow threshold plus cooldown |
| 5 | Monitoring, alerts | **Acknowledge** an alert with a note | Stored locally; no notification is sent; alerts are model flags, not diagnoses |
| 6 | Risk prediction | **Fill synthetic example**, clear a field, **Predict**, then **Explain** | Blank fields go to the model as missing (never silently filled); one observation means limited context |
| 7 | Explainability | Global SHAP vs permutation importance; Individual tab; Risk trajectory | Contributions are in each model's output space (log-odds or probability), not percentage points; association, not causation |
| 8 | Model evaluation | Seven-algorithm comparison table, then test curves and calibration, then early warning; **Protocol & robustness** for tuning, the seed study and the signal study | Validation picks the model; the test split is used once; the choice depends on the seed (random forest 2 of 5 seeds, XGBoost 3 of 5); with no simulated pre-onset drift, test AUPRC falls from 0.81 to 0.71 (simulator property, not clinical evidence) |
| 9 | Clustering & PCA | Method comparison, cluster profiles, explained variance, PCA scatter | Unsupervised groups are not diagnoses; the scatter shows stored coordinates (PCA fitted on training patients, held-out patients projected); overlap there is the weak structure in another view |
| 10 | Anomaly detection | Score distribution (switch methods), then screen `SYN-00002` | An anomaly is an unusual reading, not sepsis; most injected artifacts sit below the threshold because they look ordinary |
| 11 | Clinical NLP | Analyse the example note; point at negated concepts and n-gram contributions | Decision scores are not probabilities; the corpus is template-generated |
| 12 | Settings / About | Theme switch, polling interval, local-only statement | Only display preferences are stored in the browser |

## If something goes wrong

* **"Backend unreachable" banner**: the backend is not running, or Settings → API base
  points elsewhere. Start `scripts/dev.sh` if needed. The API base is saved in the
  browser, so restarting does not reset it: click **Default** in Settings.
* **"Not available" panels**: the report or model was not built. Re-run `api-bootstrap`;
  the panel shows the backend's reason.
* **Slow first explanation**: the first global SHAP request for a model computes and
  caches the result. Later requests are served from the cache.

## Questions to expect

* *Is this trained on real patients?* No. The generator is hand-parameterised and every
  record is fictional. The metrics describe this synthetic data only.
* *Where do the PCA points come from?* From per-patient coordinates stored in the
  unsupervised report (since Phase 8.8). An older report without them shows "Not
  available" rather than invented points.
* *What moves the monitoring clock?* A running session accrues replay time; the page
  applies it with `POST /simulations/{id}/sync` on each poll (catching up after a gap, a
  bounded number of steps per call). Plain reads never change state, and a paused or
  completed session never moves.
* *Why does a single observation give "limited context"?* The models use causal
  temporal features such as rolling windows and time since the last value. With one row
  those features are mostly missing.
