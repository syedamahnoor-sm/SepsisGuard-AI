# Frontend integration guide (Phase 8)

The Phase 7 backend is a **local-only, synthetic-data** FastAPI service. Nothing here is
clinically validated: probabilities are model outputs, alerts are *model risk alerts* and
not diagnoses, and no endpoint gives treatment advice. Show that disclaimer on every view
(every response carries a `disclaimer` field you can render).

## Start the backend

```bash
uv sync                                                   # once
uv run sepsis-synth api-bootstrap --data-dir outputs/app  # once (~3 min measured; the model stage alone took 28 s)
uv run sepsis-synth serve --data-dir outputs/app          # http://127.0.0.1:8000
```

* Swagger UI: `http://127.0.0.1:8000/docs`; OpenAPI JSON: `/api/v1/openapi.json`
  (also exported to `docs/openapi.json` with `uv run sepsis-synth export-openapi`).
* CORS allows only `http://localhost:5173` and `http://127.0.0.1:5173` (Vite defaults).
  Change with `SEPSIS_API_CORS_ORIGINS="http://localhost:3000"` (explicit origins only;
  `*` is refused).
* There is **no authentication**. The server refuses to bind to anything but loopback.
* Requests whose `Host` is not `127.0.0.1`, `localhost` or `::1` get `400 invalid_host`
  (DNS-rebinding protection). A Vite dev proxy to `http://127.0.0.1:8000` sends a loopback
  `Host` either way. To use another local host name, add it with `SEPSIS_API_ALLOWED_HOSTS`.

## Conventions

| Topic | Contract |
|---|---|
| Base path | `/api/v1` |
| Errors | `{"error": {"code", "message", "details", "request_id"}}`; switch on `code`, show `message` |
| Request ID | Send `X-Request-ID` (`[A-Za-z0-9._-]{1,64}`) to correlate; it is echoed back |
| Pagination | `?limit=` (1..200, default 50) `&offset=`; responses `{total, limit, offset, items}` |
| Timestamps | ISO 8601; naive = UTC-free simulation time; offsets are converted to UTC |
| Missing values | Every signal key is required on an observation; send `null` for "not measured" |
| Long work | `202 Accepted` + `{"job_id", "status_url"}`; poll `GET /api/v1/jobs/{job_id}` |
| Availability | Analytics return `available: false` + `reason` instead of empty/zero data |

Status codes you should handle: `404` unknown ID, `409` state conflict (e.g. stepping a
completed simulation), `413` a limit was exceeded, `422` validation (details list the
offending fields/checks), `429` capacity (sessions, job queue), `503` model/artifact
unavailable (e.g. integrity failure, provenance cannot be verified).

## Identifiers

* `model_id`: registry directory name, `^[a-z0-9][a-z0-9_-]{0,63}$` (demo: `lr-demo`,
  `rf-demo`, `xgb-demo`, `knn-demo`). List with `GET /models`.
* `cohort_id`: `coh-` + 12 hex; `session_id`: `sim-` + 16 hex; `job_id`: `job-` + 16 hex.
* `patient_id`: `SYN-NNNNN` (synthetic). The same ID exists in several cohorts, so always
  pass `cohort_id` (or rely on the `default_cohort_id` preference).

## Output spaces (explanations)

`explained_output` tells you the unit of every contribution: `log_odds` (logistic
regression, XGBoost), `decision_score` (SVM) or `probability` (random forest, decision
tree, HGB, KNN). **Do not label log-odds contributions as percentage points.** Plot them
on their own axis titled with the output space; use `prediction.calibrated_probability` for
the headline risk. `api.units_note` repeats this.

## Typical screens and calls (all verified against the running server)

```bash
B=http://127.0.0.1:8000/api/v1

# Status bar
curl -s $B/health                 # {"status":"ok",...}  (process alive)
curl -s $B/ready                  # 200 ready/degraded, 503 not_ready (no usable model)

# Model picker
curl -s $B/models                 # provenance_status: verified | unverifiable | failed
curl -s $B/models/xgb-demo        # feature schema, training summary, provenance checks
curl -s -X PUT $B/preferences -H 'Content-Type: application/json' \
     -d '{"selected_model_id":"xgb-demo"}'

# Limits and accepted input ranges (drive form validation from these)
curl -s $B/limits                 # {"limits": {...13 caps...}, "valid_ranges": {"heart_rate": [20, 250], ...}}

# Patient list and chart
curl -s "$B/patients?limit=20"                         # default cohort
curl -s "$B/patients?q=0001&min_age=30&max_age=80"     # ID substring + age filters (422 if min > max)
curl -s "$B/patients/SYN-00001"                        # retrospective{} is ground truth only
curl -s "$B/patients/SYN-00001/observations?limit=48"  # no labels unless include_labels=true

# Monitoring simulation (REST; poll every 1-2 s while running)
COH=$(curl -s $B/preferences | python3 -c 'import json,sys;print(json.load(sys.stdin)["default_cohort_id"])')
SID=$(curl -s -X POST $B/simulations -H 'Content-Type: application/json' \
      -d "{\"cohort_id\":\"$COH\",\"n_patients\":5,\"cooldown_hours\":6}" \
      | python3 -c 'import json,sys;print(json.load(sys.stdin)["session_id"])')
curl -s -X POST $B/simulations/$SID/step -H 'Content-Type: application/json' -d '{"steps":6}'
curl -s -X POST $B/simulations/$SID/start          # clock runs; reads never advance it
curl -s -X POST $B/simulations/$SID/sync           # apply elapsed steps (poll this while running)
curl -s $B/simulations/$SID                        # side-effect-free read; clock.pending_steps
curl -s -X PUT $B/simulations/$SID/speed -H 'Content-Type: application/json' -d '{"speed":4}'
curl -s -X POST $B/simulations/$SID/pause
curl -s "$B/simulations/$SID/patients/SYN-00001/risk"          # risk series up to now
curl -s "$B/simulations/$SID/patients/SYN-00001/observations"  # revealed rows only
curl -s -X POST "$B/simulations/$SID/patients/SYN-00001/explain"
curl -s -X POST $B/simulations/$SID/reset

# Alerts panel
curl -s "$B/alerts?session_id=$SID&acknowledged=false&limit=20"
curl -s -X POST $B/alerts/1/acknowledge -H 'Content-Type: application/json' -d '{"note":"seen"}'

# Dashboard
curl -s "$B/dashboard/summary?session_id=$SID"

# Ad-hoc prediction from a history (e.g. a form)
curl -s -X POST $B/predict/history -H 'Content-Type: application/json' -d '{
  "model_id": "xgb-demo", "patient_id": "SYN-00001", "output": "all",
  "observations": [
    {"timestamp":"2025-01-01T00:00:00","age":80,"heart_rate":87,"oxygen_saturation":97,
     "temperature":36.4,"systolic_bp":128,"diastolic_bp":80,"respiratory_rate":21,
     "wbc_count":null,"lactate":null,"mean_arterial_pressure":96},
    {"timestamp":"2025-01-01T01:00:00","age":80,"heart_rate":92,"oxygen_saturation":96,
     "temperature":36.9,"systolic_bp":121,"diastolic_bp":77,"respiratory_rate":22,
     "wbc_count":null,"lactate":null,"mean_arterial_pressure":92}]}'
# POST /predict with {"observation": {...}} answers too, but result.history.type is
# "single_observation" and a warning explains why that is less reliable: show it.

# Explanations
curl -s $B/explain/global/xgb-demo                  # cached; KNN/SVM -> 202 + job
curl -s $B/jobs/job-0123456789abcdef                # pending/running/completed/failed/cancelled

# Notes (synthetic template text only)
curl -s -X POST $B/nlp/classify -H 'Content-Type: application/json' -d '{"text":"febrile, rigors"}'
curl -s -X POST $B/nlp/concepts -H 'Content-Type: application/json' -d '{"text":"No fever."}'

# Analytics (charts)
curl -s $B/analytics/reports                                    # inventory + sections
curl -s $B/analytics/reports/supervised-demo/comparison         # table {columns, rows}
curl -s $B/analytics/reports/supervised-demo/confusion_matrix   # {labels, matrix}
curl -s $B/analytics/reports/supervised-demo/calibration        # reliability bins
curl -s $B/analytics/models/xgb-demo/curves                     # ROC/PR points (<= 200)
curl -s $B/unsupervised/clustering                              # saved Phase 4 results
curl -s -X POST $B/anomaly/score -H 'Content-Type: application/json' -d @history.json
```

## Simulation workflow

1. `POST /simulations` creates a **paused** session; nothing is revealed (`current_time`
   is `null`).
2. `POST /step {"steps": n}` reveals `n x step_hours` simulated hours (at most 24 per
   call). Or `POST /start`: while `running`, simulated time accrues at elapsed seconds x
   `speed` (simulated hours per second). Since Phase 8.8 **reads never advance the
   clock**: `GET` returns the state as of the last change and reports
   `clock: {pending_steps, sync_required}`. Poll `POST /simulations/{id}/sync`, which
   applies the elapsed steps (at most `max_steps_per_request`, default 24, per call) and
   returns the same state body; stop polling when `status` is `completed`. Concurrent or
   repeated syncs apply each step once (per-session lock; alerts and the new clock are
   written in one transaction). `pause`, `resume`, `step` and speed changes apply elapsed
   steps first, as before.
3. Every view of a session (state, observations, risk, explanations, dashboard) is cut
   at `current_time`. Future observations are never returned.
4. Alerts are created as the clock passes them, using the shared `AlertPolicy`
   (threshold + per-patient cooldown) and stored in SQLite. Acknowledging is idempotent.
5. `reset` rewinds and deletes the session's alerts; `DELETE` removes the session. A
   server restart pauses running sessions.

Patient `status` in the state is `not_started`, `active` or `record_ended` (the
synthetic record stopped before `current_time`).

## Phase 8 backend changes (0.7.0 → 0.8.0, no breaking changes)

* `GET /api/v1/limits`: the public request limits plus `valid_ranges` for observation
  fields, so the UI validates with the backend's own numbers.
* `GET /api/v1/patients`: optional `q` (patient-ID substring), `min_age`, `max_age`.
* Jobs: a timed-out or cancelled job **keeps its worker slot until its thread actually
  finishes**. `Job.still_executing` is `true` while that is the case, and a new job with
  the same key gets `429` instead of running twice. The UI shows this as "the server is
  still finishing the work and it keeps its job slot".
* Global explanation cache: concurrent first requests for the same model are
  single-flighted (computed once). Cache files are written through unique temporary
  names, which fixes a `500 FileNotFoundError` race found by the browser tests.
* The demo supervised report compares all seven algorithms.

## Implemented frontend (`frontend/`)

The guidance below was the plan. The implementation follows it: see the README section
*Phase 8: React frontend* and `docs/demo_guide.md`.

## Suggested Phase 8 architecture

* **Stack:** Vite + React + TypeScript; generate types from `docs/openapi.json`
  (e.g. `openapi-typescript`) so request/response shapes stay in sync.
* **Data layer:** a single `apiClient` that sets `X-Request-ID`, parses the error envelope
  into a typed error, and maps `202` responses to a job poller; TanStack Query for caching
  and polling (`refetchInterval` while a session is `running`).
* **Views:** status bar (health/ready), model picker (with provenance badge), patient
  list, patient chart (vitals + risk line + alert markers + threshold line), alerts panel
  (filter, acknowledge), explanation panel (waterfall of top contributions in the stated
  output space; group bars), analytics pages (tables, confusion matrix, calibration, ROC/PR
  from `/analytics/models/{id}/curves`), NLP playground (with the template warning).
* **Rules for the UI:** render `available: false` reasons instead of empty charts; never
  derive values the API did not return; keep retrospective outcomes visually separate
  and off by default; always show the synthetic-data disclaimer.
