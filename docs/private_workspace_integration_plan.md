# Private-workspace integration plan (proposal only)

Status: **not started**. Nothing has been copied, linked or transferred. Every step
below needs explicit human approval before it begins. This public workspace contains
only original code and synthetic data.

## 1. What would move

| Move | Do not move |
|---|---|
| `src/sepsis_synth/` (library, API), `tests/`, `frontend/src`, `frontend/e2e`, configs (`pyproject.toml`, `uv.lock`, `frontend/package*.json`, Vite/TS/ESLint configs), `docs/*.md`, `tools/` | `outputs/` (synthetic artifacts, SQLite, reports: regenerate instead), `frontend/.tools`, `node_modules`, `.venv`, `frontend/e2e/.data`, `test-results/`, screenshots (public evidence only) |

Transfer by a reviewed source archive or patch set, not by syncing directories, so that
no generated artifact or cache crosses over. Check the `uv.lock` and `package-lock.json`
hashes on arrival.

## 2. Order of work (each a separate, approved step)

1. **Code only, synthetic data.** Install in the private workspace, run the full suites
   (backend, frontend unit, browser) and the bootstrap. Results must match this phase's
   counts before going further.
2. **Data adapter, no model changes.** Map the private structured dataset onto the
   validated observation schema (`schema.py`). Run `validate` and keep its report.
   Structured data has no notes, so the NLP and multimodal parts stay synthetic-only and
   must stay labelled that way.
3. **Re-derive, don't reuse.** Retrain and re-select on the real split with the same
   leakage protections (patient-level split, training-only tuning and calibration,
   validation thresholds, a single test evaluation). No threshold, calibration or result
   from the synthetic runs carries over. Re-run the seed and signal studies' real-data
   counterpart (seeds only; signal strength is a simulator concept).
4. **Relabel the interface.** Every "synthetic" label, disclaimer and research brief
   needs a reviewed real-data wording. Clinical-use disclaimers stay.
5. **Privacy review before any server runs on real data.** Logs record method, path,
   status and timing only (no bodies), but patient identifiers appear in URL paths;
   decide whether to pseudonymise IDs or drop paths from logs. Keep loopback-only
   binding, the CORS allow-list, request-size limits and the no-`/docs`-in-production
   decision explicit.

## 3. Known gaps to close in the private workspace

- The integrity-hashed pickle loading is safe only for artifacts produced locally; keep
  the registry's provenance checks and never load models from elsewhere.
- Single-user, local SQLite. No authentication or authorisation: anyone with access to
  the machine's loopback can use the API. Real data requires access control first.
- Monitoring is a replay of stored records; it is not and must not become live
  monitoring without a separate clinical-safety process.
- GET-only API clients see a monitoring clock as of the last `POST /sync`.

## 4. Approvals needed

Separate approvals for: transferring code; connecting any real dataset; running any
server on real data; changing disclaimers; and any deployment (none is planned).
