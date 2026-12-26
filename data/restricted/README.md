# data/restricted/ — real patient data (never committed)

Everything in this folder except this README is excluded from Git by `.gitignore`.

- Only authorised project members place real data here, after reading and accepting the
  dataset's access terms. Confirm the PhysioNet/CinC 2019 licence and terms from the
  official PhysioNet page before downloading.
- Derived files (cleaned tables, feature matrices) count as restricted too, so store them
  under this folder (for example `data/restricted/processed/`), not in `data/synthetic/`.
- Do not copy restricted data into notebooks' outputs, reports, screenshots, issues or
  chat tools. Commit only aggregate statistics.
- In Phase 1 this folder holds no data. Tests marked `requires_restricted_data` are skipped
  when it is empty.
