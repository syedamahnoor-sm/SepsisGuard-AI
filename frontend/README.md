# frontend/ (planned, Phase 8)

Not scaffolded in Phase 1. Planned stack: **React + TypeScript + Vite**, consuming the
FastAPI backend over JSON. Charts: Recharts (or similar lightweight lib). No heavy UI framework.

Planned views:
1. Patient timeline: vitals/labs over ICU hours with the hourly risk score.
2. Alert view: threshold crossings, with lead time relative to the label (synthetic demo data).
3. Explanation panel: top SHAP contributions for the selected prediction.
4. Model comparison: metrics table, PR/ROC curves and confusion matrices from saved runs.

Every screen must show the "educational research prototype, not a medical device" disclaimer.

Prerequisite: Node.js LTS inside WSL (currently only the Windows Node install is present,
and using it across `/mnt/c` is slow and error-prone). Installing it needs approval.
