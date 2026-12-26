"""Dashboard summary: every number is computed from stored or revealed data.

Risk distribution and recent observations come from a simulation session (the requested
one, else the most recently updated one), so they respect the session clock. When there
is no session, those fields are ``null`` with a reason - nothing is estimated.
"""

from __future__ import annotations

from typing import Any

from sepsis_synth.api.errors import NotFoundError


def summary(state, session_id: str | None, model_id: str | None) -> dict[str, Any]:
    st = state
    prefs = st.storage.get_preferences()
    models = [e.summary() for e in st.registry.entries()]
    selected = model_id or prefs.get("selected_model_id") or st.registry.default_model_id()
    sessions, n_sessions = st.storage.list_sessions(1, 0)
    sid = session_id or (sessions[0]["session_id"] if sessions else None)
    session = None
    if sid is not None:
        try:
            session = st.simulation.state(sid)
        except NotFoundError:
            if session_id is not None:
                raise
    first, n_cohorts = st.storage.list_cohorts(1, 0)
    default_cohort = (
        st.storage.get_cohort(prefs["default_cohort_id"])
        if prefs.get("default_cohort_id")
        else (first[0] if first else None)
    )
    if session is not None:
        cats: dict[str, int] = {}
        recent = []
        for p in session["patients"]:
            lp = p["latest_prediction"]
            cats[lp["risk_category"] if lp else "not_yet_observed"] = (
                cats.get(lp["risk_category"] if lp else "not_yet_observed", 0) + 1
            )
            if p["latest_observation"]:
                recent.append({"patient_id": p["patient_id"], **p["latest_observation"]})
        risk = {
            "source": f"simulation {session['session_id']} at {session['current_time']}",
            "counts": cats,
            "n_patients": len(session["patients"]),
        }
        recent.sort(key=lambda r: r["timestamp"], reverse=True)
    else:
        risk = None
        recent = None
    performance = []
    for e in st.registry.entries():
        vm = (e.metadata or {}).get("validation_metrics")
        performance.append(
            {
                "model_id": e.model_id,
                "algorithm": e.algorithm,
                "validation_metrics": {
                    k: vm.get(k)
                    for k in ("auroc", "auprc", "precision", "recall", "brier", "threshold")
                }
                if vm
                else None,
                "source": "metadata recorded at training (validation split)" if vm else None,
            }
        )
    reports = st.reports.list()
    return {
        "health": st.readiness(),
        "patients": {
            "n_cohorts": n_cohorts,
            "default_cohort": None
            if default_cohort is None
            else {
                k: default_cohort[k] for k in ("cohort_id", "name", "n_patients", "n_observations")
            },
            "n_patients_in_session": len(session["patients"]) if session else None,
        },
        "risk_distribution": risk,
        "risk_distribution_reason": None
        if session
        else "no simulation session exists; create one with POST /api/v1/simulations",
        "alerts": st.storage.alert_counts(session["session_id"] if session else None),
        "alerts_all_sessions": st.storage.alert_counts(None),
        "models": models,
        "selected_model_id": selected,
        "session": None
        if session is None
        else {
            k: session[k]
            for k in ("session_id", "status", "current_time", "progress", "alert_policy")
        },
        "n_sessions": n_sessions,
        "recent_observations": recent[:10] if recent is not None else None,
        "performance": performance,
        "experiments": {
            kind: [r["report_id"] for r in reports if r["kind"] == kind]
            for kind in (
                "supervised",
                "unsupervised",
                "nlp",
                "multimodal",
                "explainability",
                "seed_study",
                "signal_study",
            )
        },
        "disclaimer": "Educational prototype on synthetic data only; not clinically "
        "validated; model alerts are not diagnoses.",
    }
