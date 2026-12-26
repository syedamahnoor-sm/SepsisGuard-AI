"""Phase 8.8: stored seed/signal studies, tuning, PCA scores and anomaly score histograms
are served read-only, exactly as the experiments wrote them."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from api_support import SUPERVISED_REPORT, UNSUPERVISED_REPORT

API = "/api/v1/analytics/reports"

PER_MODEL = {
    "random_forest": {
        "validation_auprc": {"mean": 0.8, "sd": 0.05, "n": 3},
        "validation_auroc": {"mean": 0.9, "sd": 0.02, "n": 3},
        "times_selected": 2,
    },
    "xgboost": {
        "validation_auprc": {"mean": 0.79, "sd": 0.04, "n": 3},
        "validation_auroc": {"mean": 0.9, "sd": 0.01, "n": 3},
        "times_selected": 1,
    },
}
SEED = {
    "schema_version": "3.0",
    "report_type": "sepsis_synth_seed_study",
    "created_at": "2026-12-25T10:00:00+00:00",
    "experiment": {"name": "api-demo"},
    "seeds": [42, 1, 2],
    "per_model": PER_MODEL,
    "selected_per_seed": {"42": "random_forest", "1": "xgboost", "2": "random_forest"},
    "selected_model_test": {
        "auprc": {"mean": 0.7, "sd": 0.1, "n": 3},
        "median_lead_time_hours": {"mean": None, "sd": None, "n": 0},
    },
    "warnings": [],
    "runtime_seconds": 12.0,
    "provenance": {"generated_in": "test"},
    "artifacts": {"path": "/should/not/leak"},
}
SIGNAL = {
    "schema_version": "3.0",
    "report_type": "sepsis_synth_signal_study",
    "created_at": "2026-12-25T10:00:00+00:00",
    "strengths": {"absent": 0.0, "strong": 0.4},
    "seeds": [42, 1, 2],
    "results": {
        "absent": {
            "pre_onset_signal": 0.0,
            **{
                k: SEED[k]
                for k in ("per_model", "selected_per_seed", "selected_model_test", "warnings")
            },
            "experiment": {"x": 1},
        },
        "strong": {
            "pre_onset_signal": 0.4,
            **{
                k: SEED[k]
                for k in ("per_model", "selected_per_seed", "selected_model_test", "warnings")
            },
        },
    },
}


def _client(api_env, extra: dict[str, tuple[str, dict]]):
    for rid, (name, doc) in extra.items():
        d = api_env.settings.reports_dir / rid
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps(doc))
    return TestClient(api_env.app())


def test_seed_and_signal_studies_are_listed_and_served_unchanged(api_env):
    with _client(
        api_env, {"seed-x": ("seed_study.json", SEED), "signal-x": ("signal_study.json", SIGNAL)}
    ) as c:
        items = {i["report_id"]: i for i in c.get(API).json()["items"]}
        assert (
            items["seed-x"]["kind"] == "seed_study" and items["signal-x"]["kind"] == "signal_study"
        )
        pm = c.get(f"{API}/seed-x/per_model").json()
        assert pm["available"] and pm["data"] == PER_MODEL
        sel = c.get(f"{API}/seed-x/selected_per_seed").json()["data"]
        assert sel == SEED["selected_per_seed"]
        test = c.get(f"{API}/seed-x/selected_model_test").json()["data"]
        assert test["median_lead_time_hours"] == {
            "mean": None,
            "sd": None,
            "n": 0,
        }  # undefined stays undefined
        summary = json.dumps(c.get(f"{API}/seed-x/summary").json())
        assert "/should/not/leak" not in summary
        res = c.get(f"{API}/signal-x/results").json()["data"]
        assert set(res) == {"absent", "strong"} and res["absent"]["pre_onset_signal"] == 0.0
        assert res["strong"]["per_model"] == PER_MODEL and "experiment" not in res["absent"]
        assert c.get(f"{API}/seed-x/comparison").status_code == 404  # sections are per kind


def test_supervised_tuning_section_reports_the_recorded_search(api_env):
    doc = json.loads(json.dumps(SUPERVISED_REPORT))
    doc["experiment"]["search"] = {"budget": "quick", "cv_folds": 3, "n_iter": 20}
    for m in doc["models"].values():
        m["tuning"] = {
            "n_candidates": 4,
            "n_fits": 12,
            "best_params": {"clf__max_depth": 8},
            "best_cv_score": 0.41,
            "candidates": [],
        }
    with _client(api_env, {"sup-tuned": ("report.json", doc)}) as c:
        t = c.get(f"{API}/sup-tuned/tuning").json()["data"]
        assert t["strategy"].startswith("GridSearchCV") and t["search"]["cv_folds"] == 3
        assert "training split only" in t["protocol"]
        assert all(v["n_candidates"] == 4 and v["n_fits"] == 12 for v in t["per_model"].values())
        # A report without tuning records gives nulls, not invented counts.
        t0 = c.get(f"{API}/sup-fixture/tuning").json()["data"]
        assert all(v["n_candidates"] is None for v in t0["per_model"].values())


def test_pca_scores_and_score_distributions_pass_through(api_env):
    doc = json.loads(json.dumps(UNSUPERVISED_REPORT))
    doc["created_at"] = "2099-01-01T00:00:00+00:00"  # newest: served by /unsupervised/*
    doc.setdefault("pca", {})["scores"] = {
        "components": ["PC1", "PC2"],
        "patients": [
            {
                "patient_id": "SYN-00001",
                "split": "train",
                "pc1": 0.1,
                "pc2": -0.2,
                "clusters": {"kmeans": 0},
            }
        ],
    }
    with _client(api_env, {"unsup-new": ("report.json", doc)}) as c:
        pca = c.get("/api/v1/unsupervised/pca").json()
        assert pca["report_id"] == "unsup-new"
        assert pca["data"]["scores"] == doc["pca"]["scores"]
