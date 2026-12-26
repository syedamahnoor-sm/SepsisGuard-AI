import json

from fastapi.testclient import TestClient

from sepsis_synth.api.app import create_app
from sepsis_synth.api.config import Settings


def test_physionet_aggregate_route_excludes_private_payload(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    report = {
        "validation": {
            "Random Forest": {
                "status": "evaluated",
                "best": {
                    "metrics": {
                        "auprc": 0.11,
                        "auroc": 0.73,
                        "f1": 0.15,
                        "patient_id": "private-patient",
                    }
                },
            },
            "XGBoost": {"status": "blocked", "reason": "private/installation/path"},
        },
        "raw_records": [{"patient_id": "private-patient"}],
    }
    (reports / "physionet_supervised.json").write_text(json.dumps(report), encoding="utf-8")
    settings = Settings(data_dir=tmp_path / "app", physionet_report_dir=reports)
    with TestClient(create_app(settings), base_url="http://localhost") as client:
        response = client.get("/api/v1/research/physionet")
        assert response.status_code == 200
        result = response.json()
        assert result["validation"][0]["auprc"] == 0.11
        assert result["validation"][1]["status"] == "blocked"
        assert result["clusters"] == []
        assert "private" not in response.text
        assert client.get("/api/v1/models").json()["total"] == 0
