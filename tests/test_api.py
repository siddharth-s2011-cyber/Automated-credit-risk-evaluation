from __future__ import annotations

from fastapi.testclient import TestClient

from config.settings import Settings
from src.api.database import configure_database, init_db
from src.api.main import create_app
from src.ml.train import train_and_evaluate
from tests.test_ml_pipeline import _make_synthetic_lendingclub_gold


def test_api_loan_approval_shap_and_audit_history(tmp_path):
    gold_df = _make_synthetic_lendingclub_gold(180)
    artifacts_dir = tmp_path / "artifacts"
    mlflow_db = tmp_path / "mlflow.db"
    db_path = tmp_path / "test_decisions.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    cfg = Settings(
        model_artifacts_dir=str(artifacts_dir),
        mlflow_tracking_uri=f"sqlite:///{mlflow_db.as_posix()}",
        mlflow_experiment_name="pytest-api",
        database_url=db_url,
    )
    train_and_evaluate(gold_df=gold_df, settings=cfg, register_model=False)

    configure_database(db_url)
    init_db()
    app = create_app(settings=cfg)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"

        payload = {
            "application_id": "LC-TEST-9001",
            "loan_amnt": 15000.0,
            "term_months": 36,
            "int_rate": 16.5,
            "grade": "C",
            "sub_grade": "C4",
            "annual_inc": 55000.0,
            "dti": 28.0,
            "fico_score": 660.0,
            "revol_util": 75.0,
        }
        resp = client.post("/v1/loans/score", json=payload)
        assert resp.status_code == 201
        data = resp.json()
        assert data["decision"] in {"APPROVED", "MANUAL_REVIEW", "REJECTED"}
        assert isinstance(data["approved"], bool)
        assert len(data["explanation"]["summary_reason"]) > 10
        assert len(data["explanation"]["top_factors"]) == 8

        pred_id = data["prediction_id"]
        assert client.get(f"/v1/predictions/{pred_id}").status_code == 200
        assert client.get("/v1/analytics/summary").json()["total_predictions"] == 1
        assert client.get("/v1/analytics/benchmark").json()["available"] is True
