"""Apache Airflow DAG for periodic batch loan approval scoring via FastAPI."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import logging
import os
from typing import Any
import urllib.request

from airflow import DAG
from airflow.operators.python import PythonOperator

from dags.banking_etl_training_dag import on_task_failure

logger = logging.getLogger("airflow.batch_loan_approval_scoring")


def _task_verify_gold_available(**context: Any) -> int:
    from config.settings import get_settings
    from src.ml.train import load_gold_dataframe

    cfg = get_settings()
    df = load_gold_dataframe(cfg)
    if df.empty:
        raise RuntimeError("Gold feature dataset is empty; cannot run batch scoring.")
    return int(len(df))


def _task_batch_score_recent_loans(**context: Any) -> dict[str, int]:
    import pandas as pd
    from config.settings import get_settings
    from src.ml.features import ALL_MODEL_FEATURES
    from src.ml.train import load_gold_dataframe

    cfg = get_settings()
    api_base_url = os.environ.get("API_BASE_URL", "http://api:8000").rstrip("/")
    df = load_gold_dataframe(cfg).tail(25)

    scored = 0
    decision_counts: dict[str, int] = {"APPROVED": 0, "MANUAL_REVIEW": 0, "REJECTED": 0}

    for idx, row in df.iterrows():
        payload: dict[str, Any] = {
            "application_id": f"BATCH-LC-{idx}",
        }
        for col in ALL_MODEL_FEATURES:
            val = row[col]
            if pd.isna(val):
                continue
            payload[col] = val.item() if hasattr(val, "item") else val

        req = urllib.request.Request(
            f"{api_base_url}/v1/loans/score",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        dec = str(result["decision"])
        decision_counts[dec] = decision_counts.get(dec, 0) + 1
        scored += 1

    logger.info("Batch scored %d loans via %s: %s", scored, api_base_url, decision_counts)
    return {"scored_count": scored, **decision_counts}


DEFAULT_ARGS: dict[str, Any] = {
    "owner": "credit-risk-ops",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=15),
    "on_failure_callback": on_task_failure,
}

with DAG(
    dag_id="batch_loan_approval_scoring",
    description="Scores latest Gold loan records through FastAPI and persists SHAP decisions to PostgreSQL.",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 1, 1),
    schedule="0 */6 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["lendingclub", "scoring", "shap", "fastapi"],
) as dag:
    verify_gold_available = PythonOperator(
        task_id="verify_gold_available",
        python_callable=_task_verify_gold_available,
    )

    batch_score_recent_loans = PythonOperator(
        task_id="batch_score_recent_loans",
        python_callable=_task_batch_score_recent_loans,
    )

    verify_gold_available >> batch_score_recent_loans
