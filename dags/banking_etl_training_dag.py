"""Apache Airflow DAG orchestrating parallel PySpark cleaning, Gold feature engineering, and XGBoost training."""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from typing import Any

from airflow import DAG
from airflow.operators.python import PythonOperator

logger = logging.getLogger("airflow.lendingclub_etl_training")


def on_task_failure(context: dict[str, Any]) -> None:
    """Structured failure callback for alerting and incident diagnostics."""
    ti = context.get("task_instance")
    dag_id = context.get("dag").dag_id if context.get("dag") else "unknown"
    task_id = ti.task_id if ti else "unknown"
    execution_date = context.get("logical_date") or context.get("execution_date")
    exception = context.get("exception")
    logger.error(
        "AIRFLOW TASK FAILURE | dag=%s | task=%s | logical_date=%s | error=%s",
        dag_id,
        task_id,
        execution_date,
        repr(exception),
    )


def _task_verify_raw_dataset(**context: Any) -> dict[str, object]:
    from config.settings import get_settings

    cfg = get_settings()
    csv_path = cfg.resolve_path(cfg.local_data_dir) / "raw" / cfg.raw_csv_filename
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing raw LendingClub dataset at {csv_path}")
    return {"path": str(csv_path), "size_mb": round(csv_path.stat().st_size / (1024 * 1024), 2)}


def _task_bronze_ingestion(**context: Any) -> dict[str, int]:
    from config.settings import get_settings
    from src.etl.bronze_ingest import run_bronze_ingestion
    from src.etl.spark_session import build_spark_session

    cfg = get_settings()
    batch_id = context.get("run_id", "manual")
    spark = build_spark_session(cfg, app_name="Airflow-Bronze-Ingest")
    try:
        return run_bronze_ingestion(spark, settings=cfg, batch_id=str(batch_id))
    finally:
        spark.stop()


def _task_silver_cleaning(**context: Any) -> dict[str, int]:
    from config.settings import get_settings
    from src.etl.silver_transform import run_silver_transformation
    from src.etl.spark_session import build_spark_session

    cfg = get_settings()
    spark = build_spark_session(cfg, app_name="Airflow-Silver-Cleaning")
    try:
        return run_silver_transformation(spark, settings=cfg)
    finally:
        spark.stop()


def _task_gold_feature_engineering(**context: Any) -> int:
    from config.settings import get_settings
    from src.etl.gold_features import run_gold_feature_engineering
    from src.etl.spark_session import build_spark_session

    cfg = get_settings()
    spark = build_spark_session(cfg, app_name="Airflow-Gold-Features")
    try:
        return run_gold_feature_engineering(spark, settings=cfg)
    finally:
        spark.stop()


def _task_data_quality_checks(**context: Any) -> dict[str, int]:
    from config.settings import get_settings
    from src.etl.data_quality import validate_gold_features
    from src.etl.spark_session import build_spark_session

    cfg = get_settings()
    spark = build_spark_session(cfg, app_name="Airflow-Gold-Quality")
    try:
        return validate_gold_features(spark, settings=cfg)
    finally:
        spark.stop()


def _task_train_and_register(**context: Any) -> dict[str, Any]:
    from config.settings import get_settings
    from src.ml.train import train_and_evaluate

    cfg = get_settings()
    return train_and_evaluate(settings=cfg, register_model=True)


DEFAULT_ARGS: dict[str, Any] = {
    "owner": "data-ml-platform",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=3),
    "retry_exponential_backoff": True,
    "max_retry_delay": timedelta(minutes=15),
    "execution_timeout": timedelta(minutes=45),
    "on_failure_callback": on_task_failure,
}

with DAG(
    dag_id="lendingclub_pyspark_etl_and_training",
    description="Parallel PySpark cleaning of 2.26M LendingClub loans, Gold feature engineering, and XGBoost/MLflow training.",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["lendingclub", "pyspark", "xgboost", "shap"],
) as dag:
    verify_raw_dataset = PythonOperator(
        task_id="verify_raw_dataset",
        python_callable=_task_verify_raw_dataset,
    )

    bronze_ingestion = PythonOperator(
        task_id="bronze_ingestion",
        python_callable=_task_bronze_ingestion,
    )

    silver_parallel_cleaning = PythonOperator(
        task_id="silver_parallel_cleaning",
        python_callable=_task_silver_cleaning,
    )

    gold_feature_engineering = PythonOperator(
        task_id="gold_feature_engineering",
        python_callable=_task_gold_feature_engineering,
    )

    data_quality_checks = PythonOperator(
        task_id="data_quality_checks",
        python_callable=_task_data_quality_checks,
    )

    train_and_register_model = PythonOperator(
        task_id="train_and_register_model",
        python_callable=_task_train_and_register,
    )

    (
        verify_raw_dataset
        >> bronze_ingestion
        >> silver_parallel_cleaning
        >> gold_feature_engineering
        >> data_quality_checks
        >> train_and_register_model
    )
