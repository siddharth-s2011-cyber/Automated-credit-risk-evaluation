from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Path(__file__).resolve().parent.parent
    local_data_dir: str = "data"
    raw_csv_filename: str = "accepted_2007_to_2018Q4.csv"
    model_artifacts_dir: str = "artifacts/models"

    # Spark settings
    spark_app_name: str = "LendingClubLoanApprovalETL"
    spark_master: str = "local[*]"
    spark_driver_memory: str = "3g"
    spark_shuffle_partitions: str = "16"

    # MLflow settings
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment_name: str = "lendingclub-loan-approval"
    mlflow_registered_model_name: str = "lendingclub-xgboost-approval"
    max_train_rows: int = 400_000
    max_test_rows: int = 150_000

    # Database settings (SQLite locally, PostgreSQL in Docker)
    database_url: str = "sqlite:///./loan_decisions.db"

    # FastAPI & Loan Approval Policy Thresholds (aligned with F1-optimal threshold ~0.51)
    api_title: str = "LendingClub Explainable Loan Approval API"
    api_version: str = "1.0.0"
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"
    risk_threshold_low: float = 0.28      # < 28% => APPROVED (LOW risk)
    risk_threshold_medium: float = 0.52   # 28%-52% => MANUAL_REVIEW (MEDIUM risk)
    risk_threshold_high: float = 0.70     # 52%-70% => REJECTED (HIGH), >= 70% => REJECTED (CRITICAL)

    def resolve_path(self, relative_or_abs: str) -> Path:
        p = Path(relative_or_abs)
        return p if p.is_absolute() else (self.project_root / p)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
