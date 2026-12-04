"""End-to-end PySpark ETL runner across Bronze, Silver, Gold, and Quality Verification."""

from __future__ import annotations

import argparse
from pathlib import Path

from config.settings import Settings, get_settings
from src.etl.bronze_ingest import run_bronze_ingestion
from src.etl.data_quality import validate_gold_features
from src.etl.gold_features import run_gold_feature_engineering
from src.etl.silver_transform import run_silver_transformation
from src.etl.spark_session import build_spark_session


def run_etl_pipeline(
    raw_csv_path: Path | str | None = None,
    settings: Settings | None = None,
) -> dict[str, object]:
    """Execute the full parallel PySpark Bronze -> Silver -> Gold -> Quality ETL pipeline."""
    cfg = settings or get_settings()
    spark = build_spark_session(cfg)
    try:
        bronze_stats = run_bronze_ingestion(spark, raw_csv_path=raw_csv_path, settings=cfg)
        silver_stats = run_silver_transformation(spark, settings=cfg)
        gold_rows = run_gold_feature_engineering(spark, settings=cfg)
        quality_summary = validate_gold_features(spark, settings=cfg)
    finally:
        spark.stop()

    return {
        "bronze_stats": bronze_stats,
        "silver_stats": silver_stats,
        "gold_rows": gold_rows,
        "quality_summary": quality_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bronze -> Silver -> Gold LendingClub PySpark ETL.")
    parser.add_argument("--raw-csv", type=str, default=None, help="Optional path to accepted_2007_to_2018Q4.csv")
    args = parser.parse_args()

    summary = run_etl_pipeline(raw_csv_path=args.raw_csv)
    print("ETL Pipeline Summary:", summary)


if __name__ == "__main__":
    main()
