"""Automated data quality validation checks for the Gold feature table."""

from __future__ import annotations

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from config.settings import Settings, get_settings
from src.etl.spark_session import read_parquet_layer, resolve_layer_uri


class DataQualityError(RuntimeError):
    """Raised when Gold feature table fails integrity or business validation rules."""


REQUIRED_NON_NULL_COLUMNS = (
    "loan_id",
    "issue_date",
    "loan_amnt",
    "annual_inc",
    "int_rate",
    "dti",
    "fico_score",
    "loan_to_income_ratio",
    "default_flag",
)


def validate_gold_features(spark: SparkSession, settings: Settings | None = None) -> dict[str, int]:
    """Run strict assertions on the Gold feature table before model training."""
    cfg = settings or get_settings()
    gold_uri = resolve_layer_uri("gold", "loan_training_features", cfg)
    df = read_parquet_layer(spark, gold_uri)

    agg_exprs = [
        F.count("*").alias("total_rows"),
        F.countDistinct("loan_id").alias("distinct_loans"),
        F.sum(F.when(F.col("default_flag") == 1, 1).otherwise(0)).alias("default_positives"),
        F.sum(F.when(~F.col("default_flag").isin(0, 1), 1).otherwise(0)).alias("invalid_labels"),
    ]
    for col_name in REQUIRED_NON_NULL_COLUMNS:
        agg_exprs.append(F.sum(F.when(F.col(col_name).isNull(), 1).otherwise(0)).alias(f"null_{col_name}"))

    summary = df.agg(*agg_exprs).collect()[0].asDict()
    total_rows = int(summary["total_rows"] or 0)
    distinct_loans = int(summary["distinct_loans"] or 0)

    if total_rows == 0:
        raise DataQualityError("Gold feature table is empty.")
    if distinct_loans != total_rows:
        raise DataQualityError(f"Duplicate loan_id detected: total={total_rows}, distinct={distinct_loans}")
    if int(summary["invalid_labels"] or 0) > 0:
        raise DataQualityError(f"Found {summary['invalid_labels']} invalid default_flag values.")

    for col_name in REQUIRED_NON_NULL_COLUMNS:
        null_cnt = int(summary[f"null_{col_name}"] or 0)
        if null_cnt > 0:
            raise DataQualityError(f"Column '{col_name}' contains {null_cnt} null values.")

    return {
        "total_rows": total_rows,
        "distinct_loans": distinct_loans,
        "default_positives": int(summary["default_positives"] or 0),
    }
