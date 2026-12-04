"""Gold layer feature engineering: parallel PySpark financial ratios and credit history features."""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from config.settings import Settings, get_settings
from src.etl.spark_session import read_parquet_layer, resolve_layer_uri, write_parquet_layer


def build_gold_features(silver_df: DataFrame) -> DataFrame:
    """Compute underwriting ratios, credit history tenure, and risk flags in PySpark."""
    gold = (
        silver_df.withColumn(
            "fico_score",
            (F.col("fico_range_low") + F.col("fico_range_high")) / F.lit(2.0),
        )
        .withColumn(
            "credit_history_months",
            F.coalesce(
                F.greatest(F.months_between(F.col("issue_date"), F.col("earliest_cr_date")), F.lit(0.0)),
                F.lit(120.0),
            ),
        )
        .withColumn(
            "loan_to_income_ratio",
            F.col("loan_amnt") / F.greatest(F.col("annual_inc"), F.lit(1.0)),
        )
        .withColumn(
            "installment_to_monthly_income",
            F.col("installment") / F.greatest(F.col("annual_inc") / F.lit(12.0), F.lit(1.0)),
        )
        .withColumn(
            "revol_bal_to_income",
            F.coalesce(F.col("revol_bal"), F.lit(0.0)) / F.greatest(F.col("annual_inc"), F.lit(1.0)),
        )
        .withColumn(
            "open_to_total_acc_ratio",
            F.coalesce(F.col("open_acc"), F.lit(0.0)) / F.greatest(F.col("total_acc"), F.lit(1.0)),
        )
        .withColumn(
            "credit_limit_utilization",
            F.when(
                F.col("tot_hi_cred_lim").isNotNull() & (F.col("tot_hi_cred_lim") > 0),
                F.coalesce(F.col("tot_cur_bal"), F.lit(0.0)) / F.col("tot_hi_cred_lim"),
            ).otherwise(F.lit(None).cast("double")),
        )
        .withColumn(
            "delinq_per_year_history",
            F.coalesce(F.col("delinq_2yrs"), F.lit(0.0))
            / F.greatest(F.col("credit_history_months") / F.lit(12.0), F.lit(1.0)),
        )
        .withColumn(
            "has_prior_delinquency",
            (F.coalesce(F.col("delinq_2yrs"), F.lit(0.0)) > 0).cast("int"),
        )
        .withColumn(
            "has_public_record_or_bankruptcy",
            (
                (F.coalesce(F.col("pub_rec"), F.lit(0.0)) > 0)
                | (F.coalesce(F.col("pub_rec_bankruptcies"), F.lit(0.0)) > 0)
            ).cast("int"),
        )
        .withColumn("issue_year", F.year(F.col("issue_date")))
        .withColumn("_feature_generated_at", F.current_timestamp())
    )

    return gold


def run_gold_feature_engineering(
    spark: SparkSession,
    settings: Settings | None = None,
) -> int:
    """Read Silver loans, compute Gold underwriting features, and persist Gold Parquet."""
    cfg = settings or get_settings()
    silver_uri = resolve_layer_uri("silver", "loans", cfg)
    gold_uri = resolve_layer_uri("gold", "loan_training_features", cfg)

    silver_df = read_parquet_layer(spark, silver_uri)
    gold_df = build_gold_features(silver_df)
    return write_parquet_layer(gold_df, gold_uri)
