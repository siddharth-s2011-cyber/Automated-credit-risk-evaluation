"""Silver layer transformation: parallel Spark cleaning, string parsing, deduplication, and quarantine."""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from config.settings import Settings, get_settings
from src.etl.spark_session import read_parquet_layer, resolve_layer_uri, write_parquet_layer


COMPLETED_PAID_STATUSES = ("Fully Paid",)
COMPLETED_DEFAULT_STATUSES = ("Charged Off", "Default")
FINALIZED_STATUSES = COMPLETED_PAID_STATUSES + COMPLETED_DEFAULT_STATUSES


def _safe_double(col_name: str):
    return F.expr(f"try_cast({col_name} as double)")


def _safe_int(col_name: str):
    return F.expr(f"try_cast(try_cast({col_name} as double) as int)")


def clean_lendingclub_loans(bronze_df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Clean raw LendingClub loans in parallel; return (valid_silver_df, quarantine_df)."""
    # Parse messy string representations into strongly-typed columns
    emp_clean = F.trim(F.col("emp_length"))
    emp_years = (
        F.when(emp_clean == "10+ years", F.lit(10.0))
        .when(emp_clean == "< 1 year", F.lit(0.5))
        .when(emp_clean.rlike(r"^\d+\s+year"), F.regexp_extract(emp_clean, r"(\d+)", 1).cast("double"))
        .otherwise(F.lit(None).cast("double"))
    )

    typed = (
        bronze_df.withColumn("loan_id", F.trim(F.col("id")))
        .withColumn("loan_amnt", _safe_double("loan_amnt"))
        .withColumn("funded_amnt", _safe_double("funded_amnt"))
        .withColumn("term_months", F.expr("try_cast(regexp_extract(term, '(\\\\d+)', 1) as int)"))
        .withColumn("int_rate", _safe_double("int_rate"))
        .withColumn("installment", _safe_double("installment"))
        .withColumn("grade", F.upper(F.trim(F.col("grade"))))
        .withColumn("sub_grade", F.upper(F.trim(F.col("sub_grade"))))
        .withColumn("emp_length_years", emp_years)
        .withColumn("home_ownership", F.upper(F.trim(F.col("home_ownership"))))
        .withColumn("annual_inc", _safe_double("annual_inc"))
        .withColumn("verification_status", F.upper(F.trim(F.col("verification_status"))))
        .withColumn("issue_date", F.to_date(F.trim(F.col("issue_d")), "MMM-yyyy"))
        .withColumn("earliest_cr_date", F.to_date(F.trim(F.col("earliest_cr_line")), "MMM-yyyy"))
        .withColumn("loan_status", F.trim(F.col("loan_status")))
        .withColumn("purpose", F.upper(F.trim(F.col("purpose"))))
        .withColumn("addr_state", F.upper(F.trim(F.col("addr_state"))))
        .withColumn("dti", _safe_double("dti"))
        .withColumn("delinq_2yrs", _safe_double("delinq_2yrs"))
        .withColumn("fico_range_low", _safe_double("fico_range_low"))
        .withColumn("fico_range_high", _safe_double("fico_range_high"))
        .withColumn("inq_last_6mths", _safe_double("inq_last_6mths"))
        .withColumn("mths_since_last_delinq", _safe_double("mths_since_last_delinq"))
        .withColumn("open_acc", _safe_double("open_acc"))
        .withColumn("pub_rec", _safe_double("pub_rec"))
        .withColumn("revol_bal", _safe_double("revol_bal"))
        .withColumn("revol_util", _safe_double("revol_util"))
        .withColumn("total_acc", _safe_double("total_acc"))
        .withColumn("initial_list_status", F.upper(F.trim(F.col("initial_list_status"))))
        .withColumn("application_type", F.upper(F.trim(F.col("application_type"))))
        .withColumn("acc_now_delinq", _safe_double("acc_now_delinq"))
        .withColumn("tot_coll_amt", _safe_double("tot_coll_amt"))
        .withColumn("tot_cur_bal", _safe_double("tot_cur_bal"))
        .withColumn("total_rev_hi_lim", _safe_double("total_rev_hi_lim"))
        .withColumn("acc_open_past_24mths", _safe_double("acc_open_past_24mths"))
        .withColumn("avg_cur_bal", _safe_double("avg_cur_bal"))
        .withColumn("bc_util", _safe_double("bc_util"))
        .withColumn("mort_acc", _safe_double("mort_acc"))
        .withColumn("num_actv_bc_tl", _safe_double("num_actv_bc_tl"))
        .withColumn("pct_tl_nvr_dlq", _safe_double("pct_tl_nvr_dlq"))
        .withColumn("percent_bc_gt_75", _safe_double("percent_bc_gt_75"))
        .withColumn("pub_rec_bankruptcies", _safe_double("pub_rec_bankruptcies"))
        .withColumn("tax_liens", _safe_double("tax_liens"))
        .withColumn("tot_hi_cred_lim", _safe_double("tot_hi_cred_lim"))
        .withColumn(
            "default_flag",
            F.when(F.col("loan_status").isin(*COMPLETED_DEFAULT_STATUSES), F.lit(1))
            .when(F.col("loan_status").isin(*COMPLETED_PAID_STATUSES), F.lit(0))
            .otherwise(F.lit(None).cast("int")),
        )
    )

    # Filter out null/summary footer rows before deduplication
    non_empty = typed.filter(F.col("loan_id").isNotNull() & (F.col("loan_id") != ""))
    win = Window.partitionBy("loan_id").orderBy(F.col("_ingested_at").desc())
    deduped = non_empty.withColumn("_rn", F.row_number().over(win)).filter(F.col("_rn") == 1).drop("_rn")

    valid_cond = (
        F.col("loan_status").isin(*FINALIZED_STATUSES)
        & F.col("default_flag").isin(0, 1)
        & (F.col("loan_amnt") > 0)
        & (F.col("annual_inc") > 0)
        & F.col("term_months").isin(36, 60)
        & F.col("int_rate").between(1.0, 45.0)
        & F.col("dti").between(0.0, 100.0)
        & F.col("fico_range_low").between(300.0, 850.0)
        & F.col("issue_date").isNotNull()
    )

    valid_df = deduped.filter(valid_cond).withColumn("approved_label", F.lit(1) - F.col("default_flag"))
    quarantine_df = deduped.filter(~valid_cond).select(
        "loan_id", "loan_status", "loan_amnt", "annual_inc", "dti", "fico_range_low", "issue_d"
    )
    return valid_df, quarantine_df


def run_silver_transformation(
    spark: SparkSession,
    settings: Settings | None = None,
) -> dict[str, int]:
    """Read Bronze loans Parquet, clean & filter finalized loans into Silver + quarantine."""
    cfg = settings or get_settings()
    bronze_uri = resolve_layer_uri("bronze", "loans", cfg)
    silver_uri = resolve_layer_uri("silver", "loans", cfg)
    quarantine_uri = resolve_layer_uri("silver", "quarantine/loans", cfg)

    bronze_df = read_parquet_layer(spark, bronze_uri)
    valid_df, quarantine_df = clean_lendingclub_loans(bronze_df)

    valid_count = write_parquet_layer(valid_df, silver_uri)
    quarantine_count = write_parquet_layer(quarantine_df, quarantine_uri)
    return {"valid": valid_count, "quarantined": quarantine_count}
