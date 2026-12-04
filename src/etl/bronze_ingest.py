"""Bronze layer ingestion: parallel PySpark ingestion of 2.26M-row LendingClub CSV into Parquet."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from config.settings import Settings, get_settings
from src.etl.spark_session import resolve_layer_uri, write_parquet_layer


# Pre-origination underwriting & outcome columns (prunes 100+ free-text/post-origination leakage columns early)
BRONZE_SELECTED_COLUMNS: tuple[str, ...] = (
    "id",
    "loan_amnt",
    "funded_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "loan_status",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "initial_list_status",
    "application_type",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "acc_open_past_24mths",
    "avg_cur_bal",
    "bc_util",
    "mort_acc",
    "num_actv_bc_tl",
    "pct_tl_nvr_dlq",
    "percent_bc_gt_75",
    "pub_rec_bankruptcies",
    "tax_liens",
    "tot_hi_cred_lim",
)


def run_bronze_ingestion(
    spark: SparkSession,
    raw_csv_path: Path | str | None = None,
    settings: Settings | None = None,
    batch_id: str | None = None,
) -> dict[str, int]:
    """Read raw LendingClub CSV in parallel partitions and write Bronze Parquet with audit columns."""
    cfg = settings or get_settings()
    run_batch_id = batch_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    csv_path = (
        Path(raw_csv_path)
        if raw_csv_path is not None
        else (cfg.resolve_path(cfg.local_data_dir) / "raw" / cfg.raw_csv_filename)
    )
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. Place accepted_2007_to_2018Q4.csv in data/raw/."
        )

    raw_df = (
        spark.read.option("header", "true")
        .option("quote", '"')
        .option("escape", '"')
        .option("inferSchema", "false")
        .csv(str(csv_path))
    )

    available_cols = [c for c in BRONZE_SELECTED_COLUMNS if c in raw_df.columns]
    bronze_df = (
        raw_df.select(*available_cols)
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_batch_id", F.lit(run_batch_id))
        .withColumn("_source_file", F.lit(csv_path.name))
    )

    target_uri = resolve_layer_uri("bronze", "loans", cfg)
    row_count = write_parquet_layer(bronze_df, target_uri)
    return {"bronze_rows": row_count, "columns": len(bronze_df.columns)}
