from __future__ import annotations

from datetime import datetime
from pyspark.sql import Row
from pyspark.sql.types import StringType, StructField, StructType, TimestampType

from src.etl.bronze_ingest import BRONZE_SELECTED_COLUMNS
from src.etl.gold_features import build_gold_features
from src.etl.silver_transform import clean_lendingclub_loans


def test_silver_cleans_strings_quarantines_current_and_excludes_leakage(spark_session):
    # Verify post-origination leakage columns are never in Bronze selection
    for leak_col in ("total_pymnt", "recoveries", "last_pymnt_d", "out_prncp", "last_fico_range_high"):
        assert leak_col not in BRONZE_SELECTED_COLUMNS

    row_paid = {c: None for c in BRONZE_SELECTED_COLUMNS}
    row_paid.update(
        {
            "id": "L100",
            "loan_amnt": "15000.0",
            "funded_amnt": "15000.0",
            "term": " 36 months",
            "int_rate": "11.5",
            "installment": "494.64",
            "grade": "B",
            "sub_grade": "B3",
            "emp_length": "10+ years",
            "home_ownership": "mortgage",
            "annual_inc": "90000.0",
            "verification_status": "Verified",
            "issue_d": "Dec-2015",
            "earliest_cr_line": "Aug-2005",
            "loan_status": "Fully Paid",
            "purpose": "debt_consolidation",
            "addr_state": "ca",
            "dti": "14.2",
            "delinq_2yrs": "0",
            "fico_range_low": "720",
            "fico_range_high": "724",
            "inq_last_6mths": "1",
            "open_acc": "9",
            "pub_rec": "0",
            "revol_bal": "12000",
            "revol_util": "35.0",
            "total_acc": "20",
            "initial_list_status": "w",
            "application_type": "Individual",
            "tot_cur_bal": "80000",
            "tot_hi_cred_lim": "160000",
            "pub_rec_bankruptcies": "0",
        }
    )

    row_current = dict(row_paid)
    row_current["id"] = "L200"
    row_current["loan_status"] = "Current"

    row_bad = dict(row_paid)
    row_bad["id"] = "L300"
    row_bad["loan_status"] = "Charged Off"
    row_bad["annual_inc"] = "-500.0"

    schema = StructType(
        [StructField(c, StringType(), True) for c in BRONZE_SELECTED_COLUMNS]
        + [StructField("_ingested_at", TimestampType(), True)]
    )
    bronze_df = spark_session.createDataFrame(
        [
            Row(**row_paid, _ingested_at=datetime(2026, 1, 1, 0, 0, 0)),
            Row(**row_current, _ingested_at=datetime(2026, 1, 1, 0, 0, 0)),
            Row(**row_bad, _ingested_at=datetime(2026, 1, 1, 0, 0, 0)),
        ],
        schema=schema,
    )

    valid_df, quarantine_df = clean_lendingclub_loans(bronze_df)
    assert valid_df.count() == 1
    assert quarantine_df.count() == 2

    gold_row = build_gold_features(valid_df).collect()[0]
    assert gold_row["term_months"] == 36
    assert gold_row["emp_length_years"] == 10.0
    assert gold_row["fico_score"] == 722.0
    assert gold_row["default_flag"] == 0
    assert gold_row["approved_label"] == 1
    assert round(gold_row["loan_to_income_ratio"], 4) == round(15000.0 / 90000.0, 4)
