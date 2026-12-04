"""Canonical LendingClub underwriting feature schema and loan approval policy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import Settings, get_settings

NUMERIC_FEATURES: list[str] = [
    "loan_amnt",
    "term_months",
    "int_rate",
    "installment",
    "emp_length_years",
    "annual_inc",
    "dti",
    "fico_score",
    "credit_history_months",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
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
    "loan_to_income_ratio",
    "installment_to_monthly_income",
    "revol_bal_to_income",
    "open_to_total_acc_ratio",
    "credit_limit_utilization",
    "delinq_per_year_history",
    "has_prior_delinquency",
    "has_public_record_or_bankruptcy",
]

CATEGORICAL_FEATURES: list[str] = [
    "grade",
    "sub_grade",
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
    "initial_list_status",
    "application_type",
]

ALL_MODEL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL: str = "default_flag"


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Align DataFrame columns and dtypes to the canonical LendingClub feature schema."""
    aligned = pd.DataFrame(index=df.index)
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            aligned[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
        else:
            aligned[col] = np.float32(np.nan)

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            aligned[col] = df[col].fillna("UNKNOWN").astype(str).str.upper().str.strip()
        else:
            aligned[col] = "UNKNOWN"

    return aligned[ALL_MODEL_FEATURES]


def assign_approval_decision(
    default_probability: float, settings: Settings | None = None
) -> dict[str, object]:
    """Map default probability to approval status, risk tier, and decision policy."""
    cfg = settings or get_settings()
    if default_probability < cfg.risk_threshold_low:
        return {
            "approved": True,
            "decision": "APPROVED",
            "risk_tier": "LOW",
        }
    if default_probability < cfg.risk_threshold_medium:
        return {
            "approved": False,
            "decision": "MANUAL_REVIEW",
            "risk_tier": "MEDIUM",
        }
    if default_probability < cfg.risk_threshold_high:
        return {
            "approved": False,
            "decision": "REJECTED",
            "risk_tier": "HIGH",
        }
    return {
        "approved": False,
        "decision": "REJECTED",
        "risk_tier": "CRITICAL",
    }
