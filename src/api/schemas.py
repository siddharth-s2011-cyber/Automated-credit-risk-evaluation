"""Pydantic schemas for LendingClub loan approval scoring & SHAP explanation responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field, model_validator


class LoanApprovalRequest(BaseModel):
    """Borrower & loan application input matching Gold LendingClub features."""

    application_id: str = Field(..., examples=["LC-2026-1001"])

    # Core loan request
    loan_amnt: float = Field(..., gt=0, le=100000)
    term_months: int = Field(default=36, ge=12, le=84)
    int_rate: float = Field(..., gt=0, le=45)
    installment: float | None = Field(default=None, gt=0)
    grade: str = Field(default="B")
    sub_grade: str = Field(default="B3")
    purpose: str = Field(default="DEBT_CONSOLIDATION")

    # Borrower profile & credit bureau history
    annual_inc: float = Field(..., gt=0)
    emp_length_years: float = Field(default=5.0, ge=0, le=50)
    home_ownership: str = Field(default="MORTGAGE")
    verification_status: str = Field(default="VERIFIED")
    addr_state: str = Field(default="CA")
    initial_list_status: str = Field(default="W")
    application_type: str = Field(default="INDIVIDUAL")

    dti: float = Field(..., ge=0, le=100)
    fico_score: float = Field(..., ge=300, le=850)
    credit_history_months: float = Field(default=144.0, ge=0)
    delinq_2yrs: float = Field(default=0.0, ge=0)
    inq_last_6mths: float = Field(default=0.0, ge=0)
    mths_since_last_delinq: float | None = Field(default=None, ge=0)
    open_acc: float = Field(default=10.0, ge=0)
    pub_rec: float = Field(default=0.0, ge=0)
    revol_bal: float = Field(default=12000.0, ge=0)
    revol_util: float = Field(default=42.0, ge=0, le=200)
    total_acc: float = Field(default=22.0, ge=1)
    acc_now_delinq: float = Field(default=0.0, ge=0)
    tot_coll_amt: float = Field(default=0.0, ge=0)
    tot_cur_bal: float = Field(default=95000.0, ge=0)
    total_rev_hi_lim: float = Field(default=32000.0, ge=0)
    acc_open_past_24mths: float = Field(default=3.0, ge=0)
    avg_cur_bal: float = Field(default=9500.0, ge=0)
    bc_util: float = Field(default=45.0, ge=0, le=200)
    mort_acc: float = Field(default=1.0, ge=0)
    num_actv_bc_tl: float = Field(default=3.0, ge=0)
    pct_tl_nvr_dlq: float = Field(default=96.0, ge=0, le=100)
    percent_bc_gt_75: float = Field(default=25.0, ge=0, le=100)
    pub_rec_bankruptcies: float = Field(default=0.0, ge=0)
    tax_liens: float = Field(default=0.0, ge=0)
    tot_hi_cred_lim: float = Field(default=160000.0, ge=0)

    # Derived ratios (automatically computed identically to PySpark Gold if omitted)
    loan_to_income_ratio: float | None = None
    installment_to_monthly_income: float | None = None
    revol_bal_to_income: float | None = None
    open_to_total_acc_ratio: float | None = None
    credit_limit_utilization: float | None = None
    delinq_per_year_history: float | None = None
    has_prior_delinquency: int | None = None
    has_public_record_or_bankruptcy: int | None = None

    @model_validator(mode="after")
    def derive_underwriting_ratios(self) -> "LoanApprovalRequest":
        """Compute monthly installment & underwriting ratios consistently with Gold PySpark logic."""
        if self.installment is None:
            monthly_rate = (self.int_rate / 100.0) / 12.0
            n = float(self.term_months)
            if monthly_rate > 0:
                self.installment = round(
                    self.loan_amnt * (monthly_rate * (1 + monthly_rate) ** n) / (((1 + monthly_rate) ** n) - 1),
                    2,
                )
            else:
                self.installment = round(self.loan_amnt / max(n, 1.0), 2)

        if self.loan_to_income_ratio is None:
            self.loan_to_income_ratio = self.loan_amnt / max(self.annual_inc, 1.0)
        if self.installment_to_monthly_income is None:
            self.installment_to_monthly_income = self.installment / max(self.annual_inc / 12.0, 1.0)
        if self.revol_bal_to_income is None:
            self.revol_bal_to_income = self.revol_bal / max(self.annual_inc, 1.0)
        if self.open_to_total_acc_ratio is None:
            self.open_to_total_acc_ratio = self.open_acc / max(self.total_acc, 1.0)
        if self.credit_limit_utilization is None and self.tot_hi_cred_lim > 0:
            self.credit_limit_utilization = self.tot_cur_bal / self.tot_hi_cred_lim
        if self.delinq_per_year_history is None:
            self.delinq_per_year_history = self.delinq_2yrs / max(self.credit_history_months / 12.0, 1.0)
        if self.has_prior_delinquency is None:
            self.has_prior_delinquency = 1 if self.delinq_2yrs > 0 else 0
        if self.has_public_record_or_bankruptcy is None:
            self.has_public_record_or_bankruptcy = 1 if (self.pub_rec > 0 or self.pub_rec_bankruptcies > 0) else 0
        return self


class ShapFactorResponse(BaseModel):
    feature: str
    display_name: str
    feature_value: Any
    shap_value: float
    direction: str


class ShapExplanationResponse(BaseModel):
    base_value: float
    summary_reason: str
    top_factors: list[ShapFactorResponse]


class LoanApprovalResponse(BaseModel):
    prediction_id: str
    application_id: str
    approved: bool
    decision: str
    risk_tier: str
    approval_probability: float
    default_probability: float
    model_version: str
    explanation: ShapExplanationResponse
    created_at: datetime


class PredictionHistoryItem(BaseModel):
    prediction_id: str
    application_id: str
    loan_amnt: float
    annual_inc: float
    fico_score: float
    dti: float
    int_rate: float
    grade: str
    approved: bool
    decision: str
    risk_tier: str
    approval_probability: float
    default_probability: float
    summary_reason: str
    model_version: str
    shap_top_factors: list[dict[str, Any]]
    created_at: datetime


class PortfolioAnalyticsResponse(BaseModel):
    total_predictions: int
    approval_rate: float
    avg_default_probability: float
    risk_tier_counts: dict[str, int]
    decision_counts: dict[str, int]
