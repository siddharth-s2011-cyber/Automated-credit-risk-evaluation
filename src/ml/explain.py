"""SHAP TreeExplainer wrapper generating plain-English approval/rejection explanations."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.ml.features import CATEGORICAL_FEATURES, prepare_feature_frame


FEATURE_LABELS: dict[str, str] = {
    "int_rate": "Interest Rate (%)",
    "grade": "Credit Grade",
    "sub_grade": "Credit Sub-Grade",
    "dti": "Debt-to-Income Ratio (%)",
    "fico_score": "FICO Credit Score",
    "annual_inc": "Annual Income ($)",
    "loan_amnt": "Requested Loan Amount ($)",
    "term_months": "Loan Term (Months)",
    "installment": "Monthly Installment ($)",
    "loan_to_income_ratio": "Loan-to-Income Ratio",
    "installment_to_monthly_income": "Payment-to-Monthly-Income Ratio",
    "revol_util": "Revolving Credit Utilization (%)",
    "revol_bal": "Revolving Credit Balance ($)",
    "revol_bal_to_income": "Revolving Debt-to-Income Ratio",
    "bc_util": "Bankcard Utilization (%)",
    "credit_history_months": "Credit History Age (Months)",
    "emp_length_years": "Employment Tenure (Years)",
    "home_ownership": "Home Ownership",
    "verification_status": "Income Verification",
    "purpose": "Loan Purpose",
    "addr_state": "Applicant State",
    "delinq_2yrs": "Delinquencies (Past 2 Years)",
    "inq_last_6mths": "Credit Inquiries (Past 6 Months)",
    "open_acc": "Open Credit Accounts",
    "total_acc": "Total Credit Accounts",
    "mort_acc": "Mortgage Accounts",
    "pub_rec": "Public Derogatory Records",
    "pub_rec_bankruptcies": "Prior Bankruptcies",
    "acc_open_past_24mths": "New Accounts (Past 24 Months)",
    "tot_cur_bal": "Total Current Balance ($)",
    "tot_hi_cred_lim": "Total High Credit Limit ($)",
    "credit_limit_utilization": "Overall Credit Limit Utilization",
    "percent_bc_gt_75": "% Bankcards Over 75% Limit",
    "pct_tl_nvr_dlq": "% Trades Never Delinquent",
    "avg_cur_bal": "Average Account Balance ($)",
    "has_prior_delinquency": "Has Recent Delinquency",
    "has_public_record_or_bankruptcy": "Has Public Record / Bankruptcy",
}


class ShapApprovalExplainer:
    """Computes local SHAP feature attributions and plain-English approval/rejection reasons."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.classifier = pipeline.named_steps["classifier"]
        self.explainer = shap.TreeExplainer(self.classifier)
        self.transformed_feature_names = list(self.preprocessor.get_feature_names_out())

    @staticmethod
    def _base_feature_name(transformed_name: str) -> str:
        if transformed_name.startswith("num__"):
            return transformed_name[len("num__") :]
        if transformed_name.startswith("cat__"):
            raw = transformed_name[len("cat__") :]
            for cat_col in CATEGORICAL_FEATURES:
                if raw.startswith(f"{cat_col}_"):
                    return cat_col
            return raw
        return transformed_name

    def explain_instance(
        self,
        row_df: pd.DataFrame,
        decision: str,
        default_probability: float,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Return SHAP base value, top feature drivers, and plain-English decision summary."""
        aligned = prepare_feature_frame(row_df).iloc[[0]]
        transformed = self.preprocessor.transform(aligned)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        shap_vals = self.explainer.shap_values(transformed)
        if isinstance(shap_vals, list):
            instance_shap = np.asarray(shap_vals[-1])[0]
            base_val = self.explainer.expected_value[-1]
        elif np.ndim(shap_vals) == 3:
            instance_shap = np.asarray(shap_vals)[0, :, -1]
            ev = self.explainer.expected_value
            base_val = ev[-1] if np.ndim(ev) > 0 else ev
        else:
            instance_shap = np.asarray(shap_vals)[0]
            ev = self.explainer.expected_value
            base_val = ev[0] if np.ndim(ev) > 0 else ev

        aggregated: dict[str, float] = {}
        for t_name, val in zip(self.transformed_feature_names, instance_shap):
            orig = self._base_feature_name(t_name)
            aggregated[orig] = aggregated.get(orig, 0.0) + float(val)

        sorted_items = sorted(aggregated.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]

        factors: list[dict[str, Any]] = []
        for feat, impact in sorted_items:
            raw_val = aligned.iloc[0][feat]
            if pd.isna(raw_val):
                formatted_val: Any = "N/A"
            elif isinstance(raw_val, (float, np.floating)):
                formatted_val = round(float(raw_val), 3)
            elif isinstance(raw_val, (int, np.integer)):
                formatted_val = int(raw_val)
            else:
                formatted_val = str(raw_val)

            factors.append(
                {
                    "feature": feat,
                    "display_name": FEATURE_LABELS.get(feat, feat.replace("_", " ").title()),
                    "feature_value": formatted_val,
                    "shap_value": round(float(impact), 5),
                    "direction": "INCREASES_DEFAULT_RISK" if impact > 0 else "SUPPORTS_APPROVAL",
                }
            )

        risk_pct = round(default_probability * 100, 1)
        if decision == "APPROVED":
            supporting = [f"{f['display_name']} ({f['feature_value']})" for f in factors if f["shap_value"] < 0][:3]
            reason_list = ", ".join(supporting) if supporting else "overall borrower profile"
            summary = f"Loan Approved ({risk_pct}% default risk). Key factors supporting approval: {reason_list}."
        elif decision == "MANUAL_REVIEW":
            risks = [f"{f['display_name']} ({f['feature_value']})" for f in factors if f["shap_value"] > 0][:3]
            reason_list = ", ".join(risks) if risks else "borderline risk profile"
            summary = f"Flagged for Manual Review ({risk_pct}% default risk). Key risk drivers to verify: {reason_list}."
        else:
            risks = [f"{f['display_name']} ({f['feature_value']})" for f in factors if f["shap_value"] > 0][:4]
            reason_list = ", ".join(risks) if risks else "elevated composite default probability"
            summary = f"Loan Rejected ({risk_pct}% default risk). Primary reasons for rejection: {reason_list}."

        return {
            "base_value": round(float(base_val), 5),
            "summary_reason": summary,
            "top_factors": factors,
        }
