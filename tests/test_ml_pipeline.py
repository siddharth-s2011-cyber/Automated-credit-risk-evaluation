from __future__ import annotations

from datetime import datetime, timedelta
import joblib
import numpy as np
import pandas as pd

from config.settings import Settings
from src.ml.explain import ShapApprovalExplainer
from src.ml.train import train_and_evaluate


def _make_synthetic_lendingclub_gold(n: int = 320) -> pd.DataFrame:
    rng = np.random.default_rng(77)
    start = datetime(2015, 1, 1)
    fico = rng.uniform(600, 820, size=n)
    dti = rng.uniform(2, 42, size=n)
    int_rate = np.clip(28.0 - 0.03 * (fico - 600) + 0.12 * dti + rng.normal(0, 1.5, n), 5.5, 30.0)
    annual_inc = rng.uniform(28000, 180000, size=n)
    loan_amnt = rng.uniform(3000, 35000, size=n)
    revol_util = rng.uniform(5, 95, size=n)

    logit = -1.2 + 0.18 * (int_rate - 13.0) + 0.07 * (dti - 18.0) - 0.025 * (fico - 700.0) + 0.025 * (revol_util - 50.0)
    probs = 1.0 / (1.0 + np.exp(-logit))
    defaults = (rng.random(n) < probs).astype(int)

    return pd.DataFrame(
        {
            "loan_id": [f"LC-{i:05d}" for i in range(n)],
            "issue_date": [(start + timedelta(days=i * 5)).strftime("%Y-%m-%d") for i in range(n)],
            "loan_amnt": loan_amnt,
            "term_months": rng.choice([36, 60], size=n),
            "int_rate": int_rate,
            "installment": loan_amnt / 36.0,
            "grade": rng.choice(["A", "B", "C", "D", "E"], size=n),
            "sub_grade": rng.choice(["A2", "B3", "C4", "D2", "E1"], size=n),
            "emp_length_years": rng.uniform(0.5, 10.0, size=n),
            "home_ownership": rng.choice(["MORTGAGE", "RENT", "OWN"], size=n),
            "annual_inc": annual_inc,
            "verification_status": rng.choice(["VERIFIED", "NOT VERIFIED"], size=n),
            "purpose": rng.choice(["DEBT_CONSOLIDATION", "CREDIT_CARD", "HOME_IMPROVEMENT"], size=n),
            "addr_state": rng.choice(["CA", "TX", "NY", "FL"], size=n),
            "initial_list_status": rng.choice(["W", "F"], size=n),
            "application_type": ["INDIVIDUAL"] * n,
            "dti": dti,
            "fico_score": fico,
            "credit_history_months": rng.uniform(36, 300, size=n),
            "delinq_2yrs": rng.integers(0, 3, size=n).astype(float),
            "inq_last_6mths": rng.integers(0, 4, size=n).astype(float),
            "mths_since_last_delinq": rng.uniform(5, 60, size=n),
            "open_acc": rng.integers(3, 18, size=n).astype(float),
            "pub_rec": rng.integers(0, 2, size=n).astype(float),
            "revol_bal": rng.uniform(1000, 35000, size=n),
            "revol_util": revol_util,
            "total_acc": rng.integers(8, 35, size=n).astype(float),
            "acc_now_delinq": np.zeros(n),
            "tot_coll_amt": np.zeros(n),
            "tot_cur_bal": rng.uniform(10000, 250000, size=n),
            "total_rev_hi_lim": rng.uniform(10000, 80000, size=n),
            "acc_open_past_24mths": rng.integers(0, 8, size=n).astype(float),
            "avg_cur_bal": rng.uniform(2000, 25000, size=n),
            "bc_util": revol_util,
            "mort_acc": rng.integers(0, 3, size=n).astype(float),
            "num_actv_bc_tl": rng.integers(1, 7, size=n).astype(float),
            "pct_tl_nvr_dlq": rng.uniform(75, 100, size=n),
            "percent_bc_gt_75": rng.uniform(0, 100, size=n),
            "pub_rec_bankruptcies": rng.integers(0, 2, size=n).astype(float),
            "tax_liens": np.zeros(n),
            "tot_hi_cred_lim": rng.uniform(40000, 350000, size=n),
            "loan_to_income_ratio": loan_amnt / annual_inc,
            "installment_to_monthly_income": (loan_amnt / 36.0) / (annual_inc / 12.0),
            "revol_bal_to_income": 0.15 * np.ones(n),
            "open_to_total_acc_ratio": 0.5 * np.ones(n),
            "credit_limit_utilization": 0.4 * np.ones(n),
            "delinq_per_year_history": 0.05 * np.ones(n),
            "has_prior_delinquency": np.zeros(n),
            "has_public_record_or_bankruptcy": np.zeros(n),
            "default_flag": defaults,
        }
    )


def test_train_benchmark_mlflow_and_shap_approval_reason(tmp_path):
    gold_df = _make_synthetic_lendingclub_gold(320)
    mlflow_db = tmp_path / "mlflow.db"
    artifacts_dir = tmp_path / "artifacts"

    cfg = Settings(
        model_artifacts_dir=str(artifacts_dir),
        mlflow_tracking_uri=f"sqlite:///{mlflow_db.as_posix()}",
        mlflow_experiment_name="pytest-lendingclub",
        mlflow_registered_model_name="pytest-lc-xgb",
    )

    summary = train_and_evaluate(gold_df=gold_df, settings=cfg, register_model=False)
    assert summary["xgboost"]["metrics"]["roc_auc"] > 0.60
    assert (artifacts_dir / "model_bundle.joblib").exists()
    assert (artifacts_dir / "shap_global_importance.png").exists()

    bundle = joblib.load(artifacts_dir / "model_bundle.joblib")
    explainer = ShapApprovalExplainer(bundle["pipeline"])
    exp = explainer.explain_instance(gold_df.iloc[[0]], decision="REJECTED", default_probability=0.52, top_k=5)
    assert "Loan Rejected" in exp["summary_reason"]
    assert len(exp["top_factors"]) == 5
    assert all(f["direction"] in {"INCREASES_DEFAULT_RISK", "SUPPORTS_APPROVAL"} for f in exp["top_factors"])
