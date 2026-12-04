"""Model training, Logistic Regression vs XGBoost benchmark, MLflow logging, and SHAP artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config.settings import Settings, get_settings
from src.ml.features import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    prepare_feature_frame,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_gold_dataframe(settings: Settings | None = None) -> pd.DataFrame:
    """Load Gold Parquet columns cleanly using PyArrow dataset projection."""
    cfg = settings or get_settings()
    gold_dir = cfg.resolve_path(cfg.local_data_dir) / "gold" / "loan_training_features"
    parquet_files = sorted(gold_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Gold Parquet files found in {gold_dir}. Run Spark ETL first.")

    needed_cols = list(dict.fromkeys([*ALL_MODEL_FEATURES, "issue_date", TARGET_COL]))
    dataset = ds.dataset([str(p) for p in parquet_files], format="parquet")
    available = [c for c in needed_cols if c in dataset.schema.names]
    table = dataset.to_table(columns=available)
    return table.to_pandas()


def temporal_train_test_split(
    df: pd.DataFrame,
    cutoff_date: str = "2017-01-01",
    max_train_rows: int = 400_000,
    max_test_rows: int = 150_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological out-of-time split by issue_date to prevent temporal leakage."""
    working = df.copy()
    working["issue_date"] = pd.to_datetime(working["issue_date"], errors="coerce")
    working = working.dropna(subset=["issue_date"]).sort_values("issue_date").reset_index(drop=True)

    cutoff = pd.Timestamp(cutoff_date)
    train_df = working[working["issue_date"] < cutoff]
    test_df = working[working["issue_date"] >= cutoff]

    # Fallback 80/20 chronological split for smaller subsets/tests
    if len(train_df) < 50 or len(test_df) < 20:
        split_idx = max(1, int(len(working) * 0.80))
        train_df = working.iloc[:split_idx]
        test_df = working.iloc[split_idx:]

    if len(train_df) > max_train_rows:
        train_df = train_df.iloc[-max_train_rows:]
    if len(test_df) > max_test_rows:
        test_df = test_df.iloc[:max_test_rows]

    return train_df.copy(), test_df.copy()


def build_preprocessor() -> ColumnTransformer:
    """Create shared sklearn ColumnTransformer for numeric and categorical features."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def evaluate_binary_classifier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, F1, precision, recall, and Brier score."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def _find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.50
    f1s = 2 * (precisions[:-1] * recalls[:-1]) / np.maximum(precisions[:-1] + recalls[:-1], 1e-8)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def _save_benchmark_plots(
    y_test: np.ndarray,
    logreg_prob: np.ndarray,
    xgb_prob: np.ndarray,
    xgb_pipeline: Pipeline,
    X_test: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Path]:
    """Generate ROC curve, PR curve, and SHAP global importance summary bar chart."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    # 1. ROC Curve
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, probs in [("Logistic Regression", logreg_prob), ("XGBoost", xgb_prob)]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Benchmark: Logistic Regression vs XGBoost")
    ax.legend(loc="lower right")
    roc_path = out_dir / "roc_comparison.png"
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    artifacts["roc_plot"] = roc_path

    # 2. PR Curve
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, probs in [("Logistic Regression", logreg_prob), ("XGBoost", xgb_prob)]:
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax.plot(rec, prec, label=f"{label} (PR-AUC = {ap:.3f})", linewidth=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Benchmark: Logistic Regression vs XGBoost")
    ax.legend(loc="upper right")
    pr_path = out_dir / "pr_comparison.png"
    fig.tight_layout()
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)
    artifacts["pr_plot"] = pr_path

    # 3. SHAP Global Feature Importance
    pre = xgb_pipeline.named_steps["preprocessor"]
    clf = xgb_pipeline.named_steps["classifier"]
    X_sample = X_test.iloc[: min(600, len(X_test))]
    X_trans = pre.transform(X_sample)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_trans)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[-1]
    elif np.ndim(shap_vals) == 3:
        shap_vals = shap_vals[:, :, -1]

    feat_names = list(pre.get_feature_names_out())
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(mean_abs)[-15:]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([feat_names[i] for i in top_idx], mean_abs[top_idx], color="#0284c7")
    ax.set_xlabel("Mean |SHAP value| (Impact on Default Log-Odds)")
    ax.set_title("Top 15 Global Default & Rejection Risk Drivers (SHAP)")
    shap_path = out_dir / "shap_global_importance.png"
    fig.tight_layout()
    fig.savefig(shap_path, dpi=150)
    plt.close(fig)
    artifacts["shap_plot"] = shap_path

    return artifacts


def train_and_evaluate(
    gold_df: pd.DataFrame | None = None,
    settings: Settings | None = None,
    register_model: bool = True,
) -> dict[str, Any]:
    """Train Logistic Regression baseline & XGBoost model, track in MLflow, and save bundle."""
    cfg = settings or get_settings()
    df = gold_df if gold_df is not None else load_gold_dataframe(cfg)
    total_gold_rows = len(df)

    train_df, test_df = temporal_train_test_split(
        df,
        max_train_rows=cfg.max_train_rows,
        max_test_rows=cfg.max_test_rows,
    )
    X_train = prepare_feature_frame(train_df)
    y_train = train_df[TARGET_COL].astype(int).to_numpy()
    X_test = prepare_feature_frame(test_df)
    y_test = test_df[TARGET_COL].astype(int).to_numpy()

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = float(n_neg / max(n_pos, 1))

    # 1. Logistic Regression Baseline
    logreg_params = {"C": 0.5, "max_iter": 400, "class_weight": "balanced", "random_state": 42}
    logreg_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(**logreg_params)),
        ]
    )
    logreg_pipeline.fit(X_train, y_train)
    logreg_prob = logreg_pipeline.predict_proba(X_test)[:, 1]
    logreg_metrics = evaluate_binary_classifier(y_test, logreg_prob, threshold=0.50)

    # 2. XGBoost Default Risk & Approval Model
    xgb_params = {
        "n_estimators": 240,
        "max_depth": 5,
        "learning_rate": 0.06,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 10,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "scale_pos_weight": round(scale_pos_weight, 3),
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": 4,
    }
    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", XGBClassifier(**xgb_params)),
        ]
    )
    xgb_pipeline.fit(X_train, y_train)
    xgb_prob = xgb_pipeline.predict_proba(X_test)[:, 1]
    best_thresh = _find_best_f1_threshold(y_train, xgb_pipeline.predict_proba(X_train)[:, 1])
    xgb_metrics = evaluate_binary_classifier(y_test, xgb_prob, threshold=0.50)
    xgb_metrics["f1_tuned_threshold"] = round(
        float(f1_score(y_test, (xgb_prob >= best_thresh).astype(int), zero_division=0)), 4
    )
    xgb_metrics["optimal_threshold"] = round(float(best_thresh), 4)

    artifacts_dir = cfg.resolve_path(cfg.model_artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plots = _save_benchmark_plots(y_test, logreg_prob, xgb_prob, xgb_pipeline, X_test, artifacts_dir)

    # 3. MLflow Experiment Tracking
    tracking_uri = cfg.mlflow_tracking_uri
    if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
        db_rel = tracking_uri[len("sqlite:///") :]
        db_abs = cfg.resolve_path(db_rel)
        db_abs.parent.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{db_abs.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg.mlflow_experiment_name)

    with mlflow.start_run(run_name="logistic_regression_baseline") as lr_run:
        mlflow.log_params({"model_type": "LogisticRegression", **logreg_params})
        mlflow.log_metrics(logreg_metrics)
        mlflow.sklearn.log_model(logreg_pipeline, name="model", serialization_format="cloudpickle")
        lr_run_id = lr_run.info.run_id

    with mlflow.start_run(run_name="xgboost_loan_approval") as xgb_run:
        mlflow.log_params(
            {
                "model_type": "XGBClassifier",
                "total_gold_rows": total_gold_rows,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "feature_count": len(ALL_MODEL_FEATURES),
                **xgb_params,
            }
        )
        mlflow.log_metrics(xgb_metrics)
        for p in plots.values():
            mlflow.log_artifact(str(p), artifact_path="evaluation_plots")

        reg_name = cfg.mlflow_registered_model_name if register_model else None
        mlflow.sklearn.log_model(
            xgb_pipeline,
            name="model",
            serialization_format="cloudpickle",
            registered_model_name=reg_name,
        )
        xgb_run_id = xgb_run.info.run_id

    bundle_path = artifacts_dir / "model_bundle.joblib"
    joblib.dump(
        {
            "pipeline": xgb_pipeline,
            "feature_columns": ALL_MODEL_FEATURES,
            "mlflow_run_id": xgb_run_id,
            "model_version": f"xgb-{xgb_run_id[:8]}",
            "metrics": xgb_metrics,
        },
        bundle_path,
    )

    summary = {
        "total_gold_rows": total_gold_rows,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "positive_rate_test": round(float(y_test.mean()), 4),
        "logistic_regression": {"run_id": lr_run_id, "metrics": logreg_metrics},
        "xgboost": {"run_id": xgb_run_id, "metrics": xgb_metrics},
        "bundle_path": str(bundle_path),
        "plots": {k: str(v) for k, v in plots.items()},
    }

    (artifacts_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark LendingClub loan approval models.")
    parser.add_argument("--no-register", action="store_true", help="Skip MLflow model registration.")
    args = parser.parse_args()
    result = train_and_evaluate(register_model=not args.no_register)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
