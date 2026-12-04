"""Model loader and SHAP inference service for real-time loan approval & rejection explanations."""

from __future__ import annotations

import logging
from typing import Any

import joblib
import mlflow.sklearn
import pandas as pd

from config.settings import Settings, get_settings
from src.ml.explain import ShapApprovalExplainer
from src.ml.features import assign_approval_decision, prepare_feature_frame

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when scoring is requested before a trained model artifact exists."""


class LoanApprovalPredictor:
    """Loads XGBoost pipeline from local bundle or MLflow registry and computes SHAP explanations."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.pipeline = None
        self.model_version = "unloaded"
        self.explainer: ShapApprovalExplainer | None = None
        self._load_model()

    def _load_model(self) -> None:
        bundle_path = self.settings.resolve_path(self.settings.model_artifacts_dir) / "model_bundle.joblib"
        if bundle_path.exists():
            bundle = joblib.load(bundle_path)
            self.pipeline = bundle["pipeline"]
            self.model_version = str(bundle.get("model_version", "xgb-local"))
            self.explainer = ShapApprovalExplainer(self.pipeline)
            logger.info("Loaded model bundle from %s (version=%s)", bundle_path, self.model_version)
            return

        try:
            tracking_uri = self.settings.mlflow_tracking_uri
            if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
                db_rel = tracking_uri[len("sqlite:///") :]
                tracking_uri = f"sqlite:///{self.settings.resolve_path(db_rel).as_posix()}"
            mlflow.set_tracking_uri(tracking_uri)
            model_uri = f"models:/{self.settings.mlflow_registered_model_name}/latest"
            self.pipeline = mlflow.sklearn.load_model(model_uri)
            self.model_version = f"{self.settings.mlflow_registered_model_name}:latest"
            self.explainer = ShapApprovalExplainer(self.pipeline)
        except Exception as exc:  # pragma: no cover
            logger.warning("Model artifact not yet available (%s).", exc)
            self.pipeline = None
            self.explainer = None

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None and self.explainer is not None

    def reload(self) -> bool:
        self._load_model()
        return self.is_ready

    def predict_and_explain(self, payload: dict[str, Any], top_k: int = 8) -> dict[str, Any]:
        """Compute loan approval outcome, default/approval probabilities, and SHAP reasons."""
        if not self.is_ready:
            self._load_model()
        if not self.is_ready or self.pipeline is None or self.explainer is None:
            raise ModelNotLoadedError(
                "No trained model bundle found. Run `python -m src.ml.train` after ETL first."
            )

        row_df = pd.DataFrame([payload])
        features_df = prepare_feature_frame(row_df)
        default_prob = float(self.pipeline.predict_proba(features_df)[0, 1])
        approval_prob = float(1.0 - default_prob)

        policy = assign_approval_decision(default_prob, self.settings)
        explanation = self.explainer.explain_instance(
            features_df,
            decision=str(policy["decision"]),
            default_probability=default_prob,
            top_k=top_k,
        )

        return {
            "approved": bool(policy["approved"]),
            "decision": str(policy["decision"]),
            "risk_tier": str(policy["risk_tier"]),
            "approval_probability": round(approval_prob, 5),
            "default_probability": round(default_prob, 5),
            "model_version": self.model_version,
            "explanation": explanation,
        }
