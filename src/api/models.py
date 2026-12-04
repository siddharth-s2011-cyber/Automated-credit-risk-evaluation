"""SQLAlchemy ORM model for persisting loan approval decisions and SHAP explanations."""

from __future__ import annotations

from datetime import datetime, timezone
import uuid
from sqlalchemy import Boolean, DateTime, Float, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.api.database import Base


class LoanPrediction(Base):
    """Audit log of scored loan applications, approval outcomes, and SHAP drivers."""

    __tablename__ = "loan_predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    application_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    loan_amnt: Mapped[float] = mapped_column(Float, nullable=False)
    annual_inc: Mapped[float] = mapped_column(Float, nullable=False)
    fico_score: Mapped[float] = mapped_column(Float, nullable=False)
    dti: Mapped[float] = mapped_column(Float, nullable=False)
    int_rate: Mapped[float] = mapped_column(Float, nullable=False)
    grade: Mapped[str] = mapped_column(String(8), nullable=False)
    approved: Mapped[bool] = mapped_column(Boolean, index=True, nullable=False)
    decision: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    approval_probability: Mapped[float] = mapped_column(Float, nullable=False)
    default_probability: Mapped[float] = mapped_column(Float, nullable=False)
    summary_reason: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    shap_base_value: Mapped[float] = mapped_column(Float, nullable=False)
    shap_top_factors: Mapped[list] = mapped_column(JSON, nullable=False)
    input_payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )
