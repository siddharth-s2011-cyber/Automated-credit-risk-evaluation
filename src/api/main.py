"""FastAPI backend for LendingClub explainable loan approval decisions and audit persistence."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import desc, func, select, text
from sqlalchemy.orm import Session

from config.settings import Settings, get_settings
from src.api.database import get_db, init_db
from src.api.models import LoanPrediction
from src.api.predictor import LoanApprovalPredictor, ModelNotLoadedError
from src.api.schemas import (
    LoanApprovalRequest,
    LoanApprovalResponse,
    PortfolioAnalyticsResponse,
    PredictionHistoryItem,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        init_db()
        app_instance.state.predictor = LoanApprovalPredictor(settings=cfg)
        yield

    application = FastAPI(
        title=cfg.api_title,
        version=cfg.api_version,
        description="Explainable Loan Approval Decision System powered by PySpark, XGBoost, SHAP, and FastAPI.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health")
    def health_check(db: Session = Depends(get_db)) -> dict[str, object]:
        db_ok = False
        try:
            db.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False

        predictor: LoanApprovalPredictor = application.state.predictor
        return {
            "status": "healthy" if (db_ok and predictor.is_ready) else "degraded",
            "database_connected": db_ok,
            "model_loaded": predictor.is_ready,
            "model_version": predictor.model_version,
        }

    @application.post("/v1/loans/score", response_model=LoanApprovalResponse, status_code=201)
    def score_loan_application(
        request: LoanApprovalRequest,
        top_k: int = Query(default=8, ge=1, le=20),
        db: Session = Depends(get_db),
    ) -> LoanApprovalResponse:
        predictor: LoanApprovalPredictor = application.state.predictor
        payload = request.model_dump()
        try:
            result = predictor.predict_and_explain(payload, top_k=top_k)
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        record = LoanPrediction(
            application_id=request.application_id,
            loan_amnt=float(request.loan_amnt),
            annual_inc=float(request.annual_inc),
            fico_score=float(request.fico_score),
            dti=float(request.dti),
            int_rate=float(request.int_rate),
            grade=str(request.grade).upper(),
            approved=bool(result["approved"]),
            decision=str(result["decision"]),
            risk_tier=str(result["risk_tier"]),
            approval_probability=float(result["approval_probability"]),
            default_probability=float(result["default_probability"]),
            summary_reason=str(result["explanation"]["summary_reason"]),
            model_version=str(result["model_version"]),
            shap_base_value=float(result["explanation"]["base_value"]),
            shap_top_factors=result["explanation"]["top_factors"],
            input_payload=payload,
        )
        db.add(record)
        db.commit()
        db.refresh(record)

        return LoanApprovalResponse(
            prediction_id=record.id,
            application_id=record.application_id,
            approved=record.approved,
            decision=record.decision,
            risk_tier=record.risk_tier,
            approval_probability=record.approval_probability,
            default_probability=record.default_probability,
            model_version=record.model_version,
            explanation=result["explanation"],
            created_at=record.created_at,
        )

    @application.get("/v1/predictions", response_model=list[PredictionHistoryItem])
    def list_predictions(
        limit: int = Query(default=50, ge=1, le=500),
        decision: str | None = Query(default=None),
        search_id: str | None = Query(default=None),
        db: Session = Depends(get_db),
    ) -> list[PredictionHistoryItem]:
        stmt = select(LoanPrediction).order_by(desc(LoanPrediction.created_at)).limit(limit)
        if decision and decision.upper() != "ALL":
            stmt = stmt.where(LoanPrediction.decision == decision.upper())
        if search_id:
            stmt = stmt.where(LoanPrediction.application_id.contains(search_id.strip()))

        rows = db.scalars(stmt).all()
        return [
            PredictionHistoryItem(
                prediction_id=r.id,
                application_id=r.application_id,
                loan_amnt=r.loan_amnt,
                annual_inc=r.annual_inc,
                fico_score=r.fico_score,
                dti=r.dti,
                int_rate=r.int_rate,
                grade=r.grade,
                approved=r.approved,
                decision=r.decision,
                risk_tier=r.risk_tier,
                approval_probability=r.approval_probability,
                default_probability=r.default_probability,
                summary_reason=r.summary_reason,
                model_version=r.model_version,
                shap_top_factors=r.shap_top_factors,
                created_at=r.created_at,
            )
            for r in rows
        ]

    @application.get("/v1/predictions/{prediction_id}", response_model=PredictionHistoryItem)
    def get_prediction(prediction_id: str, db: Session = Depends(get_db)) -> PredictionHistoryItem:
        r = db.get(LoanPrediction, prediction_id)
        if not r:
            raise HTTPException(status_code=404, detail=f"Prediction '{prediction_id}' not found.")
        return PredictionHistoryItem(
            prediction_id=r.id,
            application_id=r.application_id,
            loan_amnt=r.loan_amnt,
            annual_inc=r.annual_inc,
            fico_score=r.fico_score,
            dti=r.dti,
            int_rate=r.int_rate,
            grade=r.grade,
            approved=r.approved,
            decision=r.decision,
            risk_tier=r.risk_tier,
            approval_probability=r.approval_probability,
            default_probability=r.default_probability,
            summary_reason=r.summary_reason,
            model_version=r.model_version,
            shap_top_factors=r.shap_top_factors,
            created_at=r.created_at,
        )

    @application.get("/v1/analytics/summary", response_model=PortfolioAnalyticsResponse)
    def portfolio_analytics(db: Session = Depends(get_db)) -> PortfolioAnalyticsResponse:
        total = db.scalar(select(func.count(LoanPrediction.id))) or 0
        avg_prob = db.scalar(select(func.avg(LoanPrediction.default_probability))) or 0.0
        approved_cnt = db.scalar(select(func.count(LoanPrediction.id)).where(LoanPrediction.approved.is_(True))) or 0

        tier_rows = db.execute(
            select(LoanPrediction.risk_tier, func.count(LoanPrediction.id)).group_by(LoanPrediction.risk_tier)
        ).all()
        decision_rows = db.execute(
            select(LoanPrediction.decision, func.count(LoanPrediction.id)).group_by(LoanPrediction.decision)
        ).all()

        return PortfolioAnalyticsResponse(
            total_predictions=int(total),
            approval_rate=round((approved_cnt / total) if total else 0.0, 4),
            avg_default_probability=round(float(avg_prob), 5),
            risk_tier_counts={str(k): int(v) for k, v in tier_rows},
            decision_counts={str(k): int(v) for k, v in decision_rows},
        )

    @application.get("/v1/analytics/benchmark")
    def model_benchmark() -> dict[str, object]:
        summary_path = cfg.resolve_path(cfg.model_artifacts_dir) / "benchmark_summary.json"
        if not summary_path.exists():
            return {"available": False, "detail": "Run training pipeline to generate benchmark metrics."}
        return {"available": True, **json.loads(summary_path.read_text(encoding="utf-8"))}

    @application.post("/v1/model/reload")
    def reload_model() -> dict[str, object]:
        predictor: LoanApprovalPredictor = application.state.predictor
        loaded = predictor.reload()
        return {"model_loaded": loaded, "model_version": predictor.model_version}

    return application


app = create_app()
