FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.30.0" \
    "sqlalchemy>=2.0.30" \
    "psycopg2-binary>=2.9.9" \
    "pydantic>=2.8.0" \
    "pydantic-settings>=2.4.0" \
    "python-dotenv>=1.0.1" \
    "scikit-learn>=1.5.0" \
    "xgboost>=2.1.0" \
    "shap>=0.46.0" \
    "mlflow>=2.16.0" \
    "pandas>=2.2.0" \
    "numpy>=1.26.0" \
    "joblib>=1.4.0"

COPY config /app/config
COPY src /app/src
COPY artifacts/models /app/artifacts/models

EXPOSE 8000

CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
