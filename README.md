# LoanLens AI — Explainable Loan Approval System (2.26M LendingClub Loans)

An end-to-end big-data underwriting and explainable ML platform built on the real **2.26M-row LendingClub (`accepted_2007_to_2018Q4.csv`, 1.68 GB)** dataset using **PySpark**, **Apache Airflow**, **XGBoost**, **SHAP**, **scikit-learn**, **MLflow**, **FastAPI**, **PostgreSQL**, **React (TypeScript + Vite)**, and **Docker Compose**.

## Architecture

```mermaid
flowchart LR
    RAW[Raw CSV 1.68 GB<br/>2.26M Rows / 151 Cols] --> BRONZE[PySpark Bronze Layer<br/>Partitioned Parquet + Audit]
    BRONZE --> SILVER[PySpark Silver Layer<br/>Parallel Cleaning &amp; Quarantine]
    SILVER --> GOLD[PySpark Gold Layer<br/>Leakage-Free Ratios &amp; Features]
    GOLD --> DQ[Data Quality Gates]
    DQ --> TRAIN[LogReg Baseline vs XGBoost]
    TRAIN --> MLFLOW[MLflow Tracking &amp; Registry]
    TRAIN --> SHAP[SHAP TreeExplainer]
    MLFLOW --> API[FastAPI Approval Service]
    SHAP --> API
    API --> PG[(PostgreSQL / SQLite Audit Log)]
    REACT[React TypeScript Dashboard] <--> API
    AF[Apache Airflow DAGs] -. schedules .-> BRONZE
    AF -. schedules .-> TRAIN
```

## Key Features

1. **Distributed PySpark ETL (`src/etl/`)**:
   - **Bronze (`bronze_ingest.py`)**: Reads the 1.68 GB LendingClub CSV in parallel partitions, prunes 100+ free-text/post-origination leakage columns, and appends `_ingested_at`, `_batch_id`, and `_source_file`.
   - **Silver (`silver_transform.py`)**: Cleans messy strings (`" 36 months"`, `"10+ years"`, `"Dec-2015"`), deduplicates by `loan_id`, filters to finalized loan outcomes (`Fully Paid`, `Charged Off`, `Default`), and routes incomplete/invalid records to `data/silver/quarantine/loans`.
   - **Gold (`gold_features.py`)**: Engineers underwriting ratios (`fico_score`, `credit_history_months`, `loan_to_income_ratio`, `installment_to_monthly_income`, `credit_limit_utilization`, `delinq_per_year_history`, risk flags).
   - **Data Quality (`data_quality.py`)**: Validates non-empty rows, unique `loan_id`s, zero nulls in core features, and valid binary `default_flag`.

2. **Apache Airflow Orchestration (`dags/`)**:
   - `lendingclub_pyspark_etl_and_training`: Daily DAG chaining raw verification, Bronze, parallel Silver cleaning, Gold feature engineering, data quality checks, and XGBoost/MLflow training with retries and failure callbacks.
   - `batch_loan_approval_scoring`: Scheduled 6-hour DAG batch-scoring Gold loans via FastAPI into PostgreSQL.

3. **XGBoost + SHAP Loan Approval & Explanations (`src/ml/`)**:
   - Chronological out-of-time split (`< 2017-01-01` train / `>= 2017-01-01` test) benchmarking balanced **Logistic Regression** vs **XGBoost** (`ROC-AUC`, `PR-AUC`, `F1`, `Brier Score`).
   - `ShapApprovalExplainer` translates local `TreeExplainer` values into both diverging feature attributions and plain-English explanations answering **whether a loan was approved, and if rejected, why**.

4. **FastAPI + PostgreSQL + React Dashboard (`src/api/` & `frontend/`)**:
   - FastAPI endpoints: `POST /v1/loans/score`, `GET /v1/predictions`, `GET /v1/predictions/{id}`, `GET /v1/analytics/summary`, `GET /v1/analytics/benchmark`, `GET /health`.
   - React TypeScript UI (`frontend/`): Loan Approval Simulator with presets, SVG risk gauge + approval verdict banner, SHAP waterfall bars, filterable PostgreSQL Audit Log with `<dialog>` detail modal, and Model Benchmark view.

## Quickstart

### Option A: Run Locally (FastAPI + React)
```powershell
# 1. Run parallel PySpark ETL on data/raw/accepted_2007_to_2018Q4.csv
.\.venv\Scripts\python.exe -m src.etl.run_pipeline

# 2. Train & benchmark Logistic Regression vs XGBoost, track in MLflow, save SHAP bundle
.\.venv\Scripts\python.exe -m src.ml.train

# 3. Start FastAPI backend
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload --port 8000

# 4. Start React dashboard (in a second terminal)
cd frontend
npm run dev
```
Open `http://localhost:5173`.

### Option B: Run Full Stack in Docker (PostgreSQL + MLflow + Airflow + FastAPI + React)
```powershell
docker-compose up --build -d
```
- **React Dashboard**: `http://localhost:3000`
- **FastAPI Docs**: `http://localhost:8000/docs`
- **Airflow UI**: `http://localhost:8080` (`admin` / `admin`)
- **MLflow UI**: `http://localhost:5000`
