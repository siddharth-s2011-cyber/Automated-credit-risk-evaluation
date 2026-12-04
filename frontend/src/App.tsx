import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Database,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react'
import {
  fetchBenchmarkSummary,
  fetchHealth,
  fetchPortfolioAnalytics,
  fetchPredictions,
  scoreLoanApplication,
} from './api'
import { ApprovalResultCard } from './components/ApprovalResultCard'
import { BenchmarkPanel } from './components/BenchmarkPanel'
import { LoanApprovalForm } from './components/LoanApprovalForm'
import { PredictionHistoryTable } from './components/PredictionHistoryTable'
import { ShapWaterfall } from './components/ShapWaterfall'
import type {
  BenchmarkSummary,
  HealthStatus,
  LoanApprovalPayload,
  LoanApprovalResponse,
  PortfolioAnalytics,
  PredictionHistoryItem,
} from './types'

type ActiveTab = 'workbench' | 'history' | 'benchmark'

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('workbench')
  const [health, setHealth] = useState<HealthStatus | null>(null)
  const [analytics, setAnalytics] = useState<PortfolioAnalytics | null>(null)
  const [benchmark, setBenchmark] = useState<BenchmarkSummary | null>(null)
  const [predictions, setPredictions] = useState<PredictionHistoryItem[]>([])
  const [latestResult, setLatestResult] = useState<LoanApprovalResponse | null>(null)

  const [selectedDecision, setSelectedDecision] = useState<string>('ALL')
  const [searchFilter, setSearchFilter] = useState<string>('')
  const [isScoring, setIsScoring] = useState<boolean>(false)
  const [statusMessage, setStatusMessage] = useState<string>('')
  const [errorMessage, setErrorMessage] = useState<string>('')

  const loadDashboardData = useCallback(async () => {
    try {
      const [h, a, b, p] = await Promise.all([
        fetchHealth(),
        fetchPortfolioAnalytics(),
        fetchBenchmarkSummary(),
        fetchPredictions({ limit: 100, decision: selectedDecision, searchId: searchFilter }),
      ])
      setHealth(h)
      setAnalytics(a)
      setBenchmark(b)
      setPredictions(p)
      setErrorMessage('')
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? `Backend warning: ${err.message}. Ensure FastAPI is running on port 8000.`
          : 'Unable to reach FastAPI service.',
      )
    }
  }, [selectedDecision, searchFilter])

  useEffect(() => {
    void loadDashboardData()
  }, [loadDashboardData])

  const handleScoreSubmit = async (payload: LoanApprovalPayload) => {
    setIsScoring(true)
    setErrorMessage('')
    setStatusMessage('')
    try {
      const result = await scoreLoanApplication(payload, 8)
      setLatestResult(result)
      setStatusMessage(result.explanation.summary_reason)
      await loadDashboardData()
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Loan evaluation failed.')
    } finally {
      setIsScoring(false)
    }
  }

  const totalCount = analytics?.total_predictions ?? 0
  const approvalRatePct = (analytics?.approval_rate ?? 0) * 100
  const rejectedCount = analytics?.decision_counts?.REJECTED ?? 0

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <div className="brand-icon" aria-hidden="true">
            <ShieldCheck size={22} />
          </div>
          <div>
            <h1>LoanLens AI</h1>
            <p className="brand-subtitle">
              PySpark 2.26M-Row ETL • Airflow • XGBoost + SHAP Loan Approval System
            </p>
          </div>
        </div>

        <div className="topbar-actions">
          <div className={`health-pill ${health?.status === 'healthy' ? 'health-ok' : 'health-warn'}`}>
            <span className="health-dot" aria-hidden="true" />
            <span>
              {health
                ? `${health.status.toUpperCase()} • ${health.model_version}`
                : 'Connecting to FastAPI...'}
            </span>
          </div>

          <button type="button" className="btn-ghost" onClick={() => void loadDashboardData()}>
            <RefreshCw size={15} aria-hidden="true" /> Refresh
          </button>
        </div>
      </header>

      <main className="main-container">
        <div role="status" aria-live="polite">
          {statusMessage && <div className="banner banner-success">{statusMessage}</div>}
          {errorMessage && <div className="banner banner-error">{errorMessage}</div>}
        </div>

        <section className="kpi-grid" aria-label="Portfolio Decision Metrics">
          <article className="kpi-card">
            <div className="kpi-top">
              <span className="kpi-label">Applications Evaluated</span>
              <Database size={18} className="kpi-icon" aria-hidden="true" />
            </div>
            <strong className="kpi-value">{totalCount.toLocaleString()}</strong>
            <span className="kpi-foot">Saved in decision database</span>
          </article>

          <article className="kpi-card">
            <div className="kpi-top">
              <span className="kpi-label">Approval Rate</span>
              <CheckCircle2 size={18} className="kpi-icon kpi-ok" aria-hidden="true" />
            </div>
            <strong className="kpi-value">{approvalRatePct.toFixed(1)}%</strong>
            <span className="kpi-foot">{analytics?.decision_counts?.APPROVED ?? 0} approved</span>
          </article>

          <article className="kpi-card">
            <div className="kpi-top">
              <span className="kpi-label">Avg Default Risk</span>
              <Activity size={18} className="kpi-icon" aria-hidden="true" />
            </div>
            <strong className="kpi-value">
              {((analytics?.avg_default_probability ?? 0) * 100).toFixed(1)}%
            </strong>
            <span className="kpi-foot">Across scored applications</span>
          </article>

          <article className="kpi-card">
            <div className="kpi-top">
              <span className="kpi-label">Loans Rejected</span>
              <ShieldAlert size={18} className="kpi-icon kpi-danger" aria-hidden="true" />
            </div>
            <strong className="kpi-value">{rejectedCount}</strong>
            <span className="kpi-foot">With SHAP rejection reasons</span>
          </article>
        </section>

        <nav className="tab-bar" aria-label="Dashboard Views">
          <button
            type="button"
            className={`tab-btn ${activeTab === 'workbench' ? 'tab-active' : ''}`}
            onClick={() => setActiveTab('workbench')}
          >
            Loan Approval &amp; SHAP Explainer
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'history' ? 'tab-active' : ''}`}
            onClick={() => setActiveTab('history')}
          >
            Audit History ({predictions.length})
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'benchmark' ? 'tab-active' : ''}`}
            onClick={() => setActiveTab('benchmark')}
          >
            <BarChart3 size={15} aria-hidden="true" /> Model Benchmark
          </button>
        </nav>

        {activeTab === 'workbench' && (
          <div className="workbench-grid">
            <section className="panel-card">
              <LoanApprovalForm onSubmit={handleScoreSubmit} isSubmitting={isScoring} />
            </section>

            <section className="panel-card explain-column" aria-labelledby="explain-heading">
              <div>
                <h2 id="explain-heading">Approval Verdict &amp; SHAP Reasons</h2>
                <p className="muted-copy">
                  Determines whether the loan is approved and explains the exact drivers behind the decision.
                </p>
              </div>

              {latestResult ? (
                <div className="explain-content">
                  <ApprovalResultCard
                    approved={latestResult.approved}
                    decision={latestResult.decision}
                    riskTier={latestResult.risk_tier}
                    approvalProbability={latestResult.approval_probability}
                    defaultProbability={latestResult.default_probability}
                    summaryReason={latestResult.explanation.summary_reason}
                    modelVersion={latestResult.model_version}
                  />
                  <ShapWaterfall
                    baseValue={latestResult.explanation.base_value}
                    factors={latestResult.explanation.top_factors}
                  />
                </div>
              ) : (
                <div className="empty-explain">
                  <p>
                    Select a borrower preset or enter custom details on the left, then click{' '}
                    <strong>Check Loan Approval</strong> to see the approval decision and SHAP explanation.
                  </p>
                </div>
              )}
            </section>
          </div>
        )}

        {activeTab === 'history' && (
          <PredictionHistoryTable
            predictions={predictions}
            selectedDecision={selectedDecision}
            onDecisionChange={setSelectedDecision}
            searchFilter={searchFilter}
            onSearchFilterChange={setSearchFilter}
            onSearchSubmit={() => void loadDashboardData()}
          />
        )}

        {activeTab === 'benchmark' && <BenchmarkPanel benchmark={benchmark} />}
      </main>
    </div>
  )
}
