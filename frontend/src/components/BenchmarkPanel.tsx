import type { BenchmarkSummary } from '../types'

interface BenchmarkPanelProps {
  benchmark: BenchmarkSummary | null
}

export function BenchmarkPanel({ benchmark }: BenchmarkPanelProps) {
  if (!benchmark || !benchmark.available || !benchmark.logistic_regression || !benchmark.xgboost) {
    return (
      <section className="panel-card">
        <h2>MLflow Model Benchmark</h2>
        <p className="muted-copy">
          Run <code>python -m src.ml.train</code> after PySpark ETL to generate out-of-time benchmark metrics.
        </p>
      </section>
    )
  }

  const lr = benchmark.logistic_regression.metrics
  const xgb = benchmark.xgboost.metrics

  const rows: { metric: string; lrVal: number; xgbVal: number; lowerIsBetter?: boolean }[] = [
    { metric: 'ROC-AUC', lrVal: lr.roc_auc, xgbVal: xgb.roc_auc },
    { metric: 'PR-AUC (Avg Precision)', lrVal: lr.pr_auc, xgbVal: xgb.pr_auc },
    { metric: 'F1 Score (@ 0.50)', lrVal: lr.f1, xgbVal: xgb.f1 },
    { metric: 'Precision', lrVal: lr.precision, xgbVal: xgb.precision },
    { metric: 'Recall', lrVal: lr.recall, xgbVal: xgb.recall },
    { metric: 'Brier Score (Calibration)', lrVal: lr.brier_score, xgbVal: xgb.brier_score, lowerIsBetter: true },
  ]

  return (
    <section className="panel-card" aria-labelledby="benchmark-heading">
      <div className="benchmark-header">
        <div>
          <h2 id="benchmark-heading">Out-of-Time LendingClub Model Benchmark (MLflow)</h2>
          <p className="muted-copy">
            Gold cleaned loans: {benchmark.total_gold_rows?.toLocaleString()} total •{' '}
            {benchmark.train_rows?.toLocaleString()} pre-2017 train /{' '}
            {benchmark.test_rows?.toLocaleString()} 2017–2018 test rows (
            {((benchmark.positive_rate_test ?? 0) * 100).toFixed(1)}% default rate).
          </p>
        </div>
        <div className="run-ids">
          <code>LR run: {benchmark.logistic_regression.run_id.slice(0, 8)}</code>
          <code>XGB run: {benchmark.xgboost.run_id.slice(0, 8)}</code>
        </div>
      </div>

      <div className="table-wrapper" tabIndex={0} role="region" aria-label="Model benchmark comparison">
        <table className="audit-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Logistic Regression (Baseline)</th>
              <th>XGBoost (Champion)</th>
              <th>Delta</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const diff = r.xgbVal - r.lrVal
              const improved = r.lowerIsBetter ? diff < 0 : diff > 0
              const sign = diff >= 0 ? '+' : ''
              return (
                <tr key={r.metric}>
                  <th scope="row">{r.metric}</th>
                  <td data-label="Logistic Regression">{r.lrVal.toFixed(4)}</td>
                  <td data-label="XGBoost">
                    <strong>{r.xgbVal.toFixed(4)}</strong>
                  </td>
                  <td data-label="Delta">
                    <span className={improved ? 'risk-down' : 'muted-copy'}>
                      {sign}
                      {diff.toFixed(4)}
                    </span>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
