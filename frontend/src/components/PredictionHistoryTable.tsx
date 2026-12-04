import { useRef, useState } from 'react'
import { Eye, Search, X } from 'lucide-react'
import type { PredictionHistoryItem } from '../types'
import { ShapWaterfall } from './ShapWaterfall'

interface PredictionHistoryTableProps {
  predictions: PredictionHistoryItem[]
  selectedDecision: string
  onDecisionChange: (decision: string) => void
  searchFilter: string
  onSearchFilterChange: (value: string) => void
  onSearchSubmit: () => void
}

const DECISION_FILTERS = ['ALL', 'APPROVED', 'MANUAL_REVIEW', 'REJECTED']

export function PredictionHistoryTable({
  predictions,
  selectedDecision,
  onDecisionChange,
  searchFilter,
  onSearchFilterChange,
  onSearchSubmit,
}: PredictionHistoryTableProps) {
  const [selectedItem, setSelectedItem] = useState<PredictionHistoryItem | null>(null)
  const dialogRef = useRef<HTMLDialogElement>(null)

  const openModal = (item: PredictionHistoryItem) => {
    setSelectedItem(item)
    dialogRef.current?.showModal()
  }

  const closeModal = () => {
    dialogRef.current?.close()
    setSelectedItem(null)
  }

  return (
    <section className="panel-card" aria-labelledby="history-heading">
      <div className="history-toolbar">
        <div>
          <h2 id="history-heading">Loan Approval Audit Log</h2>
          <p className="muted-copy">
            Persisted underwriting verdicts, risk scores, and SHAP explanations.
          </p>
        </div>

        <div className="history-controls">
          <div className="tier-pills" role="group" aria-label="Filter by approval decision">
            {DECISION_FILTERS.map((dec) => (
              <button
                key={dec}
                type="button"
                className={`pill-btn ${selectedDecision === dec ? 'pill-active' : ''}`}
                onClick={() => onDecisionChange(dec)}
              >
                {dec.replace('_', ' ')}
              </button>
            ))}
          </div>

          <search>
            <form
              className="search-form"
              onSubmit={(e) => {
                e.preventDefault()
                onSearchSubmit()
              }}
            >
              <label htmlFor="app-search" className="visually-hidden">
                Filter by Application ID
              </label>
              <input
                id="app-search"
                type="search"
                placeholder="Application ID (e.g. LC-2026)"
                value={searchFilter}
                onChange={(e) => onSearchFilterChange(e.target.value)}
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
              />
              <button type="submit" className="btn-ghost" aria-label="Search applications">
                <Search size={15} aria-hidden="true" />
              </button>
            </form>
          </search>
        </div>
      </div>

      {predictions.length === 0 ? (
        <div className="empty-state">
          <p>No loan evaluations saved yet. Submit an application in the simulator to view history here.</p>
        </div>
      ) : (
        <div
          tabIndex={0}
          role="region"
          aria-labelledby="history-table-caption"
          className="table-wrapper"
        >
          <table className="audit-table">
            <caption id="history-table-caption" className="visually-hidden">
              Loan approval decision audit history
            </caption>
            <thead>
              <tr>
                <th>Application</th>
                <th>Loan Amt</th>
                <th>FICO</th>
                <th>DTI</th>
                <th>Rate / Grade</th>
                <th>Default Risk</th>
                <th>Decision</th>
                <th>SHAP</th>
              </tr>
            </thead>
            <tbody>
              {predictions.map((item) => (
                <tr key={item.prediction_id}>
                  <th scope="row">{item.application_id}</th>
                  <td data-label="Loan Amt">${item.loan_amnt.toLocaleString()}</td>
                  <td data-label="FICO">{item.fico_score}</td>
                  <td data-label="DTI">{item.dti.toFixed(1)}%</td>
                  <td data-label="Rate / Grade">
                    {item.int_rate.toFixed(2)}% ({item.grade})
                  </td>
                  <td data-label="Default Risk">
                    <strong>{(item.default_probability * 100).toFixed(1)}%</strong>
                  </td>
                  <td data-label="Decision">
                    <span className={`decision-badge decision-${item.decision.toLowerCase()}`}>
                      {item.decision.replace('_', ' ')}
                    </span>
                  </td>
                  <td data-label="SHAP">
                    <button
                      type="button"
                      className="btn-ghost btn-sm"
                      onClick={() => openModal(item)}
                      aria-label={`Inspect SHAP explanation for ${item.application_id}`}
                    >
                      <Eye size={14} aria-hidden="true" /> Why?
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <dialog ref={dialogRef} className="shap-dialog" aria-labelledby="dialog-title">
        {selectedItem && (
          <div className="dialog-body">
            <div className="dialog-header">
              <div>
                <h3 id="dialog-title">Decision Explanation: {selectedItem.application_id}</h3>
                <p className="muted-copy">
                  Evaluated {new Date(selectedItem.created_at).toLocaleString()} • Model{' '}
                  <code>{selectedItem.model_version}</code>
                </p>
              </div>
              <button
                type="button"
                className="btn-ghost"
                onClick={closeModal}
                aria-label="Close explanation dialog"
              >
                <X size={18} aria-hidden="true" />
              </button>
            </div>

            <div className="dialog-summary-pills">
              <span className={`decision-badge decision-${selectedItem.decision.toLowerCase()}`}>
                {selectedItem.decision.replace('_', ' ')}
              </span>
              <span className={`tier-badge tier-${selectedItem.risk_tier.toLowerCase()}`}>
                {selectedItem.risk_tier} RISK
              </span>
              <span className="meta-stat">
                Default Risk: <strong>{(selectedItem.default_probability * 100).toFixed(1)}%</strong>
              </span>
            </div>

            <p className="verdict-reason-box">{selectedItem.summary_reason}</p>
            <ShapWaterfall factors={selectedItem.shap_top_factors} />
          </div>
        )}
      </dialog>
    </section>
  )
}
