import { ArrowDownRight, ArrowUpRight } from 'lucide-react'
import type { ShapFactor } from '../types'

interface ShapWaterfallProps {
  baseValue?: number
  factors: ShapFactor[]
}

export function ShapWaterfall({ baseValue, factors }: ShapWaterfallProps) {
  if (!factors.length) {
    return <p className="muted-copy">No SHAP feature attributions available.</p>
  }

  const maxAbs = Math.max(...factors.map((f) => Math.abs(f.shap_value)), 0.01)

  return (
    <div className="shap-panel">
      <div className="shap-header">
        <div>
          <h3>SHAP Feature Attributions</h3>
          <p className="muted-copy">
            Log-odds impact relative to population baseline
            {typeof baseValue === 'number' ? ` (${baseValue >= 0 ? '+' : ''}${baseValue.toFixed(3)})` : ''}.
          </p>
        </div>
        <div className="shap-legend">
          <span className="legend-item risk-up">
            <ArrowUpRight size={14} aria-hidden="true" /> Pushes Toward Rejection
          </span>
          <span className="legend-item risk-down">
            <ArrowDownRight size={14} aria-hidden="true" /> Supports Approval
          </span>
        </div>
      </div>

      <ul className="shap-list">
        {factors.map((factor) => {
          const isRiskUp = factor.direction === 'INCREASES_DEFAULT_RISK'
          const widthPct = Math.max(4, Math.min(100, (Math.abs(factor.shap_value) / maxAbs) * 100))
          const signedVal = `${factor.shap_value >= 0 ? '+' : ''}${factor.shap_value.toFixed(4)}`
          const formattedInput =
            typeof factor.feature_value === 'number'
              ? factor.feature_value.toLocaleString(undefined, { maximumFractionDigits: 3 })
              : factor.feature_value

          return (
            <li key={factor.feature} className="shap-row">
              <div className="shap-meta">
                <span className="shap-name">{factor.display_name}</span>
                <span className="shap-val-pill">Value: {formattedInput}</span>
              </div>

              <div className="shap-bar-track" aria-label={`${factor.display_name}: ${signedVal}`}>
                <div
                  className={`shap-bar-fill ${isRiskUp ? 'bar-risk-up' : 'bar-risk-down'}`}
                  style={{ inlineSize: `${widthPct}%` }}
                />
              </div>

              <div className={`shap-impact ${isRiskUp ? 'risk-up' : 'risk-down'}`}>
                {isRiskUp ? <ArrowUpRight size={14} aria-hidden="true" /> : <ArrowDownRight size={14} aria-hidden="true" />}
                <span>{signedVal}</span>
              </div>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
