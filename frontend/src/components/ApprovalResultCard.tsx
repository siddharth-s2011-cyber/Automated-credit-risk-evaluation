import { CheckCircle2, Clock3, XCircle } from 'lucide-react'
import type { LoanDecision, RiskTier } from '../types'

interface ApprovalResultCardProps {
  approved: boolean
  decision: LoanDecision
  riskTier: RiskTier
  approvalProbability: number
  defaultProbability: number
  summaryReason: string
  modelVersion: string
}

const TIER_COLORS: Record<RiskTier, string> = {
  LOW: '#10b981',
  MEDIUM: '#f59e0b',
  HIGH: '#f97316',
  CRITICAL: '#ef4444',
}

export function ApprovalResultCard({
  approved,
  decision,
  riskTier,
  approvalProbability,
  defaultProbability,
  summaryReason,
  modelVersion,
}: ApprovalResultCardProps) {
  const clamped = Math.max(0, Math.min(1, defaultProbability))
  const defaultPct = Math.round(clamped * 1000) / 10
  const approvalPct = Math.round(Math.max(0, Math.min(1, approvalProbability)) * 1000) / 10
  const color = TIER_COLORS[riskTier]

  const radius = 84
  const circumference = Math.PI * radius
  const dashOffset = circumference * (1 - clamped)

  return (
    <div className="gauge-card">
      <div className={`verdict-banner verdict-${decision.toLowerCase()}`}>
        {approved ? (
          <CheckCircle2 size={22} aria-hidden="true" />
        ) : decision === 'MANUAL_REVIEW' ? (
          <Clock3 size={22} aria-hidden="true" />
        ) : (
          <XCircle size={22} aria-hidden="true" />
        )}
        <div>
          <strong className="verdict-title">
            {approved ? 'LOAN APPROVED' : decision === 'MANUAL_REVIEW' ? 'MANUAL REVIEW REQUIRED' : 'LOAN REJECTED'}
          </strong>
          <p className="verdict-reason">{summaryReason}</p>
        </div>
      </div>

      <div className="gauge-svg-wrap">
        <svg
          viewBox="0 0 220 128"
          className="gauge-svg"
          role="img"
          aria-label={`Default probability ${defaultPct}%, Decision ${decision}`}
        >
          <path
            d="M 26 104 A 84 84 0 0 1 194 104"
            fill="none"
            stroke="var(--border-subtle)"
            strokeWidth="16"
            strokeLinecap="round"
          />
          <path
            d="M 26 104 A 84 84 0 0 1 194 104"
            fill="none"
            stroke={color}
            strokeWidth="16"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            style={{ transition: 'stroke-dashoffset 450ms ease, stroke 300ms ease' }}
          />
          <text x="110" y="84" textAnchor="middle" className="gauge-pct">
            {defaultPct.toFixed(1)}%
          </text>
          <text x="110" y="106" textAnchor="middle" className="gauge-label">
            DEFAULT RISK
          </text>
        </svg>
      </div>

      <div className="decision-row">
        <div className="decision-pill-group">
          <span className="meta-caption">Approval Score</span>
          <strong className="approval-pct-val">{approvalPct.toFixed(1)}%</strong>
        </div>
        <div className="decision-pill-group">
          <span className="meta-caption">Risk Tier</span>
          <span className={`tier-badge tier-${riskTier.toLowerCase()}`}>{riskTier}</span>
        </div>
        <div className="decision-pill-group">
          <span className="meta-caption">Model</span>
          <code className="version-tag">{modelVersion}</code>
        </div>
      </div>
    </div>
  )
}
