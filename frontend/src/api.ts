import type {
  BenchmarkSummary,
  HealthStatus,
  LoanApprovalPayload,
  LoanApprovalResponse,
  PortfolioAnalytics,
  PredictionHistoryItem,
} from './types'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '/api'

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  })
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const body = (await res.json()) as { detail?: string }
      if (body.detail) detail = body.detail
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail)
  }
  return (await res.json()) as T
}

export function fetchHealth(): Promise<HealthStatus> {
  return requestJson<HealthStatus>('/health')
}

export function scoreLoanApplication(
  payload: LoanApprovalPayload,
  topK = 8,
): Promise<LoanApprovalResponse> {
  return requestJson<LoanApprovalResponse>(`/v1/loans/score?top_k=${topK}`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function fetchPredictions(params?: {
  limit?: number
  decision?: string
  searchId?: string
}): Promise<PredictionHistoryItem[]> {
  const search = new URLSearchParams()
  search.set('limit', String(params?.limit ?? 100))
  if (params?.decision && params.decision !== 'ALL') {
    search.set('decision', params.decision)
  }
  if (params?.searchId?.trim()) {
    search.set('search_id', params.searchId.trim())
  }
  return requestJson<PredictionHistoryItem[]>(`/v1/predictions?${search.toString()}`)
}

export function fetchPortfolioAnalytics(): Promise<PortfolioAnalytics> {
  return requestJson<PortfolioAnalytics>('/v1/analytics/summary')
}

export function fetchBenchmarkSummary(): Promise<BenchmarkSummary> {
  return requestJson<BenchmarkSummary>('/v1/analytics/benchmark')
}
