export type RiskTier = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
export type LoanDecision = 'APPROVED' | 'MANUAL_REVIEW' | 'REJECTED'

export interface LoanApprovalPayload {
  application_id: string
  loan_amnt: number
  term_months: number
  int_rate: number
  grade: string
  sub_grade: string
  purpose: string
  annual_inc: number
  emp_length_years: number
  home_ownership: string
  verification_status: string
  addr_state: string
  initial_list_status: string
  application_type: string
  dti: number
  fico_score: number
  credit_history_months: number
  delinq_2yrs: number
  inq_last_6mths: number
  open_acc: number
  pub_rec: number
  revol_bal: number
  revol_util: number
  total_acc: number
  acc_now_delinq: number
  tot_coll_amt: number
  tot_cur_bal: number
  total_rev_hi_lim: number
  acc_open_past_24mths: number
  avg_cur_bal: number
  bc_util: number
  mort_acc: number
  num_actv_bc_tl: number
  pct_tl_nvr_dlq: number
  percent_bc_gt_75: number
  pub_rec_bankruptcies: number
  tax_liens: number
  tot_hi_cred_lim: number
}

export interface ShapFactor {
  feature: string
  display_name: string
  feature_value: string | number
  shap_value: number
  direction: 'INCREASES_DEFAULT_RISK' | 'SUPPORTS_APPROVAL'
}

export interface ShapExplanation {
  base_value: number
  summary_reason: string
  top_factors: ShapFactor[]
}

export interface LoanApprovalResponse {
  prediction_id: string
  application_id: string
  approved: boolean
  decision: LoanDecision
  risk_tier: RiskTier
  approval_probability: number
  default_probability: number
  model_version: string
  explanation: ShapExplanation
  created_at: string
}

export interface PredictionHistoryItem {
  prediction_id: string
  application_id: string
  loan_amnt: number
  annual_inc: number
  fico_score: number
  dti: number
  int_rate: number
  grade: string
  approved: boolean
  decision: LoanDecision
  risk_tier: RiskTier
  approval_probability: number
  default_probability: number
  summary_reason: string
  model_version: string
  shap_top_factors: ShapFactor[]
  created_at: string
}

export interface PortfolioAnalytics {
  total_predictions: number
  approval_rate: number
  avg_default_probability: number
  risk_tier_counts: Record<string, number>
  decision_counts: Record<string, number>
}

export interface HealthStatus {
  status: string
  database_connected: boolean
  model_loaded: boolean
  model_version: string
}

export interface ModelMetrics {
  roc_auc: number
  pr_auc: number
  f1: number
  precision: number
  recall: number
  brier_score: number
  f1_tuned_threshold?: number
  optimal_threshold?: number
}

export interface BenchmarkSummary {
  available: boolean
  total_gold_rows?: number
  train_rows?: number
  test_rows?: number
  positive_rate_test?: number
  logistic_regression?: { run_id: string; metrics: ModelMetrics }
  xgboost?: { run_id: string; metrics: ModelMetrics }
}
