import { useState, type FormEvent } from 'react'
import { Send, Sparkles } from 'lucide-react'
import type { LoanApprovalPayload } from '../types'

interface LoanApprovalFormProps {
  onSubmit: (payload: LoanApprovalPayload) => Promise<void>
  isSubmitting: boolean
}

const PRESETS: Record<string, { label: string; payload: LoanApprovalPayload }> = {
  prime: {
    label: 'Prime Grade A (Approved)',
    payload: {
      application_id: 'LC-2026-1001',
      loan_amnt: 12000,
      term_months: 36,
      int_rate: 7.49,
      grade: 'A',
      sub_grade: 'A3',
      purpose: 'DEBT_CONSOLIDATION',
      annual_inc: 118000,
      emp_length_years: 10,
      home_ownership: 'MORTGAGE',
      verification_status: 'VERIFIED',
      addr_state: 'CA',
      initial_list_status: 'W',
      application_type: 'INDIVIDUAL',
      dti: 9.8,
      fico_score: 765,
      credit_history_months: 216,
      delinq_2yrs: 0,
      inq_last_6mths: 0,
      open_acc: 11,
      pub_rec: 0,
      revol_bal: 8400,
      revol_util: 19.5,
      total_acc: 28,
      acc_now_delinq: 0,
      tot_coll_amt: 0,
      tot_cur_bal: 215000,
      total_rev_hi_lim: 48000,
      acc_open_past_24mths: 2,
      avg_cur_bal: 19500,
      bc_util: 18.0,
      mort_acc: 2,
      num_actv_bc_tl: 3,
      pct_tl_nvr_dlq: 100,
      percent_bc_gt_75: 0,
      pub_rec_bankruptcies: 0,
      tax_liens: 0,
      tot_hi_cred_lim: 285000,
    },
  },
  review: {
    label: 'Borderline Grade C (Review)',
    payload: {
      application_id: 'LC-2026-1002',
      loan_amnt: 18000,
      term_months: 36,
      int_rate: 13.99,
      grade: 'C',
      sub_grade: 'C4',
      purpose: 'DEBT_CONSOLIDATION',
      annual_inc: 64000,
      emp_length_years: 4,
      home_ownership: 'RENT',
      verification_status: 'SOURCE VERIFIED',
      addr_state: 'TX',
      initial_list_status: 'W',
      application_type: 'INDIVIDUAL',
      dti: 21.4,
      fico_score: 682,
      credit_history_months: 132,
      delinq_2yrs: 0,
      inq_last_6mths: 1,
      open_acc: 10,
      pub_rec: 0,
      revol_bal: 14500,
      revol_util: 56.0,
      total_acc: 21,
      acc_now_delinq: 0,
      tot_coll_amt: 0,
      tot_cur_bal: 48000,
      total_rev_hi_lim: 26000,
      acc_open_past_24mths: 4,
      avg_cur_bal: 4800,
      bc_util: 58.0,
      mort_acc: 0,
      num_actv_bc_tl: 4,
      pct_tl_nvr_dlq: 94.5,
      percent_bc_gt_75: 33.3,
      pub_rec_bankruptcies: 0,
      tax_liens: 0,
      tot_hi_cred_lim: 72000,
    },
  },
  rejected: {
    label: 'High-Risk Grade E/F (Rejected)',
    payload: {
      application_id: 'LC-2026-1003',
      loan_amnt: 28000,
      term_months: 60,
      int_rate: 23.99,
      grade: 'E',
      sub_grade: 'E4',
      purpose: 'SMALL_BUSINESS',
      annual_inc: 42000,
      emp_length_years: 1,
      home_ownership: 'RENT',
      verification_status: 'VERIFIED',
      addr_state: 'FL',
      initial_list_status: 'F',
      application_type: 'INDIVIDUAL',
      dti: 36.8,
      fico_score: 642,
      credit_history_months: 78,
      delinq_2yrs: 2,
      inq_last_6mths: 4,
      open_acc: 14,
      pub_rec: 1,
      revol_bal: 24500,
      revol_util: 89.2,
      total_acc: 19,
      acc_now_delinq: 0,
      tot_coll_amt: 650,
      tot_cur_bal: 54000,
      total_rev_hi_lim: 27500,
      acc_open_past_24mths: 9,
      avg_cur_bal: 3850,
      bc_util: 91.0,
      mort_acc: 0,
      num_actv_bc_tl: 6,
      pct_tl_nvr_dlq: 82.0,
      percent_bc_gt_75: 80.0,
      pub_rec_bankruptcies: 1,
      tax_liens: 0,
      tot_hi_cred_lim: 60000,
    },
  },
}

export function LoanApprovalForm({ onSubmit, isSubmitting }: LoanApprovalFormProps) {
  const [form, setForm] = useState<LoanApprovalPayload>(PRESETS.prime.payload)

  const updateField = <K extends keyof LoanApprovalPayload>(
    key: K,
    value: LoanApprovalPayload[K],
  ) => {
    setForm((prev) => ({ ...prev, [key]: value }))
  }

  const handlePreset = (key: string) => {
    const preset = PRESETS[key]
    if (!preset) return
    const suffix = Math.floor(1000 + Math.random() * 8999)
    setForm({
      ...preset.payload,
      application_id: `LC-2026-${suffix}`,
    })
  }

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    if (!e.currentTarget.reportValidity()) return
    await onSubmit(form)
  }

  const ltiPct = (form.loan_amnt / Math.max(form.annual_inc, 1)) * 100
  const monthlyRate = form.int_rate / 100 / 12
  const estInstallment =
    monthlyRate > 0
      ? (form.loan_amnt * (monthlyRate * (1 + monthlyRate) ** form.term_months)) /
        ((1 + monthlyRate) ** form.term_months - 1)
      : form.loan_amnt / Math.max(form.term_months, 1)

  return (
    <form className="scoring-form" onSubmit={handleSubmit} aria-labelledby="scoring-form-heading">
      <div className="form-header-row">
        <div>
          <h2 id="scoring-form-heading">Loan Approval Simulator</h2>
          <p className="muted-copy">
            Check whether a borrower&apos;s loan is approved and inspect SHAP reasons if rejected.
          </p>
        </div>

        <div className="preset-bar" role="group" aria-label="Applicant Presets">
          <span className="preset-label">
            <Sparkles size={14} aria-hidden="true" /> Presets:
          </span>
          {Object.entries(PRESETS).map(([key, item]) => (
            <button
              key={key}
              type="button"
              className="btn-ghost"
              onClick={() => handlePreset(key)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      <fieldset className="form-fieldset">
        <legend>Loan Terms &amp; LendingClub Grade</legend>
        <div className="form-grid">
          <div className="field">
            <label htmlFor="application_id">
              Application ID <span aria-hidden="true">*</span>
            </label>
            <input
              id="application_id"
              name="application_id"
              type="text"
              required
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              value={form.application_id}
              onChange={(e) => updateField('application_id', e.target.value)}
            />
          </div>

          <div className="field">
            <label htmlFor="loan_amnt">
              Loan Amount ($) <span aria-hidden="true">*</span>
            </label>
            <input
              id="loan_amnt"
              name="loan_amnt"
              type="number"
              min={500}
              max={100000}
              step={500}
              required
              value={form.loan_amnt}
              onChange={(e) => updateField('loan_amnt', Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label htmlFor="term_months">Term (Months)</label>
            <select
              id="term_months"
              name="term_months"
              value={form.term_months}
              onChange={(e) => updateField('term_months', Number(e.target.value))}
            >
              <option value={36}>36 months</option>
              <option value={60}>60 months</option>
            </select>
          </div>

          <div className="field">
            <label htmlFor="int_rate">
              Interest Rate (%) <span aria-hidden="true">*</span>
            </label>
            <input
              id="int_rate"
              name="int_rate"
              type="number"
              min={3}
              max={40}
              step={0.1}
              required
              value={form.int_rate}
              onChange={(e) => updateField('int_rate', Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label htmlFor="grade">Credit Grade</label>
            <select
              id="grade"
              name="grade"
              value={form.grade}
              onChange={(e) => {
                const g = e.target.value
                updateField('grade', g)
                updateField('sub_grade', `${g}3`)
              }}
            >
              {['A', 'B', 'C', 'D', 'E', 'F', 'G'].map((g) => (
                <option key={g} value={g}>
                  Grade {g}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="purpose">Loan Purpose</label>
            <select
              id="purpose"
              name="purpose"
              value={form.purpose}
              onChange={(e) => updateField('purpose', e.target.value)}
            >
              <option value="DEBT_CONSOLIDATION">DEBT_CONSOLIDATION</option>
              <option value="CREDIT_CARD">CREDIT_CARD</option>
              <option value="HOME_IMPROVEMENT">HOME_IMPROVEMENT</option>
              <option value="MAJOR_PURCHASE">MAJOR_PURCHASE</option>
              <option value="SMALL_BUSINESS">SMALL_BUSINESS</option>
              <option value="MEDICAL">MEDICAL</option>
              <option value="OTHER">OTHER</option>
            </select>
          </div>
        </div>
      </fieldset>

      <fieldset className="form-fieldset">
        <legend>Borrower Financial &amp; Credit Bureau History</legend>
        <div className="form-grid">
          <div className="field">
            <label htmlFor="annual_inc">
              Annual Income ($) <span aria-hidden="true">*</span>
            </label>
            <input
              id="annual_inc"
              name="annual_inc"
              type="number"
              min={1000}
              step={1000}
              required
              value={form.annual_inc}
              onChange={(e) => updateField('annual_inc', Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label htmlFor="fico_score">
              FICO Score (300–850) <span aria-hidden="true">*</span>
            </label>
            <input
              id="fico_score"
              name="fico_score"
              type="number"
              min={300}
              max={850}
              required
              value={form.fico_score}
              onChange={(e) => updateField('fico_score', Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label htmlFor="dti">
              DTI Ratio (%) <span aria-hidden="true">*</span>
            </label>
            <input
              id="dti"
              name="dti"
              type="number"
              min={0}
              max={100}
              step={0.1}
              required
              value={form.dti}
              onChange={(e) => updateField('dti', Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label htmlFor="revol_util">Revolving Util (%)</label>
            <input
              id="revol_util"
              name="revol_util"
              type="number"
              min={0}
              max={150}
              step={0.5}
              value={form.revol_util}
              onChange={(e) => updateField('revol_util', Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label htmlFor="home_ownership">Home Ownership</label>
            <select
              id="home_ownership"
              name="home_ownership"
              value={form.home_ownership}
              onChange={(e) => updateField('home_ownership', e.target.value)}
            >
              <option value="MORTGAGE">MORTGAGE</option>
              <option value="RENT">RENT</option>
              <option value="OWN">OWN</option>
            </select>
          </div>

          <div className="field">
            <label htmlFor="emp_length_years">Employment (Years)</label>
            <input
              id="emp_length_years"
              name="emp_length_years"
              type="number"
              min={0}
              max={40}
              step={0.5}
              value={form.emp_length_years}
              onChange={(e) => updateField('emp_length_years', Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label htmlFor="delinq_2yrs">Delinquencies (2 Yrs)</label>
            <input
              id="delinq_2yrs"
              name="delinq_2yrs"
              type="number"
              min={0}
              max={30}
              value={form.delinq_2yrs}
              onChange={(e) => updateField('delinq_2yrs', Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label htmlFor="inq_last_6mths">Inquiries (6 Mos)</label>
            <input
              id="inq_last_6mths"
              name="inq_last_6mths"
              type="number"
              min={0}
              max={30}
              value={form.inq_last_6mths}
              onChange={(e) => updateField('inq_last_6mths', Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label htmlFor="pub_rec_bankruptcies">Prior Bankruptcies</label>
            <input
              id="pub_rec_bankruptcies"
              name="pub_rec_bankruptcies"
              type="number"
              min={0}
              max={10}
              value={form.pub_rec_bankruptcies}
              onChange={(e) => updateField('pub_rec_bankruptcies', Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label htmlFor="acc_open_past_24mths">New Accts (24 Mos)</label>
            <input
              id="acc_open_past_24mths"
              name="acc_open_past_24mths"
              type="number"
              min={0}
              max={40}
              value={form.acc_open_past_24mths}
              onChange={(e) => updateField('acc_open_past_24mths', Number(e.target.value))}
            />
          </div>
        </div>
      </fieldset>

      <div className="form-footer">
        <div className="derived-preview">
          <span>
            Est. Monthly Payment: <strong>${estInstallment.toFixed(0)}</strong>
          </span>
          <span>
            Loan-to-Income: <strong>{ltiPct.toFixed(1)}%</strong>
          </span>
        </div>

        <button type="submit" className="btn-primary" disabled={isSubmitting}>
          <Send size={16} aria-hidden="true" />
          {isSubmitting ? 'Evaluating Loan...' : 'Check Loan Approval'}
        </button>
      </div>
    </form>
  )
}
