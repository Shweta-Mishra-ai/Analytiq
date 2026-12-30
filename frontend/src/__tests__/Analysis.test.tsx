import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import AbTestPage from '../pages/AbTestPage'
import BiPage from '../pages/BiPage'
import DashboardPage from '../pages/DashboardPage'
import DeepAnalysisPage from '../pages/DeepAnalysisPage'
import EdaPage from '../pages/EdaPage'
import Outlook from '../components/Outlook'
import { change, num, pValue } from '../format'
import { useApp } from '../store/app'
import { serve } from './serve'

// Plotly needs a real browser; the page only needs to be told of a click.
vi.mock('../components/PlotlyChart', () => ({
  default: ({ figure, onClickPoint }: {
    figure: { data: { labels?: string[]; x?: string[] }[] }
    onClickPoint?: (p: Record<string, unknown>) => void
  }) => (
    <div>
      {(figure.data[0].labels ?? []).map((label) => (
        <button key={label} onClick={() => onClickPoint?.({ label })}>{label}</button>
      ))}
      {(figure.data[0].x ?? []).map((x) => (
        <button key={x} onClick={() => onClickPoint?.({ x })}>{x}</button>
      ))}
    </div>
  ),
}))

const dataset = {
  dataset_id: 'd1', filename: 'sales.csv', size_mb: 1, uploaded_at: 0, rows: 400, cols: 5, warnings: [],
}

beforeEach(() => useApp.setState({ dataset, filters: [] }))
afterEach(() => vi.unstubAllGlobals())

describe('figures', () => {
  it('keeps small values readable and never says p = 0.000', () => {
    expect(num(1234.567)).toBe('1,234.57')
    expect(num(0.00412)).toBe('0.00412')
    expect(num(-0.25)).toBe('-0.25')
    expect(num(0)).toBe('0')
    expect(num(null)).toBe('—')
    expect(pValue(0.0000001)).toBe('p < 0.001')
    expect(pValue(0.0341, 'adjusted p')).toBe('adjusted p = 0.034')
    expect(change(12.34)).toBe('+12.3%')
    expect(change(-3)).toBe('-3.0%')
    expect(change(null)).toBe('—')
  })
})

describe('BiPage', () => {
  const report = (more: object = {}) => ({
    root_causes: [], cohorts: [], pareto: [], segments: [], key_insights: [], executive_brief: '', ...more,
  })
  const cohort = {
    cohort_col: 'region', metric_col: 'complaints', best_cohort: 'North', worst_cohort: 'South',
    gap_pct: null, is_significant: true, interpretation: 'North has most.',
    cohorts: [
      { name: 'North', n: 1200, mean: 3.2, rank: 1, vs_avg_pct: 18.4 },
      { name: 'South', n: 900, mean: 0.0041, rank: 2, vs_avg_pct: null },
    ],
  }

  it('shows a group without a percentage, and does not call the highest the best', async () => {
    serve({ 'GET /api/analytics/d1/bi': report({ cohorts: [cohort] }) })
    render(<BiPage />)
    const south = (await screen.findByText('lowest')).closest('tr')!
    expect(south).toHaveTextContent('South')
    expect(south).toHaveTextContent('0.0041')
    expect(south).toHaveTextContent('—')
    const north = screen.getByText('highest').closest('tr')!
    expect(north).toHaveTextContent('1,200')
    expect(north).toHaveTextContent('+18.4%')
    expect(north.querySelector('.text-teal, .text-rose')).toBeNull()
  })

  it('ranks no group when the gap is chance', async () => {
    serve({ 'GET /api/analytics/d1/bi': report({ cohorts: [{ ...cohort, is_significant: false }] }) })
    render(<BiPage />)
    // Nothing to see in it, so it opens only on request.
    fireEvent.click(await screen.findByRole('button', { name: 'Show all 2 groups' }))
    expect(screen.getByText('North')).toBeInTheDocument()
    expect(screen.queryByText('highest')).toBeNull()
  })

  it('shows the two ends of a long list', async () => {
    const cohorts = Array.from({ length: 30 }, (_, i) => (
      { name: `City ${i}`, n: 40, mean: 90 - i, rank: i + 1, vs_avg_pct: 1 }))
    serve({
      'GET /api/analytics/d1/bi': report({
        cohorts: [{ ...cohort, cohorts, best_cohort: 'City 0', worst_cohort: 'City 29' }],
      }),
    })
    render(<BiPage />)
    expect(await screen.findByText('… 20 groups between')).toBeInTheDocument()
    expect(screen.getByText('highest').closest('tr')).toHaveTextContent('City 0')
    expect(screen.getByText('lowest').closest('tr')).toHaveTextContent('City 29')
    expect(screen.queryByText('City 14')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Show all 30 groups' }))
    expect(screen.getByText('City 14')).toBeInTheDocument()
  })

  it('says each finding once', async () => {
    const first = "For the top 25% on 'complaints', 'wait' differs most."
    serve({ 'GET /api/analytics/d1/bi': report({ key_insights: [first, 'Another.'], executive_brief: first }) })
    render(<BiPage />)
    expect(await screen.findAllByText(first)).toHaveLength(1)
  })

  it('says so when nothing stands out', async () => {
    serve({ 'GET /api/analytics/d1/bi': report() })
    render(<BiPage />)
    expect(await screen.findByText(/stands out by more than chance/)).toBeInTheDocument()
  })

  it('gives the direction where a percentage means nothing', async () => {
    serve({
      'GET /api/analytics/d1/bi': report({
        root_causes: [{
          target_col: 'profit', n_low_performers: 10, low_pct: 25, top_driver: 'returns', interpretation: '',
          recommendations: [],
          drivers: [
            { factor: 'returns', impact: 0.4, direction: '', detail: 'a', dtype: 'numeric', diff_pct: null, low_mean: 4, high_mean: 0 },
            { factor: 'visits', impact: 0.3, direction: '', detail: 'b', dtype: 'numeric', diff_pct: 41.6, low_mean: 4, high_mean: 7 },
          ],
        }],
      }),
    })
    render(<BiPage />)
    expect(await screen.findByText('higher')).toBeInTheDocument()
    expect(screen.getByText('−42%')).toBeInTheDocument()
  })
})

describe('Outlook', () => {
  const why = (better: number, pct: number) => ({
    why: {
      measure: 'Spend', period: '3 months to Nov', prior_period: '3 months to Aug', prior: 32_800,
      current: 40_700, pct, better, column: null, segments: [], sentences: ['Spend rose.'],
    },
    forecast: null, priorities: [], notes: [],
  })

  it.each([[1, 23.9, 'text-teal'], [-1, 23.9, 'text-rose'], [-1, -5, 'text-teal'], [0, 23.9, 'text-ink']])(
    'colours a change by whether it is good (%s, %s)', async (better, pct, colour) => {
      serve({ 'GET /api/analytics/d1/outlook': why(better, pct) })
      render(<Outlook ds="d1" />)
      expect(await screen.findByText('Spend: 32.8K → 40.7K')).toBeInTheDocument()
      expect(screen.getByText(/%$/)).toHaveClass(colour)
    })
})

describe('EdaPage', () => {
  const pair = (col_a: string, col_b: string, is_significant: boolean) => ({
    col_a, col_b, test_name: 'Spearman', statistic: 0.71, p_value: 0, is_significant,
    effect_label: 'Large', interpretation: `${col_a} with ${col_b}`,
  })
  const report = {
    n_rows: 400, n_cols: 5, key_findings: [], univariate: {}, time_series: [],
    correlations: [pair('price', 'cost', true), pair('price', 'age', false)],
    pairs_tested: 1225, pairs_linked: 1,
    group_comparisons: [{
      numeric_col: 'price', group_col: 'region', n_groups: 4, test_used: 'Kruskal-Wallis', p_value: 0.62,
      is_significant: false, effect_label: 'Negligible', interpretation: 'nothing here',
    }],
    groups_tested: 3, groups_different: 0,
    multicollinearity: [{ feature: 'cost', vif: 1000, verdict: 'Severe', interpretation: '' }],
    warnings: ['The first 30 of 90 columns are described one by one.'],
  }

  it('lists only what is more than chance, and out of how many', async () => {
    serve({ 'GET /api/analytics/d1/eda': report })
    render(<EdaPage />)
    expect(await screen.findByText('1 of 1,225 pairs of measures move together by more than chance.')).toBeInTheDocument()
    expect(screen.getByText('price with cost')).toBeInTheDocument()
    expect(screen.queryByText('price with age')).toBeNull()
    expect(screen.getByText(/adjusted p < 0.001/)).toBeInTheDocument()
    expect(screen.getByText('None of the 3 comparisons between groups differ by more than chance.')).toBeInTheDocument()
    expect(screen.queryByText('nothing here')).toBeNull()
    expect(screen.getByText('VIF over 1,000 — Severe')).toBeInTheDocument()
    expect(screen.getByText('The first 30 of 90 columns are described one by one.')).toBeInTheDocument()
  })
})

describe('AbTestPage', () => {
  it('gives the difference and its interval in the same units, at the level chosen', async () => {
    serve({
      'GET /api/analytics/d1/ab-test/fields': { group_columns: ['variant'], metric_columns: ['bought'] },
      'POST /api/analytics/d1/ab-test': {
        test_type: 'conversion', metric_name: 'bought', variant_a_name: 'A', variant_b_name: 'B',
        n_a: 1000, n_b: 1000, conversions_a: 100, conversions_b: 160, rate_a: 0.1, rate_b: 0.16,
        mean_a: null, mean_b: null, median_a: null, median_b: null, test_used: 'chi-square',
        p_value: 0.00000001, is_significant: true, confidence_level: 0.99, relative_uplift: 60,
        absolute_diff: 0.06, ci_lower: 0.0213, ci_upper: 0.0987, power: 0.98, sample_size_adequate: true,
        verdict: 'B is higher.', recommendation: 'Keep B.', warnings: [],
      },
    })
    render(<AbTestPage />)
    fireEvent.click(await screen.findByRole('button', { name: /run/i }))
    expect(await screen.findByText('6.00 pp')).toBeInTheDocument()
    expect(screen.getByText('2.13 … 9.87 pp')).toBeInTheDocument()
    expect(screen.getByText('99% CI on difference')).toBeInTheDocument()
    expect(screen.getByText('< 0.0001')).toBeInTheDocument()
  })
})

describe('DeepAnalysisPage', () => {
  it('names the source of a reference range, or says there is none', async () => {
    const range = { low: 23, high: 30, unit: '%', note: 'Average annual turnover', source: 'SHRM 2022', published: true }
    serve({
      'GET /api/analytics/d1/benchmarks': { benchmarks: [] },
      'GET /api/analytics/d1/industry-benchmarks': {
        domain: 'hr',
        benchmarks: [
          { column: 'Attrition', benchmark: range },
          { column: 'eNPS', benchmark: { ...range, note: 'Usual score', source: 'General industry commentary', published: false } },
        ],
      },
      'GET /api/analytics/d1/drivers/fields': { candidates: [], default: null },
      'GET /api/analytics/d1/scenario/fields': { numeric_columns: [] },
    })
    render(<DeepAnalysisPage />)
    expect(await screen.findByText('Industry reference ranges — HR')).toBeInTheDocument()
    expect(screen.getByRole('row', { name: /Attrition 23–30% Average annual turnover SHRM 2022/ })).toBeInTheDocument()
    expect(screen.getByRole('row', { name: /eNPS .* Rule of thumb, not checked against a publication/ })).toBeInTheDocument()
  })

  it('says when the drivers were worked out on part of the rows', async () => {
    serve({
      'GET /api/analytics/d1/benchmarks': { benchmarks: [] },
      'GET /api/analytics/d1/industry-benchmarks': { domain: 'general', benchmarks: [] },
      'GET /api/analytics/d1/drivers/fields': { candidates: ['churned'], default: 'churned' },
      'GET /api/analytics/d1/scenario/fields': { numeric_columns: ['price', 'units'] },
      'GET /api/analytics/d1/drivers?target=churned': {
        target: 'churned', auc: 0.81, accuracy: 0.9, n_rows: 20000, n_features: 4,
        top_drivers: [['price', 60], ['units', 40]], high_risk_profile: 'price above 90', high_risk_rate: 44,
        base_rate: 12, high_risk_n: 12345, model_name: 'Forest', event_label: 'Yes', signal: 'useful',
        verdict: '', note: 'Worked out on a random 20,000 of the 600,000 rows.',
      },
    })
    render(<DeepAnalysisPage />)
    expect(await screen.findByText('Worked out on a random 20,000 of the 600,000 rows.')).toBeInTheDocument()
    expect(screen.getByText('(12,345 records)')).toBeInTheDocument()
  })
})

describe('DashboardPage', () => {
  beforeEach(() =>
    vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} unobserve() {} }))

  it('filters by the slice that is clicked, but not by the pie\'s "Other"', async () => {
    serve({
      'GET /api/charts/d1/fields': { fields: [{ name: 'city', kind: 'categorical', dtype: 'str', unique: 40 }] },
      'GET /api/charts/d1/auto-tiles': { tiles: [{ id: 't1', title: 'Sales by city', type: 'pie', x: 'city', y: 'sales' }] },
      'POST /api/charts/d1/kpis': { kpis: [] },
      'POST /api/charts/d1/build': { figure: { data: [{ labels: ['Pune', 'Other (31 more)'] }], layout: {} } },
    })
    render(<MemoryRouter><DashboardPage /></MemoryRouter>)
    fireEvent.click(await screen.findByRole('button', { name: 'Other (31 more)' }))
    expect(useApp.getState().filters).toEqual([])
    fireEvent.click(screen.getByRole('button', { name: 'Pune' }))
    await waitFor(() => expect(useApp.getState().filters).toEqual([{ column: 'city', op: 'eq', value: 'Pune' }]))
  })
})
