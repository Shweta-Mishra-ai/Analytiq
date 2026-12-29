/**
 * With one file the page was a single sentence, and with two it read
 * backwards: growth on the file before showed as a fall.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { render } from '../test/render'
import ComparePage from './ComparePage'
import { useApp } from '../store/app'
import * as client from '../api/client'
import type { DatasetMeta } from '../api/client'

const meta = (id: string, filename: string): DatasetMeta => ({
  dataset_id: id,
  filename,
  size_mb: 1,
  uploaded_at: 0,
  rows: 500,
  cols: 5,
  warnings: [],
})

const column = (name: string, over: object = {}) => ({
  column: name, dtype: 'numeric', mean_a: 100, mean_b: 110,
  median_a: 1, median_b: 1, pct_change_mean: 10,
  missing_pct_a: 0, missing_pct_b: 0, is_significant: true, p_value: 0.001,
  test_used: 't', verdict: `${name} verdict`,
  top_category_a: null, top_category_b: null, category_shift_detected: null,
  ...over,
})
const report = {
  label_a: '1 Jan 2025 – 31 Jan 2025', label_b: '1 Feb 2025 – 2 Mar 2025',
  n_rows_a: 90, n_rows_b: 95, row_delta_pct: 5.6, dup_pct_a: 0, dup_pct_b: 0,
  schema_diff: {
    added_columns: [], removed_columns: [], common_columns: [], dtype_changes: {},
  },
  column_comparisons: [
    column('units', { is_significant: false, pct_change_mean: 40 }),
    column('unit_price'),
    column('region', {
      mean_a: null, mean_b: null, pct_change_mean: null,
      top_category_a: 'North', top_category_b: 'South',
    }),
  ],
  most_changed: [], significant_changes: [{}, {}], summary: 'Two moved.',
  warnings: [],
}
const periods = [
  { key: '30', label: 'Last 30 days against the 30 before',
    earlier: '1 Jan 2025 – 31 Jan 2025', later: '1 Feb 2025 – 2 Mar 2025',
    rows_earlier: 90, rows_later: 95 },
  { key: 'halves', label: 'Second half of the file against the first',
    earlier: 'a', later: 'b', rows_earlier: 200, rows_later: 200 },
]

function stub(offered: object[], datasets = [meta('now', 'q2.csv')]) {
  return vi.spyOn(client, 'apiGet').mockImplementation(async (path: string) => {
    if (path === '/api/datasets') return { datasets } as never
    if (path.endsWith('/compare/periods'))
      return {
        date_column: offered.length ? 'order_date' : null,
        periods: offered,
      } as never
    if (path.includes('/compare/period?')) return report as never
    throw new Error(`unexpected ${path}`)
  })
}

beforeEach(() => {
  vi.restoreAllMocks()
  useApp.setState({ dataset: meta('now', 'q2.csv'), filters: [] })
})

describe('one file', () => {
  it('opens on its own latest period against the one before', async () => {
    const get = stub(periods)
    render(<ComparePage />)
    expect(await screen.findByText('Two moved.')).toBeInTheDocument()
    expect(screen.getByText(/This is your only file/)).toBeInTheDocument()

    await userEvent.selectOptions(screen.getByLabelText('Compare'), 'halves')
    await waitFor(() =>
      expect(get).toHaveBeenCalledWith(
        '/api/analytics/now/compare/period?key=halves',
      ),
    )
  })

  it('puts real changes first and keeps the ones that are not numbers', async () => {
    stub(periods)
    render(<ComparePage />)
    await screen.findByText('Two moved.')
    const names = screen
      .getAllByRole('row')
      .slice(1)
      .map((r) => r.querySelector('td')!.textContent)
    expect(names).toEqual(['Unit Price', 'Region', 'Units'])
  })

  it('says why when the file has no dates', async () => {
    stub([])
    render(<ComparePage />)
    expect(await screen.findByText(/There is no date column/)).toBeInTheDocument()
  })
})

describe('two files', () => {
  it('measures the change from the earlier file to this one', async () => {
    stub([], [meta('now', 'q2.csv'), meta('before', 'q1.csv')])
    const post = vi.spyOn(client, 'apiPost').mockResolvedValue(report as never)
    render(<ComparePage />)
    await userEvent.click(await screen.findByRole('button', { name: 'Compare' }))
    expect(post).toHaveBeenCalledWith('/api/analytics/before/compare', {
      other_dataset_id: 'now',
      label_a: 'Earlier',
      label_b: 'Current',
    })
    expect(await screen.findByText('Two moved.')).toBeInTheDocument()
  })
})
