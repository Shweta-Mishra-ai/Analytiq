/**
 * The reports page is the product's delivery surface: whatever it sends
 * is what reaches the client. These tests pin the request it builds and
 * the file it names, because a wrong flag here silently ships a report
 * missing a section the user asked for.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, screen, waitFor } from '@testing-library/react'
import { render } from '../test/render'
import userEvent from '@testing-library/user-event'
import ReportsPage from './ReportsPage'
import { useApp } from '../store/app'
import * as client from '../api/client'
import type { DatasetMeta } from '../api/client'

const meta: DatasetMeta = {
  dataset_id: 'ds1',
  filename: 'hr.csv',
  size_mb: 1.2,
  uploaded_at: 0,
  rows: 1470,
  cols: 35,
  warnings: [],
}

const health = {
  domain: 'hr',
  health: {
    score: 82,
    grade: 'B',
    label: 'Good',
    color: '#2dd4bf',
    missing_pct: 1.2,
    dup_pct: 0,
    outlier_pct: 8,
    rows: 1470,
    cols: 35,
  },
  insights: [
    { tag: 'RISK', title: 'Overtime drives attrition', body: '', action: '', severity: 'critical' },
  ],
  executive_summary: 'Attrition is concentrated in two departments.',
  key_findings: ['a', 'b', 'c'],
  risks: ['r'],
  opportunities: [],
  actions: ['x', 'y'],
}

const account = {
  username: 'amy',
  plan_label: 'Free',
  metered: true,
  branding: true,
  remaining: { reports_per_month: 4 },
}

const artifact = {
  artifact_id: 'a1',
  dataset_id: 'gone',
  dataset: 'deleted.csv',
  kind: 'report',
  format: 'pdf',
  filename: 'Acme - Review.pdf',
  title: 'Review',
  size_bytes: 1000,
  created_at: Date.now() / 1000 - 60,
  expires_at: Date.now() / 1000 + 86400,
  shared: false,
  share_views: 0,
  shares_revoked: false,
}

/** What the server holds, by path. An Error is what it answers with. */
function mockGets(
  over: { health?: unknown; account?: unknown; artifacts?: unknown[] } = {},
) {
  return vi.spyOn(client, 'apiGet').mockImplementation((path: string) => {
    const said = path.endsWith('/health')
      ? (over.health ?? health)
      : path === '/api/account'
        ? (over.account ?? account)
        : path === '/api/artifacts'
          ? { artifacts: over.artifacts ?? [] }
          : { schedules: [] }
    return (
      said instanceof Error ? Promise.reject(said) : Promise.resolve(said)
    ) as never
  })
}

const made = {
  blob: new Blob(['%PDF']),
  filename: 'Acme - Review - 2026-05-04.pdf',
  skipped: [] as string[],
}

let fileSpy: ReturnType<typeof vi.spyOn>

beforeEach(() => {
  useApp.setState({ dataset: meta, filters: [] })
  mockGets()
  fileSpy = vi.spyOn(client, 'apiFile').mockResolvedValue(made)
  vi.spyOn(client, 'saveFile').mockImplementation(() => {})
})

/** The page, once it knows who is looking at it. */
async function opened() {
  const user = userEvent.setup()
  const page = render(<ReportsPage />)
  await screen.findAllByText(/Uses 1 report|Whatever is left blank/)
  return { user, ...page }
}

const button = (name: RegExp) => screen.getByRole('button', { name })
/** What the n-th request for a file asked for. */
const asked = (n = 0) =>
  fileSpy.mock.calls[n][2] as unknown as Record<string, unknown>

describe('without a dataset', () => {
  it('asks for data instead of offering a report of nothing', async () => {
    useApp.setState({ dataset: null })
    const get = mockGets()
    render(<ReportsPage />)
    await waitFor(() => expect(get).toHaveBeenCalledWith('/api/artifacts'))
    expect(screen.getByText('No dataset loaded')).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Generate report/ })).toBeNull()
    expect(screen.queryByText('Reports you have built')).toBeNull()
  })

  it('still gives back what was already built', async () => {
    /* A report outlives the data it was made from, and with the data gone
       there was no page that listed it. */
    useApp.setState({ dataset: null })
    mockGets({ artifacts: [artifact] })
    render(<ReportsPage />)
    expect(await screen.findByText('Review')).toBeTruthy()
    expect(screen.getByText(/deleted\.csv/)).toBeTruthy()
    expect(screen.getByRole('button', { name: /Download/ })).toBeEnabled()
    expect(screen.queryByRole('button', { name: /Add schedule/ })).toBeNull()
  })
})

describe('the names on a report', () => {
  it('are typed once and go on all three', async () => {
    /* The health report had a field of its own, filled in with ours. */
    const { user } = await opened()
    await user.type(
      screen.getByLabelText('Your practice or company'),
      'Mishra & Co',
    )
    await user.type(screen.getByLabelText('Client'), 'Acme')
    for (const name of [/Generate report/, /Generate deck/, /Generate health/]) {
      await user.click(button(name))
      await waitFor(() => expect(button(name)).toBeEnabled())
    }
    expect([0, 1, 2].map((n) => fileSpy.mock.calls[n][0])).toEqual([
      '/api/reports/ds1/pdf',
      '/api/reports/ds1/pdf',
      '/api/reports/ds1/health-pdf',
    ])
    for (const n of [0, 1, 2])
      expect(asked(n)).toMatchObject({
        agency_name: 'Mishra & Co',
        client_name: 'Acme',
      })
  })

  it('are nobody’s until somebody types them', async () => {
    const { user } = await opened()
    await user.click(button(/Generate health/))
    await waitFor(() => expect(fileSpy).toHaveBeenCalled())
    expect(asked()).toEqual({ agency_name: '', client_name: '' })
  })

  it('are ours where somebody runs this for themselves', async () => {
    mockGets({ account: { ...account, metered: false, branding: false } })
    await opened()
    await waitFor(() =>
      expect(screen.getByLabelText('Your practice or company')).toHaveValue(
        'Analytiq',
      ),
    )
  })

  it('are still there the next time, for this account alone', async () => {
    const { user, unmount } = await opened()
    await user.type(
      screen.getByLabelText('Your practice or company'),
      'Mishra & Co',
    )
    unmount()
    const again = await opened()
    expect(screen.getByLabelText('Your practice or company')).toHaveValue(
      'Mishra & Co',
    )
    again.unmount()

    mockGets({ account: { ...account, username: 'bob' } })
    await opened()
    expect(screen.getByLabelText('Your practice or company')).toHaveValue('')
  })

  it('never put one client’s name on another client’s report', async () => {
    const { user } = await opened()
    const client_ = () => screen.getByLabelText('Client')
    const title = () => screen.getByLabelText('Report title')
    await user.type(client_(), 'Acme')
    await user.clear(title())
    await user.type(title(), 'Acme attrition')

    act(() => useApp.setState({ dataset: { ...meta, dataset_id: 'ds2' } }))
    await waitFor(() => expect(client_()).toHaveValue(''))
    expect(title()).toHaveValue('Data Analysis Report')

    // And each keeps its own.
    act(() => useApp.setState({ dataset: meta }))
    await waitFor(() => expect(client_()).toHaveValue('Acme'))
    expect(title()).toHaveValue('Acme attrition')
  })

  it.each([
    ['says what the free plan adds', {}, /also says “Made with Analytiq”/, true],
    [
      'says that a paid one adds nothing',
      { plan_label: 'Solo', branding: false },
      /not mentioned anywhere/,
      false,
    ],
  ])('%s', async (_, over, said, offered) => {
    mockGets({ account: { ...account, ...over } })
    await opened()
    expect(await screen.findByText(said)).toBeTruthy()
    expect(!!screen.queryByRole('link', { name: 'See plans' })).toBe(offered)
  })
})

describe('a report that could not be made whole', () => {
  it('says which parts are missing', async () => {
    fileSpy.mockResolvedValue({ ...made, skipped: ['forecast', 'charts'] })
    const { user } = await opened()
    await user.click(button(/Generate report/))
    expect(
      await screen.findByText(/built without its outlook and charts/),
    ).toBeTruthy()
    // Said of that report, not of the next one.
    fileSpy.mockResolvedValue(made)
    await user.click(button(/Generate report/))
    await waitFor(() => expect(screen.queryByText(/built without/)).toBeNull())
  })
})

describe('the PDF request', () => {
  it('carries the title, client and section choices the user set', async () => {
    const { user } = await opened()

    const title = screen.getByDisplayValue('Data Analysis Report')
    await user.clear(title)
    await user.type(title, 'Attrition Review')
    await user.type(
      screen.getByPlaceholderText(/S. Mishra/),
      'S. Mishra, Data Analytics',
    )
    // ML is off by default; a user who trained a model wants it in.
    await user.click(screen.getByLabelText('ML results (if trained)'))
    await user.click(screen.getByRole('button', { name: /Generate report/ }))

    await waitFor(() => expect(fileSpy).toHaveBeenCalled())
    const [path, method, body] = fileSpy.mock.calls[0]
    expect(path).toBe('/api/reports/ds1/pdf')
    expect(method).toBe('POST')
    expect(body).toMatchObject({
      title: 'Attrition Review',
      prepared_by: 'S. Mishra, Data Analytics',
      include_stats: true,
      include_bi: true,
      include_ml: true,
      format: 'pdf',
    })
  })

  it('asks for a deck on the deck button and keeps the name it came with', async () => {
    const { user } = await opened()
    await user.click(button(/Generate deck/))

    await waitFor(() => expect(client.saveFile).toHaveBeenCalledWith(made))
    expect(asked()).toMatchObject({ format: 'pptx' })
  })

  it('leaves attribution empty rather than inventing a name', async () => {
    const { user } = await opened()
    await user.click(button(/Generate report/))
    await waitFor(() => expect(fileSpy).toHaveBeenCalled())
    expect(asked()).toMatchObject({
      prepared_by: '',
      agency_name: '',
      client_name: '',
      subtitle: '',
    })
  })

  it('reads an amount as it is written, and says when it cannot', async () => {
    /* "1,200" was not a number, so the report left the money out without
       a word about it. */
    const { user } = await opened()
    const cost = screen.getByLabelText(/Replacement cost/)
    await user.type(cost, '1,200')
    await user.click(button(/Generate report/))
    await waitFor(() => expect(fileSpy).toHaveBeenCalled())
    expect(asked()).toMatchObject({ avg_salary_k: 1200 })

    await user.clear(cost)
    await user.type(cost, '65k')
    expect(screen.getByText(/“65k” is not an amount/)).toBeTruthy()
    expect(button(/Generate report/)).toBeDisabled()
    await user.clear(cost)
    expect(button(/Generate report/)).toBeEnabled()
  })

  it('puts the new report in the list below, and counts it', async () => {
    const get = mockGets()
    const { user } = await opened()
    await screen.findByText('Nothing built yet')
    const looked = (path: string) =>
      get.mock.calls.filter(([p]) => p === path).length
    const before = looked('/api/account')
    mockGets({ artifacts: [{ ...artifact, dataset_id: 'ds1' }] })
    await user.click(button(/Generate report/))
    expect(await screen.findByText('Review')).toBeTruthy()
    await waitFor(() => expect(looked('/api/account')).toBeGreaterThan(before))
  })

  it('shows the failure instead of a silent no-op', async () => {
    fileSpy.mockRejectedValue(new Error('PDF build failed: no numeric columns'))
    const { user } = await opened()
    await user.click(button(/Generate report/))
    expect(
      await screen.findByText(/PDF build failed: no numeric columns/),
    ).toBeInTheDocument()
  })
})

describe('the health panel', () => {
  it('shows the grade and what the report will contain', async () => {
    render(<ReportsPage />)
    expect(await screen.findByText(/Grade B — Good/)).toBeInTheDocument()
    expect(
      screen.getByText('Attrition is concentrated in two departments.'),
    ).toBeInTheDocument()
    expect(screen.getByText('3 findings')).toBeInTheDocument()
    expect(screen.getByText('1 risk')).toBeInTheDocument()
    expect(screen.getByText('1 insight')).toBeInTheDocument()
  })

  it('omits a count of zero rather than showing "0 opportunities"', async () => {
    render(<ReportsPage />)
    await screen.findByText(/Grade B/)
    expect(screen.queryByText(/0 opportunities/)).toBeNull()
  })

  /**
   * When one ruinous fault caps the grade, the score and the grade
   * disagree on purpose — a D printed beside 71/100. Showing both with
   * no explanation asks the reader to pick one.
   */
  it('says why the grade is capped when it has been', async () => {
    mockGets({
      health: {
        ...health,
        health: {
          ...health.health,
          score: 71,
          grade: 'D',
          label: 'Poor',
          blocking_defect:
            '98% of the rows are exact duplicates — this file describes 50 distinct records, not 2,000.',
        },
      },
    })
    render(<ReportsPage />)
    expect(await screen.findByText(/Grade D — Poor/)).toBeInTheDocument()
    expect(screen.getByText(/Why the grade is capped/)).toBeInTheDocument()
    expect(
      screen.getByText(/98% of the rows are exact duplicates/),
    ).toBeInTheDocument()
  })

  it('shows no such banner on data with nothing ruinous about it', async () => {
    render(<ReportsPage />)
    await screen.findByText(/Grade B/)
    expect(screen.queryByText(/Why the grade is capped/)).toBeNull()
  })

  it('stays usable when the health call fails', async () => {
    mockGets({ health: new Error('down') })
    render(<ReportsPage />)
    expect(screen.getByText('Computing data health…')).toBeInTheDocument()
    // It went on "computing" for as long as the page was open.
    expect(
      await screen.findByText(/score could not be shown just now/),
    ).toBeInTheDocument()
    // The report buttons must not depend on the scorecard loading.
    expect(button(/Generate report/)).toBeEnabled()
  })
})

describe('data exports', () => {
  it('asks for the right one and keeps the name it came with', async () => {
    const { user } = await opened()
    for (const [label, path] of [
      ['Cleaned CSV', '/api/reports/ds1/csv'],
      ['Excel workbook', '/api/reports/ds1/excel'],
    ]) {
      const file = { ...made, filename: `hr ${label}` }
      fileSpy.mockResolvedValue(file)
      await user.click(screen.getByText(label))
      await waitFor(() => expect(client.saveFile).toHaveBeenCalledWith(file))
      expect(fileSpy).toHaveBeenLastCalledWith(path)
    }
  })
})
