/**
 * Upload is the first thing every user does and the only place the
 * backend's warnings about their data reach them. A warning that gets
 * dropped here — "this table is cut off, so this is a portion of it" —
 * is a client analysing a fragment without knowing it.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { render } from '../test/render'
import UploadPage from './UploadPage'
import { useApp } from '../store/app'
import { day } from '../lib/format'
import * as client from '../api/client'
import type { DatasetMeta, TableData } from '../api/client'

const meta = (over: Partial<DatasetMeta> = {}): DatasetMeta => ({
  dataset_id: 'ds1',
  filename: 'hr.csv',
  size_mb: 1.2,
  uploaded_at: 0,
  rows: 1470,
  cols: 35,
  warnings: [],
  ...over,
})

const preview: TableData = {
  columns: ['department', 'salary'],
  dtypes: { department: 'str', salary: 'int64' },
  records: [{ department: 'Sales', salary: 61000 }],
  total_rows: 1470,
  truncated: true,
}

const account = {
  username: 'amy',
  plan_label: 'Free',
  metered: true,
  data_days: 30,
  remaining: { ai_requests_per_month: 38 },
  accepts: {
    file_mb: 10,
    media_mb: 10,
    rows: 25000,
    server_file_mb: 200,
    server_media_mb: 100,
    ai_per_photo: 1,
    ai_per_video: 5,
  },
}

/** The page makes different GETs — the recent list, the account, and the
 *  preview for whichever dataset is selected — so the stub answers by
 *  path. */
function stubGet(datasets: DatasetMeta[] = [], who: unknown = account) {
  return vi.spyOn(client, 'apiGet').mockImplementation(async (path: string) => {
    if (path.includes('/preview')) return preview
    if (path === '/api/account') return who
    return { datasets }
  })
}

/** A file that says it is this large without being it. */
function sized(mb: number, name = 'export.csv', type = 'text/csv') {
  const file = new File(['a,b'], name, { type })
  Object.defineProperty(file, 'size', { value: mb * 1024 * 1024 })
  return file
}

beforeEach(() => {
  useApp.setState({ dataset: null, filters: [] })
  stubGet()
})

const csv = () =>
  new File(['department,salary\nSales,61000'], 'hr.csv', { type: 'text/csv' })

/** The file inputs are visually hidden, so they are addressed by the
 *  accept list rather than by a label. */
function inputFor(accept: string) {
  return document.querySelector<HTMLInputElement>(`input[accept*="${accept}"]`)!
}

describe('the limits of whoever is uploading', () => {
  it('states theirs, not the largest there is', async () => {
    render(<UploadPage />)
    expect(
      await screen.findByText(/up to 10 MB and 25,000 rows/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/200 MB/)).toBeNull()
  })

  it('refuses a file that is too large before sending it', async () => {
    const upload = vi.spyOn(client, 'apiUpload')
    render(<UploadPage />)
    await screen.findByText(/up to 10 MB/)
    await userEvent.upload(inputFor('.csv'), sized(12.3))

    expect(
      screen.getByText(/export.csv is 12.3 MB and the Free plan accepts/),
    ).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'See plans' })).toHaveAttribute(
      'href',
      '/account',
    )
    expect(upload).not.toHaveBeenCalled()
  })

  it('does not suggest a plan where the server is the limit', async () => {
    stubGet([], {
      ...account,
      plan_label: 'Practice',
      accepts: { ...account.accepts, file_mb: 200 },
    })
    render(<UploadPage />)
    await screen.findByText(/up to 200 MB/)
    await userEvent.upload(inputFor('.csv'), sized(201))

    expect(screen.getByText(/this server accepts files up to 200 MB/))
      .toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'See plans' })).toBeNull()
  })

  it('says what a photo and a video will use before they are chosen', async () => {
    render(<UploadPage />)
    expect(
      await screen.findByText('Uses 1 AI request · 38 left this month'),
    ).toBeInTheDocument()
    expect(
      screen.getByText('Uses 5 AI requests · 38 left this month'),
    ).toBeInTheDocument()
  })

  it('says nothing about counting where nobody counts', async () => {
    stubGet([], {
      ...account,
      metered: false,
      remaining: { ai_requests_per_month: null },
    })
    render(<UploadPage />)
    await screen.findByText(/up to 10 MB/)
    expect(screen.queryByText(/AI request/)).toBeNull()
  })

  it('takes the same file again after it failed', async () => {
    const upload = vi
      .spyOn(client, 'apiUpload')
      .mockRejectedValueOnce(new Error('Could not reach the server.'))
      .mockResolvedValueOnce({ meta: meta(), preview })
    render(<UploadPage />)
    const file = csv()
    await userEvent.upload(inputFor('.csv'), file)
    expect(await screen.findByText(/Could not reach/)).toBeInTheDocument()
    expect(inputFor('.csv').value).toBe('')
    await userEvent.upload(inputFor('.csv'), file)

    expect(await screen.findByText('hr.csv')).toBeInTheDocument()
    expect(upload).toHaveBeenCalledTimes(2)
    expect(screen.queryByText(/Could not reach/)).toBeNull()
  })
})

describe('deleting a dataset', () => {
  it('asks first, and says what goes with it', async () => {
    stubGet([meta()])
    const del = vi.spyOn(client, 'apiDelete').mockResolvedValue({})
    const ask = vi.spyOn(window, 'confirm').mockReturnValue(false)
    render(<UploadPage />)
    await userEvent.click(await screen.findByTitle('Delete dataset'))

    expect(ask.mock.calls[0][0]).toMatch(
      /hr\.csv.*scheduled reports.*built from it stay on the Reports page/,
    )
    expect(del).not.toHaveBeenCalled()

    ask.mockReturnValue(true)
    await userEvent.click(screen.getByTitle('Delete dataset'))
    expect(del).toHaveBeenCalledWith('/api/datasets/ds1')
  })

  it('says so when it could not be deleted', async () => {
    stubGet([meta()])
    vi.spyOn(client, 'apiDelete').mockRejectedValue(new Error('Disk is full'))
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    render(<UploadPage />)
    await userEvent.click(await screen.findByTitle('Delete dataset'))
    expect(await screen.findByText('Disk is full')).toBeInTheDocument()
  })
})

describe('uploading a file', () => {
  it('selects the new dataset and shows its shape', async () => {
    vi.spyOn(client, 'apiUpload').mockResolvedValue({ meta: meta(), preview })
    render(<UploadPage />)
    await userEvent.upload(inputFor('.csv'), csv())

    expect(await screen.findByText('hr.csv')).toBeInTheDocument()
    expect(screen.getByText(/1,470 rows × 35 columns/)).toBeInTheDocument()
    expect(useApp.getState().dataset?.dataset_id).toBe('ds1')
  })

  it('posts to the tabular endpoint, not an extraction one', async () => {
    const upload = vi
      .spyOn(client, 'apiUpload')
      .mockResolvedValue({ meta: meta(), preview })
    render(<UploadPage />)
    await userEvent.upload(inputFor('.csv'), csv())
    await waitFor(() =>
      expect(upload).toHaveBeenCalledWith(
        '/api/datasets/upload',
        expect.any(File),
      ),
    )
  })

  it('routes an image to the extraction endpoint instead', async () => {
    const upload = vi
      .spyOn(client, 'apiUpload')
      .mockResolvedValue({ meta: meta({ filename: 'table.png' }), preview })
    render(<UploadPage />)
    await userEvent.upload(
      inputFor('.png'),
      new File(['x'], 'table.png', { type: 'image/png' }),
    )
    await waitFor(() =>
      expect(upload).toHaveBeenCalledWith(
        '/api/datasets/extract-from-image',
        expect.any(File),
      ),
    )
  })

  it('shows the reason an upload was rejected', async () => {
    vi.spyOn(client, 'apiUpload').mockRejectedValue(
      new Error('File too large — the limit is 200 MB'),
    )
    render(<UploadPage />)
    await userEvent.upload(inputFor('.csv'), csv())
    expect(
      await screen.findByText(/the limit is 200 MB/),
    ).toBeInTheDocument()
    expect(useApp.getState().dataset).toBeNull()
  })
})

describe('warnings about the data', () => {
  it('shows every warning on its own line', async () => {
    vi.spyOn(client, 'apiUpload').mockResolvedValue({
      meta: meta({
        warnings: [
          'The table is cut off, so this is a portion of it.',
          '2 column(s) mix numbers and text and are stored as text: amount, code',
        ],
      }),
      preview,
    })
    render(<UploadPage />)
    await userEvent.upload(inputFor('.csv'), csv())

    const first = await screen.findByText(/The table is cut off/)
    const second = screen.getByText(/mix numbers and text/)
    // Run together on one line they read as noise and get skipped.
    expect(first.closest('li')).not.toBe(second.closest('li'))
  })

  it('shows no warning strip when the upload was clean', async () => {
    vi.spyOn(client, 'apiUpload').mockResolvedValue({ meta: meta(), preview })
    render(<UploadPage />)
    await userEvent.upload(inputFor('.csv'), csv())
    await screen.findByText('hr.csv')
    expect(screen.queryByText('⚠')).toBeNull()
  })
})

describe('dates that could be read either way', () => {
  it('lets the owner say it is the other one', async () => {
    vi.spyOn(client, 'apiUpload').mockResolvedValue({
      meta: meta({ date_order: { order_date: 'day' } }),
      preview,
    })
    const post = vi.spyOn(client, 'apiPost').mockResolvedValue({
      meta: meta({ date_order: { order_date: 'month' } }),
      preview,
    })
    render(<UploadPage />)
    await userEvent.upload(inputFor('.csv'), csv())
    await userEvent.click(await screen.findByRole('button', { name: 'They are month first' }))
    expect(post).toHaveBeenCalledWith('/api/datasets/ds1/dates', { order: 'month' })
    expect(await screen.findByText(/order_date are read month first/)).toBeInTheDocument()
  })
})

describe('recent datasets', () => {
  it('lists earlier uploads so work can be resumed', async () => {
    stubGet([meta({ dataset_id: 'ds9', filename: 'sales_2024.csv' })])
    render(<UploadPage />)
    expect(await screen.findByText('sales_2024.csv')).toBeInTheDocument()
  })

  it('says when each one goes, and what would keep it', async () => {
    // They were deleted on the thirtieth day, and nothing had said so.
    const soon = Date.now() / 1000 + 2 * 86400
    const later = Date.now() / 1000 + 20 * 86400
    stubGet([
      meta({ filename: 'old.csv', removed_at: soon }),
      meta({ dataset_id: 'ds2', filename: 'new.csv', removed_at: later }),
      meta({ dataset_id: 'ds3', filename: 'scheduled.csv', removed_at: 0 }),
    ])
    render(<UploadPage />)
    const [first, second, ...others] = await screen.findAllByText(/^Removed on/)
    expect(others).toEqual([])
    expect(first.textContent).toBe(`Removed on ${day(soon)}`)
    expect(first.className).toMatch(/amber/)
    expect(second.className).not.toMatch(/amber/)
    expect(
      await screen.findByText(/Free plan keeps a dataset for 30 days/),
    ).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'See plans' })).toBeTruthy()
  })

  it('offers no plan to somebody whose data is kept', async () => {
    stubGet([meta({ removed_at: 0 })], { ...account, data_days: 0 })
    render(<UploadPage />)
    await screen.findByText('hr.csv')
    await screen.findByText(/up to 10 MB/)
    expect(screen.queryByText(/keeps a dataset/)).toBeNull()
    expect(screen.queryByText(/^Removed on/)).toBeNull()
  })

  it('does not show the panel when there is nothing to resume', async () => {
    render(<UploadPage />)
    await waitFor(() =>
      expect(screen.queryByText('Recent datasets')).toBeNull(),
    )
  })
})
