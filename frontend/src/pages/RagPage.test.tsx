/**
 * Documents cost money to have read and reports are counted, so this
 * page must not throw either away: not the report on screen because a
 * file was added, not four files because the fifth could not be read,
 * and not a second report off the allowance for a PDF of the first.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { render } from '../test/render'
import RagPage from './RagPage'
import { day } from '../lib/format'
import * as client from '../api/client'

const kb = { kb_id: 'k1', name: 'Contracts', files: 1, chunks: 4 }
const detail = {
  kb_id: 'k1',
  name: 'Contracts',
  embedder: 'local',
  chunks: 4,
  files: [{ filename: 'lease.pdf', kind: 'document', chunks: 4 }],
}
const account = {
  username: 'amy',
  plan_label: 'Free',
  metered: true,
  branding: true,
  remaining: { ai_requests_per_month: 38, reports_per_month: 4 },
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

/** What the server holds. */
function mockGets(set: object = detail, listed: object = kb) {
  vi.spyOn(client, 'apiGet').mockImplementation((path: string) =>
    Promise.resolve(
      path === '/api/account'
        ? account
        : path === '/api/rag/kb'
          ? { knowledge_bases: [listed] }
          : set,
    ) as never,
  )
}

beforeEach(() => {
  vi.restoreAllMocks()
  // jsdom has no layout, so nothing to scroll.
  Element.prototype.scrollIntoView = vi.fn()
  mockGets()
})

const made = { blob: new Blob(['x']), filename: 'Acme - T.pdf', skipped: [] }

async function opened() {
  render(<RagPage />)
  await userEvent.click(await screen.findByText('Contracts'))
  await screen.findByText('lease.pdf')
}

const files = () =>
  document.querySelector<HTMLInputElement>('input[type="file"]')!
const pdf = (name: string) => new File(['x'], name, { type: 'application/pdf' })

describe('the report', () => {
  it('downloads the words on the screen, not a second report', async () => {
    vi.spyOn(client, 'apiPost').mockResolvedValue({
      title: 'Contracts — Analysis Report',
      markdown: '# Notice periods\n\nThirty days.',
    } as never)
    const ask = vi.spyOn(client, 'apiFile').mockResolvedValue(made)
    const save = vi.spyOn(client, 'saveFile').mockImplementation(() => {})
    await opened()
    await userEvent.click(screen.getByRole('button', { name: /Generate report/ }))
    await userEvent.type(await screen.findByLabelText('Client'), 'Acme')
    await userEvent.type(
      screen.getByLabelText('Your practice or company'),
      'Mishra & Co',
    )
    await userEvent.click(screen.getByRole('button', { name: /PDF/ }))

    expect(ask.mock.calls[0][2]).toEqual({
      title: 'Contracts — Analysis Report',
      markdown: '# Notice periods\n\nThirty days.',
      client_name: 'Acme',
      agency_name: 'Mishra & Co',
      prepared_by: '',
    })
    // It was "rag_report.pdf", for every client there was.
    await waitFor(() => expect(save).toHaveBeenCalledWith(made))
  })

  it('is there when the set is opened again', async () => {
    // It was on the screen and nowhere else: leaving the page cost
    // another one off the month's allowance.
    const post = vi.spyOn(client, 'apiPost')
    mockGets({
      ...detail,
      files: [{ ...detail.files[0], added_at: 1_790_000_001 }],
      report: {
        title: 'T',
        markdown: 'Notice is thirty days [1].',
        sources: [{ ref: 1, source: 'lease.pdf', locator: 'page 4' }],
        written_at: 1_790_000_000,
      },
    })
    await opened()
    expect(screen.getByText('Notice is thirty days [1].')).toBeTruthy()
    expect(screen.getByText(`[1] lease.pdf · page 4`)).toBeTruthy()
    expect(screen.getByText(/Written on/)).toBeTruthy()
    expect(screen.getByText(/One file was added after this/)).toBeTruthy()
    expect(post).not.toHaveBeenCalled()
    // And what another would cost is said where it is asked for.
    expect(screen.getByRole('button', { name: /Generate it again/ })).toBeTruthy()
    expect(screen.getByText('Uses 1 report · 4 left this month')).toBeTruthy()
  })

  it('goes on the set it was written about', async () => {
    let done: (report: unknown) => void = () => {}
    vi.spyOn(client, 'apiPost').mockReturnValue(
      new Promise((resolve) => (done = resolve)) as never,
    )
    await opened()
    await userEvent.click(screen.getByRole('button', { name: /Generate report/ }))
    // Another set is opened while the first one's report is being written.
    mockGets({
      ...detail,
      kb_id: 'k2',
      name: 'Another client',
      files: [{ ...detail.files[0], filename: 'theirs.pdf' }],
    })
    await userEvent.click(screen.getByText('Contracts'))
    await screen.findByText('theirs.pdf')
    done({ markdown: 'Thirty days.' })
    await waitFor(() => expect(screen.queryByText(/Writing the/)).toBeNull())
    expect(screen.queryByText('Thirty days.')).toBeNull()
  })

  it('says so when the PDF could not be made', async () => {
    vi.spyOn(client, 'apiPost').mockResolvedValue({ markdown: '# T' } as never)
    vi.spyOn(client, 'apiFile').mockRejectedValue(new Error('No room left'))
    await opened()
    await userEvent.click(screen.getByRole('button', { name: /Generate report/ }))
    await userEvent.click(await screen.findByRole('button', { name: /PDF/ }))
    expect(await screen.findByText('No room left')).toBeTruthy()
  })

  it('is still there after another file is added', async () => {
    const report = { markdown: 'Thirty days.' }
    vi.spyOn(client, 'apiPost').mockImplementation(() => {
      mockGets({ ...detail, report })
      return Promise.resolve(report) as never
    })
    const upload = vi.spyOn(client, 'apiUpload').mockResolvedValue({} as never)
    await opened()
    await userEvent.click(screen.getByRole('button', { name: /Generate report/ }))
    await screen.findByText('Thirty days.')
    await userEvent.upload(files(), pdf('new.pdf'))

    await waitFor(() => expect(upload).toHaveBeenCalled())
    await waitFor(() => expect(screen.queryByText(/Ingesting/)).toBeNull())
    expect(screen.getByText('Thirty days.')).toBeTruthy()
  })
})

describe('adding files', () => {
  it('goes on to the next one when one cannot be read', async () => {
    const upload = vi
      .spyOn(client, 'apiUpload')
      .mockImplementation((_path, file) =>
        file.name === 'b.pdf'
          ? Promise.reject(new Error('No text in it'))
          : (Promise.resolve({}) as never),
      )
    await opened()
    await userEvent.upload(files(), [pdf('a.pdf'), pdf('b.pdf'), pdf('c.pdf')])

    expect(await screen.findByText('b.pdf: No text in it')).toBeTruthy()
    expect(upload.mock.calls.map(([, f]) => f.name)).toEqual([
      'a.pdf',
      'b.pdf',
      'c.pdf',
    ])
  })

  it('does not send one the plan would refuse', async () => {
    const upload = vi.spyOn(client, 'apiUpload')
    await opened()
    const big = pdf('big.pdf')
    Object.defineProperty(big, 'size', { value: 11 * 1024 * 1024 })
    await userEvent.upload(files(), big)

    expect(await screen.findByText(/big.pdf is 11.0 MB/)).toBeTruthy()
    expect(upload).not.toHaveBeenCalled()
  })

  it('says what costs an AI request and what does not', async () => {
    await opened()
    expect(
      screen.getByText(/Text costs nothing to add.*a video 5\./),
    ).toBeTruthy()
  })
})

describe('a set that will not be kept', () => {
  it('says when it goes', async () => {
    mockGets(detail, { ...kb, removed_at: 1_893_456_000 })
    await opened()
    expect(
      screen.getByText(`Removed on ${day(1_893_456_000)}`),
    ).toBeTruthy()
  })

  it('says nothing about one that will', async () => {
    mockGets(detail, { ...kb, removed_at: 0 })
    await opened()
    expect(screen.queryByText(/Removed on/)).toBeNull()
  })
})

describe('deleting a set', () => {
  it('asks first', async () => {
    const del = vi.spyOn(client, 'apiDelete').mockResolvedValue({} as never)
    const ask = vi.spyOn(window, 'confirm').mockReturnValue(false)
    await opened()
    await userEvent.click(
      screen.getByRole('button', { name: 'Delete Contracts' }),
    )
    expect(ask.mock.calls[0][0]).toMatch(/Contracts.*1 file /)
    expect(del).not.toHaveBeenCalled()
  })
})
