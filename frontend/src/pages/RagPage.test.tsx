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
  plan_label: 'Free',
  metered: true,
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

beforeEach(() => {
  vi.restoreAllMocks()
  // jsdom has no layout, so nothing to scroll.
  Element.prototype.scrollIntoView = vi.fn()
  vi.spyOn(client, 'apiGet').mockImplementation((path: string) =>
    Promise.resolve(
      path === '/api/account'
        ? account
        : path === '/api/rag/kb'
          ? { knowledge_bases: [kb] }
          : detail,
    ) as never,
  )
})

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
      markdown: '# Notice periods\n\nThirty days.',
    } as never)
    const blob = vi.spyOn(client, 'apiBlob').mockResolvedValue(new Blob(['x']))
    vi.spyOn(client, 'downloadBlob').mockImplementation(() => {})
    await opened()
    await userEvent.click(screen.getByRole('button', { name: /Generate report/ }))
    await userEvent.click(await screen.findByRole('button', { name: /PDF/ }))

    expect(blob.mock.calls[0][2]).toMatchObject({
      markdown: '# Notice periods\n\nThirty days.',
    })
  })

  it('says so when the PDF could not be made', async () => {
    vi.spyOn(client, 'apiPost').mockResolvedValue({ markdown: '# T' } as never)
    vi.spyOn(client, 'apiBlob').mockRejectedValue(new Error('No room left'))
    await opened()
    await userEvent.click(screen.getByRole('button', { name: /Generate report/ }))
    await userEvent.click(await screen.findByRole('button', { name: /PDF/ }))
    expect(await screen.findByText('No room left')).toBeTruthy()
  })

  it('is still there after another file is added', async () => {
    vi.spyOn(client, 'apiPost').mockResolvedValue({
      markdown: 'Thirty days.',
    } as never)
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

describe('deleting a set', () => {
  it('asks first', async () => {
    const del = vi.spyOn(client, 'apiDelete').mockResolvedValue({} as never)
    const ask = vi.spyOn(window, 'confirm').mockReturnValue(false)
    await opened()
    await userEvent.click(screen.getByTitle('Delete'))
    expect(ask.mock.calls[0][0]).toMatch(/Contracts.*1 file /)
    expect(del).not.toHaveBeenCalled()
  })
})
