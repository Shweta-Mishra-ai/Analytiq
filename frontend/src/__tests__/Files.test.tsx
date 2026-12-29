import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import RagPage from '../pages/RagPage'
import UploadPage from '../pages/UploadPage'
import { useApp } from '../store/app'
import { fileOf, serve, type Call } from './serve'

const HEALTH = { 'GET /api/health': { max_file_mb: 50, max_media_mb: 100 } }

beforeEach(() => useApp.setState({ dataset: null }))
afterEach(() => vi.unstubAllGlobals())

describe('UploadPage', () => {
  const meta = {
    dataset_id: 'd1', filename: 'sales.csv', size_mb: 1, uploaded_at: 0, rows: 2, cols: 1, warnings: [],
  }
  const table = { columns: ['a'], dtypes: { a: 'int64' }, records: [{ a: 1 }], total_rows: 2, truncated: false }
  const show = () => {
    const { container } = render(<MemoryRouter><UploadPage /></MemoryRouter>)
    return () => container.querySelector<HTMLInputElement>('input[accept^=".csv"]')!
  }

  it('says that a file is too large without sending it', async () => {
    const calls = serve({ ...HEALTH, 'GET /api/datasets': { datasets: [] } })
    const input = show()
    await screen.findByText(/up to 50 MB/)
    fireEvent.change(input(), { target: { files: [fileOf('big.csv', 120)] } })
    expect(await screen.findByText('The file is 120 MB; the limit is 50 MB.')).toBeInTheDocument()
    expect(calls.some((c) => c.key.startsWith('POST'))).toBe(false)
  })

  it('takes the same file again after it was refused', async () => {
    let tries = 0
    serve({
      ...HEALTH,
      'GET /api/datasets': { datasets: [] },
      'GET /api/datasets/d1/preview?rows=50': table,
      'POST /api/datasets/upload': () =>
        ++tries === 1 ? [422, { detail: 'File is empty or could not be parsed.' }] : [200, { meta, preview: table }],
    })
    const input = show()
    const choose = () => fireEvent.change(input(), { target: { files: [fileOf('sales.csv')] } })
    choose()
    expect(await screen.findByText('File is empty or could not be parsed.')).toBeInTheDocument()
    expect(input().value).toBe('') // or the browser reports no second choice
    choose()
    await waitFor(() => expect(tries).toBe(2))
    await waitFor(() => expect(screen.queryByText('File is empty or could not be parsed.')).toBeNull())
  })
})

describe('RagPage', () => {
  const kb = (files: string[]) => ({
    kb_id: 'k1', name: 'Policies', embedder: 'local', chunks: files.length,
    files: files.map((filename) => ({ filename, kind: 'document', chunks: 1 })),
  })
  const list = { knowledge_bases: [{ kb_id: 'k1', name: 'Policies', files: 0, chunks: 0 }] }
  const openKb = async () => {
    render(<RagPage />)
    fireEvent.click(await screen.findByText('Policies'))
    return (await screen.findByTestId('kb-files')) as HTMLInputElement
  }

  it('adds the other files when one is refused, and says why and what was left out', async () => {
    const stored: string[] = []
    const calls = serve({
      ...HEALTH,
      'GET /api/rag/kb': list,
      'GET /api/rag/kb/k1': () => [200, kb(stored)],
      'POST /api/rag/kb/k1/files': ({ body }: Call) => {
        const name = ((body as FormData).get('file') as File).name
        if (name === 'locked.pdf') return [422, { detail: 'This PDF is protected with a password.' }]
        stored.push(name)
        return [200, { notes: name === 'scan.pdf' ? ['2 of 3 pages hold no text.'] : [] }]
      },
    })
    const input = await openKb()
    await screen.findByText(/up to 100 MB each/)
    fireEvent.change(input, {
      target: { files: [fileOf('locked.pdf'), fileOf('film.mp4', 300), fileOf('scan.pdf'), fileOf('terms.pdf')] },
    })
    expect(await screen.findByText('terms.pdf')).toBeInTheDocument()
    expect(screen.getByText(/locked\.pdf: This PDF is protected/)).toHaveTextContent(
      'film.mp4: The file is 300 MB; the limit is 100 MB.')
    expect(screen.getByTestId('kb-notes')).toHaveTextContent('scan.pdf: 2 of 3 pages hold no text.')
    expect(calls.filter((c) => c.key.startsWith('POST'))).toHaveLength(3)
  })

  it('removes one file after asking', async () => {
    let files = ['old.pdf', 'new & improved.pdf']
    const calls = serve({
      ...HEALTH,
      'GET /api/rag/kb': list,
      'GET /api/rag/kb/k1': () => [200, kb(files)],
      'DELETE /api/rag/kb/k1/files?name=new%20%26%20improved.pdf': () => {
        files = ['old.pdf']
        return [200, {}]
      },
    })
    await openKb()
    const ask = vi.fn().mockReturnValueOnce(false).mockReturnValue(true)
    vi.stubGlobal('confirm', ask)
    const remove = screen.getByLabelText('Remove new & improved.pdf')
    fireEvent.click(remove)
    expect(calls.some((c) => c.key.startsWith('DELETE'))).toBe(false)
    fireEvent.click(remove)
    await waitFor(() => expect(screen.queryByText('new & improved.pdf')).toBeNull())
    expect(screen.getByText('old.pdf')).toBeInTheDocument()
  })

  it('keeps the question when it could not be answered, and the answers when a file is added', async () => {
    let up = false
    serve({
      ...HEALTH,
      'GET /api/rag/kb': list,
      'GET /api/rag/kb/k1': kb(['terms.pdf']),
      'POST /api/rag/kb/k1/files': { notes: [] },
      'POST /api/rag/kb/k1/query': () =>
        up ? [200, { answer: 'Fourteen days.', sources: [], grounded: true }]
          : [503, { detail: 'No AI model answered.' }],
    })
    const input = await openKb()
    const box = screen.getByPlaceholderText(/key metrics/) as HTMLInputElement
    const askIt = () => fireEvent.keyDown(box, { key: 'Enter' })
    fireEvent.change(box, { target: { value: 'How long do refunds take?' } })
    askIt()
    expect(await screen.findByText('No AI model answered.')).toBeInTheDocument()
    expect(box.value).toBe('How long do refunds take?')
    up = true
    askIt()
    expect(await screen.findByText('Fourteen days.')).toBeInTheDocument()
    fireEvent.change(input, { target: { files: [fileOf('more.pdf')] } })
    await waitFor(() => expect(screen.queryByText(/Ingesting/)).toBeNull())
    expect(screen.getByText('Fourteen days.')).toBeInTheDocument()
  })

  it('downloads the report on the page, and shows its tables', async () => {
    const markdown = '# Policies\n\n| Region | Refunds |\n|---|---|\n| North | 1,204 |'
    const calls = serve({
      ...HEALTH,
      'GET /api/rag/kb': list,
      'GET /api/rag/kb/k1': kb(['terms.pdf']),
      'POST /api/rag/kb/k1/report': { markdown },
      'POST /api/rag/kb/k1/report/pdf': {},
    })
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: () => 'blob:x', revokeObjectURL: () => {} }))
    let saved = ''
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      saved = this.download
    })
    await openKb()
    fireEvent.click(screen.getByText('Generate report'))
    expect(await screen.findByRole('cell', { name: '1,204' })).toBeInTheDocument()
    fireEvent.click(screen.getByText('PDF'))
    await waitFor(() => expect(saved).toBe('Policies_report.pdf'))
    const sent = calls.find((c) => c.key.endsWith('/report/pdf'))
    expect(sent?.body).toMatchObject({ markdown })
  })
})
