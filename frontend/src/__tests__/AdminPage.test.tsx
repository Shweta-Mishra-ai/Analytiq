import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import AdminPage from '../pages/AdminPage'
import { fileOf, serve } from './serve'

const status = {
  memory_mb: 300, heavy_jobs: { slots: 2, running: 0, waiting: 0 }, disk_free_mb: 4000, disk_total_mb: 5000,
  clients: 1, limits: {}, recent_errors: [], alerts_configured: false, backups: [], backup_every_hours: 24,
  problems: [], your_address: { ip: '49.36.10.20', problem: '' }, storage: { database: 'files', files: 'local' },
}
const person = (i: number) => ({
  username: `shop${i}`, created_at: 0, usage: { used_mb: 1, datasets: 2, quota_mb: 1024 },
  credits: { unlimited: false, account_unlimited: false, paid: 0, free_left: 5 },
})
const upi = { id: 'u1', user: 'acme', pack: '50', credits: 50, amount: 19900, utr: '412345678901', created: 0 }
const routes = {
  'GET /api/admin/users': { users: [], total: 0 },
  'GET /api/admin/status': status,
  'GET /api/admin/upi-payments': { pending: [upi] },
}

beforeEach(() => sessionStorage.setItem('analytiq-admin-key', 'k'))
afterEach(() => {
  vi.unstubAllGlobals()
  sessionStorage.clear()
})

describe('AdminPage', () => {
  it('shows what is wrong with the server and the address it sees', async () => {
    serve({
      ...routes,
      'GET /api/admin/status': {
        ...status,
        problems: ['Email is set up, but APP_PUBLIC_URL is not.'],
        your_address: { ip: '172.70.1.2', problem: 'This is one of Cloudflare’s servers, not you.' },
      },
    })
    render(<AdminPage />)
    expect(await screen.findByTestId('problems')).toHaveTextContent('APP_PUBLIC_URL is not')
    expect(screen.getByTestId('your-address')).toHaveTextContent('172.70.1.2')
    expect(screen.getByTestId('your-address')).toHaveTextContent('Cloudflare’s servers')
  })

  it('has no warning when nothing is wrong', async () => {
    serve(routes)
    render(<AdminPage />)
    expect(await screen.findByTestId('your-address')).toHaveTextContent('49.36.10.20')
    expect(screen.queryByTestId('problems')).toBeNull()
  })

  it('still shows what is wrong when the clients cannot be read', async () => {
    const down = [503, { detail: 'The service is busy or briefly unavailable.' }]
    serve({
      'GET /api/admin/users': () => down,
      'GET /api/admin/upi-payments': () => down,
      'GET /api/admin/status': {
        ...status, clients: null, backups: null, problems: ['The database cannot be reached.'],
      },
    })
    render(<AdminPage />)
    expect(await screen.findByTestId('backups')).toHaveTextContent('They cannot be listed just now.')
    expect(await screen.findByTestId('problems')).toHaveTextContent('The database cannot be reached.')
    expect(screen.getByText('The clients cannot be listed just now.')).toBeInTheDocument()
    expect(screen.queryByText(/No clients yet/)).toBeNull()
    expect(sessionStorage.getItem('analytiq-admin-key')).toBe('k')
  })

  it('asks for the key again when it is wrong, and keeps it when the server is away', async () => {
    const answer = { code: 401, body: { detail: 'Admin key required' } as unknown }
    const reply = () => [answer.code, answer.body]
    serve({ 'GET /api/admin/users': reply, 'GET /api/admin/status': reply, 'GET /api/admin/upi-payments': reply })
    render(<AdminPage />)
    expect(await screen.findByText('That admin key was not accepted.')).toBeInTheDocument()
    fireEvent.change(screen.getByPlaceholderText('Admin key'), { target: { value: 'right-key' } })
    answer.code = 503
    answer.body = { detail: 'Try again in a moment.' }
    fireEvent.click(screen.getByText('Open'))
    expect(await screen.findByText('Try again in a moment.')).toBeInTheDocument()
    expect(screen.getByPlaceholderText('Admin key')).toHaveValue('right-key')
    serve(routes)
    fireEvent.click(screen.getByText('Open'))
    expect(await screen.findByTestId('admin')).toBeInTheDocument()
  })

  it('lists clients a page at a time and finds one', async () => {
    const calls = serve({
      ...routes,
      'GET /api/admin/users': ({ key }: { key: string }) => {
        const q = new URLSearchParams(key.split('?')[1])
        const from = Number(q.get('offset'))
        if (q.get('find')) return [200, { total: 1, users: [{ ...person(7), email: 'boss@acme.example' }] }]
        return [200, { total: 120, users: Array.from({ length: Math.min(50, 120 - from) }, (_, i) => person(120 - from - i)) }]
      },
    })
    render(<AdminPage />)
    expect(await screen.findByTestId('client-pages')).toHaveTextContent('1–50 of 120, newest first')
    expect(screen.getByText('Newer')).toBeDisabled()
    fireEvent.click(screen.getByText('Older'))
    expect(await screen.findByText('shop70')).toBeInTheDocument()
    fireEvent.click(screen.getByText('Older'))
    expect(await screen.findByText('shop1')).toBeInTheDocument()
    expect(screen.getByTestId('client-pages')).toHaveTextContent('101–120 of 120')
    expect(screen.getByText('Older')).toBeDisabled()
    fireEvent.change(screen.getByLabelText('Find a client'), { target: { value: ' acme ' } })
    fireEvent.click(screen.getByText('Find'))
    expect(await screen.findByText('boss@acme.example')).toBeInTheDocument()
    expect(calls.at(-3)?.key ?? '').toContain('find=acme&limit=50&offset=0')
    expect(screen.queryByTestId('client-pages')).toBeNull()
  })

  it('says which payments of a statement were not approved, and why', async () => {
    serve({
      ...routes,
      'POST /api/admin/upi-payments/statement': {
        approved: [1, 2], wrong_amount: [3],
        problems: [{ user: 'globex', utr: '499999999999', reason: 'This account no longer exists.' }],
      },
    })
    render(<AdminPage />)
    fireEvent.change(await screen.findByTestId('statement-file'), { target: { files: [fileOf('bank.csv')] } })
    const note = await screen.findByText(/2 payment\(s\) found/)
    expect(note).toHaveTextContent('1 had the right reference but a different amount')
    expect(note).toHaveTextContent("'globex' (UTR 499999999999) was not approved: This account no longer exists.")
  })
})
