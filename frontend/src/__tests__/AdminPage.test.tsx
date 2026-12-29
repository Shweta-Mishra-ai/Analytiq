import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import AdminPage from '../pages/AdminPage'
import { fileOf, serve } from './serve'

const status = {
  memory_mb: 300, heavy_jobs: { slots: 2, running: 0, waiting: 0 }, disk_free_mb: 4000, disk_total_mb: 5000,
  clients: 1, limits: {}, recent_errors: [], alerts_configured: false, backups: [], backup_every_hours: 24,
  problems: [], your_address: { ip: '49.36.10.20', problem: '' },
}
const upi = { id: 'u1', user: 'acme', pack: '50', credits: 50, amount: 19900, utr: '412345678901', created: 0 }
const routes = {
  'GET /api/admin/users': { users: [] },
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
