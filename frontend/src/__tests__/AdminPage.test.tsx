import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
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
const sale = {
  id: 'razorpay:order_1', at: 1795000000, user: 'acme', provider: 'razorpay', pack: 'pro', credits: 150,
  amount: 49900, currency: 'INR', status: 'paid', reference: 'pay_1', invoice: 'AQ-2627-00007', gst: 7612,
}
const nothingSold = { totals: [], waiting: [], total: 0, sales: [] }
const routes = {
  'GET /api/admin/sales': nothingSold,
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
        if (q.get('find'))
          return [200, { total: 1, users: [{ ...person(7), email: 'boss@acme.example', terms_accepted_at: 1795000000 }] }]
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
    fireEvent.submit(screen.getByLabelText('Find a client'))
    expect(await screen.findByText('boss@acme.example')).toBeInTheDocument()
    expect(screen.getByText(/^terms accepted .*2026$/)).toBeInTheDocument()
    const asked = calls.filter((c) => c.key.startsWith('GET /api/admin/users'))
    expect(asked.at(-1)?.key ?? '').toContain('find=acme&limit=50&offset=0')
    expect(screen.queryByTestId('client-pages')).toBeNull()
  })

  it('takes credits back, and says when there were fewer', async () => {
    const calls = serve({
      ...routes,
      'GET /api/admin/users': { users: [person(1)], total: 1 },
      'POST /api/admin/users/shop1/credits': { paid: 0, changed: -30 },
    })
    vi.stubGlobal('prompt', () => '-50')
    render(<AdminPage />)
    fireEvent.click(await screen.findByText('Credits ±'))
    expect(await screen.findByText("30 credits taken back from 'shop1': there were no more.")).toBeInTheDocument()
    expect(calls.find((c) => c.key.startsWith('POST'))?.body).toEqual({ amount: -50 })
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

describe('sales', () => {
  const sold = {
    totals: [
      { currency: 'INR', purchases: 2, amount: 69800, gst: 10647, refunded: 19900 },
      { currency: 'USD', purchases: 1, amount: 1200, gst: 0, refunded: 0 },
    ],
    waiting: [],
    total: 1,
    sales: [sale],
  }
  const asked = (calls: { key: string }[]) =>
    calls.filter((c) => c.key.startsWith('GET /api/admin/sales')).map((c) => new URLSearchParams(c.key.split('?')[1]))

  it('shows this month, another period and one sale of any date', async () => {
    const calls = serve({ ...routes, 'GET /api/admin/sales': sold })
    render(<AdminPage />)
    const panel = await screen.findByTestId('sales')
    await waitFor(() => expect(panel).toHaveTextContent('AQ-2627-00007'))
    expect(screen.getByTestId('sales-totals')).toHaveTextContent('₹698 from 2 purchases, ₹106.47 of it GST; ₹199 refunded')
    expect(screen.getByTestId('sales-totals')).toHaveTextContent('$12 from 1 purchase')
    expect(panel).toHaveTextContent('₹499 (150 credits)')
    expect(asked(calls)[0].get('start')).toMatch(/^\d{4}-\d\d-01$/)

    fireEvent.change(screen.getByLabelText('From'), { target: { value: '2026-04-01' } })
    await waitFor(() => expect(asked(calls).at(-1)?.get('start')).toBe('2026-04-01'))
    fireEvent.change(screen.getByLabelText('Find a sale of any date'), { target: { value: ' pay_1 ' } })
    fireEvent.click(screen.getAllByText('Find')[0])
    await waitFor(() => expect(asked(calls).at(-1)?.get('find')).toBe('pay_1'))
  })

  it('marks a sale as refunded only when the money has been sent back', async () => {
    const calls = serve({
      ...routes,
      'GET /api/admin/sales': sold,
      'POST /api/admin/sales/settle': { status: 'refunded', taken: 120, credits: 150 },
    })
    const ask = vi.fn(() => false)
    vi.stubGlobal('confirm', ask)
    render(<AdminPage />)
    fireEvent.click(await screen.findByText('Refunded…'))
    expect(ask.mock.calls[0]).toEqual([expect.stringContaining('This does not send money')])
    expect(calls.some((c) => c.key.startsWith('POST'))).toBe(false)
    ask.mockReturnValue(true)
    fireEvent.click(screen.getByText('Refunded…'))
    expect(await screen.findByText(/120 of its 150 credits were still there and are taken back/)).toBeInTheDocument()
    expect(calls.find((c) => c.key.startsWith('POST'))?.body).toEqual({ id: 'razorpay:order_1' })
    // Read again afterwards: the sale now says so.
    expect(asked(calls).length).toBeGreaterThan(1)
  })

  it('says what to do about payments that wait, and leaves the ones that only take time alone', async () => {
    const waiting = { ...sale, invoice: null, gst: 0 }
    serve({
      ...routes,
      'GET /api/admin/sales': {
        ...nothingSold,
        waiting: [
          { ...waiting, id: 'a', user: 'odd', status: 'mismatch', reason: '1.00 INR', settle: true },
          { ...waiting, id: 'b', user: 'gone', status: 'refund', reason: '', settle: true },
          { ...waiting, id: 'c', user: 'slow', provider: 'paypal', status: 'processing', reason: 'PENDING_REVIEW', settle: false },
        ],
      },
    })
    render(<AdminPage />)
    const list = await screen.findByTestId('waiting')
    expect(list).toHaveTextContent('1.00 INR arrived, which does not match the order')
    expect(list).toHaveTextContent('Look it up in Razorpay')
    expect(list).toHaveTextContent('The account was deleted before the money arrived')
    expect(list).toHaveTextContent('On its way (pending review)')
    expect(screen.getAllByText('Settled')).toHaveLength(2)
    expect(screen.getByText('Nothing was sold in this period.')).toBeInTheDocument()
  })

  it('turns pages, and downloads the invoices of the period with the admin key', async () => {
    const calls = serve({
      ...routes,
      'GET /api/admin/sales': { ...sold, total: 70 },
      'GET /api/admin/invoices.csv': 'Number,Date',
      'GET /api/admin/invoices/AQ-2627-00007': '%PDF',
    })
    URL.createObjectURL = vi.fn(() => 'blob:x')
    URL.revokeObjectURL = vi.fn()
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    render(<AdminPage />)
    expect(await screen.findByTestId('sale-pages')).toHaveTextContent('1–50 of 70')
    fireEvent.click(screen.getByText('Older sales'))
    await waitFor(() => expect(asked(calls).at(-1)?.get('offset')).toBe('50'))
    fireEvent.change(screen.getByLabelText('From'), { target: { value: '2026-04-01' } })
    fireEvent.change(screen.getByLabelText('To'), { target: { value: '2026-04-30' } })
    fireEvent.click(screen.getByText('Download invoices (CSV)'))
    await waitFor(() => expect(click).toHaveBeenCalledTimes(1))
    expect(calls.at(-1)?.key).toBe('GET /api/admin/invoices.csv?start=2026-04-01&end=2026-04-30')
    fireEvent.click(await screen.findByText('AQ-2627-00007'))
    await waitFor(() => expect(click).toHaveBeenCalledTimes(2))
    click.mockRestore()
  })

  it('says so when the sales cannot be read', async () => {
    serve({ ...routes, 'GET /api/admin/sales': () => [503, { detail: 'busy' }] })
    render(<AdminPage />)
    expect(await screen.findByText('The sales cannot be listed just now.')).toBeInTheDocument()
  })
})
