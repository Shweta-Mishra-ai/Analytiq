import { afterEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import BillingPage from '../pages/BillingPage'
import AuthGate from '../components/AuthGate'
import { OUT_OF_CREDITS_EVENT, apiPost } from '../api/client'

type Reply = unknown | ((body: unknown) => [number, unknown])

function serve(routes: Record<string, Reply>) {
  const calls: { key: string; body: unknown }[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init?: RequestInit) => {
      const key = `${init?.method ?? 'GET'} ${url}`
      const body = init?.body ? JSON.parse(String(init.body)) : undefined
      calls.push({ key, body })
      const r = routes[key]
      const [status, out] =
        typeof r === 'function' ? (r as (b: unknown) => [number, unknown])(body) : r ? [200, r] : [404, { detail: 'not found' }]
      return new Response(JSON.stringify(out), { status, headers: { 'Content-Type': 'application/json' } })
    }),
  )
  return calls
}

afterEach(() => vi.unstubAllGlobals())

const overview = (extra: Record<string, unknown> = {}) => ({
  balance: { unlimited: false, free_left: 0, free_daily: 0, paid: 0, total: 0, needs_verification: true },
  history: [],
  recovered: 0,
  packs: [{ id: 'starter', name: 'Starter', credits: 50, inr: 19900, usd: 500 }],
  costs: [{ action: 'pdf_report', label: 'PDF report', credits: 2 }],
  free_daily: 5,
  providers: { razorpay: false, stripe: false, paypal: false, upi: true },
  stripe_currency: 'USD',
  invoices: [],
  payments: [],
  upi: {
    id: 'shop@okaxis', payee: 'Shop',
    links: { starter: 'upi://pay?pa=shop%40okaxis', pro: 'upi://pay?am=499' },
    codes: { starter: '<svg id="50"/>', pro: '<svg id="150"/>' },
  },
  upi_requests: [],
  details: {},
  tax_invoices: false,
  places: [
    { code: '29', name: 'Karnataka' },
    { code: '27', name: 'Maharashtra' },
    { code: 'abroad', name: 'Outside India' },
  ],
  ...extra,
})

describe('BillingPage', () => {
  it('asks an unverified account to confirm its email, and takes a UPI reference', async () => {
    const calls = serve({
      'GET /api/billing': overview(),
      'POST /api/billing/upi': { id: 'x', status: 'pending' },
    })
    render(
      <MemoryRouter>
        <BillingPage />
      </MemoryRouter>,
    )
    expect(await screen.findByText('Confirm your email to switch these on')).toBeInTheDocument()
    expect(screen.getByTestId('upi-id')).toHaveTextContent('shop@okaxis')
    const button = screen.getByRole('button', { name: /I have paid/ })
    expect(button).toBeDisabled()
    fireEvent.change(screen.getByPlaceholderText(/12 digits/), { target: { value: '4123 4567 8901' } })
    expect(button).toBeEnabled()
    fireEvent.click(button)
    await screen.findByText(/We will check the payment/)
    const sent = calls.find((c) => c.key === 'POST /api/billing/upi')
    expect(sent?.body).toEqual({ pack: 'starter', utr: '4123 4567 8901' })
  })

  it('lists invoices and shows a rejected UPI payment with its reason', async () => {
    serve({
      'GET /api/billing': overview({
        invoices: [{ number: 'AQ-2627-00001', issued_at: 1795000000, amount: 19900, currency: 'INR', credits: 50, tax_invoice: true }],
        upi_requests: [{ id: 'a', pack: 'starter', credits: 50, utr: '412345678901', status: 'rejected', created: 1, note: 'Payment not found' }],
      }),
    })
    render(
      <MemoryRouter>
        <BillingPage />
      </MemoryRouter>,
    )
    expect(await screen.findByText('AQ-2627-00001')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Tax invoice PDF' })).toBeInTheDocument()
    expect(screen.getByText('Payment not found')).toBeInTheDocument()
  })
})

describe('billing details', () => {
  const page = () =>
    render(
      <MemoryRouter>
        <BillingPage />
      </MemoryRouter>,
    )
  const providers = { razorpay: true, stripe: true, paypal: true, upi: true }

  it('wants the State before a purchase in rupees, and nothing before one in dollars', async () => {
    const answer = overview({ tax_invoices: true, providers })
    const calls = serve({
      'GET /api/billing': () => [200, answer],
      'POST /api/billing/details': (body: unknown) => {
        answer.details = body as object
        return [200, body]
      },
    })
    page()
    const rupees = await screen.findByRole('button', { name: /UPI \/ Card \/ Netbanking/ })
    expect(rupees).toBeDisabled()
    expect(screen.queryByTestId('upi-id')).toBeNull()
    expect(screen.getByRole('button', { name: /Card \(Stripe\)/ })).toBeEnabled()
    expect(screen.getByRole('button', { name: /PayPal/ })).toBeEnabled()
    expect(screen.getByText(/Choose your State before you pay in rupees/)).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('State'), { target: { value: '29' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save billing details' }))
    await waitFor(() => expect(rupees).toBeEnabled())
    expect(calls.find((c) => c.key === 'POST /api/billing/details')?.body).toEqual({ state: '29' })
    expect(screen.getByTestId('upi-id')).toBeInTheDocument()
    expect(screen.getByTestId('billing-details')).toHaveTextContent('Karnataka')
  })

  it('takes the State from the GSTIN, and says why details were refused', async () => {
    const calls = serve({
      'GET /api/billing': overview({ tax_invoices: true, providers, details: { state: '29' } }),
      'POST /api/billing/details': () => [422, { detail: 'That is not a valid GSTIN.' }],
    })
    page()
    fireEvent.click(await screen.findByRole('button', { name: 'Change' }))
    fireEvent.change(screen.getByLabelText('Name or company'), { target: { value: 'Asha Traders' } })
    fireEvent.change(screen.getByLabelText('Address'), { target: { value: '1 MG Road\nPune' } })
    fireEvent.change(screen.getByLabelText(/^GSTIN/), { target: { value: '27 AAPFU0939F1ZX' } })
    expect(screen.getByLabelText('State')).toHaveValue('27')
    expect(screen.getByLabelText('State')).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: 'Save billing details' }))
    expect(await screen.findByText('That is not a valid GSTIN.')).toBeInTheDocument()
    expect(calls.at(-1)?.body).toEqual({
      name: 'Asha Traders', address: '1 MG Road\nPune', state: '27', gstin: '27 AAPFU0939F1ZX',
    })
  })

  it('a pack chosen for a direct UPI payment brings its code and its amount', async () => {
    const pro = { id: 'pro', name: 'Pro', credits: 150, inr: 49900, usd: 1200 }
    const answer = overview()
    serve({ 'GET /api/billing': { ...answer, packs: [...answer.packs, pro] } })
    const scroll = vi.fn()
    Element.prototype.scrollIntoView = scroll
    page()
    const code = await screen.findByRole('img', { name: 'QR code to pay ₹199 by UPI' })
    expect(code.getAttribute('src')).toBe(`data:image/svg+xml,${encodeURIComponent('<svg id="50"/>')}`)
    fireEvent.click(screen.getByRole('button', { name: 'Pay by UPI · ₹499' }))
    expect(scroll).toHaveBeenCalled()
    expect(screen.getByLabelText('Pack')).toHaveValue('pro')
    expect(screen.getByRole('img', { name: 'QR code to pay ₹499 by UPI' }).getAttribute('src')).toContain('150')
    expect(screen.getByText('Open UPI app')).toHaveAttribute('href', 'upi://pay?am=499')
  })

  it('asks for no State where no tax invoice is made', async () => {
    serve({ 'GET /api/billing': overview({ providers, details: { name: 'Asha' } }) })
    page()
    expect(await screen.findByTestId('billing-details')).toHaveTextContent('Asha')
    expect(screen.getByRole('button', { name: /UPI \/ Card \/ Netbanking/ })).toBeEnabled()
    fireEvent.click(screen.getByRole('button', { name: 'Change' }))
    expect(screen.queryByLabelText('State')).toBeNull()
  })
})

describe('back from paying', () => {
  const at = (address: string) =>
    render(
      <MemoryRouter initialEntries={[address]}>
        <BillingPage />
      </MemoryRouter>,
    )
  const payment = { provider: 'paypal', credits: 50, amount: 500, currency: 'USD', created: 1795000000 }

  it('a payment still on its way is a notice, not an error, and stays listed', async () => {
    const calls = serve({
      'POST /api/billing/paypal/confirm': { credited: 0, processing: 'PayPal is still processing this payment.' },
      'GET /api/billing': overview({ payments: [{ ...payment, status: 'processing' }] }),
    })
    at('/billing?provider=paypal&token=PP1')
    expect(await screen.findByText('PayPal is still processing this payment.')).toHaveClass('text-teal')
    expect(calls[0].body).toEqual({ order_id: 'PP1' })
    const list = await screen.findByTestId('payments')
    expect(list).toHaveTextContent('50 credits for $5')
    expect(list).toHaveTextContent('you need not pay again')
    expect(list).toHaveTextContent('on its way')
  })

  it('a payment of another amount is said to be looked into, not lost', async () => {
    serve({ 'GET /api/billing': overview({ payments: [{ ...payment, status: 'mismatch' }] }) })
    at('/billing')
    const list = await screen.findByTestId('payments')
    expect(list).toHaveTextContent('does not match the order')
    expect(list).toHaveTextContent('being looked into')
  })

  it('a payment that failed is said once, and not as "out of credits"', async () => {
    serve({
      'POST /api/billing/stripe/confirm': () => [402, { detail: 'Your bank did not make this payment.' }],
      'GET /api/billing': overview({ payments: [{ ...payment, provider: 'stripe', status: 'failed' }] }),
    })
    const seen = vi.fn()
    window.addEventListener(OUT_OF_CREDITS_EVENT, seen)
    at('/billing?provider=stripe&session_id=cs_1')
    expect(await screen.findByText('Your bank did not make this payment.')).toBeInTheDocument()
    expect(await screen.findByText('not completed')).toBeInTheDocument()
    window.removeEventListener(OUT_OF_CREDITS_EVENT, seen)
    expect(seen).not.toHaveBeenCalled()
  })
})

describe('out of credits', () => {
  it('a 402 answer raises the out-of-credits event with the server message', async () => {
    serve({ 'POST /api/reports/x/pdf': () => [402, { detail: 'This needs 2 credits and you have 1.' }] })
    const seen: string[] = []
    const on = (e: Event) => seen.push((e as CustomEvent<string>).detail)
    window.addEventListener(OUT_OF_CREDITS_EVENT, on)
    await expect(apiPost('/api/reports/x/pdf')).rejects.toThrow('This needs 2 credits')
    window.removeEventListener(OUT_OF_CREDITS_EVENT, on)
    expect(seen).toEqual(['This needs 2 credits and you have 1.'])
  })
})

describe('AuthGate', () => {
  const health = { auth_required: true, signup_enabled: true, email_enabled: true, email_required: true }

  it('signs up with an email and stores the token', async () => {
    const calls = serve({
      'GET /api/health': health,
      'POST /api/auth/signup': { token: 'tok-1', username: 'newbie' },
    })
    render(
      <MemoryRouter>
        <AuthGate>
          <div>inside the app</div>
        </AuthGate>
      </MemoryRouter>,
    )
    fireEvent.click(await screen.findByText(/New here\?/))
    expect(screen.getByText(/we send a link to confirm it/)).toBeInTheDocument()
    const inputs = document.querySelectorAll('form input')
    fireEvent.change(inputs[0], { target: { value: 'newbie' } })
    fireEvent.change(inputs[1], { target: { value: 'a-good-passphrase' } })
    fireEvent.change(inputs[2], { target: { value: 'n@example.com' } })
    const create = screen.getByRole('button', { name: 'Create free account' })
    expect(create).toBeDisabled() // until the terms are accepted
    fireEvent.click(screen.getByRole('checkbox', { name: /I accept the Terms and the Privacy Policy/ }))
    fireEvent.click(create)
    expect(await screen.findByText('inside the app')).toBeInTheDocument()
    expect(localStorage.getItem('analytiq-token')).toBe('tok-1')
    expect(calls.find((c) => c.key === 'POST /api/auth/signup')?.body).toEqual({
      username: 'newbie',
      password: 'a-good-passphrase',
      email: 'n@example.com',
      captcha: '',
      accept_terms: true,
    })
  })

  it('asks for a reset link without a password and shows the neutral answer', async () => {
    serve({
      'GET /api/health': health,
      'POST /api/auth/forgot-password': { message: 'If an account exists, a link is on its way.' },
    })
    render(
      <MemoryRouter>
        <AuthGate>
          <div>inside</div>
        </AuthGate>
      </MemoryRouter>,
    )
    fireEvent.click(await screen.findByText('Forgot password?'))
    expect(screen.queryByText('Password')).not.toBeInTheDocument()
    fireEvent.change(document.querySelector('form input')!, { target: { value: 'me@example.com' } })
    fireEvent.click(screen.getByRole('button', { name: 'Email me a reset link' }))
    await waitFor(() => expect(screen.getByText(/a link is on its way/)).toBeInTheDocument())
  })
})
