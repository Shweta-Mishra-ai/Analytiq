import type { ReactElement } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { PricingPage, PrivacyPage, TermsPage } from '../pages/PublicPages'
import { VerifyEmailPage } from '../pages/AccountLinks'
import { serve } from './serve'

afterEach(() => vi.unstubAllGlobals())

const health = { business: { name: 'Asha Analytics', address: '', phone: '', email: 'help@asha.example' } }
const plans = (providers: object) => ({
  packs: [{ id: 'starter', name: 'Starter', credits: 50, inr: 19900, usd: 500 }],
  costs: [{ action: 'pdf_report', label: 'PDF report', credits: 2 }],
  free_daily: 5,
  providers: { razorpay: false, stripe: false, paypal: false, upi: false, ...providers },
})
const open = (page: ReactElement, providers = {}, address = '/') => {
  const calls = serve({
    'GET /api/health': health,
    'GET /api/billing/plans': plans(providers),
    'POST /api/auth/verify-email': { verified: true },
  })
  render(<MemoryRouter initialEntries={[address]}>{page}</MemoryRouter>)
  return calls
}

describe('public pages', () => {
  it('names only the ways to pay that are switched on', async () => {
    open(<PricingPage />, { razorpay: true, paypal: true })
    const line = await screen.findByText(/^Pay by UPI, card, netbanking or wallet through Razorpay or with PayPal/)
    expect(line).not.toHaveTextContent('Stripe')
    expect(line).not.toHaveTextContent('checked by hand')
  })

  it('says how long a direct UPI payment takes, and when nothing is switched on', async () => {
    open(<PricingPage />, { upi: true })
    expect(await screen.findByText(/a UPI transfer is checked by hand/)).toHaveTextContent('Pay by a UPI transfer to us.')
  })

  it('does not promise payments that are off', async () => {
    open(<PricingPage />)
    expect(await screen.findByText(/Online payment is not switched on yet/)).toBeInTheDocument()
  })

  it('dates the Terms and the Privacy Policy, and names who handles the data', async () => {
    open(<TermsPage />)
    expect(screen.getByText(/^Last changed on \d+ \w+ 20\d\d\.$/)).toBeInTheDocument()
    open(<PrivacyPage />, { stripe: true })
    expect(screen.getAllByText(/^Last changed on/)).toHaveLength(2)
    await waitFor(() => expect(screen.getByText(/the payment provider you choose \(Stripe\)/)).toBeInTheDocument())
    expect(screen.getByText(/You can delete your account there too/)).toBeInTheDocument()
  })

  it('confirms an address from its link, once', async () => {
    const calls = open(<VerifyEmailPage />, {}, '/verify-email?token=abc')
    expect(await screen.findByTestId('verified')).toHaveTextContent('Your email address is confirmed.')
    expect(calls.filter((c) => c.key.startsWith('POST')).map((c) => c.body)).toEqual([{ token: 'abc' }])
  })
})
