/**
 * The page a customer lands on when they want to know what they are
 * paying for. Two things carry real consequences: the usage meters have
 * to warn before a ceiling bites rather than after, and a deployment
 * that cannot take money must say so instead of offering a dead button.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useLocation } from 'react-router-dom'
import { render } from '../test/render'
import AccountPage from './AccountPage'
import * as client from '../api/client'
import { ASK_AGAIN_MS } from '../lib/useSubscription'

const account = {
  username: 'amy',
  email: 'amy@example.com',
  is_admin: false,
  plan: 'free',
  plan_label: 'Free',
  branding: true,
  limits: {
    datasets: 3,
    rows_per_dataset: 25000,
    max_upload_mb: 10,
    reports_per_month: 3,
    models_per_month: 2,
    ai_requests_per_month: 50,
    scheduled_reports: 0,
    share_links: 3,
  },
  used: { datasets: 1, reports: 1, models: 0 },
  remaining: { datasets: 2, reports_per_month: 2, models_per_month: 2 },
  metered: true,
  data_days: 30,
}

const catalogue = {
  plans: [
    {
      key: 'free',
      label: 'Free',
      price_inr_month: 0,
      datasets: 3,
      rows_per_dataset: 25000,
      max_upload_mb: 10,
      reports_per_month: 3,
      models_per_month: 2,
      ai_requests_per_month: 50,
      scheduled_reports: 0,
      share_links: 3,
      branding: true,
      data_days: 30,
      notes: 'Enough to judge the product on.',
    },
    {
      key: 'solo',
      label: 'Solo',
      price_inr_month: 2400,
      datasets: 100,
      rows_per_dataset: 2000000,
      max_upload_mb: 200,
      reports_per_month: null,
      models_per_month: 300,
      ai_requests_per_month: 2000,
      scheduled_reports: 10,
      share_links: 200,
      branding: false,
      data_days: 0,
      notes: 'For one freelancer and their clients.',
    },
  ],
  checkout_available: true,
  metered: true,
  currency: 'INR',
}

const notSubscribed = { subscribed: false, portal_available: false }

function mockApi(
  over: {
    account?: unknown
    catalogue?: unknown
    subscription?: unknown
  } = {},
) {
  vi.spyOn(client, 'apiGet').mockImplementation((path: string) => {
    if (path === '/api/account')
      return Promise.resolve((over.account ?? account) as never)
    if (path === '/api/billing/plans')
      return Promise.resolve((over.catalogue ?? catalogue) as never)
    if (path === '/api/billing/subscription')
      return Promise.resolve((over.subscription ?? notSubscribed) as never)
    return Promise.reject(new Error(`unexpected GET ${path}`))
  })
}

beforeEach(() => {
  vi.restoreAllMocks()
})

describe('what the account is on', () => {
  it('names the plan and who it belongs to', async () => {
    mockApi()
    render(<AccountPage />)

    expect(await screen.findByText('amy')).toBeTruthy()
    expect(screen.getByText('amy@example.com')).toBeTruthy()
    expect(screen.getAllByText('Free').length).toBeGreaterThan(0)
  })

  it('does not advertise the Analytiq mark as a feature', async () => {
    /* plans.branding is true when the deliverable carries OUR name —
       the one thing a freelancer pays to remove — so the paid tiers are
       the false ones. Read the intuitive way round, this row told every
       customer the exact opposite of what they were buying. */
    mockApi()
    render(<AccountPage />)

    await screen.findByText('amy')
    expect(screen.getByText('Analytiq mark')).toBeTruthy()
    expect(screen.getByText('Your name only')).toBeTruthy()
  })

  it('marks which plan in the list is the current one', async () => {
    mockApi()
    render(<AccountPage />)

    expect(await screen.findByText('Your plan')).toBeTruthy()
  })
})

describe('usage against the ceiling', () => {
  it('shows what has been used and what the cap is', async () => {
    mockApi()
    render(<AccountPage />)

    const meter = await screen.findByRole('meter', { name: /Datasets/ })
    expect(meter.getAttribute('aria-valuenow')).toBe('1')
    expect(meter.getAttribute('aria-valuemax')).toBe('3')
  })

  it('warns at four fifths, before the ceiling actually bites', async () => {
    /* Learning about a quota at the moment it refuses an upload is a bad
       way to find out what you bought. Four of five reports is amber. */
    mockApi({
      account: {
        ...account,
        limits: { ...account.limits, reports_per_month: 5 },
        used: { datasets: 1, reports: 4, models: 0 },
      },
    })
    render(<AccountPage />)

    const bar = (
      await screen.findByRole('meter', { name: /Reports this month/ })
    ).firstElementChild as HTMLElement

    expect(bar.className).toContain('bg-amber')
    expect(bar.className).not.toContain('bg-accent')
  })

  it('goes red once the ceiling is reached', async () => {
    mockApi({
      account: { ...account, used: { datasets: 1, reports: 3, models: 0 } },
    })
    render(<AccountPage />)

    const bar = (
      await screen.findByRole('meter', { name: /Reports this month/ })
    ).firstElementChild as HTMLElement

    expect(bar.className).toContain('bg-rose')
  })

  it('is calm well below the ceiling', async () => {
    mockApi({
      account: { ...account, used: { datasets: 1, reports: 1, models: 0 } },
    })
    render(<AccountPage />)

    const bar = (
      await screen.findByRole('meter', { name: /Reports this month/ })
    ).firstElementChild as HTMLElement

    expect(bar.className).toContain('bg-accent')
  })

  it('shows every ceiling, so none is found by running into it', async () => {
    mockApi({
      account: {
        ...account,
        used: { ...account.used, ai_requests: 48, share_links: 1 },
      },
    })
    render(<AccountPage />)

    const ai = await screen.findByRole('meter', { name: /AI requests/ })
    expect(ai.getAttribute('aria-valuenow')).toBe('48')
    expect(ai.getAttribute('aria-valuemax')).toBe('50')
    expect((ai.firstElementChild as HTMLElement).className).toContain('bg-amber')
    expect(screen.getByRole('meter', { name: /share links/ })).toBeTruthy()
    // What it counts cannot be guessed from the name.
    expect(screen.getByText(/One AI request is a question/)).toBeTruthy()
  })

  it('says a thing is not included without calling it used up', async () => {
    mockApi()
    render(<AccountPage />)

    await screen.findByText('amy')
    expect(screen.queryByRole('meter', { name: /Scheduled reports/ })).toBeNull()
    expect(screen.getAllByText('Not included').length).toBeGreaterThan(0)
  })

  it('goes red over schedules kept from a larger plan', async () => {
    mockApi({
      account: { ...account, used: { ...account.used, scheduled_reports: 4 } },
    })
    render(<AccountPage />)

    const meter = await screen.findByRole('meter', { name: /Scheduled reports/ })
    expect((meter.firstElementChild as HTMLElement).className).toContain('bg-rose')
  })

  it('does not draw a bar for a plan with no ceiling', async () => {
    mockApi({
      account: {
        ...account,
        plan: 'unlimited',
        plan_label: 'Unlimited',
        limits: { ...account.limits, datasets: null },
      },
    })
    render(<AccountPage />)

    await screen.findByText('amy')
    expect(screen.queryByRole('meter', { name: /Datasets/ })).toBeNull()
  })

  it('says nothing is capped on a self-hosted deployment', async () => {
    /* Capping the container its own operator pays for serves nobody. */
    mockApi({ account: { ...account, metered: false } })
    render(<AccountPage />)

    expect(
      await screen.findByText(/Every ceiling is off/),
    ).toBeTruthy()
    expect(screen.queryByRole('meter')).toBeNull()
  })
})

describe('the price list', () => {
  it('states every ceiling of every plan', async () => {
    mockApi()
    render(<AccountPage />)

    expect(await screen.findAllByText('AI requests / mo')).toHaveLength(2)
    expect(screen.getByText('2,000')).toBeTruthy()
    expect(screen.getAllByText('Models / mo')).toHaveLength(2)
    expect(screen.getAllByText('Share links')).toHaveLength(2)
    expect(screen.getByText('200')).toBeTruthy()
  })

  it('never sells a ceiling it was not told about as unlimited', async () => {
    const { share_links: _, ...solo } = catalogue.plans[1]
    mockApi({
      catalogue: {
        ...catalogue,
        plans: [{ ...solo, reports_per_month: 200 }],
      },
    })
    render(<AccountPage />)

    await screen.findByText('Share links')
    expect(screen.queryByText('Unlimited')).toBeNull()
  })
})

describe('moving to a paid plan', () => {
  it('sends the plan key and follows the checkout url', async () => {
    mockApi()
    const post = vi
      .spyOn(client, 'apiPost')
      .mockResolvedValue({ url: 'https://checkout.stripe.test/s/1' } as never)

    // jsdom refuses a real navigation, so watch the assignment instead.
    const href = vi.fn()
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: {
        get href() {
          return ''
        },
        set href(v: string) {
          href(v)
        },
      },
    })

    render(<AccountPage />)
    await userEvent.click(await screen.findByText(/Move to Solo/))

    await waitFor(() =>
      expect(post).toHaveBeenCalledWith('/api/billing/checkout', {
        plan: 'solo',
      }),
    )
    expect(href).toHaveBeenCalledWith('https://checkout.stripe.test/s/1')
  })

  it('says so rather than offering a dead button when payments are off', async () => {
    mockApi({ catalogue: { ...catalogue, checkout_available: false } })
    render(<AccountPage />)

    expect(
      await screen.findByText(/Payments are not set up on this deployment/),
    ).toBeTruthy()
    const btn = screen.getByText(/Move to Solo/).closest('button')
    expect(btn?.disabled).toBe(true)
  })

  it('surfaces a checkout failure instead of silently doing nothing', async () => {
    mockApi()
    vi.spyOn(client, 'apiPost').mockRejectedValue(
      new Error('Payments are not set up on this deployment.'),
    )

    render(<AccountPage />)
    await userEvent.click(await screen.findByText(/Move to Solo/))

    expect(
      await screen.findByText(/Payments are not set up on this deployment./),
    ).toBeTruthy()
  })
})

describe('when the account itself will not load', () => {
  it('reports the failure rather than showing an empty page', async () => {
    vi.spyOn(client, 'apiGet').mockRejectedValue(new Error('Not authenticated'))
    render(<AccountPage />)

    expect(await screen.findByText(/Not authenticated/)).toBeTruthy()
  })

  it('still shows the plan when only the catalogue is unreachable', async () => {
    /* The catalogue is the upgrade path, not the account. Losing it must
       not take away the answer to "what am I on?". */
    vi.spyOn(client, 'apiGet').mockImplementation((path: string) => {
      if (path === '/api/account') return Promise.resolve(account as never)
      return Promise.reject(new Error('billing is down'))
    })

    render(<AccountPage />)

    expect(await screen.findByText('amy')).toBeTruthy()
    expect(screen.getByText(/Loading plans/)).toBeTruthy()
  })
})

describe('changing a password', () => {
  it('sends both passwords and confirms', async () => {
    mockApi()
    const post = vi.spyOn(client, 'apiPost').mockResolvedValue({} as never)

    render(<AccountPage />)
    await screen.findByText('amy')

    await userEvent.type(
      screen.getByLabelText(/Current password/),
      'old-one-123',
    )
    await userEvent.type(screen.getByLabelText(/New password/), 'new-one-456')
    await userEvent.click(screen.getByText(/Change password/))

    await waitFor(() =>
      expect(post).toHaveBeenCalledWith('/api/account/password', {
        current_password: 'old-one-123',
        new_password: 'new-one-456',
      }),
    )
    expect(await screen.findByText(/Password changed/)).toBeTruthy()
  })

  it('will not submit half a form', async () => {
    mockApi()
    render(<AccountPage />)
    await screen.findByText('amy')

    const btn = screen.getByText(/Change password/).closest('button')
    expect(btn?.disabled).toBe(true)
  })
})


// ══════════════════════════════════════════════════════════
//  Not buying the same thing twice
// ══════════════════════════════════════════════════════════

describe('an account that already subscribes', () => {
  const subscribed = { subscribed: true, portal_available: true }

  it('is not offered a second checkout', async () => {
    /* Stripe would run the new subscription beside the existing one
       and charge the customer for both, every month, until somebody
       noticed. A plan change belongs in the portal. */
    mockApi({ subscription: subscribed })
    render(<AccountPage />)

    await screen.findByText('amy')

    expect(screen.queryByText(/Move to Solo/)).toBeNull()
    expect(screen.getAllByText(/Switch in billing/).length).toBeGreaterThan(0)
  })

  it('can reach the portal to change a card or cancel', async () => {
    mockApi({ subscription: subscribed })
    const post = vi
      .spyOn(client, 'apiPost')
      .mockResolvedValue({ url: 'https://portal.test/p/1' } as never)

    const href = vi.fn()
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: {
        get href() {
          return ''
        },
        set href(v: string) {
          href(v)
        },
      },
    })

    render(<AccountPage />)
    await userEvent.click(await screen.findByText(/Billing & invoices/))

    await waitFor(() =>
      expect(post).toHaveBeenCalledWith('/api/billing/portal', {}),
    )
    expect(href).toHaveBeenCalledWith('https://portal.test/p/1')
  })

  it('says plainly what cancelling does to the data', async () => {
    /* "Your data stays where it is", it said, and thirty days later the
       data was deleted. */
    mockApi({ subscription: { ...subscribed, cancels_at: 1893456000 } })
    render(<AccountPage />)

    expect(
      await screen.findByText(/Free plan, which keeps your data for 30 days/),
    ).toBeTruthy()
    expect(
      screen.getByText(/kept for another 30 days after that and then deleted/),
    ).toBeTruthy()
    expect(screen.queryByText(/stays where it is/)).toBeNull()
  })

  it('says it stays on a server that deletes nothing', async () => {
    const [free, solo] = catalogue.plans
    mockApi({
      subscription: { ...subscribed, cancels_at: 1893456000 },
      catalogue: { ...catalogue, plans: [{ ...free, data_days: 0 }, solo] },
    })
    render(<AccountPage />)
    expect(await screen.findAllByText(/stays where it is/)).toHaveLength(2)
  })
})

describe('an account that has never paid', () => {
  it('is offered checkout, not the portal', async () => {
    mockApi()
    render(<AccountPage />)

    await screen.findByText('amy')

    expect(screen.getAllByText(/Move to Solo/).length).toBeGreaterThan(0)
    expect(screen.queryByText(/Billing & invoices/)).toBeNull()
  })

  it('still works when the subscription call fails', async () => {
    /* Billing being unreachable must not take away the page that tells
       somebody what they are on. */
    vi.spyOn(client, 'apiGet').mockImplementation((path: string) => {
      if (path === '/api/account') return Promise.resolve(account as never)
      if (path === '/api/billing/plans')
        return Promise.resolve(catalogue as never)
      return Promise.reject(new Error('billing is down'))
    })

    render(<AccountPage />)

    expect(await screen.findByText('amy')).toBeTruthy()
    expect(screen.getAllByText(/Move to Solo/).length).toBeGreaterThan(0)
  })
})

describe('coming back from paying', () => {
  /* The webhook that moves the account is a second or two behind the
     customer. A page that says "Free" to somebody who has just paid is
     a page they pay on again. */
  const settled = {
    subscribed: true,
    portal_available: true,
    asked: true,
    clearing: false,
  }
  const waiting = { ...settled, subscribed: false, clearing: true }
  const solo = { ...account, plan: 'solo', plan_label: 'Solo' }

  afterEach(() => {
    vi.useRealTimers()
  })

  function Address() {
    return <output data-testid="address">{useLocation().search}</output>
  }

  it('asks, and shows the plan they bought', async () => {
    mockApi({ account: solo })
    const post = vi
      .spyOn(client, 'apiPost')
      .mockResolvedValue(settled as never)
    render(
      <>
        <AccountPage />
        <Address />
      </>,
      '/account?upgraded=solo',
    )

    expect(await screen.findByText(/Your payment arrived/)).toBeTruthy()
    expect(post).toHaveBeenCalledWith('/api/billing/refresh')
    expect(screen.queryByText(/Move to/)).toBeNull()
    // Reloading must not thank them for the same payment again.
    expect(screen.getByTestId('address').textContent).toBe('')
  })

  it('says a payment is on its way, then that it arrived', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    mockApi()
    const post = vi
      .spyOn(client, 'apiPost')
      .mockResolvedValueOnce(waiting as never)
      .mockResolvedValue(settled as never)
    render(<AccountPage />, '/account?upgraded=solo')

    expect(await screen.findByText(/no need to pay again/)).toBeTruthy()
    await act(() => vi.advanceTimersByTimeAsync(ASK_AGAIN_MS))
    expect(await screen.findByText(/Your payment arrived/)).toBeTruthy()

    await act(() => vi.advanceTimersByTimeAsync(ASK_AGAIN_MS * 3))
    expect(post).toHaveBeenCalledTimes(2)
  })

  it.each([
    ['the processor is silent', { ...waiting, asked: false, clearing: false }],
    ['the server is', new Error('Failed to fetch')],
  ])('asks them not to pay again when %s', async (_, answer) => {
    mockApi()
    const post = vi.spyOn(client, 'apiPost')
    if (answer instanceof Error) post.mockRejectedValue(answer)
    else post.mockResolvedValue(answer as never)
    render(<AccountPage />, '/account?upgraded=solo')

    expect(await screen.findByText(/Please do not pay again/)).toBeTruthy()
    expect(screen.getByText('amy')).toBeTruthy()
  })

  it('does not thank somebody who paid nothing', async () => {
    mockApi()
    vi.spyOn(client, 'apiPost').mockResolvedValue({
      ...settled,
      subscribed: false,
    } as never)
    render(<AccountPage />, '/account?upgraded=solo')

    await screen.findByText('amy')
    await waitFor(() => expect(screen.queryByRole('status')).toBeNull())
  })

  it('shows what changed in the portal without a word about paying', async () => {
    mockApi({ account: solo })
    const post = vi
      .spyOn(client, 'apiPost')
      .mockResolvedValue(settled as never)
    render(<AccountPage />, '/account?billing=changed')

    await screen.findByText('amy')
    await waitFor(() =>
      expect(post).toHaveBeenCalledWith('/api/billing/refresh'),
    )
    expect(screen.queryByRole('status')).toBeNull()
  })

  it('leaves the button working when they come back with Back', async () => {
    /* The browser restores the page as it was left: mid-click. */
    mockApi()
    vi.spyOn(client, 'apiPost').mockReturnValue(new Promise(() => {}))
    render(<AccountPage />)
    await userEvent.click(await screen.findByText(/Move to Solo/))
    expect(await screen.findByText(/Opening checkout/)).toBeTruthy()

    fireEvent(
      window,
      Object.assign(new Event('pageshow'), { persisted: true }),
    )
    const button = (await screen.findByText(/Move to Solo/)).closest('button')
    expect(button?.disabled).toBe(false)
  })
})

describe('a subscription that needs attention', () => {
  const subscribed = { subscribed: true, portal_available: true }
  const spring = Date.UTC(2031, 2, 15, 12) / 1000

  it.each([
    ['a failed card', { past_due: true }, /Your plan stays on/, 'Check your card'],
    [
      'an unpaid subscription',
      { past_due: true, on_hold: true },
      /on hold because the last payments did not go through/,
      'Settle it in billing',
    ],
    ['a cancellation', { cancels_at: spring }, /ends on .*2031/, 'Keep the plan'],
  ])('explains %s and offers the way out', async (_, state, said, way) => {
    mockApi({ subscription: { ...subscribed, ...state } })
    const post = vi
      .spyOn(client, 'apiPost')
      .mockRejectedValue(new Error('no portal in a test'))
    render(<AccountPage />)

    const notice = await screen.findByRole('status')
    expect(notice.textContent).toMatch(said)
    await userEvent.click(screen.getByText(way))
    expect(post).toHaveBeenCalledWith('/api/billing/portal', {})
  })

  it('says until when a plan given by hand lasts', async () => {
    mockApi({
      account: { ...account, plan: 'solo', plan_label: 'Solo' },
      subscription: { subscribed: false, portal_available: false, until: spring },
    })
    render(<AccountPage />)
    expect(await screen.findByText(/until .*2031/)).toBeTruthy()
  })
})

describe('a plan that would add nothing', () => {
  it.each(['solo', 'unlimited'])('is not sold to %s', async (plan) => {
    /* Given by hand, so there is no subscription, and nothing on the
       list is a step up. */
    mockApi({ account: { ...account, plan, plan_label: 'Theirs' } })
    render(<AccountPage />)
    await screen.findByText('amy')
    await screen.findAllByText('Solo')
    expect(screen.queryByText(/Move to/)).toBeNull()
  })
})
