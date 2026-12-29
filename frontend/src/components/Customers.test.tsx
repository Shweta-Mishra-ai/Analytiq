/**
 * A customer who paid by UPI has to end up on the plan they paid for,
 * and this is the only place that can be done.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { render } from '../test/render'
import Customers from './Customers'
import ReadyToSell from './ReadyToSell'
import * as client from '../api/client'

const amy = {
  username: 'amy',
  created_at: 1_780_000_000,
  is_admin: false,
  email: 'amy@example.com',
  plan: 'free',
  plan_label: 'Free',
  plan_source: 'signup',
  plan_until: 0,
  plan_note: '',
  subscribed: false,
  paying_twice: false,
  past_due: false,
  on_hold: false,
  cancels_at: 0,
  reports_this_month: 1,
}
const listing = (users: object[], metered = true) => ({
  users,
  metered,
  min_password_length: 8,
  plans: [
    { key: 'free', label: 'Free', price_inr_month: 0 },
    { key: 'solo', label: 'Solo', price_inr_month: 2400 },
  ],
})

function answer(users: object[] = [amy], metered = true) {
  return vi
    .spyOn(client, 'apiGet')
    .mockResolvedValue(listing(users, metered) as never)
}

beforeEach(() => {
  vi.restoreAllMocks()
})

describe('Customers', () => {
  it('puts somebody on the plan they paid for, for as long as they paid', async () => {
    const get = answer()
    const post = vi.spyOn(client, 'apiPost').mockResolvedValue({} as never)
    render(<Customers />)
    await userEvent.click(await screen.findByText('Manage'))
    await userEvent.selectOptions(screen.getByLabelText('Paid for'), '3')
    await userEvent.type(screen.getByLabelText('Payment reference'), 'UPI 4411')
    await userEvent.click(screen.getByText('Put on Solo'))

    expect(post).toHaveBeenCalledWith('/api/admin/users/amy/plan', {
      plan: 'solo',
      months: 3,
      note: 'UPI 4411',
    })
    expect(await screen.findByText('amy is on Solo now.')).toBeTruthy()
    await waitFor(() => expect(get).toHaveBeenCalledTimes(2))
  })

  it('extends one that is running, and can take it back', async () => {
    answer([
      {
        ...amy,
        plan: 'solo',
        plan_label: 'Solo',
        plan_source: 'granted',
        plan_until: 1_790_000_000,
        plan_note: 'UPI 1',
      },
    ])
    const post = vi.spyOn(client, 'apiPost').mockResolvedValue({} as never)
    render(<Customers />)
    expect(await screen.findByText(/Set by you, until .* UPI 1/)).toBeTruthy()
    await userEvent.click(screen.getByText('Manage'))
    expect(screen.getByText('Extend Solo')).toBeTruthy()
    await userEvent.click(screen.getByText('Take it back'))
    expect(post).toHaveBeenCalledWith('/api/admin/users/amy/plan', { plan: '' })
  })

  it('deletes only once the name is typed', async () => {
    answer()
    const del = vi.spyOn(client, 'apiDelete').mockResolvedValue({} as never)
    render(<Customers />)
    await userEvent.click(await screen.findByText('Manage'))
    const button = screen.getByText('Delete for good').closest('button')!
    expect(button.disabled).toBe(true)
    await userEvent.type(screen.getByLabelText('Type the name to confirm'), 'amy')
    await userEvent.click(button)
    expect(del).toHaveBeenCalledWith('/api/admin/users/amy')
  })

  it('does not delete somebody Stripe still charges without being told to', async () => {
    answer()
    const del = vi
      .spyOn(client, 'apiDelete')
      .mockRejectedValueOnce(new Error('Nothing was deleted. sub_1 is open.'))
      .mockResolvedValue({} as never)
    render(<Customers />)
    await userEvent.click(await screen.findByText('Manage'))
    await userEvent.type(screen.getByLabelText('Type the name to confirm'), 'amy')
    await userEvent.click(screen.getByText('Delete for good'))
    await userEvent.click(await screen.findByRole('checkbox'))
    await userEvent.click(screen.getByText('Delete for good'))
    expect(del).toHaveBeenLastCalledWith(
      '/api/admin/users/amy?even_if_billed=true',
    )
  })

  it('asks before handing over data left under a name', async () => {
    answer([])
    const post = vi
      .spyOn(client, 'apiPost')
      .mockRejectedValueOnce(new Error('there is data on file under that name'))
      .mockResolvedValue({} as never)
    render(<Customers />)
    await userEvent.click(await screen.findByText('New customer'))
    await userEvent.type(screen.getByLabelText('Username'), 'bob')
    await userEvent.type(screen.getByLabelText('First password'), 'long-enough')
    await userEvent.click(screen.getByText('Create account'))
    await userEvent.click(await screen.findByRole('checkbox'))
    await userEvent.click(screen.getByText('Create account'))
    expect(post).toHaveBeenLastCalledWith(
      '/api/admin/users',
      expect.objectContaining({ username: 'bob', give_back_data: true }),
    )
  })

  it('shows who is being charged twice, and says when plans do nothing', async () => {
    answer([{ ...amy, paying_twice: true }], false)
    render(<Customers />)
    expect(await screen.findByText('Paying twice')).toBeTruthy()
    expect(screen.getByText(/every account here is unlimited/)).toBeTruthy()
  })
})

describe('ReadyToSell', () => {
  it('says when accounts will not survive, and what is wrong with checkout', async () => {
    vi.spyOn(client, 'apiGet').mockImplementation(((path: string) =>
      Promise.resolve(
        path.endsWith('/storage')
          ? {
              accounts_durable: false,
              accounts_detail: 'The next deploy removes every one of them.',
              durable: true,
              detail: 'kept',
              datasets_durable: true,
              datasets_detail: 'kept too',
            }
          : {
              status: 'problems',
              detail: '1 thing to fix before taking a payment.',
              checks: [{ ok: false, what: 'Payments can be confirmed', detail: 'x' }],
            },
      )) as never)
    render(<ReadyToSell />)
    const row = (await screen.findByText(/Accounts, plans and schedules/)).closest(
      'li',
    )!
    expect(within(row).getByText(/removes every one/)).toBeTruthy()
    expect(row.querySelector('.text-rose')).toBeTruthy()
    expect(await screen.findByText('Payments can be confirmed')).toBeTruthy()
  })
})
