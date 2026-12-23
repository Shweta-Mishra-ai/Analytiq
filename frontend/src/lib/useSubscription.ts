import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { apiGet, apiPost } from '../api/client'

export interface Subscription {
  /** Whether this account holds a subscription. One that does changes
   *  plan in the billing portal: a second checkout would run a second
   *  subscription beside the first and charge for both. */
  subscribed: boolean
  portal_available: boolean
  /** Until when a plan given by hand lasts, in seconds, or 0. */
  until?: number
  /** When a cancellation already asked for takes effect, or 0. */
  cancels_at?: number
  /** A charge failed and the card is being tried again. */
  past_due?: boolean
  /** Nobody is paying for the subscription, so the plan is off. */
  on_hold?: boolean
  /** Whether the payment processor could be asked just now. */
  asked?: boolean
  /** A payment is on its way and has not arrived. */
  clearing?: boolean
}

/** What became of the payment somebody is just back from. */
export type Outcome = '' | 'checking' | 'paid' | 'clearing' | 'unknown'

// How often a payment that has not settled is asked after, and how many
// times: two minutes in all. Some banks take days, and the page does not
// have to be open for the plan to change.
export const ASK_AGAIN_MS = 5000
const ASK_TIMES = 24

/**
 * What this account holds with the payment processor.
 *
 * Coming back from checkout or the portal, the processor is asked
 * directly. The message it sends the server is usually a second or two
 * behind the customer, and "I have just paid and it still says Free" is
 * how somebody ends up paying twice.
 */
export function useSubscription(onSettled: () => void) {
  const [params, setParams] = useSearchParams()
  // Read once. The address is cleaned up at once, so that reloading the
  // page does not thank them for the same payment again.
  const [paying] = useState(() => params.has('upgraded'))
  const [returning] = useState(() => paying || params.has('billing'))
  const [sub, setSub] = useState<Subscription | null>(null)
  const [outcome, setOutcome] = useState<Outcome>(paying ? 'checking' : '')

  useEffect(() => {
    if (params.toString()) setParams({}, { replace: true })
  }, [params, setParams])

  useEffect(() => {
    let left = false
    let timer: number | undefined

    async function look() {
      try {
        const now = await apiGet<Subscription>('/api/billing/subscription')
        if (!left) setSub(now)
      } catch {
        /* Not subscribed, or billing is unreachable. Either way the page
           falls back to offering checkout, which checks for itself. */
      }
    }

    async function ask(again: number) {
      let now: Subscription | null = null
      try {
        now = await apiPost<Subscription>('/api/billing/refresh')
      } catch {
        await look()
      }
      if (left) return
      if (now) {
        setSub(now)
        onSettled()
      }
      if (!paying) return
      if (now?.asked && !now.clearing) {
        setOutcome(now.subscribed ? 'paid' : '')
        return
      }
      setOutcome(now?.clearing ? 'clearing' : 'unknown')
      if (again > 0) {
        timer = window.setTimeout(() => void ask(again - 1), ASK_AGAIN_MS)
      }
    }

    void (returning ? ask(ASK_TIMES) : look())
    return () => {
      left = true
      window.clearTimeout(timer)
    }
  }, [paying, returning, onSettled])

  return { sub, outcome }
}
