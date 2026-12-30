import { useEffect, useState } from 'react'
import { call, download } from '../api/admin'
import { money } from '../format'

interface Sale {
  id: string
  at: number
  user: string
  provider: string
  credits: number
  amount: number
  currency: string
  status: string
  reference: string
  invoice: string | null
}
interface Waiting extends Sale {
  reason: string
  /** Whether it is for the operator to close, or only takes time. */
  settle: boolean
}
interface Answer {
  totals: { currency: string; purchases: number; amount: number; gst: number; refunded: number }[]
  waiting: Waiting[]
  total: number
  sales: Sale[]
}

const PAGE = 50
const PROVIDERS: Record<string, string> = { razorpay: 'Razorpay', stripe: 'Stripe', paypal: 'PayPal', upi: 'UPI' }
const paidBy = (s: Sale) => PROVIDERS[s.provider] ?? s.provider

const iso = (d: Date) =>
  [d.getFullYear(), d.getMonth() + 1, d.getDate()].map((n) => String(n).padStart(2, '0')).join('-')
/** The month `back` months before this one, up to today. */
function month(back = 0) {
  const now = new Date()
  const start = new Date(now.getFullYear(), now.getMonth() - back, 1)
  const end = new Date(now.getFullYear(), now.getMonth() - back + 1, 0)
  return { start: iso(start), end: iso(end < now ? end : now) }
}

const why = (w: Waiting) =>
  w.status === 'mismatch'
    ? `${w.reason || 'Another amount'} arrived, which does not match the order, so nothing was credited. Look it up in ${paidBy(w)}, then refund it or give the credits yourself.`
    : w.status === 'refund'
      ? `The account was deleted before the money arrived. Refund it in ${paidBy(w)}.`
      : w.settle
        ? `On its way for over a month. Look it up in ${paidBy(w)}.`
        : `On its way${w.reason ? ` (${w.reason.replaceAll('_', ' ').toLowerCase()})` : ''}: the credits are added when the money arrives.`

/** What was sold, the payments only the operator can settle, and the list for
 *  the accountant. `stamp` changes when something else on the page did. */
export default function Sales({
  adminKey,
  stamp,
  act,
}: {
  adminKey: string
  stamp: number
  act: <T>(fn: () => Promise<T>, ok: string | ((result: T) => string)) => void
}) {
  const [dates, setDates] = useState(month)
  const [typed, setTyped] = useState('')
  const [shown, setShown] = useState({ find: '', offset: 0 })
  // null: it cannot be read just now.
  const [data, setData] = useState<Answer | null | undefined>(undefined)
  const [error, setError] = useState('')

  useEffect(() => {
    let current = true
    const query = new URLSearchParams({ ...dates, find: shown.find, limit: String(PAGE), offset: String(shown.offset) })
    call<Answer>(adminKey, `/api/admin/sales?${query}`)
      .then((d) => current && setData(d))
      .catch(() => current && setData(null))
    return () => {
      current = false
    }
  }, [adminKey, stamp, dates, shown])

  const save = async (path: string, name: string) => {
    setError('')
    try {
      await download(adminKey, path, name)
    } catch (e) {
      setError((e as Error).message)
    }
  }
  const settle = (s: Sale, question: string) => {
    if (!window.confirm(question)) return
    act(
      () => call<{ status: string; taken: number; credits: number }>(adminKey, '/api/admin/sales/settle', 'POST', { id: s.id }),
      (r) =>
        r.status === 'settled'
          ? `The payment of '${s.user}' is settled.`
          : `Marked as refunded. ${r.taken} of its ${r.credits} credits were still there and are taken back.`,
    )
  }
  const period = (d: { start: string; end: string }) => {
    if (!d.start || !d.end) return // a date being typed
    setDates(d)
    setTyped('')
    setShown({ find: '', offset: 0 })
  }

  const btn = 'rounded-lg border border-edge px-2.5 py-1 text-[11px] font-semibold text-ink2 hover:bg-panel2'
  const input =
    'rounded-lg border border-edge bg-panel2 px-3 py-1 text-xs text-ink outline-none focus:border-accent'

  return (
    <div className="rounded-xl border border-edge bg-panel p-4" data-testid="sales">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-bold text-ink">Sales</h2>
        <div className="flex flex-wrap items-center gap-2 text-xs text-mute">
          <button className={btn} onClick={() => period(month())}>
            This month
          </button>
          <button className={btn} onClick={() => period(month(1))}>
            Last month
          </button>
          <input
            type="date"
            aria-label="From"
            className={input}
            value={dates.start}
            onChange={(e) => period({ ...dates, start: e.target.value })}
          />
          to
          <input
            type="date"
            aria-label="To"
            className={input}
            value={dates.end}
            onChange={(e) => period({ ...dates, end: e.target.value })}
          />
          <button
            className={btn}
            title="One row for each invoice, with its taxes, for your accountant"
            onClick={() =>
              save(`/api/admin/invoices.csv?${new URLSearchParams(dates)}`, `invoices-${dates.start}-to-${dates.end}.csv`)
            }
          >
            Download invoices (CSV)
          </button>
        </div>
      </div>
      {error && <p className="mt-2 text-xs text-rose">{error}</p>}

      {data && data.waiting.length > 0 && (
        <ul className="mt-3 space-y-2" data-testid="waiting">
          {data.waiting.map((w) => (
            <li
              key={w.id}
              className={`flex flex-wrap items-center justify-between gap-2 rounded-lg border p-3 text-xs ${
                w.settle ? 'border-rose/40 bg-rose/8' : 'border-edge bg-panel2'
              }`}
            >
              <span className="text-ink2">
                <b>{w.user}</b>, {new Date(w.at * 1000).toLocaleDateString()}: a pack of {money(w.amount, w.currency)},
                reference <span className="font-data">{w.reference}</span>
                <span className="block text-mute">{why(w)}</span>
              </span>
              {w.settle && (
                <button
                  className={btn}
                  onClick={() =>
                    settle(w, `Have you dealt with the payment of '${w.user}' (${w.reference})? It is taken off this list.`)
                  }
                >
                  Settled
                </button>
              )}
            </li>
          ))}
        </ul>
      )}

      <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
        <div className="space-y-0.5 text-xs text-ink2" data-testid="sales-totals">
          {data?.totals.map((t) => (
            <p key={t.currency}>
              <b className="text-sm text-ink">{money(t.amount, t.currency)}</b> from {t.purchases.toLocaleString()}{' '}
              {t.purchases === 1 ? 'purchase' : 'purchases'}
              {t.gst > 0 && `, ${money(t.gst, t.currency)} of it GST`}
              {t.refunded > 0 && `; ${money(t.refunded, t.currency)} refunded`}
            </p>
          ))}
        </div>
        <form
          className="flex gap-2"
          onSubmit={(e) => {
            e.preventDefault()
            setShown({ find: typed.trim(), offset: 0 })
          }}
        >
          <input
            className={`${input} w-56`}
            type="search"
            placeholder="Client, invoice or reference"
            aria-label="Find a sale of any date"
            value={typed}
            onChange={(e) => setTyped(e.target.value)}
          />
          <button className={btn}>Find</button>
        </form>
      </div>

      <div className="overflow-x-auto">
        <table className="mt-3 w-full min-w-[42rem] text-left text-xs [&_td]:pr-4 [&_th]:pr-4 [&_td:last-child]:pr-0">
          <thead className="text-[10px] uppercase text-mute">
            <tr>
              <th className="py-1.5">Date</th>
              <th>Client</th>
              <th>Amount</th>
              <th>Paid by</th>
              <th>Invoice</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {data?.sales.map((s) => (
              <tr key={s.id} className="border-t border-edge text-ink2">
                <td className="py-2">{new Date(s.at * 1000).toLocaleDateString()}</td>
                <td className="font-semibold">{s.user}</td>
                <td className={s.status === 'refunded' ? 'line-through' : ''}>
                  {money(s.amount, s.currency)} ({s.credits} credits)
                </td>
                <td>
                  {paidBy(s)}
                  <span className="block break-all font-data text-[10px] text-mute">{s.reference}</span>
                </td>
                <td>
                  {s.invoice ? (
                    <button
                      className="font-data text-accent hover:underline"
                      onClick={() => save(`/api/admin/invoices/${encodeURIComponent(s.invoice!)}`, `${s.invoice}.pdf`)}
                    >
                      {s.invoice}
                    </button>
                  ) : (
                    '—'
                  )}
                </td>
                <td className="text-right">
                  {s.status === 'refunded' ? (
                    <span className="text-mute">Refunded</span>
                  ) : (
                    <button
                      className={btn}
                      onClick={() =>
                        settle(
                          s,
                          `Have you sent ${money(s.amount, s.currency)} back to '${s.user}' through ${paidBy(s)} (reference ${s.reference})? ` +
                            'This does not send money: it marks the sale as refunded and takes back what is left of its credits.',
                        )
                      }
                    >
                      Refunded…
                    </button>
                  )}
                </td>
              </tr>
            ))}
            {!data?.sales.length && data !== undefined && (
              <tr>
                <td colSpan={6} className="py-4 text-center text-mute">
                  {data === null
                    ? 'The sales cannot be listed just now.'
                    : shown.find
                      ? `No sale has “${shown.find}” in its client, invoice or reference.`
                      : 'Nothing was sold in this period.'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {data && data.total > PAGE && (
        <div className="mt-3 flex items-center justify-end gap-3 text-xs text-mute" data-testid="sale-pages">
          {shown.offset + 1}–{Math.min(shown.offset + PAGE, data.total)} of {data.total.toLocaleString()}, newest first
          <button
            className={`${btn} disabled:opacity-40`}
            disabled={shown.offset === 0}
            onClick={() => setShown({ ...shown, offset: Math.max(0, shown.offset - PAGE) })}
          >
            Newer sales
          </button>
          <button
            className={`${btn} disabled:opacity-40`}
            disabled={shown.offset + PAGE >= data.total}
            onClick={() => setShown({ ...shown, offset: shown.offset + PAGE })}
          >
            Older sales
          </button>
        </div>
      )}
    </div>
  )
}
