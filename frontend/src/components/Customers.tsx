import { useCallback, useEffect, useState } from 'react'
import { KeyRound, Loader2, Trash2, UserPlus } from 'lucide-react'
import { apiDelete, apiGet, apiPost } from '../api/client'
import * as fmt from '../lib/format'
import { Badge, Btn, EmptyState, ErrorBox, Notice, Panel } from './Ui'

interface Customer {
  username: string
  created_at: number
  is_admin: boolean
  email: string
  plan: string
  plan_label: string
  plan_source: 'granted' | 'subscription' | 'signup'
  plan_until: number
  plan_note: string
  subscribed: boolean
  paying_twice: boolean
  past_due: boolean
  on_hold: boolean
  cancels_at: number
  reports_this_month: number
}

interface Listing {
  users: Customer[]
  plans: { key: string; label: string; price_inr_month: number }[]
  metered: boolean
  min_password_length: number
}

const field =
  'w-full rounded-lg border border-edge bg-panel2 px-3 py-2 text-sm text-ink outline-none focus:border-accent'

const PERIODS = [
  { months: 1, label: '1 month' },
  { months: 3, label: '3 months' },
  { months: 6, label: '6 months' },
  { months: 12, label: '12 months' },
  { months: 0, label: 'Until I take it back' },
]

/** Where the plan comes from, and what is wrong with it if something is. */
function standing(c: Customer): string {
  if (c.plan_source === 'granted') {
    const until = c.plan_until ? `until ${fmt.day(c.plan_until)}` : 'no end date'
    return `Set by you, ${until}${c.plan_note ? ` · ${c.plan_note}` : ''}`
  }
  if (c.cancels_at) return `Cancelled, runs until ${fmt.day(c.cancels_at)}`
  if (c.plan_source === 'subscription') return 'Paying through Stripe'
  return 'From sign-up'
}

/**
 * The accounts on this deployment, for whoever runs it.
 *
 * A customer who pays by UPI or bank transfer is put on their plan here;
 * without it the only way onto a paid plan was a card.
 */
export default function Customers() {
  const [listing, setListing] = useState<Listing | null>(null)
  const [error, setError] = useState('')
  const [done, setDone] = useState('')
  const [open, setOpen] = useState('')
  const [adding, setAdding] = useState(false)
  const [find, setFind] = useState('')

  const load = useCallback(
    () =>
      apiGet<Listing>('/api/admin/users')
        .then(setListing)
        .catch((e: Error) => setError(e.message)),
    [],
  )
  useEffect(() => {
    void load()
  }, [load])

  function finished(said: string) {
    setDone(said)
    setOpen('')
    setAdding(false)
    void load()
  }

  const wanted = find.trim().toLowerCase()
  const shown = (listing?.users ?? []).filter(
    (c) => !wanted || c.username.includes(wanted) || c.email.includes(wanted),
  )

  return (
    <Panel
      title="Customers"
      subtitle="Put somebody on a plan after a UPI or bank payment, let them back in, or close their account."
      right={
        <Btn size="sm" variant="subtle" onClick={() => setAdding((v) => !v)}>
          <UserPlus className="h-3.5 w-3.5" /> New customer
        </Btn>
      }
    >
      <div className="mb-3 space-y-2 empty:hidden">
        {error && <ErrorBox message={error} />}
        {done && <Notice tone="teal">{done}</Notice>}
        {listing && !listing.metered && (
          <Notice>
            Sign-up is off, so every account here is unlimited and a plan changes
            nothing. Set SIGNUP_ENABLED to sell plans.
          </Notice>
        )}
      </div>

      {adding && listing && (
        <NewCustomer listing={listing} onDone={finished} />
      )}

      {!listing && !error && (
        <div className="py-6 text-sm text-mute">Loading customers…</div>
      )}
      {listing?.users.length === 0 && !adding && (
        <EmptyState
          title="No customers yet"
          hint="Whoever signs up appears here. You can also set up an account for somebody yourself."
        />
      )}

      {listing && listing.users.length > 6 && (
        <input
          value={find}
          onChange={(e) => setFind(e.target.value)}
          placeholder="Find by name or email"
          aria-label="Find a customer"
          className={`mb-3 ${field}`}
        />
      )}

      <ul className="divide-y divide-edge">
        {shown.map((c) => (
          <li key={c.username} className="py-3">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
              <div className="min-w-0 flex-1 basis-52">
                <div className="truncate text-sm font-medium text-ink">
                  {c.username}
                  {c.is_admin && (
                    <span className="ml-2 text-xs font-normal text-mute">
                      administrator
                    </span>
                  )}
                </div>
                <div className="truncate text-xs text-faint">
                  {[
                    c.email,
                    `since ${fmt.day(c.created_at)}`,
                    `${fmt.counted(c.reports_this_month, 'report')} this month`,
                  ]
                    .filter(Boolean)
                    .join(' · ')}
                </div>
              </div>
              <div className="min-w-0 flex-1 basis-44">
                <div className="flex flex-wrap items-center gap-1.5">
                  <Badge tone={c.plan_source === 'signup' ? 'neutral' : 'accent'}>
                    {c.plan_label}
                  </Badge>
                  {c.paying_twice && <Badge tone="rose">Paying twice</Badge>}
                  {c.past_due && <Badge tone="amber">Card failed</Badge>}
                  {c.on_hold && !c.past_due && (
                    <Badge tone="amber">Not paying</Badge>
                  )}
                </div>
                <div className="mt-1 text-xs text-mute">{standing(c)}</div>
              </div>
              <Btn
                size="sm"
                variant="ghost"
                onClick={() => setOpen(open === c.username ? '' : c.username)}
              >
                {open === c.username ? 'Close' : 'Manage'}
              </Btn>
            </div>
            {open === c.username && listing && (
              <Manage customer={c} listing={listing} onDone={finished} />
            )}
          </li>
        ))}
      </ul>
      {listing && listing.users.length > 0 && shown.length === 0 && (
        <p className="py-4 text-sm text-mute">Nobody matches “{find}”.</p>
      )}
    </Panel>
  )
}

/** Runs one request, and holds what it said. */
function useSend(onDone: (said: string) => void) {
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  async function send(what: string, call: () => Promise<unknown>, said: string) {
    setBusy(what)
    setError('')
    try {
      await call()
      onDone(said)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy('')
    }
  }
  return { busy, error, send }
}

function Manage({
  customer: c,
  listing,
  onDone,
}: {
  customer: Customer
  listing: Listing
  onDone: (said: string) => void
}) {
  const at = `/api/admin/users/${encodeURIComponent(c.username)}`
  const sold = listing.plans.filter((p) => p.price_inr_month > 0)
  const [plan, setPlan] = useState(
    c.plan_source === 'granted' ? c.plan : (sold[0]?.key ?? ''),
  )
  const [months, setMonths] = useState(1)
  const [note, setNote] = useState('')
  const [password, setPassword] = useState('')
  const [typed, setTyped] = useState('')
  const [billed, setBilled] = useState(false)
  const { busy, error, send } = useSend(onDone)
  const label = listing.plans.find((p) => p.key === plan)?.label ?? plan
  const renewing =
    c.plan_source === 'granted' && c.plan === plan && c.plan_until > 0

  return (
    <div className="mt-3 space-y-5 rounded-lg border border-edge bg-panel2/40 p-4">
      {error && <ErrorBox message={error} />}

      <section>
        <h3 className="text-xs font-semibold text-ink2">Plan</h3>
        <div className="mt-2 grid gap-2 sm:grid-cols-3">
          <select
            aria-label="Plan"
            className={field}
            value={plan}
            onChange={(e) => setPlan(e.target.value)}
          >
            {listing.plans.map((p) => (
              <option key={p.key} value={p.key}>
                {p.label}
                {p.price_inr_month
                  ? ` (₹${p.price_inr_month.toLocaleString('en-IN')} a month)`
                  : ''}
              </option>
            ))}
          </select>
          <select
            aria-label="Paid for"
            className={field}
            value={months}
            onChange={(e) => setMonths(Number(e.target.value))}
          >
            {PERIODS.map((p) => (
              <option key={p.months} value={p.months}>
                {p.label}
              </option>
            ))}
          </select>
          <input
            aria-label="Payment reference"
            className={field}
            value={note}
            maxLength={200}
            placeholder="Payment reference (optional)"
            onChange={(e) => setNote(e.target.value)}
          />
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <Btn
            size="sm"
            disabled={!!busy || !plan}
            onClick={() =>
              send(
                'plan',
                () =>
                  apiPost(`${at}/plan`, { plan, months: months || null, note }),
                `${c.username} is on ${label} now.`,
              )
            }
          >
            {busy === 'plan' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            {renewing ? `Extend ${label}` : `Put on ${label}`}
          </Btn>
          {c.plan_source === 'granted' && (
            <Btn
              size="sm"
              variant="ghost"
              disabled={!!busy}
              onClick={() =>
                send(
                  'back',
                  () => apiPost(`${at}/plan`, { plan: '' }),
                  `${c.username} no longer has the plan you set.`,
                )
              }
            >
              Take it back
            </Btn>
          )}
          {renewing && months > 0 && (
            <span className="text-xs text-mute">
              Added after {fmt.day(c.plan_until)}.
            </span>
          )}
        </div>
        {c.subscribed && (
          <p className="mt-2 text-xs text-amber">
            Stripe is charging this customer as well. Setting a plan here does
            not stop that.
          </p>
        )}
      </section>

      <section>
        <h3 className="text-xs font-semibold text-ink2">New password</h3>
        <p className="mt-0.5 text-xs text-mute">
          Signs them out everywhere. Tell them the new one yourself.
        </p>
        <div className="mt-2 flex flex-wrap gap-2">
          <input
            aria-label="New password"
            className={`${field} max-w-xs`}
            value={password}
            autoComplete="off"
            placeholder={`At least ${listing.min_password_length} characters`}
            onChange={(e) => setPassword(e.target.value)}
          />
          <Btn
            size="sm"
            variant="subtle"
            disabled={!!busy || password.length < listing.min_password_length}
            onClick={() =>
              send(
                'password',
                () => apiPost(`${at}/password`, { password }),
                `${c.username} has a new password.`,
              )
            }
          >
            <KeyRound className="h-3.5 w-3.5" /> Set password
          </Btn>
        </div>
      </section>

      <section>
        <h3 className="text-xs font-semibold text-ink2">Close account</h3>
        <p className="mt-0.5 text-xs text-mute">
          Cancels any subscription, then removes the account with every dataset,
          document, report and shared link. It cannot be undone. Type{' '}
          <b className="text-ink2">{c.username}</b> to confirm.
        </p>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <input
            aria-label="Type the name to confirm"
            className={`${field} max-w-xs`}
            value={typed}
            autoComplete="off"
            onChange={(e) => setTyped(e.target.value)}
          />
          <Btn
            size="sm"
            variant="danger"
            disabled={!!busy || typed.trim() !== c.username}
            onClick={() =>
              send(
                'delete',
                () => apiDelete(billed ? `${at}?even_if_billed=true` : at),
                `${c.username} and everything they had is gone.`,
              )
            }
          >
            {busy === 'delete' ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Trash2 className="h-3.5 w-3.5" />
            )}
            Delete for good
          </Btn>
        </div>
        {error.startsWith('Nothing was deleted') && (
          <label className="mt-2 flex items-start gap-2 text-xs text-ink2">
            <input
              type="checkbox"
              className="mt-0.5"
              checked={billed}
              onChange={(e) => setBilled(e.target.checked)}
            />
            I have cancelled it in the Stripe dashboard. Delete anyway.
          </label>
        )}
      </section>
    </div>
  )
}

function NewCustomer({
  listing,
  onDone,
}: {
  listing: Listing
  onDone: (said: string) => void
}) {
  const [username, setUsername] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [plan, setPlan] = useState('')
  const [theirs, setTheirs] = useState(false)
  const { busy, error, send } = useSend(onDone)

  return (
    <div className="mb-4 rounded-lg border border-edge bg-panel2/40 p-4">
      {error && (
        <div className="mb-3">
          <ErrorBox message={error} />
        </div>
      )}
      <div className="grid gap-2 sm:grid-cols-2">
        <input
          aria-label="Username"
          className={field}
          placeholder="Username"
          value={username}
          autoComplete="off"
          onChange={(e) => setUsername(e.target.value)}
        />
        <input
          aria-label="Email"
          className={field}
          placeholder="Email (optional)"
          value={email}
          autoComplete="off"
          onChange={(e) => setEmail(e.target.value)}
        />
        <input
          aria-label="First password"
          className={field}
          placeholder={`Password, at least ${listing.min_password_length} characters`}
          value={password}
          autoComplete="off"
          onChange={(e) => setPassword(e.target.value)}
        />
        <select
          aria-label="Starting plan"
          className={field}
          value={plan}
          onChange={(e) => setPlan(e.target.value)}
        >
          <option value="">No paid plan</option>
          {listing.plans
            .filter((p) => p.key !== 'free')
            .map((p) => (
              <option key={p.key} value={p.key}>
                {p.label}, until I take it back
              </option>
            ))}
        </select>
      </div>
      {error.includes('data on file') && (
        <label className="mt-3 flex items-start gap-2 text-xs text-ink2">
          <input
            type="checkbox"
            className="mt-0.5"
            checked={theirs}
            onChange={(e) => setTheirs(e.target.checked)}
          />
          That data belongs to this customer. Give it back to them.
        </label>
      )}
      <Btn
        size="sm"
        className="mt-3"
        disabled={
          !!busy ||
          !username.trim() ||
          password.length < listing.min_password_length
        }
        onClick={() =>
          send(
            'new',
            () =>
              apiPost('/api/admin/users', {
                username,
                email,
                password,
                plan,
                give_back_data: theirs,
              }),
            `${username.trim().toLowerCase()} can sign in now.`,
          )
        }
      >
        {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
        Create account
      </Btn>
    </div>
  )
}
