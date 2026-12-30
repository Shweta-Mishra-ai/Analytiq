import { useCallback, useEffect, useState, type FormEvent } from 'react'

/**
 * The operator's screen: client accounts, server status and backups. It
 * uses the admin key (APP_ADMIN_KEY), not a client sign-in, and keeps the
 * key for this browser tab only.
 */
interface ClientUser {
  username: string
  created_at: number
  usage: { used_mb: number; datasets: number; quota_mb: number }
  email?: string
  credits?: { unlimited: boolean; account_unlimited: boolean; paid: number; free_left: number }
}
interface Status {
  memory_mb: number | null
  heavy_jobs: { slots: number; running: number; waiting: number }
  // null: it could not be read (see problems).
  disk_free_mb: number | null
  disk_total_mb: number | null
  clients: number | null
  limits: Record<string, number>
  recent_errors: { reference: string; at: number; method: string; path: string; user: string; error: string }[]
  alerts_configured: boolean
  backups: { name: string; created_at: number; size_mb: number }[] | null
  backup_every_hours: number
  storage: { database: string; files: string }
  /** What is wrong with how the server is set up, in sentences. */
  problems: string[]
  your_address: { ip: string; problem: string }
}

interface StatementResult {
  approved: unknown[]
  wrong_amount: unknown[]
  problems: { user: string; utr: string; reason: string }[]
}

const statementNote = ({ approved, wrong_amount, problems }: StatementResult) =>
  [
    `${approved.length} payment(s) found in the statement and approved.`,
    wrong_amount.length &&
      `${wrong_amount.length} had the right reference but a different amount: check them by hand.`,
    ...problems.map((p) => `The payment of '${p.user}' (UTR ${p.utr}) was not approved: ${p.reason}`),
  ]
    .filter(Boolean)
    .join(' ')

interface UpiPayment {
  id: string
  user: string
  pack: string
  credits: number
  amount: number
  utr: string
  created: number
}

const KEY = 'analytiq-admin-key'
const PAGE = 50

class Refused extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function call<T>(key: string, path: string, method = 'GET', body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: { Authorization: `Bearer ${key}`, ...(body ? { 'Content-Type': 'application/json' } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    let detail = res.statusText
    try {
      detail = (await res.json()).detail ?? detail
    } catch {
      /* not JSON */
    }
    throw new Refused(res.status === 401 ? 'That admin key was not accepted.' : String(detail), res.status)
  }
  return res.json() as Promise<T>
}

export default function AdminPage() {
  const [key, setKey] = useState(() => {
    try {
      return sessionStorage.getItem(KEY) ?? ''
    } catch {
      return ''
    }
  })
  const [typed, setTyped] = useState('')
  const [open, setOpen] = useState(false)
  // null: they cannot be read just now.
  const [users, setUsers] = useState<ClientUser[] | null>(null)
  const [total, setTotal] = useState(0)
  const [shown, setShown] = useState({ find: '', offset: 0 })
  const [find, setFind] = useState('')
  const [status, setStatus] = useState<Status | null>(null)
  const [error, setError] = useState('')
  const [note, setNote] = useState('')
  const [name, setName] = useState('')
  const [pass, setPass] = useState('')
  const [upi, setUpi] = useState<UpiPayment[]>([])

  const load = useCallback(async (k: string) => {
    setError('')
    // Each part on its own: when the database is down the clients cannot be
    // listed, and that is when the server's status is wanted.
    const list = new URLSearchParams({ find: shown.find, limit: String(PAGE), offset: String(shown.offset) })
    const [u, s, p] = await Promise.allSettled([
      call<{ users: ClientUser[]; total: number }>(k, `/api/admin/users?${list}`),
      call<Status>(k, '/api/admin/status'),
      call<{ pending: UpiPayment[] }>(k, '/api/admin/upi-payments'),
    ])
    const failed = [u, s, p].flatMap((r) => (r.status === 'rejected' ? [r.reason as Error] : []))
    const refused = failed.find((e) => e instanceof Refused && [401, 429].includes(e.status))
    if (failed.length) setError((refused ?? failed[0]).message)
    if (refused || failed.length === 3) {
      setOpen(false)
      setKey('')
      if (!refused) setTyped(k) // nothing wrong with the key: Open tries again
      return
    }
    setOpen(true)
    if (u.status === 'fulfilled' && !u.value.users.length && shown.offset) {
      // The last client of the last page was deleted.
      setShown({ ...shown, offset: Math.max(0, shown.offset - PAGE) })
      return
    }
    setUsers(u.status === 'fulfilled' ? u.value.users : null)
    setTotal(u.status === 'fulfilled' ? u.value.total : 0)
    if (s.status === 'fulfilled') setStatus(s.value)
    if (p.status === 'fulfilled') setUpi(p.value.pending)
    try {
      sessionStorage.setItem(KEY, k)
    } catch {
      /* private window */
    }
  }, [shown])

  useEffect(() => {
    if (key) load(key)
  }, [key, load])

  const act = async <T,>(fn: () => Promise<T>, ok: string | ((result: T) => string)) => {
    setError('')
    setNote('')
    try {
      const result = await fn()
      setNote(typeof ok === 'function' ? ok(result) : ok)
      await load(key)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const create = (e: FormEvent) => {
    e.preventDefault()
    act(
      () => call(key, '/api/admin/users', 'POST', { username: name, password: pass }),
      `Client '${name}' created. Give them the username and password.`,
    ).then(() => {
      setName('')
      setPass('')
    })
  }

  const backup = async (saved?: string) => {
    setError('')
    try {
      const res = await fetch(saved ? `/api/admin/backups/${encodeURIComponent(saved)}` : '/api/admin/backup', {
        headers: { Authorization: `Bearer ${key}` },
      })
      if (!res.ok) throw new Error('The backup could not be downloaded.')
      const url = URL.createObjectURL(await res.blob())
      const a = document.createElement('a')
      a.href = url
      a.download = saved ?? `analytiq-backup-${new Date().toISOString().slice(0, 10)}.tar.gz`
      document.body.appendChild(a)
      a.click()
      a.remove()
      setTimeout(() => URL.revokeObjectURL(url), 60_000)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const input =
    'rounded-lg border border-edge bg-panel2 px-3 py-2 text-sm text-ink outline-none focus:border-accent'
  const btn = 'rounded-lg border border-edge px-2.5 py-1 text-[11px] font-semibold text-ink2 hover:bg-panel2'

  if (!key || !open) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <form
          onSubmit={(e) => {
            e.preventDefault()
            setKey(typed.trim())
          }}
          className="w-full max-w-sm rounded-xl border border-edge bg-panel p-6"
        >
          <h1 className="text-base font-bold text-ink">Analytiq admin</h1>
          <p className="mt-1 text-xs text-mute">Enter the admin key set on the server (APP_ADMIN_KEY).</p>
          <input
            className={`${input} mt-4 w-full`}
            type="password"
            placeholder="Admin key"
            value={typed}
            onChange={(e) => setTyped(e.target.value)}
            autoFocus
          />
          {error && <p className="mt-2 text-xs text-rose">{error}</p>}
          <button className="mt-4 w-full rounded-lg bg-accent px-4 py-2 text-xs font-semibold text-white">
            Open
          </button>
        </form>
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-4xl space-y-5 p-6" data-testid="admin">
      <div className="flex items-center justify-between">
        <h1 className="text-lg font-bold text-ink">Analytiq admin</h1>
        <button
          className={btn}
          onClick={() => {
            try {
              sessionStorage.removeItem(KEY)
            } catch {
              /* private window */
            }
            setKey('')
            setTyped('')
            setOpen(false)
          }}
        >
          Lock
        </button>
      </div>
      {error && <p className="rounded-lg border border-rose/40 bg-rose/10 p-3 text-xs text-rose">{error}</p>}
      {note && <p className="rounded-lg border border-teal/40 bg-teal/10 p-3 text-xs text-teal">{note}</p>}

      {status && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          {[
            ['Memory in use', status.memory_mb != null ? `${status.memory_mb} MB` : '—'],
            [
              'Disk free',
              status.disk_free_mb != null && status.disk_total_mb != null
                ? `${(status.disk_free_mb / 1024).toFixed(1)} of ${(status.disk_total_mb / 1024).toFixed(1)} GB`
                : '—',
            ],
            ['Heavy jobs', `${status.heavy_jobs.running} running, ${status.heavy_jobs.waiting} waiting`],
            ['Clients', status.clients?.toLocaleString() ?? '—'],
          ].map(([label, value]) => (
            <div key={label} className="rounded-xl border border-edge bg-panel p-3">
              <div className="text-[10px] uppercase text-mute">{label}</div>
              <div className="mt-1 text-sm font-bold text-ink">{value}</div>
            </div>
          ))}
        </div>
      )}

      {status && status.problems.length > 0 && (
        <div className="rounded-xl border border-rose/40 bg-rose/8 p-4" data-testid="problems">
          <h2 className="text-sm font-bold text-rose">To put right on the server</h2>
          <ul className="mt-2 list-disc space-y-1.5 pl-4 text-xs text-ink2">
            {status.problems.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        </div>
      )}
      {status && (
        <p className="text-xs text-mute" data-testid="your-address">
          The server sees you at <code className="text-ink2">{status.your_address.ip}</code>. This should be your own
          internet address: sign-up limits and free credits are counted by it.{' '}
          {status.your_address.problem && <span className="text-amber">{status.your_address.problem}</span>}
        </p>
      )}

      <div className="rounded-xl border border-edge bg-panel p-4">
        <h2 className="text-sm font-bold text-ink">New client</h2>
        <form onSubmit={create} className="mt-3 flex flex-wrap gap-2">
          <input className={input} placeholder="Username" value={name} onChange={(e) => setName(e.target.value)} required />
          <input
            className={input}
            placeholder="Password (8+ characters)"
            value={pass}
            onChange={(e) => setPass(e.target.value)}
            required
            minLength={8}
          />
          <button className="rounded-lg bg-accent px-4 py-2 text-xs font-semibold text-white">Create</button>
        </form>
      </div>

      {upi.length > 0 && (
        <div className="rounded-xl border border-amber/40 bg-panel p-4" data-testid="upi-queue">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-bold text-ink">UPI payments to check ({upi.length})</h2>
            <label className={`${btn} cursor-pointer`}>
              Match bank statement (CSV / Excel)
              <input
                type="file"
                accept=".csv,.xlsx,.xls,.tsv,.txt"
                className="hidden"
                data-testid="statement-file"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  e.target.value = ''
                  if (!f) return
                  act(async () => {
                    const form = new FormData()
                    form.append('file', f)
                    const res = await fetch('/api/admin/upi-payments/statement', {
                      method: 'POST',
                      headers: { Authorization: `Bearer ${key}` },
                      body: form,
                    })
                    const body = await res.json()
                    if (!res.ok) throw new Error(String(body.detail ?? res.statusText))
                    return body as StatementResult
                  }, statementNote)
                }}
              />
            </label>
          </div>
          <p className="mt-1 text-xs text-mute">
            Upload your bank or UPI-app statement to approve every payment whose reference (UTR)
            and amount it shows, or find each one yourself before approving.
          </p>
          <table className="mt-3 w-full text-left text-xs">
            <thead className="text-[10px] uppercase text-mute">
              <tr>
                <th className="py-1.5">Client</th>
                <th>Amount</th>
                <th>UTR</th>
                <th>Reported</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {upi.map((p) => (
                <tr key={p.id} className="border-t border-edge text-ink2">
                  <td className="py-2 font-semibold">{p.user}</td>
                  <td>
                    ₹{(p.amount / 100).toLocaleString('en-IN')} ({p.credits} credits)
                  </td>
                  <td className="font-data">{p.utr}</td>
                  <td>{new Date(p.created * 1000).toLocaleString()}</td>
                  <td className="space-x-2 text-right">
                    <button
                      className={`${btn} text-teal`}
                      onClick={() =>
                        act(
                          () => call(key, `/api/admin/upi-payments/${p.id}`, 'POST', { approve: true }),
                          `Approved: ${p.credits} credits added to '${p.user}'.`,
                        )
                      }
                    >
                      Approve
                    </button>
                    <button
                      className={`${btn} text-rose`}
                      onClick={() => {
                        const why = window.prompt('Reason (shown to the client):', 'Payment not found')
                        if (why !== null)
                          act(
                            () =>
                              call(key, `/api/admin/upi-payments/${p.id}`, 'POST', {
                                approve: false,
                                note: why,
                              }),
                            `Rejected the payment reported by '${p.user}'.`,
                          )
                      }}
                    >
                      Reject
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="rounded-xl border border-edge bg-panel p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold text-ink">Clients</h2>
          <form
            className="flex gap-2"
            onSubmit={(e) => {
              e.preventDefault()
              setShown({ find: find.trim(), offset: 0 })
            }}
          >
            <input
              className={`${input} w-56 py-1 text-xs`}
              type="search"
              placeholder="Name or email address"
              aria-label="Find a client"
              value={find}
              onChange={(e) => setFind(e.target.value)}
            />
            <button className={btn}>Find</button>
          </form>
        </div>
        <table className="mt-3 w-full text-left text-xs">
          <thead className="text-[10px] uppercase text-mute">
            <tr>
              <th className="py-1.5">Username</th>
              <th>Created</th>
              <th>Datasets</th>
              <th>Storage</th>
              <th>Credits</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {(users ?? []).map((u) => (
              <tr key={u.username} className="border-t border-edge text-ink2">
                <td className="py-2">
                  <div className="font-semibold">{u.username}</div>
                  {u.email && <div className="text-[10px] text-mute">{u.email}</div>}
                </td>
                <td>{new Date(u.created_at * 1000).toLocaleDateString()}</td>
                <td>{u.usage.datasets}</td>
                <td>
                  {u.usage.used_mb} MB{u.usage.quota_mb ? ` of ${u.usage.quota_mb}` : ''}
                </td>
                <td>
                  {u.credits?.unlimited
                    ? 'Unlimited'
                    : `${u.credits?.paid ?? 0} bought · ${u.credits?.free_left ?? 0} free today`}
                </td>
                <td className="space-x-2 text-right">
                  <button
                    className={btn}
                    onClick={() => {
                      const a = window.prompt(
                        `Credits to give ${u.username} (e.g. for a payment you received outside the app):`,
                      )
                      const n = Number(a)
                      if (a && Number.isInteger(n) && n > 0)
                        act(
                          () => call(key, `/api/admin/users/${u.username}/credits`, 'POST', { amount: n }),
                          `${n} credits given to '${u.username}'.`,
                        )
                    }}
                  >
                    Give credits
                  </button>
                  <button
                    className={btn}
                    onClick={() => {
                      const on = !u.credits?.account_unlimited
                      act(
                        () => call(key, `/api/admin/users/${u.username}/unlimited`, 'POST', { unlimited: on }),
                        on
                          ? `'${u.username}' is now never charged.`
                          : `'${u.username}' is charged as usual again.`,
                      )
                    }}
                  >
                    {u.credits?.account_unlimited ? 'Stop free use' : 'Make unlimited'}
                  </button>
                  <button
                    className={btn}
                    onClick={() => {
                      const p = window.prompt(`New password for ${u.username} (8+ characters):`)
                      if (p)
                        act(
                          () => call(key, `/api/admin/users/${u.username}/password`, 'POST', { password: p }),
                          `Password reset for '${u.username}'. Their other sessions are signed out.`,
                        )
                    }}
                  >
                    Reset password
                  </button>
                  <button
                    className={`${btn} text-rose`}
                    onClick={() => {
                      if (window.confirm(`Delete '${u.username}' and ALL of their data? This cannot be undone.`))
                        act(() => call(key, `/api/admin/users/${u.username}`, 'DELETE'), `Client '${u.username}' and their data deleted.`)
                    }}
                  >
                    Delete
                  </button>
                </td>
              </tr>
            ))}
            {!users?.length && (
              <tr>
                <td colSpan={6} className="py-4 text-center text-mute">
                  {!users
                    ? 'The clients cannot be listed just now.'
                    : shown.find
                      ? `No client's name or email address contains “${shown.find}”.`
                      : 'No clients yet. Create the first one above.'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
        {total > PAGE && (
          <div className="mt-3 flex items-center justify-end gap-3 text-xs text-mute" data-testid="client-pages">
            {shown.offset + 1}–{Math.min(shown.offset + PAGE, total)} of {total.toLocaleString()}, newest first
            <button
              className={`${btn} disabled:opacity-40`}
              disabled={shown.offset === 0}
              onClick={() => setShown({ ...shown, offset: Math.max(0, shown.offset - PAGE) })}
            >
              Newer
            </button>
            <button
              className={`${btn} disabled:opacity-40`}
              disabled={shown.offset + PAGE >= total}
              onClick={() => setShown({ ...shown, offset: shown.offset + PAGE })}
            >
              Older
            </button>
          </div>
        )}
      </div>

      {status && (
        <div className="grid gap-5 lg:grid-cols-2">
          <div className="rounded-xl border border-edge bg-panel p-4" data-testid="backups">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-bold text-ink">Saved backups</h2>
              <span className="space-x-2">
                <button className={btn} onClick={() => backup()}>
                  Download everything now
                </button>
                <button
                  className={btn}
                  onClick={() => act(() => call(key, '/api/admin/backups', 'POST'), 'Backup taken.')}
                >
                  Back up now
                </button>
              </span>
            </div>
            <p className="mt-1 text-[11px] text-mute">
              {status.backup_every_hours > 0
                ? `Taken every ${status.backup_every_hours} hours and kept ${
                    status.storage.files === 's3' ? 'in your S3 bucket.' : "on the server's disk."
                  }`
                : 'Scheduled backups are off (BACKUP_EVERY_HOURS=0).'}{' '}
              {status.storage.files === 's3'
                ? 'They hold accounts, credits and invoices, not clients’ files, which are in the bucket itself.'
                : 'They do not survive losing that disk: download one regularly and keep it elsewhere.'}
            </p>
            <ul className="mt-3 space-y-1.5 text-xs">
              {status.backups?.map((b) => (
                <li key={b.name} className="flex items-center justify-between text-ink2">
                  <span>
                    {new Date(b.created_at * 1000).toLocaleString()} · {b.size_mb} MB
                  </span>
                  <button className={btn} onClick={() => backup(b.name)}>
                    Download
                  </button>
                </li>
              ))}
              {!status.backups?.length && (
                <li className="text-mute">{status.backups ? 'None yet.' : 'They cannot be listed just now.'}</li>
              )}
            </ul>
          </div>

          <div className="rounded-xl border border-edge bg-panel p-4" data-testid="errors">
            <h2 className="text-sm font-bold text-ink">Recent errors</h2>
            <p className="mt-1 text-[11px] text-mute">
              {status.storage.database === 'files'
                ? 'Unexpected failures since the server last started, newest first.'
                : 'The latest unexpected failures of all your servers, newest first.'}{' '}
              A client quoting a reference is quoting one of these.{' '}
              {status.alerts_configured
                ? 'Alerts are being sent to your webhook.'
                : 'Set ALERT_WEBHOOK_URL to be told as they happen.'}
            </p>
            <ul className="mt-3 space-y-2 text-xs">
              {status.recent_errors.map((e) => (
                <li key={e.reference} className="text-ink2">
                  <div>
                    <code className="text-ink">{e.reference}</code> · {new Date(e.at * 1000).toLocaleString()} ·{' '}
                    {e.user}
                  </div>
                  <div className="break-all text-mute">
                    {e.method} {e.path} — {e.error}
                  </div>
                </li>
              ))}
              {status.recent_errors.length === 0 && <li className="text-mute">None.</li>}
            </ul>
          </div>
        </div>
      )}
    </div>
  )
}
