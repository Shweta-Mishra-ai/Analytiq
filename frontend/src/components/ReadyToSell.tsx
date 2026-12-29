import { useEffect, useState } from 'react'
import { CheckCircle2, CircleDashed, XCircle } from 'lucide-react'
import { apiGet } from '../api/client'
import { Panel } from './Ui'

interface Billing {
  status: 'off' | 'ready' | 'problems'
  detail: string
  checks: { ok: boolean | null; what: string; detail: string }[]
}

interface Storage {
  accounts_durable: boolean
  accounts_detail: string
  durable: boolean
  detail: string
  datasets_durable: boolean
  datasets_detail: string
}

function Line({
  ok,
  what,
  detail,
}: {
  ok: boolean | null
  what: string
  detail: string
}) {
  const Icon = ok === null ? CircleDashed : ok ? CheckCircle2 : XCircle
  const tone = ok === null ? 'text-mute' : ok ? 'text-teal' : 'text-rose'
  return (
    <li className="flex gap-2.5 py-2">
      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${tone}`} />
      <div className="min-w-0 text-sm text-ink2">
        {what}
        {detail && (
          <div className="mt-0.5 text-xs leading-relaxed text-mute">{detail}</div>
        )}
      </div>
    </li>
  )
}

/**
 * What would go wrong once people pay: customers lost with the container,
 * or a checkout that charges something other than the page says. Neither
 * shows until a customer finds it.
 */
export default function ReadyToSell() {
  const [storage, setStorage] = useState<Storage | null>(null)
  const [billing, setBilling] = useState<Billing | null>(null)
  const [failed, setFailed] = useState<string[]>([])

  useEffect(() => {
    const missed = (what: string) => (e: Error) =>
      setFailed((f) => [...f, `${what}: ${e.message}`])
    apiGet<Storage>('/api/admin/storage')
      .then(setStorage)
      .catch(missed('Storage'))
    apiGet<Billing>('/api/admin/billing')
      .then(setBilling)
      .catch(missed('Payments'))
  }, [])

  return (
    <div className="grid items-start gap-6 lg:grid-cols-2">
      <Panel
        title="What a redeploy keeps"
        subtitle="Everything works until the container is replaced. This says what is still there afterwards."
      >
        {storage ? (
          <ul className="divide-y divide-edge">
            <Line
              ok={storage.accounts_durable}
              what="Accounts, plans and schedules"
              detail={storage.accounts_detail}
            />
            <Line
              ok={storage.datasets_durable}
              what="Uploaded data"
              detail={storage.datasets_detail}
            />
            <Line ok={storage.durable} what="Reports" detail={storage.detail} />
          </ul>
        ) : (
          <p className="text-sm text-mute">
            {failed.find((f) => f.startsWith('Storage')) ?? 'Checking…'}
          </p>
        )}
      </Panel>
      <Panel
        title="Online payments"
        subtitle={billing?.detail ?? 'Checking what Stripe would do…'}
      >
        {billing && billing.checks.length > 0 && (
          <ul className="divide-y divide-edge">
            {billing.checks.map((c) => (
              <Line key={c.what} {...c} />
            ))}
          </ul>
        )}
        {failed
          .filter((f) => f.startsWith('Payments'))
          .map((f) => (
            <p key={f} className="text-sm text-rose">
              {f}
            </p>
          ))}
      </Panel>
    </div>
  )
}
