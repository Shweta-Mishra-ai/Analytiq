/**
 * Whose names a report carries.
 *
 * A report goes out under the name of whoever made it, and the page is
 * where they say it. It is asked for once and used on everything: the
 * health report used to have a field of its own, filled in with ours, so
 * a customer who had typed their name into the other one sent a client a
 * document with our name at the head of every page.
 */
import { useId } from 'react'
import { Link } from 'react-router-dom'
import type { Account } from '../lib/useAccount'
import type { Signature } from '../lib/useSignature'

/** The longest the server takes. */
export const NAME_LENGTH = 120

export const input =
  'w-full rounded-lg border border-edge bg-panel2 px-3 py-2 text-sm text-ink placeholder:text-mute focus:border-accent focus:outline-none'

export function TextField({
  label,
  hint,
  value,
  onChange,
  placeholder,
  maxLength = NAME_LENGTH,
  numeric = false,
}: {
  label: string
  hint?: string
  value: string
  onChange: (value: string) => void
  placeholder?: string
  maxLength?: number
  numeric?: boolean
}) {
  const id = useId()
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-xs text-mute">
        {label}
      </label>
      <input
        id={id}
        value={value}
        maxLength={maxLength}
        inputMode={numeric ? 'decimal' : undefined}
        placeholder={placeholder}
        onChange={(e) => onChange(e.target.value)}
        className={input}
      />
      {hint && <p className="mt-1 text-[11px] text-mute">{hint}</p>}
    </div>
  )
}

export default function ReportNames({
  account,
  signature,
  onSign,
  client,
  onClient,
}: {
  account: Account | null
  signature: Signature
  onSign: (part: Partial<Signature>) => void
  client: string
  onClient: (client: string) => void
}) {
  return (
    <div className="space-y-3">
      <div className="grid gap-3 sm:grid-cols-3">
        <TextField
          label="Your practice or company"
          value={signature.agency_name}
          onChange={(agency_name) => onSign({ agency_name })}
          placeholder="e.g. Mishra & Co"
          hint="On the cover and at the top of every page."
        />
        <TextField
          label="Prepared by"
          value={signature.prepared_by}
          onChange={(prepared_by) => onSign({ prepared_by })}
          placeholder="e.g. S. Mishra, Data Analytics"
          hint="The person accountable for the analysis."
        />
        <TextField
          label="Client"
          value={client}
          onChange={onClient}
          placeholder="e.g. Acme Ltd"
          hint="Who it is for, on every page and in the file’s name."
        />
      </div>
      <p className="text-xs text-mute">
        Whatever is left blank is left out.
        {account?.metered &&
          (account.branding ? (
            <>
              {' '}
              On the {account.plan_label} plan every page also says “Made with
              Analytiq” at the foot.{' '}
              <Link
                to="/account"
                className="font-semibold text-accent hover:underline"
              >
                See plans
              </Link>
            </>
          ) : (
            ' Analytiq is not mentioned anywhere on them.'
          ))}
      </p>
    </div>
  )
}
