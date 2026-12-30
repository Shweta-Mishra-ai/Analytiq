import { useState, type FormEvent } from 'react'
import { apiPost } from '../api/client'
import { Btn, Panel } from './Ui'

export interface Details {
  name?: string
  address?: string
  state?: string
  gstin?: string
}
export interface Place {
  code: string
  name: string
}

const field =
  'mt-1 w-full rounded-lg border border-edge bg-panel2 px-3 py-2 text-sm text-ink focus:border-accent focus:outline-none disabled:opacity-60'

/** Who the next invoices are made out to. With tax invoices the State is
 *  needed before a purchase in rupees. */
export default function BillingDetails({
  details,
  places,
  taxed,
  onSaved,
}: {
  details: Details
  places: Place[]
  taxed: boolean
  onSaved: () => void
}) {
  const needed = taxed && !details.state
  const [open, setOpen] = useState(needed)
  const [form, setForm] = useState(details)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  // A GSTIN begins with the code of its State.
  const gstin = (form.gstin ?? '').replace(/[\s-]/g, '')
  const byGstin = places.find((p) => p.code === gstin.slice(0, 2))

  const save = async (e: FormEvent) => {
    e.preventDefault()
    setError('')
    setBusy(true)
    try {
      setForm(await apiPost<Details>('/api/billing/details', { ...form, state: byGstin?.code ?? form.state }))
      setOpen(false)
      onSaved()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const set = (part: Details) => setForm({ ...form, ...part })

  return (
    <Panel
      title="Billing details"
      subtitle={
        needed
          ? 'Choose your State before you pay in rupees: it has to be on your tax invoice.'
          : 'Printed on your next invoices. Invoices you already have do not change.'
      }
    >
      <div data-testid="billing-details">
        {!open ? (
          <div className="flex flex-wrap items-center justify-between gap-3 text-sm">
            <span className="text-ink2">
              {[
                details.name,
                details.address?.replaceAll('\n', ', '),
                taxed && places.find((p) => p.code === details.state)?.name,
                taxed && details.gstin && `GSTIN ${details.gstin}`,
              ]
                .filter(Boolean)
                .join(' · ') || 'Your username and email address only.'}
            </span>
            <Btn variant="subtle" size="sm" onClick={() => setOpen(true)}>
              Change
            </Btn>
          </div>
        ) : (
          <form onSubmit={save} className="grid gap-4 text-xs text-mute md:grid-cols-2">
            <label>
              Name or company
              <input className={field} value={form.name ?? ''} onChange={(e) => set({ name: e.target.value })} />
            </label>
            {taxed && (
              <label>
                State
                <select
                  className={field}
                  required
                  value={byGstin?.code ?? form.state ?? ''}
                  disabled={Boolean(byGstin)}
                  onChange={(e) => set({ state: e.target.value })}
                >
                  <option value="" disabled>
                    Choose…
                  </option>
                  {places.map((p) => (
                    <option key={p.code} value={p.code}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <label>
              Address
              <textarea
                className={field}
                rows={3}
                value={form.address ?? ''}
                onChange={(e) => set({ address: e.target.value })}
              />
            </label>
            {taxed && (
              <label>
                GSTIN, if your business is registered
                <input
                  className={`${field} font-data`}
                  autoCapitalize="characters"
                  value={form.gstin ?? ''}
                  onChange={(e) => set({ gstin: e.target.value })}
                />
              </label>
            )}
            <div className="flex items-center gap-3 md:col-span-2">
              <Btn size="sm" disabled={busy}>
                {busy ? 'Saving…' : 'Save billing details'}
              </Btn>
              {error && <span className="text-rose">{error}</span>}
            </div>
          </form>
        )}
      </div>
    </Panel>
  )
}
