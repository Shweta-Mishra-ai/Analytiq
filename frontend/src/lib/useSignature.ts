/**
 * Who makes the reports: the same on all of them, so it is kept for the
 * account and not typed again for each one.
 */
import type { Account } from './useAccount'
import { useKept } from './useKept'

export interface Signature {
  /** At the top of every page: the practice or the company. */
  agency_name: string
  /** The person answerable for the analysis. */
  prepared_by: string
}

export function useSignature(account: Account | null) {
  return useKept<Signature>(account ? `analytiq-names:${account.username}` : '', {
    // On a server somebody runs for themselves this was always filled in
    // for them. A customer is never signed up to our name.
    agency_name: account && !account.metered ? 'Analytiq' : '',
    prepared_by: '',
  })
}
