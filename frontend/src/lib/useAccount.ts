import { useCallback, useEffect, useState } from 'react'
import { apiGet, planLimit } from '../api/client'

/** The largest things this account can send, and what it costs to have a
 *  model read one. The `server_` limits are what anybody could send:
 *  where they are no higher, a larger plan would not help. */
export interface Accepts {
  file_mb: number
  media_mb: number
  rows: number
  server_file_mb: number
  server_media_mb: number
  ai_per_photo: number
  ai_per_video: number
}

/** What this account is on, what it has used and what it may still do.
 *  A limit of null is no limit; zero is not included. */
export interface Account {
  username: string
  email: string
  is_admin: boolean
  plan: string
  plan_label: string
  branding: boolean
  limits: Record<string, number | null>
  used: Record<string, number>
  remaining: Record<string, number | null>
  metered: boolean
  accepts?: Accepts
  /** How many days data is kept after it arrives. 0 is until somebody
   *  deletes it. */
  data_days?: number
}

/** This account, and a way to ask again once something has been used. */
export function useAccount() {
  const [account, setAccount] = useState<Account | null>(null)
  const reload = useCallback(() => {
    apiGet<Account>('/api/account')
      .then(setAccount)
      .catch(() => {
        /* For showing limits before they are met. The server holds to
           them whether or not they could be shown. */
      })
  }, [])
  useEffect(reload, [reload])
  return { account, reload }
}

/** The files just chosen, with the input left ready for the same ones
 *  again: otherwise choosing the file that failed a second time is not a
 *  change, and trying again does nothing. */
export function chosen(input: HTMLInputElement): File[] {
  // Copied first. Clearing the input empties its own list.
  const files = Array.from(input.files ?? [])
  input.value = ''
  return files
}

const MB = 1024 * 1024

/** Why this file cannot be sent, or '' if it can.
 *
 *  Said before it is sent. On a slow connection a file that is too large
 *  took minutes to be refused. */
export function tooLarge(
  file: File,
  account: Account | null,
  media = false,
): string {
  const takes = account?.accepts
  if (!takes) return ''
  const [most, server] = media
    ? [takes.media_mb, takes.server_media_mb]
    : [takes.file_mb, takes.server_file_mb]
  if (file.size <= most * MB) return ''

  const size = (file.size / MB).toFixed(1)
  const byPlan = most < server
  const said = `${file.name} is ${
    Number(size) <= most ? `just over ${most}` : size
  } MB and ${
    byPlan ? `the ${account.plan_label} plan` : 'this server'
  } accepts files up to ${most} MB.`
  return byPlan ? planLimit(said) : said
}

/** What something will use up, said next to the button that does it. ''
 *  where nobody is counting. */
function uses(
  account: Account | null,
  limit: string,
  n: number | undefined,
  one: string,
): string {
  const left = account?.remaining?.[limit]
  if (!account?.metered || !n || left === null || left === undefined) return ''
  return `Uses ${n} ${one}${
    n === 1 ? '' : 's'
  } · ${left.toLocaleString()} left this month`
}

/** Having a model read something. */
export const aiCost = (account: Account | null, requests?: number) =>
  uses(account, 'ai_requests_per_month', requests, 'AI request')

/** Training a model. */
export const modelCost = (account: Account | null) =>
  uses(account, 'models_per_month', 1, 'model')

/** Building a report, of any kind. */
export const reportCost = (account: Account | null) =>
  uses(account, 'reports_per_month', 1, 'report')
