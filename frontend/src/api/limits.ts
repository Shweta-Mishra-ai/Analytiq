import { useEffect, useState } from 'react'
import { apiGet } from './client'

/** The largest files the server takes. Its own numbers, not ones written
 *  here: they follow the memory the deployment has. */
export interface Limits {
  max_file_mb?: number
  max_media_mb?: number
}

/** Empty until the server has answered, or when it cannot say. */
export function useLimits(): Limits {
  const [limits, setLimits] = useState<Limits>({})
  useEffect(() => {
    apiGet<Limits>('/api/health')
      .then(setLimits)
      .catch(() => setLimits({}))
  }, [])
  return limits
}

/** Why `file` cannot be uploaded, before minutes are spent on sending it:
 *  the server refuses it only once most of it has arrived. */
export function tooLarge(file: File, limitMb?: number): string {
  const mb = file.size / 2 ** 20
  return limitMb && mb > limitMb
    ? `The file is ${Math.ceil(mb).toLocaleString()} MB; the limit is ${limitMb.toLocaleString()} MB.`
    : ''
}

/** What an error says, whatever was thrown. */
export const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))
