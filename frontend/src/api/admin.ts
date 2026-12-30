import { downloadBlob } from './client'

/** Calls made with the admin key, which is not a client's sign-in: they are
 *  kept apart from api/client.ts, whose token and sign-out rules differ. */
export class Refused extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function ask(key: string, path: string, init: RequestInit = {}): Promise<Response> {
  const res = await fetch(path, { ...init, headers: { Authorization: `Bearer ${key}`, ...init.headers } })
  if (res.ok) return res
  let detail = res.statusText
  try {
    detail = (await res.json()).detail ?? detail
  } catch {
    /* not JSON */
  }
  throw new Refused(res.status === 401 ? 'That admin key was not accepted.' : String(detail), res.status)
}

/** `body`: an object is sent as JSON, a form as it is. */
export async function call<T>(key: string, path: string, method = 'GET', body?: unknown): Promise<T> {
  const form = body instanceof FormData
  const res = await ask(key, path, {
    method,
    headers: body && !form ? { 'Content-Type': 'application/json' } : {},
    body: form ? body : body ? JSON.stringify(body) : undefined,
  })
  return res.json() as Promise<T>
}

export async function download(key: string, path: string, filename: string): Promise<void> {
  downloadBlob(await (await ask(key, path)).blob(), filename)
}
