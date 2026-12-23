const BASE = ''
const TOKEN_KEY = 'analytiq-token'

export function getToken(): string {
  return localStorage.getItem(TOKEN_KEY) ?? ''
}
export function setToken(t: string) {
  if (t) localStorage.setItem(TOKEN_KEY, t)
  else localStorage.removeItem(TOKEN_KEY)
}

function authHeaders(): Record<string, string> {
  const t = getToken()
  return t ? { Authorization: `Bearer ${t}` } : {}
}

function onUnauthorized() {
  setToken('')
  window.dispatchEvent(new Event('analytiq-unauthorized'))
}

/** Refusals a larger plan would lift, by the sentence they said. Pages
 *  keep only the sentence, so this is how the box that shows it knows to
 *  put the way out beside it. */
const planLimits = new Set<string>()

export function planLimit(message: string): string {
  planLimits.add(message)
  return message
}

export function isPlanLimit(message: string): boolean {
  return planLimits.has(message)
}

/** What went wrong, in words, whichever way the server put it. */
function explain(body: unknown): string {
  const detail = (body as { detail?: unknown } | null)?.detail
  if (typeof detail === 'string') return detail
  // A form the server could not accept: one entry for each field.
  if (Array.isArray(detail))
    return detail
      .map((d) => (d as { msg?: string } | null)?.msg)
      .filter(Boolean)
      .join('; ')
  // A refusal that carries more than its sentence, such as a plan limit.
  const error = (detail as { error?: unknown } | null | undefined)?.error
  return typeof error === 'string' ? error : ''
}

/** The answer if it is one, or an Error a person can read. */
async function answered(res: Response): Promise<Response> {
  if (res.status === 401) {
    onUnauthorized()
    throw new Error('Not authenticated — please log in')
  }
  if (res.ok) return res

  let said = ''
  try {
    said = explain(await res.json())
  } catch {
    /* Not from the app: a proxy's own error page, or nothing at all. */
  }
  if (said) throw new Error(res.status === 402 ? planLimit(said) : said)
  // Over HTTP/2 there is no status text, and an error with no words is
  // one that pages do not show.
  throw new Error(
    `Something went wrong on the server (${`${res.status} ${res.statusText}`.trim()}). Please try again in a minute.`,
  )
}

async function send(path: string, init: RequestInit): Promise<Response> {
  let res: Response
  try {
    res = await fetch(`${BASE}${path}`, init)
  } catch {
    // The browser's own words for this are "Failed to fetch".
    throw new Error(
      'Could not reach the server. Check your connection and try again.',
    )
  }
  return answered(res)
}

async function handle<T>(res: Promise<Response>): Promise<T> {
  return (await res).json() as Promise<T>
}

export async function apiGet<T>(path: string): Promise<T> {
  return handle<T>(send(path, { headers: authHeaders() }))
}

export async function apiPost<T>(path: string, body?: unknown): Promise<T> {
  return handle<T>(
    send(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeaders() },
      body: JSON.stringify(body ?? {}),
    }),
  )
}

export async function apiDelete<T>(path: string): Promise<T> {
  return handle<T>(send(path, { method: 'DELETE', headers: authHeaders() }))
}

export async function apiUpload<T>(path: string, file: File): Promise<T> {
  const form = new FormData()
  form.append('file', file)
  return handle<T>(
    send(path, {
      method: 'POST',
      body: form,
      headers: authHeaders(),
    }),
  )
}

export async function apiBlob(
  path: string,
  method: 'GET' | 'POST' = 'GET',
  body?: unknown,
): Promise<Blob> {
  const res = await send(path, {
    method,
    headers:
      method === 'POST'
        ? { 'Content-Type': 'application/json', ...authHeaders() }
        : authHeaders(),
    body: method === 'POST' ? JSON.stringify(body ?? {}) : undefined,
  })
  return res.blob()
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

// ── shared types ─────────────────────────────────────────
export interface DatasetMeta {
  dataset_id: string
  filename: string
  size_mb: number
  uploaded_at: number
  rows: number
  cols: number
  warnings: string[]
}

export interface TableData {
  columns: string[]
  dtypes: Record<string, string>
  records: Record<string, unknown>[]
  total_rows: number
  truncated: boolean
}

export interface Field {
  name: string
  kind: 'numeric' | 'categorical' | 'datetime'
  missing_pct: number
  unique: number
  values?: string[]
  min?: number | string
  max?: number | string
}

export interface Filter {
  column: string
  op: string
  value: unknown
}

export interface Kpi {
  label: string
  value: number
  format: 'int' | 'pct' | 'num'
  mean?: number
  unit?: string
  /** Column(s) the figure came from, so a reader can check it. */
  source_column?: string
  /** Published range for this metric, where one exists. */
  benchmark?: string
  /** Drives wording only — a panel that colours a high defect rate green
   *  is worse than one with no colour at all. */
  higher_is_better?: boolean | null
  note?: string
}
