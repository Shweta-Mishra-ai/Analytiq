import { vi } from 'vitest'

export interface Call {
  key: string
  body: unknown
}

/** Answers `fetch` from a table of "METHOD /path" → the body to answer with,
 *  or a function of the call that gives [status, body]. A path without its
 *  query matches every query. Returns the calls. */
export function serve(
  routes: Record<string, unknown | ((call: Call) => [number, unknown])>,
): Call[] {
  const calls: Call[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init?: RequestInit) => {
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) : init?.body
      const call = { key: `${init?.method ?? 'GET'} ${url}`, body }
      calls.push(call)
      const route = routes[call.key] ?? routes[call.key.split('?')[0]]
      const [status, answer] =
        route === undefined ? [404, { detail: 'not found' }]
        : typeof route === 'function' ? route(call)
        : [200, route]
      return new Response(JSON.stringify(answer), {
        status,
        headers: { 'Content-Type': 'application/json' },
      })
    }),
  )
  return calls
}

/** A file of `mb` megabytes, without the megabytes. */
export function fileOf(name: string, mb = 0.01): File {
  const f = new File(['x'], name)
  Object.defineProperty(f, 'size', { value: Math.round(mb * 2 ** 20) })
  return f
}
