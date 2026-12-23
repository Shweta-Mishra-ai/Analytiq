/**
 * The API client is the one place every page's error handling passes
 * through. If it swallows a 401 or shows "Bad Request" instead of the
 * server's reason, every page in the app degrades at once.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import {
  apiFile,
  apiGet,
  apiPost,
  apiUpload,
  getToken,
  isPlanLimit,
  RELEASE_AFTER_MS,
  saveFile,
  setToken,
} from './client'

function mockFetch(res: Partial<Response> & { status: number }) {
  const fn = vi.fn().mockResolvedValue({
    ok: res.status >= 200 && res.status < 300,
    statusText: 'Bad Request',
    json: async () => ({}),
    blob: async () => new Blob(),
    headers: new Headers(),
    ...res,
  } as Response)
  vi.stubGlobal('fetch', fn)
  return fn
}

beforeEach(() => setToken(''))

describe('auth token', () => {
  it('round-trips through localStorage and clears on empty', () => {
    setToken('abc123')
    expect(getToken()).toBe('abc123')
    setToken('')
    expect(getToken()).toBe('')
  })

  it('sends the token as a bearer header once set', async () => {
    setToken('abc123')
    const fetchMock = mockFetch({ status: 200, json: async () => ({ ok: 1 }) })
    await apiGet('/api/datasets')
    const headers = fetchMock.mock.calls[0][1].headers
    expect(headers.Authorization).toBe('Bearer abc123')
  })

  it('sends no Authorization header when logged out', async () => {
    const fetchMock = mockFetch({ status: 200, json: async () => ({}) })
    await apiGet('/api/datasets')
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBeUndefined()
  })
})

describe('401 handling', () => {
  it('drops the stale token and announces it so the app can re-prompt', async () => {
    setToken('expired')
    mockFetch({ status: 401 })
    const heard = vi.fn()
    window.addEventListener('analytiq-unauthorized', heard)

    await expect(apiGet('/api/datasets')).rejects.toThrow(/Not authenticated/)
    expect(getToken()).toBe('')
    expect(heard).toHaveBeenCalled()
    window.removeEventListener('analytiq-unauthorized', heard)
  })

  it('handles a 401 on a download too, not just on JSON calls', async () => {
    setToken('expired')
    mockFetch({ status: 401 })
    await expect(apiFile('/api/reports/x/pdf', 'POST', {})).rejects.toThrow(
      /Not authenticated/,
    )
    expect(getToken()).toBe('')
  })
})

describe('error messages', () => {
  it("surfaces the server's reason rather than the status text", async () => {
    mockFetch({
      status: 422,
      json: async () => ({ detail: "Target 'salary' is not in the dataset" }),
    })
    await expect(apiPost('/api/ml/x/train', {})).rejects.toThrow(
      "Target 'salary' is not in the dataset",
    )
  })

  it('falls back to the status text when the body is not JSON', async () => {
    mockFetch({
      status: 500,
      statusText: 'Internal Server Error',
      json: async () => {
        throw new Error('not json')
      },
    })
    await expect(apiGet('/api/datasets')).rejects.toThrow(
      'Internal Server Error',
    )
  })

  it('reports a failed report build with the reason the server gave', async () => {
    mockFetch({
      status: 500,
      json: async () => ({ detail: 'PDF build failed: no numeric columns' }),
    })
    await expect(apiFile('/api/reports/x/pdf', 'POST', {})).rejects.toThrow(
      'PDF build failed: no numeric columns',
    )
  })
})

describe('a refusal the plan is behind', () => {
  const refusal = {
    status: 402,
    json: async () => ({
      detail: {
        error: 'The Free plan includes 5 reports a month and you have used 5.',
        limit: 'reports_per_month',
        allowed: 5,
        used: 5,
        plan: 'free',
        upgrade: '/api/billing/plans',
      },
    }),
  }

  it.each([
    ['an ordinary call', () => apiPost('/api/jobs', {})],
    ['a download', () => apiFile('/api/reports/x/pdf', 'POST', {})],
    ['an upload', () => apiUpload('/api/datasets/upload', new File([], 'x'))],
  ])('says which limit it was, on %s', async (_, call) => {
    // It read "[object Object]", at the moment somebody would have paid.
    mockFetch(refusal)
    const error = (await call().catch((e: Error) => e)) as Error
    expect(error.message).toBe(
      'The Free plan includes 5 reports a month and you have used 5.',
    )
    expect(isPlanLimit(error.message)).toBe(true)
  })

  it('does not offer a plan for what no plan would fix', async () => {
    mockFetch({ status: 413, json: async () => ({ detail: 'Too large.' }) })
    await expect(apiPost('/api/x')).rejects.toThrow('Too large.')
    expect(isPlanLimit('Too large.')).toBe(false)
  })
})

describe('an error with no words in it', () => {
  it('names each field the server could not accept', async () => {
    mockFetch({
      status: 422,
      json: async () => ({
        detail: [
          { loc: ['body', 'hour'], msg: 'Input should be a valid integer' },
          { loc: ['body', 'kind'], msg: 'Field required' },
        ],
      }),
    })
    await expect(apiPost('/api/schedules', {})).rejects.toThrow(
      'Hour: Input should be a valid integer; Kind: Field required',
    )
  })

  it('is not an empty one', async () => {
    // Over HTTP/2 there is no status text. Pages show an error when it
    // says something, so a gateway's 502 showed nothing at all.
    mockFetch({
      status: 502,
      statusText: '',
      json: async () => {
        throw new Error('<html>')
      },
    })
    await expect(apiGet('/api/datasets')).rejects.toThrow(/server \(502\)/)
  })

  it('is plain about a connection that dropped', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    await expect(apiGet('/api/datasets')).rejects.toThrow(
      /Could not reach the server/,
    )
  })
})

describe('request shapes', () => {
  it('posts JSON with the right content type', async () => {
    const fetchMock = mockFetch({ status: 200, json: async () => ({}) })
    await apiPost('/api/ml/x/train', { target: 'attrition' })
    const [, init] = fetchMock.mock.calls[0]
    expect(init.method).toBe('POST')
    expect(init.headers['Content-Type']).toBe('application/json')
    expect(JSON.parse(init.body)).toEqual({ target: 'attrition' })
  })

  it('leaves the content type off an upload so the boundary survives', async () => {
    // Setting Content-Type by hand on a FormData post strips the
    // multipart boundary and the server rejects the file.
    const fetchMock = mockFetch({ status: 200, json: async () => ({}) })
    await apiUpload('/api/datasets/upload', new File(['a,b\n1,2'], 'x.csv'))
    const [, init] = fetchMock.mock.calls[0]
    expect(init.headers['Content-Type']).toBeUndefined()
    expect(init.body).toBeInstanceOf(FormData)
  })

  it('sends no body on a GET download', async () => {
    const fetchMock = mockFetch({ status: 200, blob: async () => new Blob() })
    await apiFile('/api/reports/x/csv')
    expect(fetchMock.mock.calls[0][1].body).toBeUndefined()
  })
})

describe('a file the server made', () => {
  const named = async (disposition: string | null, skipped = '') => {
    const headers = new Headers({ 'X-Skipped-Sections': skipped })
    if (disposition) headers.set('Content-Disposition', disposition)
    mockFetch({ status: 200, headers })
    return apiFile('/api/reports/x/pdf', 'POST', {})
  }

  it('is called what the server called it, in any script', async () => {
    const real = encodeURIComponent('एक्मे — Café "FY24" - 2026-05-04.pdf')
    const file = await named(
      `attachment; filename="Cafe FY24.pdf"; filename*=UTF-8''${real}`,
    )
    expect(file.filename).toBe('एक्मे — Café "FY24" - 2026-05-04.pdf')
  })

  it('makes do with the plain name, a broken one and none', async () => {
    expect((await named('attachment; filename="a b.csv"')).filename).toBe('a b.csv')
    expect(
      (await named(`attachment; filename="a.csv"; filename*=UTF-8''%E0%A4%A`))
        .filename,
    ).toBe('a.csv')
    expect((await named(null)).filename).toBe('')
  })

  it('says which parts of a report could not be made', async () => {
    expect((await named(null, 'forecast,charts')).skipped).toEqual([
      'forecast',
      'charts',
    ])
    expect((await named(null)).skipped).toEqual([])
  })
})

describe('saveFile', () => {
  it('names the file and lets go of it, but not at once', () => {
    vi.useFakeTimers()
    try {
      const create = vi.fn().mockReturnValue('blob:fake')
      const revoke = vi.fn()
      vi.stubGlobal('URL', { ...URL, createObjectURL: create, revokeObjectURL: revoke })
      const names: string[] = []
      vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
        this: HTMLAnchorElement,
      ) {
        names.push(this.download)
      })

      saveFile({ blob: new Blob(['x']), filename: 'Acme - Review.pdf' })
      saveFile({ blob: new Blob(['x']), filename: '' })
      expect(names).toEqual(['Acme - Review.pdf', 'report'])

      // A browser may still be about to read it.
      vi.advanceTimersByTime(1000)
      expect(revoke).not.toHaveBeenCalled()
      // Leaking these keeps the whole blob in memory for the session.
      vi.advanceTimersByTime(RELEASE_AFTER_MS)
      expect(revoke).toHaveBeenCalledTimes(2)
    } finally {
      vi.useRealTimers()
    }
  })
})
