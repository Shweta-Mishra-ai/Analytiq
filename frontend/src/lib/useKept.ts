import { useCallback, useEffect, useMemo, useState } from 'react'

function read<T>(key: string): Partial<T> {
  if (!key) return {}
  try {
    const kept: unknown = JSON.parse(localStorage.getItem(key) ?? '{}')
    return kept && typeof kept === 'object' ? (kept as Partial<T>) : {}
  } catch {
    return {}
  }
}

/** What somebody typed into a form, still there the next time they come
 *  to it, in this browser.
 *
 *  `key` says whose it is and what it is about. It may be '' until that
 *  is known: what is typed meanwhile is kept once it is. For another
 *  subject, mount another component. */
export function useKept<T extends object>(
  key: string,
  blank: T,
): [T, (part: Partial<T>) => void] {
  const [typed, setTyped] = useState<Partial<T>>({})
  const kept = useMemo(() => read<T>(key), [key])

  useEffect(() => {
    if (!key || !Object.keys(typed).length) return
    try {
      localStorage.setItem(key, JSON.stringify({ ...kept, ...typed }))
    } catch {
      /* A browser that keeps nothing. The form works all the same. */
    }
  }, [key, kept, typed])

  const change = useCallback(
    (part: Partial<T>) => setTyped((before) => ({ ...before, ...part })),
    [],
  )
  return [{ ...blank, ...kept, ...typed }, change]
}
