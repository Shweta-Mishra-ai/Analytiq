/** A figure as the tables show it: 1,234.57. Below 1 it keeps three
 * significant digits: a return rate of 0.0041 used to read "0". */
export function num(v: number | null | undefined, digits = 2): string {
  if (v == null || Number.isNaN(v)) return '—'
  return v !== 0 && Math.abs(v) < 1
    ? v.toLocaleString(undefined, { maximumSignificantDigits: 3 })
    : v.toLocaleString(undefined, { maximumFractionDigits: digits })
}

/** "p < 0.001" or "p = 0.034", never "p = 0.000". */
export function pValue(p: number, name = 'p'): string {
  return p < 0.001 ? `${name} < 0.001` : `${name} = ${p.toFixed(3)}`
}

/** "+12.3%". Without a sign of good or bad: more complaints are not good. */
export function change(v: number | null | undefined, digits = 1): string {
  return v == null ? '—' : `${v > 0 ? '+' : ''}${v.toFixed(digits)}%`
}

/** The kind of business a file was read as, the way people write it. */
export const domainName = (d: string) =>
  ({ hr: 'HR', ecommerce: 'E-commerce', saas: 'SaaS' } as Record<string, string>)[d] ??
  d.charAt(0).toUpperCase() + d.slice(1)

// Whole amounts without decimals, others with both: ₹199, ₹2.50.
const price = (hundredths: number, locale: string) =>
  (hundredths / 100)
    .toLocaleString(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 })
    .replace(/\.00$/, '')
export const inr = (paise: number) => '₹' + price(paise, 'en-IN')
export const usd = (cents: number) => '$' + price(cents, 'en-US')

/** A price, given in the currency's hundredths. */
export const money = (amount: number, currency: string) =>
  currency === 'INR' ? inr(amount) : currency === 'USD' ? usd(amount) : `${currency} ${amount / 100}`
