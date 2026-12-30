import { useEffect, useState } from 'react'
import { apiGet } from '../api/client'
import { useApp } from '../store/app'
import { num, pValue } from '../format'
import { ErrorBox, NeedData, PageHeader, Panel, Spinner } from '../components/Ui'

interface Univariate {
  column: string
  n: number
  missing_pct: number
  mean?: number
  median?: number
  std?: number
  skewness?: number
  skew_label?: string
  normality_verdict?: string
  outliers_iqr: number
  outlier_pct: number
  best_fit_dist?: string
  unique_count: number
  top_value?: string
  interpretation: string
}

interface Bivariate {
  col_a: string
  col_b: string
  test_name: string
  statistic: number
  p_value: number
  is_significant: boolean
  effect_label?: string
  interpretation: string
}

interface GroupComparison {
  numeric_col: string
  group_col: string
  n_groups: number
  test_used: string
  p_value: number
  is_significant: boolean
  effect_label?: string
  interpretation: string
}

interface Vif {
  feature: string
  vif: number
  verdict: string
  interpretation: string
}

interface TimeSeries {
  column: string
  date_col: string
  is_stationary?: boolean
  trend?: string
  seasonality?: string
  interpretation: string
}

interface EdaReport {
  n_rows: number
  n_cols: number
  univariate: Record<string, Univariate>
  /** The strongest of the pairs, and of the comparisons, that were tested. */
  correlations: Bivariate[]
  pairs_tested: number
  pairs_linked: number
  group_comparisons: GroupComparison[]
  groups_tested: number
  groups_different: number
  multicollinearity: Vif[]
  time_series: TimeSeries[]
  key_findings: string[]
  warnings: string[]
}

// p here is adjusted for every pair or comparison that was tested.
const sig = (p: number) => pValue(p, 'adjusted p')
// The server stops at 1,000: identical columns have no finite figure.
const vif = (v: number) => (v >= 1000 ? 'over 1,000' : v.toFixed(1))

/** "7 of 45 pairs of measures are linked by more than chance; the 5 strongest:" */
function counted(found: number, tested: number, what: string, does: string, shown: number) {
  if (!found) return `None of the ${tested.toLocaleString()} ${what} ${does} by more than chance.`
  const more = found > shown ? ` The ${shown} strongest:` : ''
  return `${found.toLocaleString()} of ${tested.toLocaleString()} ${what} ${does} by more than chance.${more}`
}

export default function EdaPage() {
  const dataset = useApp((s) => s.dataset)
  const [report, setReport] = useState<EdaReport | null>(null)
  const [error, setError] = useState('')
  const ds = dataset?.dataset_id

  useEffect(() => {
    if (!ds) return
    setReport(null)
    setError('')
    apiGet<EdaReport>(`/api/analytics/${ds}/eda`)
      .then(setReport)
      .catch((e) => setError(e.message))
  }, [ds])

  if (!dataset) return <NeedData />

  const linked = report?.correlations.filter((c) => c.is_significant) ?? []
  const different = report?.group_comparisons.filter((g) => g.is_significant) ?? []

  return (
    <div className="page">
      <PageHeader
        title="Deep EDA"
        subtitle="Statistical tests, distributions, VIF, group comparisons and time series"
      />
      {error && <ErrorBox message={error} />}
      {!report && !error && (
        <Spinner label="Running statistical analysis… (first run can take a moment)" />
      )}

      {report && (
        <div className="space-y-5">
          {report.key_findings.length > 0 && (
            <Panel title="Key findings">
              <ul className="space-y-1.5 text-sm text-mute">
                {report.key_findings.map((f, i) => (
                  <li key={i} className="flex gap-2">
                    <span className="text-accent">▸</span> {f}
                  </li>
                ))}
              </ul>
            </Panel>
          )}

          {report.warnings.length > 0 && (
            <ul className="space-y-1 text-xs text-mute">
              {report.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          )}

          <Panel title="Univariate analysis">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[920px] text-left text-xs">
                <thead>
                  <tr className="text-mute">
                    {['Column', 'Mean', 'Median', 'Std', 'Skew', 'Normality', 'Outliers', 'Best fit', 'Interpretation'].map(
                      (h) => (
                        <th key={h} className="px-2 py-2 whitespace-nowrap">{h}</th>
                      ),
                    )}
                  </tr>
                </thead>
                <tbody>
                  {Object.values(report.univariate).map((u) => (
                    <tr key={u.column} className="border-t border-edge/60 text-mute">
                      <td className="px-2 py-2 font-semibold text-ink">{u.column}</td>
                      <td className="px-2 py-2">{num(u.mean)}</td>
                      <td className="px-2 py-2">{num(u.median)}</td>
                      <td className="px-2 py-2">{num(u.std)}</td>
                      <td className="px-2 py-2">{u.skew_label ?? '—'}</td>
                      <td className="px-2 py-2">{u.normality_verdict ?? '—'}</td>
                      <td className="px-2 py-2">
                        {u.outliers_iqr > 0 ? (
                          <span className="text-amber">{u.outliers_iqr.toLocaleString()} ({u.outlier_pct.toFixed(1)}%)</span>
                        ) : ('0')}
                      </td>
                      <td className="px-2 py-2">{u.best_fit_dist ?? '—'}</td>
                      <td className="max-w-xs px-2 py-2">{u.interpretation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>

          {report.pairs_tested > 0 && (
            <Panel title="Relationships between measures">
              <p className="mb-3 text-xs text-mute">
                {counted(report.pairs_linked, report.pairs_tested, 'pairs of measures', 'move together', linked.length)}
              </p>
              <div className="space-y-2">
                {linked.map((c, i) => (
                  <div key={i} className="rounded-lg bg-panel2 px-3 py-2 text-xs">
                    <div className="font-semibold text-ink">
                      {c.col_a} ↔ {c.col_b}
                      <span className="ml-2 font-normal text-mute">
                        {c.test_name} · r = {c.statistic.toFixed(3)} · {sig(c.p_value)}
                        {c.effect_label && ` · ${c.effect_label} effect`}
                      </span>
                    </div>
                    <div className="mt-0.5 text-mute">{c.interpretation}</div>
                  </div>
                ))}
              </div>
            </Panel>
          )}

          {report.groups_tested > 0 && (
            <Panel title="Group comparisons">
              <p className="mb-3 text-xs text-mute">
                {counted(report.groups_different, report.groups_tested, 'comparisons between groups', 'differ', different.length)}
              </p>
              <div className="space-y-2">
                {different.map((g, i) => (
                  <div key={i} className="rounded-lg bg-panel2 px-3 py-2 text-xs">
                    <div className="font-semibold text-ink">
                      {g.numeric_col} across {g.group_col}
                      <span className="ml-2 font-normal text-mute">
                        {g.test_used} · {sig(g.p_value)}
                        {g.effect_label && ` · ${g.effect_label} effect`}
                      </span>
                    </div>
                    <div className="mt-0.5 text-mute">{g.interpretation}</div>
                  </div>
                ))}
              </div>
            </Panel>
          )}

          <div className="grid gap-5 lg:grid-cols-2">
            {report.multicollinearity.length > 0 && (
              <Panel title="Multicollinearity (VIF)">
                <div className="space-y-1.5 text-xs">
                  {report.multicollinearity.map((v) => (
                    <div key={v.feature} className="flex items-center justify-between rounded-lg bg-panel2 px-3 py-2">
                      <span className="font-semibold text-ink">{v.feature}</span>
                      <span className={
                        v.verdict === 'OK' ? 'text-teal'
                          : v.verdict === 'Moderate' ? 'text-amber' : 'text-rose'
                      }>
                        VIF {vif(v.vif)} — {v.verdict}
                      </span>
                    </div>
                  ))}
                </div>
              </Panel>
            )}
            {report.time_series.length > 0 && (
              <Panel title="Time series">
                <div className="space-y-2 text-xs">
                  {report.time_series.map((t, i) => (
                    <div key={i} className="rounded-lg bg-panel2 px-3 py-2">
                      <div className="font-semibold text-ink">
                        {t.column} <span className="font-normal text-mute">over {t.date_col}</span>
                      </div>
                      <div className="mt-0.5 text-mute">
                        Trend: {t.trend ?? '—'}
                        {t.is_stationary != null && ` · Stationary: ${t.is_stationary ? 'yes' : 'no'}`}
                        {t.seasonality && ` · ${t.seasonality}`}
                      </div>
                      <div className="mt-0.5 text-mute">{t.interpretation}</div>
                    </div>
                  ))}
                </div>
              </Panel>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
