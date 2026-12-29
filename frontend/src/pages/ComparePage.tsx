import { useEffect, useState } from 'react'
import { GitCompare } from 'lucide-react'
import { Link } from 'react-router-dom'
import { apiGet, apiPost, type DatasetMeta } from '../api/client'
import { useApp } from '../store/app'
import { Btn, ErrorBox, NeedData, PageHeader, Panel, Spinner } from '../components/Ui'
import * as fmt from '../lib/format'

interface SchemaDiff {
  added_columns: string[]
  removed_columns: string[]
  common_columns: string[]
  dtype_changes: Record<string, string>
}

interface ColumnComparison {
  column: string
  dtype: string
  mean_a: number | null
  mean_b: number | null
  median_a: number | null
  median_b: number | null
  pct_change_mean: number | null
  missing_pct_a: number
  missing_pct_b: number
  is_significant: boolean | null
  p_value: number | null
  test_used: string | null
  verdict: string
  top_category_a: string | null
  top_category_b: string | null
  category_shift_detected: boolean | null
}

interface ComparisonReport {
  label_a: string
  label_b: string
  n_rows_a: number
  n_rows_b: number
  row_delta_pct: number
  dup_pct_a: number
  dup_pct_b: number
  schema_diff: SchemaDiff
  column_comparisons: ColumnComparison[]
  most_changed: ColumnComparison[]
  significant_changes: ColumnComparison[]
  summary: string
  warnings: string[]
}

interface Period {
  key: string
  label: string
  earlier: string
  later: string
  rows_earlier: number
  rows_later: number
}

const field =
  'w-full rounded-lg border border-edge bg-panel2 px-3 py-2 text-sm text-ink'

const pct = (v: number | null) =>
  v == null ? '—' : `${v >= 0 ? '+' : ''}${v.toFixed(1)}%`

export default function ComparePage() {
  const dataset = useApp((s) => s.dataset)
  if (!dataset) return <NeedData />
  return (
    <div className="page">
      <PageHeader
        title="Compare"
        subtitle="This period against the last: what moved, and whether it's real"
      />
      {/* A new page for a new dataset, so nothing of the last one stays. */}
      <div key={dataset.dataset_id} className="space-y-8">
        <WithinThisFile ds={dataset.dataset_id} />
        <AgainstAnother ds={dataset.dataset_id} filename={dataset.filename} />
      </div>
    </div>
  )
}

/** This file's latest stretch against the one before it. Opens on an
 *  answer: with one upload the page used to be a single sentence. */
function WithinThisFile({ ds }: { ds: string }) {
  const [periods, setPeriods] = useState<Period[] | null>(null)
  const [dated, setDated] = useState<string | null>(null)
  const [key, setKey] = useState('')
  const [report, setReport] = useState<ComparisonReport | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let live = true
    apiGet<{ date_column: string | null; periods: Period[] }>(
      `/api/analytics/${ds}/compare/periods`,
    )
      .then((r) => {
        if (!live) return
        setPeriods(r.periods)
        setDated(r.date_column)
        setKey(r.periods[0]?.key ?? '')
      })
      .catch((e) => live && setError(e.message))
    return () => {
      live = false
    }
  }, [ds])

  useEffect(() => {
    if (!key) return
    let live = true
    setReport(null)
    setError('')
    apiGet<ComparisonReport>(
      `/api/analytics/${ds}/compare/period?key=${encodeURIComponent(key)}`,
    )
      .then((r) => live && setReport(r))
      .catch((e) => live && setError(e.message))
    return () => {
      live = false
    }
  }, [ds, key])

  const chosen = periods?.find((p) => p.key === key)
  return (
    <section className="space-y-5">
      <Panel title="Inside this file">
        {periods === null && !error && <Spinner label="Reading the dates…" />}
        {periods?.length === 0 && (
          <p className="text-sm text-mute">
            {dated
              ? `${fmt.label(dated)} does not cover enough time, or enough rows, to hold two periods worth comparing.`
              : 'There is no date column here, so this file cannot be split into an earlier and a later period.'}{' '}
            It can still be compared with another file below.
          </p>
        )}
        {!!periods?.length && (
          <>
            <label className="block max-w-md">
              <span className="mb-1 block text-xs text-mute">Compare</span>
              <select
                value={key}
                onChange={(e) => setKey(e.target.value)}
                className={field}
              >
                {periods.map((p) => (
                  <option key={p.key} value={p.key}>
                    {p.label}
                  </option>
                ))}
              </select>
            </label>
            {chosen && (
              <p className="mt-2 text-xs text-mute">
                {chosen.later} against {chosen.earlier}, by{' '}
                {fmt.label(dated)}. Counted back from the last date in the
                file.
              </p>
            )}
          </>
        )}
        {error && <ErrorBox message={error} />}
      </Panel>
      {key && !report && !error && <Spinner label="Comparing the two periods…" />}
      {report && <Report report={report} />}
    </section>
  )
}

function AgainstAnother({ ds, filename }: { ds: string; filename: string }) {
  const [others, setOthers] = useState<DatasetMeta[] | null>(null)
  const [otherId, setOtherId] = useState('')
  const [labelNow, setLabelNow] = useState('Current')
  const [labelBefore, setLabelBefore] = useState('Earlier')
  const [report, setReport] = useState<ComparisonReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let live = true
    apiGet<{ datasets: DatasetMeta[] }>('/api/datasets')
      .then((r) => {
        if (!live) return
        const rest = r.datasets.filter((d) => d.dataset_id !== ds)
        setOthers(rest)
        setOtherId(rest[0]?.dataset_id ?? '')
      })
      .catch((e) => live && setError(e.message))
    return () => {
      live = false
    }
  }, [ds])

  const run = async () => {
    setBusy(true)
    setError('')
    setReport(null)
    try {
      // From the earlier file to this one. Asked the other way round,
      // which it was, a quarter that grew by a tenth read "-9%".
      setReport(
        await apiPost<ComparisonReport>(`/api/analytics/${otherId}/compare`, {
          other_dataset_id: ds,
          label_a: labelBefore,
          label_b: labelNow,
        }),
      )
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="space-y-5">
      <Panel title="Against another file">
        {others?.length === 0 && (
          <p className="text-sm text-mute">
            This is your only file. Upload another with the same columns, last
            quarter&apos;s export for example, and it can be chosen here.{' '}
            <Link to="/" className="font-semibold text-accent hover:underline">
              Upload a file
            </Link>
          </p>
        )}
        {!!others?.length && (
          <div className="flex flex-wrap items-end gap-3">
            <label className="min-w-0 basis-56">
              <span className="mb-1 block text-xs text-mute">Earlier file</span>
              <select
                value={otherId}
                onChange={(e) => setOtherId(e.target.value)}
                className={field}
              >
                {others.map((d) => (
                  <option key={d.dataset_id} value={d.dataset_id}>
                    {d.filename} ({d.rows.toLocaleString()} rows)
                  </option>
                ))}
              </select>
            </label>
            <label className="basis-40">
              <span className="mb-1 block text-xs text-mute">Call it</span>
              <input
                value={labelBefore}
                maxLength={40}
                onChange={(e) => setLabelBefore(e.target.value)}
                className={field}
              />
            </label>
            <label className="min-w-0 basis-40">
              <span className="mb-1 block truncate text-xs text-mute">
                Call {filename}
              </span>
              <input
                value={labelNow}
                maxLength={40}
                onChange={(e) => setLabelNow(e.target.value)}
                className={field}
              />
            </label>
            <Btn onClick={run} disabled={busy || !otherId}>
              <GitCompare className="h-4 w-4" /> Compare
            </Btn>
          </div>
        )}
        {error && (
          <div className="mt-3">
            <ErrorBox message={error} />
          </div>
        )}
      </Panel>
      {busy && <Spinner label="Comparing the two files…" />}
      {report && !busy && <Report report={report} />}
    </section>
  )
}

function Report({ report }: { report: ComparisonReport }) {
  // It listed numbers only, so a mix of regions that had changed
  // completely was counted above the table and missing from it.
  const rows = [...report.column_comparisons]
    .sort(
      (a, b) =>
        Number(!!b.is_significant) - Number(!!a.is_significant) ||
        Math.abs(b.pct_change_mean ?? 0) - Math.abs(a.pct_change_mean ?? 0),
    )
    .slice(0, 15)
  return (
    <div className="space-y-5">
      <Panel>
        <p className="text-sm text-ink">{report.summary}</p>
      </Panel>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat
          label={`${report.label_a} rows`}
          value={report.n_rows_a.toLocaleString()}
        />
        <Stat
          label={`${report.label_b} rows`}
          value={report.n_rows_b.toLocaleString()}
        />
        <Stat
          label="Row change"
          value={pct(report.row_delta_pct)}
          tone={report.row_delta_pct >= 0 ? 'teal' : 'rose'}
        />
        <Stat
          label="Significant shifts"
          value={String(report.significant_changes.length)}
          tone={report.significant_changes.length > 0 ? 'amber' : 'teal'}
        />
      </div>

      {(report.schema_diff.added_columns.length > 0 ||
        report.schema_diff.removed_columns.length > 0 ||
        Object.keys(report.schema_diff.dtype_changes).length > 0) && (
        <Panel title="Schema changes">
          <div className="space-y-2 text-xs">
            {report.schema_diff.added_columns.length > 0 && (
              <div>
                <span className="font-semibold text-teal">Added: </span>
                <span className="text-mute">
                  {report.schema_diff.added_columns.join(', ')}
                </span>
              </div>
            )}
            {report.schema_diff.removed_columns.length > 0 && (
              <div>
                <span className="font-semibold text-rose">Removed: </span>
                <span className="text-mute">
                  {report.schema_diff.removed_columns.join(', ')}
                </span>
              </div>
            )}
            {Object.entries(report.schema_diff.dtype_changes).map(
              ([col, change]) => (
                <div key={col}>
                  <span className="font-semibold text-amber">
                    Type changed:{' '}
                  </span>
                  <span className="text-mute">
                    {col} — {change}
                  </span>
                </div>
              ),
            )}
          </div>
        </Panel>
      )}

      {rows.length > 0 && (
        <Panel
          title="Column by column"
          subtitle="Averages for numbers, the most common value for the rest. The changes that are real come first."
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="text-mute">
                  {['Column', report.label_a, report.label_b, 'Change',
                    'Significant?', 'Verdict'].map((h) => (
                    <th key={h} className="px-2 py-2 whitespace-nowrap">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((c) => (
                  <tr key={c.column} className="border-t border-edge/60 align-top">
                    <td className="px-2 py-2 font-semibold text-ink">
                      {fmt.label(c.column)}
                    </td>
                    <td className="px-2 py-2 text-mute">
                      {c.mean_a != null
                        ? c.mean_a.toLocaleString(undefined, {
                            maximumFractionDigits: 2,
                          })
                        : (c.top_category_a ?? '—')}
                    </td>
                    <td className="px-2 py-2 text-mute">
                      {c.mean_b != null
                        ? c.mean_b.toLocaleString(undefined, {
                            maximumFractionDigits: 2,
                          })
                        : (c.top_category_b ?? '—')}
                    </td>
                    <td
                      className={`px-2 py-2 font-semibold ${
                        c.pct_change_mean == null
                          ? 'text-mute'
                          : c.pct_change_mean >= 0
                            ? 'text-teal'
                            : 'text-rose'
                      }`}
                    >
                      {pct(c.pct_change_mean)}
                    </td>
                    <td className="px-2 py-2">
                      {c.is_significant == null ? (
                        <span className="text-mute">—</span>
                      ) : c.is_significant ? (
                        <span className="text-teal">
                          yes{c.p_value != null && ` (p=${c.p_value.toFixed(3)})`}
                        </span>
                      ) : (
                        <span className="text-mute">no</span>
                      )}
                    </td>
                    <td className="min-w-64 px-2 py-2 text-mute">{c.verdict}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      {report.warnings.length > 0 && (
        <Panel title="Notes">
          <ul className="space-y-1 text-xs text-amber">
            {report.warnings.map((w, i) => (
              <li key={i}>⚠ {w}</li>
            ))}
          </ul>
        </Panel>
      )}
    </div>
  )
}

function Stat({
  label,
  value,
  tone = 'ink',
}: {
  label: string
  value: string
  tone?: 'ink' | 'teal' | 'amber' | 'rose'
}) {
  const tones = {
    ink: 'text-ink',
    teal: 'text-teal',
    amber: 'text-amber',
    rose: 'text-rose',
  }
  return (
    <Panel>
      <div className="text-xs text-mute uppercase">{label}</div>
      <div className={`text-xl font-bold ${tones[tone]}`}>{value}</div>
    </Panel>
  )
}
