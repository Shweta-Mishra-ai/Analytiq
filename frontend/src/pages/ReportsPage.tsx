import { useEffect, useState } from 'react'
import {
  Download as DownloadIcon,
  FileSpreadsheet,
  FileText,
  HeartPulse,
  Loader2,
  Presentation,
  type LucideIcon,
} from 'lucide-react'
import {
  apiFile,
  apiGet,
  saveFile,
  type DatasetMeta,
} from '../api/client'
import { useApp } from '../store/app'
import Delivery from '../components/Delivery'
import ReportNames, { TextField } from '../components/ReportNames'
import {
  Badge,
  Btn,
  ErrorBox,
  NeedData,
  Notice,
  PageHeader,
  Panel,
} from '../components/Ui'
import { reportCost, useAccount } from '../lib/useAccount'
import { useKept } from '../lib/useKept'
import { useSignature } from '../lib/useSignature'
import { joinAnd, reportPart } from '../lib/format'

interface HealthInsight {
  tag: string
  title: string
  body: string
  action: string
  severity: string
}

interface HealthSummary {
  domain: string
  health: {
    score: number
    grade: string
    label: string
    color: string
    missing_pct: number
    dup_pct: number
    outlier_pct: number
    rows: number
    cols: number
    // Set when one fault is bad enough to cap the grade whatever the
    // weighted score says. Without it the panel shows "D" beside a score
    // of 71 and explains neither.
    blocking_defect?: string
  }
  insights: HealthInsight[]
  executive_summary: string
  key_findings: string[]
  risks: string[]
  opportunities: string[]
  actions: string[]
}

const SEVERITY_TONE: Record<string, string> = {
  critical: 'text-rose',
  warning: 'text-amber',
  positive: 'text-teal',
  info: 'text-accent',
}

/** What a report on one dataset is asked to say. */
const BLANK = {
  title: 'Data Analysis Report',
  subtitle: '',
  client_name: '',
  confidential: false,
  include_stats: true,
  include_bi: true,
  include_ml: false,
  // Costing the avoidable events needs a number only the client has.
  // Left blank the report states the headcount and asserts no money,
  // rather than quoting a default back at them as their own figure.
  replacement_cost: '',
}

const SECTIONS = [
  ['include_stats', 'Statistical analysis'],
  ['include_bi', 'Business intelligence'],
  ['include_ml', 'ML results (if trained)'],
  ['confidential', 'Confidential banner'],
] as const

/** "1,200" is a number to whoever typed it. null if it is not one. */
function amount(text: string): number | null {
  const plain = text.replace(/[,\s]/g, '')
  if (!plain) return 0
  const n = Number(plain)
  return Number.isFinite(n) && n >= 0 ? n : null
}

type Kind = 'pdf' | 'pptx' | 'health-pdf' | 'csv' | 'excel'

function BuildButton({
  kind,
  busy,
  onClick,
  icon: Icon,
  label,
  working,
  disabled = false,
  variant,
}: {
  kind: Kind
  busy: string
  onClick: (kind: Kind) => void
  icon: LucideIcon
  label: string
  working: string
  disabled?: boolean
  variant?: 'ghost'
}) {
  const mine = busy === kind
  return (
    <Btn
      onClick={() => onClick(kind)}
      disabled={!!busy || disabled}
      variant={variant}
      className="w-full"
    >
      <span className="flex items-center justify-center gap-2">
        {mine ? (
          <Loader2 className="h-4 w-4 animate-spin" />
        ) : (
          <Icon className="h-4 w-4" />
        )}
        {mine ? working : label}
      </span>
    </Btn>
  )
}

export default function ReportsPage() {
  const dataset = useApp((s) => s.dataset)
  if (!dataset)
    return (
      <>
        <NeedData />
        {/* A report outlives the data it was made from. With nothing
            loaded there was no way to one that had been paid for. */}
        <div className="px-8 pb-8">
          <Delivery />
        </div>
      </>
    )
  // Another dataset is another client's. A page that stayed as it was
  // would put the last client's name on this one's report.
  return <ReportsOn key={dataset.dataset_id} dataset={dataset} />
}

function ReportsOn({ dataset }: { dataset: DatasetMeta }) {
  const ds = dataset.dataset_id
  const { account, reload } = useAccount()
  const [signature, sign] = useSignature(account)
  const [about, change] = useKept(
    account ? `analytiq-report:${account.username}:${ds}` : '',
    BLANK,
  )
  const [health, setHealth] = useState<HealthSummary | null>(null)
  const [healthFailed, setHealthFailed] = useState(false)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [skipped, setSkipped] = useState<string[]>([])
  // How many have been built here, so that the list below looks again.
  const [built, setBuilt] = useState(0)

  useEffect(() => {
    apiGet<HealthSummary>(`/api/reports/${ds}/health`)
      .then(setHealth)
      .catch(() => setHealthFailed(true))
  }, [ds])

  const cost = amount(about.replacement_cost)
  const { replacement_cost: _, ...said } = about
  // What the buttons ask for is what a schedule asks for.
  const settings = { ...said, ...signature, avg_salary_k: cost ?? 0 }

  const download = async (kind: Kind) => {
    setBusy(kind)
    setError('')
    setSkipped([])
    try {
      const file =
        kind === 'csv' || kind === 'excel'
          ? await apiFile(`/api/reports/${ds}/${kind}`)
          : kind === 'health-pdf'
            ? await apiFile(`/api/reports/${ds}/health-pdf`, 'POST', {
                agency_name: signature.agency_name,
                client_name: about.client_name,
              })
            : await apiFile(`/api/reports/${ds}/pdf`, 'POST', {
                ...settings,
                format: kind,
              })
      saveFile(file)
      setSkipped(file.skipped)
      if (kind !== 'csv' && kind !== 'excel') {
        setBuilt((n) => n + 1)
        reload()
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy('')
    }
  }

  return (
    <div className="page">
      <PageHeader
        title="Reports"
        subtitle="Client-ready analysis PDF, plus clean data exports"
      />
      <div className="mb-4 space-y-2 empty:hidden">
        {error && <ErrorBox message={error} />}
        {skipped.length > 0 && (
          <Notice>
            The report was built without its{' '}
            {joinAnd(skipped.map(reportPart), 9)}. Something in this data
            stopped {skipped.length === 1 ? 'that part' : 'those parts'} from
            being worked out, and the report itself does not say so.
          </Notice>
        )}
      </div>

      <Panel
        title="Names on the reports"
        subtitle="Asked for once and used on every report below, scheduled ones included."
        className="mb-5"
      >
        <ReportNames
          account={account}
          signature={signature}
          onSign={sign}
          client={about.client_name}
          onClient={(client_name) => change({ client_name })}
        />
      </Panel>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="min-w-0 space-y-5">
        <Panel title="Analysis report">
          <div className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-2">
              <TextField
                label="Report title"
                value={about.title}
                onChange={(title) => change({ title })}
              />
              <TextField
                label="Subtitle"
                value={about.subtitle}
                onChange={(subtitle) => change({ subtitle })}
                placeholder="optional"
                maxLength={200}
              />
            </div>
            {/* Only a file about people has somebody to replace. */}
            {(health?.domain === 'hr' || about.replacement_cost) && (<TextField
              label="Replacement cost per person, in thousands (optional)"
              value={about.replacement_cost}
              onChange={(replacement_cost) => change({ replacement_cost })}
              placeholder="e.g. 65"
              maxLength={20}
              numeric
              hint="Used to put a cost against the avoidable events. Left blank, the report gives the headcount and no money figure."
            />)}
            {cost === null && (
              <Notice>
                “{about.replacement_cost}” is not an amount. Write it in
                figures only, such as 65, or leave it blank.
              </Notice>
            )}
            <div className="flex flex-wrap gap-4 pt-1 text-sm text-mute">
              {SECTIONS.map(([key, label]) => (
                <label key={key} className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={about[key]}
                    onChange={(e) => change({ [key]: e.target.checked })}
                    className="accent-[#4f8ef7]"
                  />
                  {label}
                </label>
              ))}
            </div>
            <div className="flex flex-col gap-2 sm:flex-row">
              <BuildButton
                kind="pdf"
                busy={busy}
                onClick={download}
                icon={FileText}
                label="Generate report"
                working="Building… (30–60s)"
                disabled={cost === null}
              />
              <BuildButton
                kind="pptx"
                busy={busy}
                onClick={download}
                icon={Presentation}
                label="Generate deck"
                working="Building deck…"
                disabled={cost === null}
                variant="ghost"
              />
            </div>
            <p className="text-xs text-mute">
              The report carries the full evidence: cover, contents, executive
              summary, numbered exhibits with sources, benchmarks, statistics,
              annotated charts, data preparation with SQL, and a glossary. The
              deck is the same analysis for presenting — headline numbers,
              findings, where to act, and the charts. {reportCost(account)}
            </p>
          </div>
        </Panel>

        <Panel title="Data exports">
          <div className="space-y-3">
            {(
              [
                [
                  'csv',
                  DownloadIcon,
                  'text-accent',
                  'Cleaned CSV',
                  'Current active dataset as UTF-8 CSV',
                ],
                [
                  'excel',
                  FileSpreadsheet,
                  'text-teal',
                  'Excel workbook',
                  'Data sheet + numeric summary sheet',
                ],
              ] as const
            ).map(([kind, Icon, tone, label, what]) => (
              <button
                key={kind}
                onClick={() => download(kind)}
                disabled={!!busy}
                className="flex w-full items-center gap-3 rounded-xl border border-edge bg-panel2 px-4 py-3 text-left text-sm transition hover:border-accent/50"
              >
                <Icon className={`h-5 w-5 ${tone}`} />
                <div>
                  <div className="font-semibold text-ink">{label}</div>
                  <div className="text-xs text-mute">{what}</div>
                </div>
                {busy === kind && (
                  <Loader2 className="ml-auto h-4 w-4 animate-spin text-mute" />
                )}
              </button>
            ))}
          </div>
        </Panel>
        </div>

        <Panel title="Health report">
          <div className="space-y-3">
            {health ? (
              <>
                <div className="flex items-center gap-4 rounded-xl border border-edge bg-panel2 px-4 py-3">
                  <div
                    className="text-3xl font-bold"
                    style={{ color: health.health.color }}
                  >
                    {health.health.score}
                    <span className="text-base text-mute">/100</span>
                  </div>
                  <div className="min-w-0">
                    <div
                      className="text-sm font-semibold"
                      style={{ color: health.health.color }}
                    >
                      Grade {health.health.grade} — {health.health.label}
                    </div>
                    <div className="text-xs text-mute">
                      {health.health.missing_pct}% missing ·{' '}
                      {health.health.dup_pct}% duplicates ·{' '}
                      {health.health.outlier_pct}% outlier cols · domain{' '}
                      {health.domain}
                    </div>
                  </div>
                </div>

                {health.health.blocking_defect && (
                  <p className="rounded-lg border border-rose/40 bg-rose/5 px-3 py-2.5 text-xs leading-relaxed text-ink2">
                    <span className="font-semibold text-rose">
                      Why the grade is capped:{' '}
                    </span>
                    {health.health.blocking_defect}
                  </p>
                )}

                {health.executive_summary && (
                  <p className="rounded-lg border border-edge bg-panel2 px-3 py-2.5 text-xs leading-relaxed text-ink2">
                    {health.executive_summary}
                  </p>
                )}

                {/* What the generated report will actually contain — so the
                    depth is visible before spending 30s on a download. */}
                <div className="flex flex-wrap gap-1.5">
                  {(
                    [
                      ['insight', 'insights', health.insights.length, 'accent'],
                      ['finding', 'findings', health.key_findings.length, 'neutral'],
                      ['risk', 'risks', health.risks.length, 'rose'],
                      // "opportunity" does not pluralise by adding an s
                      ['opportunity', 'opportunities', health.opportunities.length, 'teal'],
                      ['action', 'actions', health.actions.length, 'amber'],
                    ] as const
                  )
                    .filter(([, , n]) => n > 0)
                    .map(([one, many, n, tone]) => (
                      <Badge key={one} tone={tone}>
                        {n} {n === 1 ? one : many}
                      </Badge>
                    ))}
                </div>

                {health.insights.length > 0 && (
                  <ul className="max-h-40 space-y-1 overflow-y-auto pr-1">
                    {health.insights.map((ins, i) => (
                      <li key={i} className="flex gap-2 text-xs">
                        <span
                          className={`shrink-0 font-semibold ${
                            SEVERITY_TONE[ins.severity] ?? 'text-mute'
                          }`}
                        >
                          {ins.tag}
                        </span>
                        <span className="truncate text-mute">{ins.title}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </>
            ) : (
              <p className="text-sm text-mute">
                {healthFailed
                  ? 'The score could not be shown just now. The report can still be built.'
                  : 'Computing data health…'}
              </p>
            )}

            <BuildButton
              kind="health-pdf"
              busy={busy}
              onClick={download}
              icon={HeartPulse}
              label="Generate health report"
              working="Building health report…"
            />
            <p className="text-xs text-mute">
              Client-ready data-health scorecard: quality grade, dataset
              summary, column-level breakdown, and business insight cards in a
              What → Why → What&nbsp;to&nbsp;do format. {reportCost(account)}
            </p>
          </div>
        </Panel>
      </div>

      {/* Where a report goes after it is built: kept, linkable, and
          able to arrive on its own. */}
      <div className="mt-5">
        <Delivery datasetId={ds} settings={settings} built={built} />
      </div>
    </div>
  )
}
