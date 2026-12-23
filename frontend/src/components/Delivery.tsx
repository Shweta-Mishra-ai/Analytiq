/**
 * Delivery — where a report goes after it is built.
 *
 * The backend gained three things the UI could not reach: a report that
 * survives the request that asked for it, a link that opens it for
 * someone with no account, and a schedule that produces one without
 * anyone asking. A capability nobody can press is not a feature, so
 * this is the surface for all three.
 *
 * The share link is the part that needs care in the wording as well as
 * the code. It widens access, so the panel says plainly what it grants,
 * when it stops working, and offers withdrawing it in the same place —
 * not buried in a settings page found after the link has already been
 * sent to the wrong address.
 */
import { useCallback, useEffect, useState } from 'react'
import {
  Ban,
  CalendarClock,
  Check,
  Clock,
  Download,
  Link2,
  Loader2,
  Mail,
  Trash2,
} from 'lucide-react'
import { apiDelete, apiFile, apiGet, apiPost, saveFile } from '../api/client'
import { Link } from 'react-router-dom'
import { joinAnd, reportPart } from '../lib/format'
import { Badge, Btn, EmptyState, ErrorBox, Notice, Panel } from './Ui'

interface Artifact {
  artifact_id: string
  dataset_id: string
  kind: string
  format: string
  filename: string
  title: string
  size_bytes: number
  created_at: number
  expires_at: number
  /** The file it was made from, by name. It outlives the dataset. */
  dataset?: string
  client?: string
  /** Parts it had to be built without. */
  skipped?: string[]
  shared: boolean
  share_views: number
  shares_revoked: boolean
}

interface Schedule {
  schedule_id: string
  dataset_id: string
  dataset?: string
  kind: string
  cadence: string
  hour: number
  /** Whose clock the hour is on. Empty is the server's. */
  timezone?: string
  recipients: string[]
  enabled: boolean
  /** What its reports say on them. */
  title?: string
  client?: string
  agency_name?: string
  /** Why the plan is holding it back, or empty if it is not. */
  paused?: string
  last_run_at: number
  last_status: string
  last_artifact_id: string
  next_run_at: number
}

/** What the page's own buttons ask of a report. */
export interface ReportSettings {
  title: string
  client_name: string
  agency_name: string
  [setting: string]: unknown
}

const KIND_LABEL: Record<string, string> = {
  report: 'Analysis report',
  'health-report': 'Health report',
  deck: 'Deck',
}

/** The day is part of the promise. "Every week" left people to find out
 *  which one. */
const CADENCE_LABEL: Record<string, string> = {
  daily: 'every day',
  weekly: 'every Monday',
  monthly: 'on the 1st of the month',
}

/** How many reports are listed before the rest have to be asked for. */
const FIRST = 10

/** Where this browser is: whose seven o'clock a schedule means. */
const HERE = Intl.DateTimeFormat().resolvedOptions().timeZone

function clockOf(s: Schedule): string {
  const at = `${String(s.hour).padStart(2, '0')}:00`
  if (s.timezone === HERE) return at
  return `${at} (${s.timezone || 'server time'})`
}

/** "in 3 days" / "2 hours ago" — a bare timestamp makes the reader do
 *  arithmetic to answer the only question they have. */
function when(epochSeconds: number): string {
  if (!epochSeconds) return '—'
  const seconds = epochSeconds - Date.now() / 1000
  const ahead = seconds > 0
  const abs = Math.abs(seconds)
  const [n, unit] =
    abs < 90 ? [Math.round(abs), 'second']
    : abs < 5400 ? [Math.round(abs / 60), 'minute']
    : abs < 172800 ? [Math.round(abs / 3600), 'hour']
    : [Math.round(abs / 86400), 'day']
  const plural = `${n} ${unit}${n === 1 ? '' : 's'}`
  return ahead ? `in ${plural}` : `${plural} ago`
}

function size(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

/** "“FY24 Review” for Acme, by Mishra & Co": whichever of it is said. */
function carries(s: { title?: string; client?: string; agency_name?: string }) {
  return [
    s.title?.trim() && `“${s.title.trim()}”`,
    s.client?.trim() && `for ${s.client.trim()}`,
    s.agency_name?.trim() && `by ${s.agency_name.trim()}`,
  ]
    .filter(Boolean)
    .join(' ')
}

/** What a schedule set up now would put on its reports, in words. */
function willSay(kind: string, settings?: ReportSettings): string {
  const names = {
    client: settings?.client_name,
    agency_name: settings?.agency_name,
  }
  const said = carries(
    kind === 'report' ? { title: settings?.title, ...names } : names,
  )
  if (!said) return 'No names are filled in above, so its reports carry none.'
  return `Its reports will be ${said}, as filled in above. Changing that later does not change a schedule already set up.`
}

/**
 * With a dataset, the reports made from it and the schedules on it, and
 * the others one click away. Without one, everything there is: a report
 * outlives the data it was made from, and has to be reachable when that
 * is gone.
 */
export default function Delivery({
  datasetId = '',
  settings,
  built = 0,
}: {
  datasetId?: string
  /** What a schedule set up here will ask for. */
  settings?: ReportSettings
  /** Goes up when a report has been built, to look again. */
  built?: number
}) {
  const [artifacts, setArtifacts] = useState<Artifact[] | null>(null)
  const [schedules, setSchedules] = useState<Schedule[]>([])
  // Why this server cannot email anybody, or empty if it can.
  const [cannotEmail, setCannotEmail] = useState('')
  const [busy, setBusy] = useState('')
  // What went wrong, and which half of the panel it belongs to. Shown at
  // the top, a refused schedule was off the screen of whoever was at the
  // bottom pressing the button.
  const [error, setError] = useState({ about: '', message: '' })
  // The minted link, kept beside the report it belongs to so it is
  // obvious which one is on the clipboard.
  const [link, setLink] = useState<{ id: string; url: string; expires: number } | null>(null)
  const [copied, setCopied] = useState(false)

  const [everything, setEverything] = useState(!datasetId)
  const [wanted, setWanted] = useState('')
  const [atMost, setAtMost] = useState(FIRST)

  const [cadence, setCadence] = useState('weekly')
  const [kind, setKind] = useState('health-report')
  const [hour, setHour] = useState(7)
  const [recipients, setRecipients] = useState('')

  const load = useCallback(async () => {
    try {
      const [a, s] = await Promise.all([
        apiGet<{ artifacts: Artifact[] }>('/api/artifacts'),
        apiGet<{ schedules: Schedule[]; cannot_email?: string }>(
          '/api/schedules',
        ),
      ])
      // Defensive against a response that is not the shape expected —
      // a proxy error page, a partial deploy. A delivery panel that
      // throws takes the whole Reports page down with it, and the
      // report the user came for is the thing they lose.
      setArtifacts(Array.isArray(a?.artifacts) ? a.artifacts : [])
      setSchedules(Array.isArray(s?.schedules) ? s.schedules : [])
      setCannotEmail(s?.cannot_email ?? '')
    } catch (e) {
      setError({
        about: 'reports',
        message: e instanceof Error ? e.message : String(e),
      })
      setArtifacts((before) => before ?? [])
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load, built])

  const act = async (tag: string, fn: () => Promise<unknown>) => {
    setBusy(tag)
    setError({ about: '', message: '' })
    try {
      await fn()
      await load()
    } catch (e) {
      setError({
        about: tag.startsWith('sched') ? 'schedules' : 'reports',
        message: e instanceof Error ? e.message : String(e),
      })
    } finally {
      setBusy('')
    }
  }

  const download = (art: Artifact) =>
    act(`get:${art.artifact_id}`, async () => {
      const { blob } = await apiFile(
        `/api/artifacts/${art.artifact_id}/download`,
      )
      saveFile({ blob, filename: art.filename })
    })

  const share = (art: Artifact) =>
    act(`share:${art.artifact_id}`, async () => {
      const res = await apiPost<{ url: string; expires_at: number }>(
        `/api/artifacts/${art.artifact_id}/share`,
        { ttl_days: 7 },
      )
      setLink({ id: art.artifact_id, url: res.url, expires: res.expires_at })
      setCopied(false)
    })

  const revoke = (art: Artifact) =>
    act(`revoke:${art.artifact_id}`, async () => {
      await apiDelete(`/api/artifacts/${art.artifact_id}/share`)
      setLink((cur) => (cur?.id === art.artifact_id ? null : cur))
    })

  const copy = async (url: string) => {
    try {
      await navigator.clipboard.writeText(url)
      setCopied(true)
    } catch {
      // A browser that refuses the clipboard is not an error worth
      // showing — the link is on screen and selectable.
      setCopied(false)
    }
  }

  const addSchedule = () =>
    act('schedule', async () => {
      await apiPost('/api/schedules', {
        dataset_id: datasetId,
        kind,
        cadence,
        hour,
        timezone: HERE,
        recipients: recipients
          .split(',')
          .map((r) => r.trim())
          .filter(Boolean),
        params: settings ?? {},
      })
      setRecipients('')
    })

  const inView = <T extends { dataset_id: string }>(all: T[]) =>
    everything ? all : all.filter((x) => x.dataset_id === datasetId)
  const all = artifacts ?? []
  const here = inView(all)
  const elsewhere = all.length - inView(all).length
  const find = wanted.trim().toLowerCase()
  const found = here.filter((art) =>
    [art.title, art.client, art.dataset, art.filename].some((x) =>
      x?.toLowerCase().includes(find),
    ),
  )
  const shownSchedules = inView(schedules)

  // Nothing is loaded and nothing has been made: there is nothing here to
  // say that the page above does not.
  if (!datasetId && !error.message && !all.length && !schedules.length)
    return null

  const input =
    'rounded-lg border border-edge bg-panel2 px-3 py-2 text-sm text-ink placeholder:text-mute focus:border-accent focus:outline-none'

  return (
    <>
      {error.about === 'reports' && (
        <div className="mb-4">
          <ErrorBox message={error.message} />
        </div>
      )}

      <Panel
        title="Reports you have built"
        subtitle="Kept for 30 days, or for as long as a link to one works, then removed. A report is a photograph of the data at a moment, and an old one misleads."
        right={
          datasetId && (elsewhere > 0 || everything) ? (
            <Btn
              size="sm"
              variant="ghost"
              onClick={() => {
                setEverything((x) => !x)
                setAtMost(FIRST)
              }}
            >
              {everything ? 'Only this dataset' : `Show all ${all.length}`}
            </Btn>
          ) : undefined
        }
      >
        {here.length > FIRST && (
          <input
            type="search"
            aria-label="Find a report"
            placeholder="Find by client, title or file…"
            value={wanted}
            onChange={(e) => setWanted(e.target.value)}
            className={`mb-3 w-full ${input}`}
          />
        )}
        {artifacts === null ? (
          <p className="text-sm text-mute">Loading…</p>
        ) : here.length === 0 ? (
          <EmptyState
            title="Nothing built yet"
            hint="Generate a report above and it will be kept here, ready to download again or send to someone without an account."
            icon={<Clock className="h-6 w-6" />}
          />
        ) : found.length === 0 ? (
          <p className="text-sm text-mute">
            No report here matches “{wanted.trim()}”.
          </p>
        ) : (
          <ul className="space-y-2">
            {found.slice(0, atMost).map((art) => (
              <li
                key={art.artifact_id}
                className="rounded-xl border border-edge bg-panel2 px-4 py-3"
              >
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
                  <span className="text-sm font-semibold text-ink">
                    {art.title || KIND_LABEL[art.kind] || art.kind}
                    {art.client && (
                      <span className="font-normal text-ink2">
                        {' '}
                        for {art.client}
                      </span>
                    )}
                  </span>
                  <Badge>{art.format.toUpperCase()}</Badge>
                  {art.shares_revoked ? (
                    <Badge tone="rose">link withdrawn</Badge>
                  ) : art.shared ? (
                    <Badge tone="teal">
                      shared · {art.share_views} {art.share_views === 1 ? 'view' : 'views'}
                    </Badge>
                  ) : null}
                  <span className="ml-auto text-xs text-mute">
                    {everything && art.dataset && `${art.dataset} · `}
                    {size(art.size_bytes)} · built {when(art.created_at)} ·
                    removed {when(art.expires_at)}
                  </span>
                </div>
                {!!art.skipped?.length && (
                  <p className="mt-1 text-[11px] text-amber">
                    Built without its {joinAnd(art.skipped.map(reportPart), 9)}.
                  </p>
                )}

                <div className="mt-2.5 flex flex-wrap gap-2">
                  <Btn
                    size="sm"
                    variant="subtle"
                    onClick={() => download(art)}
                    disabled={!!busy}
                  >
                    <span className="flex items-center gap-1.5">
                      {busy === `get:${art.artifact_id}` ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Download className="h-3.5 w-3.5" />
                      )}
                      Download
                    </span>
                  </Btn>
                  <Btn
                    size="sm"
                    variant="ghost"
                    onClick={() => share(art)}
                    disabled={!!busy}
                  >
                    <span className="flex items-center gap-1.5">
                      <Link2 className="h-3.5 w-3.5" />
                      {art.shared && !art.shares_revoked ? 'New link' : 'Get a link'}
                    </span>
                  </Btn>
                  {art.shared && !art.shares_revoked && (
                    <Btn
                      size="sm"
                      variant="ghost"
                      onClick={() => revoke(art)}
                      disabled={!!busy}
                    >
                      <span className="flex items-center gap-1.5">
                        <Ban className="h-3.5 w-3.5" />
                        Withdraw
                      </span>
                    </Btn>
                  )}
                  <Btn
                    size="sm"
                    variant="ghost"
                    onClick={() =>
                      act(`del:${art.artifact_id}`, () =>
                        apiDelete(`/api/artifacts/${art.artifact_id}`),
                      )
                    }
                    disabled={!!busy}
                  >
                    <span className="flex items-center gap-1.5">
                      <Trash2 className="h-3.5 w-3.5" />
                      Delete
                    </span>
                  </Btn>
                </div>

                {link?.id === art.artifact_id && (
                  <div className="mt-3 rounded-lg border border-teal/30 bg-teal/[0.06] px-3 py-2.5">
                    <div className="flex items-center gap-2">
                      <code className="min-w-0 flex-1 truncate text-xs text-ink2">
                        {link.url}
                      </code>
                      <Btn size="sm" variant="subtle" onClick={() => copy(link.url)}>
                        <span className="flex items-center gap-1.5">
                          {copied ? (
                            <Check className="h-3.5 w-3.5" />
                          ) : (
                            <Link2 className="h-3.5 w-3.5" />
                          )}
                          {copied ? 'Copied' : 'Copy'}
                        </span>
                      </Btn>
                    </div>
                    <p className="mt-1.5 text-[11px] leading-relaxed text-mute">
                      Opens this one report for anyone who has the link, with
                      no sign-in — and grants nothing else: not your data, not
                      your other reports. It stops working{' '}
                      {when(link.expires)}, and you can withdraw it before
                      then.
                    </p>
                  </div>
                )}
              </li>
            ))}
          </ul>
        )}
        {found.length > atMost && (
          <div className="mt-3 text-center">
            <Btn
              size="sm"
              variant="ghost"
              onClick={() => setAtMost((n) => n + 5 * FIRST)}
            >
              Show more ({found.length - atMost} left)
            </Btn>
          </div>
        )}
      </Panel>

      {(datasetId || shownSchedules.length > 0) && (
        <Panel
          title={datasetId ? 'Send it on a schedule' : 'Scheduled reports'}
          subtitle="A report that arrives on its own, without anyone opening the app."
          className="mt-5"
        >
          {error.about === 'schedules' && (
            <div className="mb-4">
              <ErrorBox message={error.message} />
            </div>
          )}
          {shownSchedules.length > 0 && (
            <ul className="mb-4 space-y-2">
              {shownSchedules.map((s) => (
                <li
                  key={s.schedule_id}
                  className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-xl border border-edge bg-panel2 px-4 py-3"
                >
                  <CalendarClock className="h-4 w-4 shrink-0 text-accent" />
                  <span className="text-sm text-ink">
                    {KIND_LABEL[s.kind] ?? s.kind},{' '}
                    {CADENCE_LABEL[s.cadence] ?? s.cadence} at {clockOf(s)}
                  </span>
                  {s.recipients.length > 0 ? (
                    <Badge tone="teal">
                      <span className="flex items-center gap-1">
                        <Mail className="h-3 w-3" />
                        {s.recipients.join(', ')}
                      </span>
                    </Badge>
                  ) : (
                    <Badge>waits here</Badge>
                  )}
                  <span className="ml-auto text-xs text-mute">
                    {s.paused
                      ? 'paused'
                      : // Late, and made as soon as the server gets to it.
                        s.next_run_at * 1000 < Date.now() + 60_000
                        ? 'next in a few minutes'
                        : `next ${when(s.next_run_at)}`}
                    {s.last_status && ` · last: ${s.last_status}`}
                  </span>
                  <Btn
                    size="sm"
                    variant="ghost"
                    disabled={!!busy}
                    onClick={() =>
                      act(`sched:${s.schedule_id}`, () =>
                        apiDelete(`/api/schedules/${s.schedule_id}`),
                      )
                    }
                  >
                    Remove
                  </Btn>
                  {(carries(s) || (everything && s.dataset)) && (
                    <p className="w-full text-xs text-mute">
                      {[everything && s.dataset, carries(s)]
                        .filter(Boolean)
                        .join(' · ')}
                    </p>
                  )}
                  {s.paused && (
                    <div className="w-full pt-1">
                      <Notice>
                        {s.paused}{' '}
                        <Link
                          to="/account"
                          className="font-semibold text-accent hover:underline"
                        >
                          See plans
                        </Link>
                      </Notice>
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}

          {datasetId && (
            <>
              <div className="flex flex-wrap items-end gap-3">
                <div>
                  <label className="mb-1 block text-xs text-mute" htmlFor="sched-kind">
                    Report
                  </label>
                  <select
                    id="sched-kind"
                    value={kind}
                    onChange={(e) => setKind(e.target.value)}
                    className={input}
                  >
                    <option value="health-report">Health report</option>
                    <option value="report">Analysis report</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs text-mute" htmlFor="sched-cadence">
                    How often
                  </label>
                  <select
                    id="sched-cadence"
                    value={cadence}
                    onChange={(e) => setCadence(e.target.value)}
                    className={input}
                  >
                    <option value="daily">Every day</option>
                    <option value="weekly">Every Monday</option>
                    <option value="monthly">On the 1st of the month</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs text-mute" htmlFor="sched-hour">
                    At
                  </label>
                  <select
                    id="sched-hour"
                    value={hour}
                    onChange={(e) => setHour(Number(e.target.value))}
                    className={input}
                  >
                    {Array.from({ length: 24 }, (_, h) => (
                      <option key={h} value={h}>
                        {String(h).padStart(2, '0')}:00
                      </option>
                    ))}
                  </select>
                </div>
                <div className="min-w-[14rem] flex-1">
                  <label className="mb-1 block text-xs text-mute" htmlFor="sched-to">
                    Email it to (optional, comma separated)
                  </label>
                  <input
                    id="sched-to"
                    value={recipients}
                    onChange={(e) => setRecipients(e.target.value)}
                    placeholder="cfo@client.com"
                    className={`w-full ${input}`}
                  />
                </div>
                <Btn onClick={addSchedule} disabled={!!busy}>
                  {busy === 'schedule' ? 'Adding…' : 'Add schedule'}
                </Btn>
              </div>
              <p className="mt-2 text-xs text-mute">
                {willSay(kind, settings)}{' '}
                {cannotEmail
                  ? `Reports cannot be emailed yet: ${cannotEmail}. They are still built on time and wait here for you.`
                  : 'Left without an address, the report is still built on time and waits here for you.'}
              </p>
            </>
          )}
        </Panel>
      )}
    </>
  )
}
