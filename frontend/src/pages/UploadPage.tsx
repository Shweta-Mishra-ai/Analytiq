import { useCallback, useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { UploadCloud, Trash2, FileSpreadsheet, ScanText, FileVideo } from 'lucide-react'
import {
  apiDelete,
  apiGet,
  apiPost,
  apiUpload,
  type DatasetMeta,
  type TableData,
} from '../api/client'
import { useApp } from '../store/app'
import { aiCost, chosen, tooLarge, useAccount } from '../lib/useAccount'
import WarehouseSource from '../components/WarehouseSource'
import DataTable from '../components/DataTable'
import { Btn, ErrorBox, PageHeader, Panel, Spinner } from '../components/Ui'
import { day } from '../lib/format'

/** Near enough to its last day for the date to stand out. */
const SOON_MS = 7 * 86_400_000

/** What the page says it does, with the limits that apply to whoever is
 *  reading it. It told every account "up to 200 MB". */
function subtitle(takes?: { file_mb: number; rows: number }): string {
  const most = takes
    ? ` up to ${takes.file_mb.toLocaleString()} MB and ${takes.rows.toLocaleString()} rows`
    : ''
  return `CSV, Excel (multi-sheet) or JSON${most} — or let AI extract a table from a photo or video`
}

export default function UploadPage() {
  const nav = useNavigate()
  const { dataset, setDataset } = useApp()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [preview, setPreview] = useState<TableData | null>(null)
  const [recent, setRecent] = useState<DatasetMeta[]>([])
  const [dragOver, setDragOver] = useState(false)
  const [extracting, setExtracting] = useState(false)
  const [extractingVideo, setExtractingVideo] = useState(false)
  const { account, reload } = useAccount()
  const takes = account?.accepts

  const [turning, setTurning] = useState(false)
  const order = Object.values(dataset?.date_order ?? {})[0]
  const other = order === 'day' ? 'month' : 'day'

  const readDates = async (as: 'day' | 'month') => {
    if (!dataset) return
    setTurning(true)
    setError('')
    try {
      const res = await apiPost<{ meta: DatasetMeta; preview: TableData }>(
        `/api/datasets/${dataset.dataset_id}/dates`,
        { order: as },
      )
      setDataset(res.meta)
      setPreview(res.preview)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not change how the dates are read.')
    } finally {
      setTurning(false)
    }
  }

  const refresh = useCallback(() => {
    apiGet<{ datasets: DatasetMeta[] }>('/api/datasets')
      .then((r) => setRecent(r.datasets))
      // Swallowed, this rendered an empty "Recent datasets" panel, and
      // a user with datasets could not tell it apart from a user with
      // none. On the first page of the app that reads as data loss.
      .catch((e) =>
        setError(
          e instanceof Error
            ? `Could not list your datasets: ${e.message}`
            : 'Could not list your datasets.',
        ),
      )
  }, [])
  useEffect(refresh, [refresh])

  useEffect(() => {
    if (dataset)
      apiGet<TableData>(`/api/datasets/${dataset.dataset_id}/preview?rows=50`)
        .then(setPreview)
        .catch(() => setPreview(null))
  }, [dataset])

  /** Whether this file is worth sending. If not, the page says why. */
  const canSend = (file: File, media = false): boolean => {
    const why = tooLarge(file, account, media)
    setError(why)
    return !why
  }

  const doUpload = async (file?: File) => {
    if (!file || !canSend(file)) return
    setBusy(true)
    try {
      const r = await apiUpload<{ meta: DatasetMeta; preview: TableData }>(
        '/api/datasets/upload',
        file,
      )
      setDataset(r.meta)
      setPreview(r.preview)
      refresh()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const doExtract = async (file?: File) => {
    if (!file || !canSend(file, true)) return
    setExtracting(true)
    try {
      const r = await apiUpload<{ meta: DatasetMeta; preview: TableData }>(
        '/api/datasets/extract-from-image',
        file,
      )
      setDataset(r.meta)
      setPreview(r.preview)
      refresh()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setExtracting(false)
      reload()
    }
  }

  const doExtractVideo = async (file?: File) => {
    if (!file || !canSend(file, true)) return
    setExtractingVideo(true)
    try {
      const r = await apiUpload<{ meta: DatasetMeta; preview: TableData }>(
        '/api/datasets/extract-from-video',
        file,
      )
      setDataset(r.meta)
      setPreview(r.preview)
      refresh()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setExtractingVideo(false)
      reload()
    }
  }

  const remove = async (m: DatasetMeta) => {
    // One tap on a phone, next to the name you meant to open, and the
    // client's data was gone.
    if (
      !window.confirm(
        `Delete “${m.filename}”? Any scheduled reports on it stop too. Reports already built from it stay on the Reports page until they expire. This cannot be undone.`,
      )
    )
      return
    setError('')
    try {
      await apiDelete(`/api/datasets/${m.dataset_id}`)
      if (dataset?.dataset_id === m.dataset_id) setDataset(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
    refresh()
  }

  return (
    <div className="page">
      <PageHeader
        title="Data Upload"
        subtitle={subtitle(takes)}
      />
      {error && (
        <div className="mb-4">
          <ErrorBox message={error} />
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-3">
        <label
          onDragOver={(e) => {
            e.preventDefault()
            setDragOver(true)
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragOver(false)
            void doUpload(e.dataTransfer.files[0])
          }}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed py-14 transition ${
            dragOver
              ? 'border-accent bg-accent/10'
              : 'border-edge bg-panel hover:border-accent/50'
          }`}
        >
          <UploadCloud className="h-10 w-10 text-accent" />
          <p className="mt-3 text-sm text-ink">
            Drop your file here or <span className="text-accent">browse</span>
          </p>
          <p className="mt-1 text-xs text-mute">.csv · .xlsx · .xls · .json</p>
          <input
            type="file"
            accept=".csv,.xlsx,.xls,.json"
            className="hidden"
            onChange={(e) => doUpload(chosen(e.target)[0])}
          />
        </label>

        <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-edge bg-panel py-14 transition hover:border-teal/60">
          <ScanText className="h-10 w-10 text-teal" />
          <p className="mt-3 px-4 text-center text-sm text-ink">
            Photo or screenshot of a <span className="text-teal">table</span>
          </p>
          <p className="mt-1 px-4 text-center text-xs text-mute">
            AI extracts it into a real, analyzable dataset
          </p>
          <p className="mt-1 text-[11px] text-faint">
            {aiCost(account, takes?.ai_per_photo)}
          </p>
          <input
            type="file"
            accept=".png,.jpg,.jpeg,.webp"
            className="hidden"
            onChange={(e) => doExtract(chosen(e.target)[0])}
          />
        </label>

        <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-edge bg-panel py-14 transition hover:border-violet-400/60">
          <FileVideo className="h-10 w-10 text-violet-400" />
          <p className="mt-3 px-4 text-center text-sm text-ink">
            Video of a <span className="text-violet-400">table or dashboard</span>
          </p>
          <p className="mt-1 px-4 text-center text-xs text-mute">
            AI reads the data across the clip into a real dataset
          </p>
          <p className="mt-1 text-[11px] text-faint">
            {aiCost(account, takes?.ai_per_video)}
          </p>
          <input
            type="file"
            accept=".mp4,.mov,.webm,.avi,.mkv"
            className="hidden"
            onChange={(e) => doExtractVideo(chosen(e.target)[0])}
          />
        </label>
      </div>

      {busy && <Spinner label="Uploading and profiling…" />}
      {extracting && (
        <Spinner label="Reading the table from your image… (10–30s)" />
      )}
      {extractingVideo && (
        <Spinner label="Reading the table from your video… (30s–a few min)" />
      )}

      {dataset && preview && (
        <div className="mt-6 space-y-4">
          <Panel>
            <div className="flex items-start justify-between gap-4">
              <div className="min-w-0">
                <div className="font-semibold text-ink">{dataset.filename}</div>
                <div className="text-xs text-mute">
                  {dataset.rows.toLocaleString()} rows × {dataset.cols} columns
                  · {dataset.size_mb} MB
                </div>
              </div>
              <Btn onClick={() => nav('/quality')}>Check quality →</Btn>
            </div>
            {/* One per line. Extraction warnings say things like "the table
                is cut off, so this is a portion of it" — run together with
                a separator they read as noise and get skipped, which is
                the one outcome that makes them pointless. */}
            {dataset.warnings?.length > 0 && (
              <ul className="mt-3 space-y-1.5 border-t border-edge pt-3">
                {dataset.warnings.map((w, i) => (
                  <li key={i} className="flex gap-2 text-xs text-amber">
                    <span aria-hidden="true">⚠</span>
                    <span className="text-mute">{w}</span>
                  </li>
                ))}
              </ul>
            )}
            {order && (
              <div className="mt-3 flex flex-wrap items-center gap-3 border-t border-edge pt-3">
                <span className="text-xs text-mute">
                  Dates in {Object.keys(dataset.date_order ?? {}).join(', ')} are read {order} first.
                </span>
                <Btn variant="ghost" disabled={turning} onClick={() => readDates(other)}>
                  {turning ? 'Changing…' : `They are ${other} first`}
                </Btn>
              </div>
            )}
          </Panel>
          <DataTable data={preview} />
        </div>
      )}

      <div className="mt-6">
        <WarehouseSource
          customer={!!account?.metered}
          onImported={(m) => {
            setDataset(m)
            setError('')
          }}
        />
      </div>

      {recent.length > 0 && (
        <Panel title="Recent datasets" className="mt-6">
          {account?.metered && !!account.data_days && (
            <p className="mb-3 text-xs text-mute">
              The {account.plan_label} plan keeps a dataset for{' '}
              {account.data_days} days. A paid plan keeps it for as long as
              you are on it.{' '}
              <Link
                to="/account"
                className="font-semibold text-accent hover:underline"
              >
                See plans
              </Link>
            </p>
          )}
          <div className="space-y-1.5">
            {recent.map((m) => (
              <div
                key={m.dataset_id}
                className={`flex items-center justify-between rounded-lg px-3 py-2 text-sm ${
                  dataset?.dataset_id === m.dataset_id
                    ? 'bg-accent/10 text-accent'
                    : 'bg-panel2 text-mute hover:text-ink'
                }`}
              >
                <button
                  className="flex min-w-0 flex-1 items-center gap-2 text-left"
                  onClick={() => setDataset(m)}
                >
                  <FileSpreadsheet className="h-4 w-4 shrink-0" />
                  <span className="truncate">{m.filename}</span>
                  <span className="shrink-0 text-xs opacity-70">
                    {m.rows.toLocaleString()} × {m.cols}
                  </span>
                  {!!m.removed_at && (
                    <span
                      className={`ml-auto shrink-0 text-xs ${
                        m.removed_at * 1000 - Date.now() < SOON_MS
                          ? 'text-amber'
                          : 'opacity-70'
                      }`}
                    >
                      Removed on {day(m.removed_at)}
                    </span>
                  )}
                </button>
                <button
                  title="Delete dataset"
                  onClick={() => remove(m)}
                  className="ml-3 text-mute hover:text-rose"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>
        </Panel>
      )}
    </div>
  )
}
