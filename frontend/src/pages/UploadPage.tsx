import { useCallback, useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { UploadCloud, Trash2, FileSpreadsheet, ScanText, FileVideo } from 'lucide-react'
import {
  apiDelete,
  apiGet,
  apiUpload,
  type DatasetMeta,
  type TableData,
} from '../api/client'
import { messageOf, tooLarge, useLimits } from '../api/limits'
import { useApp } from '../store/app'
import DataTable from '../components/DataTable'
import { Btn, ErrorBox, PageHeader, Panel, Spinner } from '../components/Ui'

/** A file input that reports the same file again when it is chosen again: a
 *  browser stays silent about that, so a file that was refused, corrected and
 *  chosen a second time did nothing. */
function FileInput({ accept, onFile }: { accept: string; onFile: (f?: File) => void }) {
  return (
    <input
      type="file"
      accept={accept}
      className="hidden"
      onChange={(e) => {
        const file = e.target.files?.[0]
        e.target.value = ''
        onFile(file)
      }}
    />
  )
}

export default function UploadPage() {
  const nav = useNavigate()
  const { dataset, setDataset } = useApp()
  /** What is being done with a file, while it is. */
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [preview, setPreview] = useState<TableData | null>(null)
  const [recent, setRecent] = useState<DatasetMeta[]>([])
  const [dragOver, setDragOver] = useState(false)
  const limits = useLimits()

  const refresh = useCallback(() => {
    apiGet<{ datasets: DatasetMeta[] }>('/api/datasets')
      .then((r) => setRecent(r.datasets))
      .catch((e) => setError(`Your saved datasets could not be listed: ${messageOf(e)}`))
  }, [])
  useEffect(refresh, [refresh])

  useEffect(() => {
    if (dataset)
      apiGet<TableData>(`/api/datasets/${dataset.dataset_id}/preview?rows=50`)
        .then(setPreview)
        .catch((e) => {
          setPreview(null)
          setError(`The preview could not be loaded: ${messageOf(e)}`)
        })
  }, [dataset])

  const send = async (file: File | undefined, path: string, label: string, limitMb?: number) => {
    if (!file || busy) return
    const problem = tooLarge(file, limitMb)
    setError(problem)
    if (problem) return
    setBusy(label)
    try {
      const r = await apiUpload<{ meta: DatasetMeta; preview: TableData }>(path, file)
      setDataset(r.meta)
      setPreview(r.preview)
      refresh()
    } catch (e) {
      setError(messageOf(e))
    } finally {
      setBusy('')
    }
  }
  const sendTable = (f?: File) =>
    send(f, '/api/datasets/upload', 'Uploading and profiling…', limits.max_file_mb)
  const sendPhoto = (f?: File) =>
    send(f, '/api/datasets/extract-from-image', 'Reading the table from your image… (10–30s)',
      limits.max_media_mb)
  const sendVideo = (f?: File) =>
    send(f, '/api/datasets/extract-from-video',
      'Reading the table from your video… (30s–a few min)', limits.max_media_mb)

  return (
    <div className="page">
      <PageHeader
        title="Data Upload"
        subtitle={`CSV, TSV, Excel (multi-sheet) or JSON${limits.max_file_mb ? ` up to ${limits.max_file_mb} MB` : ''} — or let AI extract a table from a photo or video`}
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
            sendTable(e.dataTransfer.files[0])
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
          <FileInput accept=".csv,.tsv,.txt,.xlsx,.xls,.json" onFile={sendTable} />
        </label>

        <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-edge bg-panel py-14 transition hover:border-teal/60">
          <ScanText className="h-10 w-10 text-teal" />
          <p className="mt-3 px-4 text-center text-sm text-ink">
            Photo or screenshot of a <span className="text-teal">table</span>
          </p>
          <p className="mt-1 px-4 text-center text-xs text-mute">
            AI extracts it into a real, analyzable dataset
          </p>
          <FileInput accept=".png,.jpg,.jpeg,.webp" onFile={sendPhoto} />
        </label>

        <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-edge bg-panel py-14 transition hover:border-violet-400/60">
          <FileVideo className="h-10 w-10 text-violet-400" />
          <p className="mt-3 px-4 text-center text-sm text-ink">
            Video of a <span className="text-violet-400">table or dashboard</span>
          </p>
          <p className="mt-1 px-4 text-center text-xs text-mute">
            AI reads the data across the clip into a real dataset
          </p>
          <FileInput accept=".mp4,.mov,.webm,.avi,.mkv" onFile={sendVideo} />
        </label>
      </div>

      {busy && <Spinner label={busy} />}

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
              <div className="flex shrink-0 gap-2">
                <Btn variant="subtle" onClick={() => nav('/columns')}>Check columns</Btn>
                <Btn onClick={() => nav('/quality')}>Check quality →</Btn>
              </div>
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
          </Panel>
          <DataTable data={preview} />
        </div>
      )}

      {recent.length > 0 && (
        <Panel title="Recent datasets" className="mt-6">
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
                  {m.expires_at != null && (
                    <span
                      className={`shrink-0 text-[11px] ${
                        m.expires_at * 1000 - Date.now() < 7 * 86400_000 ? 'text-amber' : 'opacity-60'
                      }`}
                      data-testid="expires"
                      title="Datasets are deleted automatically; download what you need before then"
                    >
                      deleted on {new Date(m.expires_at * 1000).toLocaleDateString()}
                    </span>
                  )}
                </button>
                <button
                  title="Delete dataset"
                  aria-label={`Delete dataset ${m.filename}`}
                  onClick={async () => {
                    if (!confirm(`Delete "${m.filename}"? The original upload and its cleaned version are both removed. This cannot be undone.`)) return
                    try {
                      await apiDelete(`/api/datasets/${m.dataset_id}`)
                      if (dataset?.dataset_id === m.dataset_id) setDataset(null)
                      refresh()
                    } catch (e) {
                      setError(messageOf(e))
                    }
                  }}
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
