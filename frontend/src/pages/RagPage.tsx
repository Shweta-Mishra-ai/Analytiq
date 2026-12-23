/**
 * Ask Your Documents — sets of documents, tables, images and video,
 * searched together and answered with a citation.
 * Upload anything → ask questions with citations → generate an executive report.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import {
  FileText,
  FileImage,
  FileVideo,
  Table2,
  Layers,
  Plus,
  Send,
  Trash2,
  UploadCloud,
  FileOutput,
  Download,
} from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import {
  apiBlob,
  apiDelete,
  apiGet,
  apiPost,
  apiUpload,
  downloadBlob,
} from '../api/client'
import { Btn, ErrorBox, PageHeader, Panel, Spinner } from '../components/Ui'
import { chosen, tooLarge, useAccount } from '../lib/useAccount'

interface Kb {
  kb_id: string
  name: string
  files: number
  chunks: number
}

interface KbDetail {
  kb_id: string
  name: string
  embedder: string
  chunks: number
  files: { filename: string; kind: string; chunks: number }[]
}

interface Source {
  ref: number
  source: string
  locator: string
  excerpt?: string
}

interface QaItem {
  question: string
  answer: string
  sources: Source[]
  /** False when the documents did not cover the question — the answer is
   *  a refusal, not a finding, and must not be styled like one. */
  grounded?: boolean
  /** True when no model was available to write an answer, so the reply
   *  is the ranked passages themselves. In that mode the excerpts are
   *  the answer and have to be readable, not hidden in a tooltip. */
  retrieval_only?: boolean
  /** The model answered without citing any passage. */
  uncited?: boolean
}

const kindIcon = (kind: string) =>
  kind === 'image' ? FileImage : kind === 'video' ? FileVideo : kind === 'table' ? Table2 : FileText

export default function RagPage() {
  const [kbs, setKbs] = useState<Kb[]>([])
  const [active, setActive] = useState<KbDetail | null>(null)
  const [newName, setNewName] = useState('')
  const [error, setError] = useState('')
  const [uploading, setUploading] = useState(false)
  const [question, setQuestion] = useState('')
  const [qa, setQa] = useState<QaItem[]>([])
  const [asking, setAsking] = useState(false)
  const [report, setReport] = useState('')
  const [reporting, setReporting] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const { account } = useAccount()

  const refresh = useCallback(() => {
    apiGet<{ knowledge_bases: Kb[] }>('/api/rag/kb')
      .then((r) => setKbs(r.knowledge_bases))
      .catch((e) => setError(e.message))
  }, [])
  useEffect(refresh, [refresh])

  const load = (kbId: string) =>
    apiGet<KbDetail>(`/api/rag/kb/${kbId}`)
      .then(setActive)
      .catch((e) => setError(e.message))

  const open = (kbId: string) => {
    setQa([])
    setReport('')
    setError('')
    void load(kbId)
  }

  const create = async () => {
    if (!newName.trim()) return
    try {
      const r = await apiPost<{ kb_id: string }>('/api/rag/kb', { name: newName })
      setNewName('')
      refresh()
      open(r.kb_id)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const upload = async (files: File[]) => {
    if (!files.length || !active) return
    setUploading(true)
    setError('')
    // One that cannot be read must not cost the others their place, and
    // each says for itself what was wrong with it.
    const failed: string[] = []
    for (const f of files) {
      const why = tooLarge(f, account, true)
      if (why) {
        failed.push(why)
        continue
      }
      try {
        await apiUpload(`/api/rag/kb/${active.kb_id}/files`, f)
      } catch (e) {
        const said = e instanceof Error ? e.message : String(e)
        failed.push(files.length > 1 ? `${f.name}: ${said}` : said)
      }
    }
    setError(failed.join(' '))
    setUploading(false)
    // The files, and not the page: adding one used to clear the answers
    // and the report already on screen.
    void load(active.kb_id)
    refresh()
  }

  const ask = async () => {
    if (!question.trim() || !active || asking) return
    const q = question
    setQuestion('')
    setAsking(true)
    setError('')
    try {
      const r = await apiPost<{
        answer: string
        sources: Source[]
        grounded?: boolean
        retrieval_only?: boolean
        uncited?: boolean
      }>(
        `/api/rag/kb/${active.kb_id}/query`,
        { question: q },
      )
      setQa((x) => [...x, { question: q, ...r }])
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setAsking(false)
    }
  }

  const makeReport = async () => {
    if (!active) return
    setReporting(true)
    setError('')
    try {
      const r = await apiPost<{ markdown: string }>(
        `/api/rag/kb/${active.kb_id}/report`,
        { title: `${active.name} — Analysis Report` },
      )
      setReport(r.markdown)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setReporting(false)
    }
  }

  const downloadPdf = async () => {
    if (!active) return
    setError('')
    try {
      const blob = await apiBlob(`/api/rag/kb/${active.kb_id}/report/pdf`, 'POST', {
        title: `${active.name} — Analysis Report`,
        // The report that has been read, not a second one in other words.
        markdown: report,
      })
      downloadBlob(blob, 'rag_report.pdf')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const remove = async (kb: Kb) => {
    if (
      !window.confirm(
        `Delete “${kb.name}” and the ${kb.files} ${
          kb.files === 1 ? 'file' : 'files'
        } in it? This cannot be undone.`,
      )
    )
      return
    setError('')
    try {
      await apiDelete(`/api/rag/kb/${kb.kb_id}`)
      if (active?.kb_id === kb.kb_id) setActive(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
    refresh()
  }

  return (
    <div className="flex h-full">
      {/* KB list */}
      <div className="w-64 shrink-0 space-y-3 border-r border-edge p-4">
        <h2 className="flex items-center gap-2 text-sm font-bold text-ink">
          <Layers className="h-4 w-4 text-accent" /> Document sets
        </h2>
        <div className="flex gap-1.5">
          <input
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && create()}
            placeholder="Name a new set…"
            className="min-w-0 flex-1 rounded-lg border border-edge bg-panel px-2.5 py-1.5 text-xs text-ink placeholder:text-mute focus:border-accent focus:outline-none"
          />
          <button
            onClick={create}
            className="rounded-lg bg-accent px-2 text-white disabled:opacity-40"
            disabled={!newName.trim()}
          >
            <Plus className="h-4 w-4" />
          </button>
        </div>
        <div className="space-y-1">
          {kbs.map((kb) => (
            <div
              key={kb.kb_id}
              className={`group flex items-center justify-between rounded-lg px-3 py-2 text-xs ${
                active?.kb_id === kb.kb_id
                  ? 'bg-accent/15 text-accent'
                  : 'text-mute hover:bg-panel2 hover:text-ink'
              }`}
            >
              <button onClick={() => open(kb.kb_id)} className="min-w-0 flex-1 text-left">
                <div className="truncate font-semibold">{kb.name}</div>
                <div className="opacity-70">
                  {kb.files} files · {kb.chunks} chunks
                </div>
              </button>
              <button
                onClick={() => remove(kb)}
                className="hidden text-mute group-hover:block hover:text-rose"
                title="Delete"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
          {!kbs.length && (
            <p className="px-1 text-xs text-mute">
              Name a set above to start — one per topic, client or project.
            </p>
          )}
        </div>
      </div>

      {/* Main */}
      <div className="min-w-0 flex-1 overflow-y-auto p-6">
        <PageHeader
          title="Ask Your Documents"
          subtitle="Add contracts, reports, spreadsheets, photos or video, then ask questions in plain English and get answers that cite the page they came from"
          right={
            active ? (
              <div className="flex gap-2">
                <Btn variant="ghost" onClick={makeReport} disabled={reporting || !active.chunks}>
                  <span className="flex items-center gap-1.5">
                    <FileOutput className="h-4 w-4" /> Generate report
                  </span>
                </Btn>
                {report && (
                  <Btn onClick={downloadPdf}>
                    <span className="flex items-center gap-1.5">
                      <Download className="h-4 w-4" /> PDF
                    </span>
                  </Btn>
                )}
              </div>
            ) : undefined
          }
        />
        {error && (
          <div className="mb-4">
            <ErrorBox message={error} />
          </div>
        )}

        {!active ? (
          /* This was one paragraph listing file extensions and naming the
             vendor's vision model, above four-fifths of an empty page. A
             reader arriving here needs to know what the thing is for
             before they need to know it accepts .webp. */
          <Panel>
            <p className="text-sm text-ink">
              Put a pile of documents in one place and ask questions of all
              of them at once.
            </p>
            <ul className="mt-4 space-y-3 text-sm text-mute">
              <li className="flex gap-3">
                <span className="text-accent">1</span>
                <span>
                  <span className="text-ink">Name a set</span> on the left —
                  one per client, project or topic.
                </span>
              </li>
              <li className="flex gap-3">
                <span className="text-accent">2</span>
                <span>
                  <span className="text-ink">Add the files.</span> Contracts,
                  board packs, invoices, spreadsheets — and photos or video of
                  a whiteboard or dashboard, which are read for you.
                </span>
              </li>
              <li className="flex gap-3">
                <span className="text-accent">3</span>
                <span>
                  <span className="text-ink">Ask in plain English.</span>{' '}
                  &ldquo;What notice period do these contracts require?&rdquo;
                  Every answer names the file and page it came from, so you
                  can check it.
                </span>
              </li>
            </ul>
            <p className="mt-4 border-t border-edge pt-3 text-xs text-faint">
              Accepts PDF, Word, Excel, text, Markdown, CSV and TSV files,
              images (PNG, JPG, WebP) and video (MP4, MOV, WebM). Tables and
              spreadsheets are indexed in full — every row is searchable, not
              a sample.
            </p>
          </Panel>
        ) : (
          <div className="space-y-5">
            <Panel title={`${active.name} — files`}>
              <div
                onClick={() => fileInput.current?.click()}
                className="mb-3 flex cursor-pointer items-center justify-center gap-2 rounded-xl border-2 border-dashed border-edge py-6 text-sm text-mute transition hover:border-accent/50 hover:text-ink"
              >
                <UploadCloud className="h-5 w-5 text-accent" />
                Add files (PDF · DOCX · CSV · images · video)
                <input
                  ref={fileInput}
                  type="file"
                  multiple
                  className="hidden"
                  accept=".pdf,.docx,.txt,.md,.log,.csv,.tsv,.xlsx,.xlsm,.xls,.png,.jpg,.jpeg,.webp,.gif,.bmp,.mp4,.mov,.webm,.avi,.mkv"
                  onChange={(e) => upload(chosen(e.target))}
                />
              </div>
              {account?.metered && account.accepts && (
                <p className="mb-3 text-center text-[11px] text-faint">
                  Text costs nothing to add. A photo or a scanned page uses{' '}
                  {account.accepts.ai_per_photo} AI request, a video{' '}
                  {account.accepts.ai_per_video}.
                </p>
              )}
              {uploading && <Spinner label="Ingesting… media analysis can take a minute" />}
              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {active.files.map((f, i) => {
                  const Icon = kindIcon(f.kind)
                  return (
                    <div key={i} className="flex items-center gap-2 rounded-lg bg-panel2 px-3 py-2 text-xs">
                      <Icon className="h-4 w-4 shrink-0 text-accent" />
                      <span className="truncate text-ink">{f.filename}</span>
                      <span className="ml-auto shrink-0 text-mute">{f.chunks}</span>
                    </div>
                  )
                })}
              </div>
            </Panel>

            {/* Q&A */}
            <Panel title="Ask a question">
              <div className="mb-3 flex gap-2">
                <input
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && ask()}
                  placeholder="e.g. 'What were the key metrics in the video?'"
                  className="flex-1 rounded-xl border border-edge bg-panel2 px-4 py-2.5 text-sm text-ink placeholder:text-mute focus:border-accent focus:outline-none"
                />
                <button
                  onClick={ask}
                  disabled={asking || !question.trim() || !active.chunks}
                  className="rounded-xl bg-accent px-4 text-white disabled:opacity-40"
                >
                  <Send className="h-4 w-4" />
                </button>
              </div>
              {asking && <Spinner label="Searching and answering…" />}
              <div className="space-y-4">
                {qa.map((item, i) => (
                  <div key={i} className="rounded-xl border border-edge bg-panel2 p-4">
                    <div className="text-xs font-semibold text-accent">{item.question}</div>
                    <div className="prose prose-sm prose-invert mt-2 max-w-none text-sm [&_p]:my-1">
                      <ReactMarkdown>{item.answer}</ReactMarkdown>
                    </div>
                    {item.grounded === false && (
                      <div className="mt-2 text-[11px] text-mute">
                        Not answered from your documents — nothing in this
                        knowledge base was close enough to the question.
                      </div>
                    )}
                    {item.grounded !== false && item.uncited && (
                      <div className="mt-2 text-[11px] text-amber">
                        ⚠ This answer cites no passage. Check it against the
                        sources below before relying on it.
                      </div>
                    )}
                    {item.sources.length > 0 && item.retrieval_only && (
                      // The passages ARE the answer here, so they are set
                      // out to be read. A hover tooltip would put the only
                      // content behind a gesture that does not exist on a
                      // phone.
                      <div className="mt-3 space-y-2">
                        {item.sources.map((s) => (
                          <div
                            key={s.ref}
                            className="rounded-lg border border-edge bg-panel2 px-3 py-2"
                          >
                            <div className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-mute">
                              [{s.ref}] {s.source} · {s.locator}
                            </div>
                            <p className="whitespace-pre-wrap text-xs leading-relaxed text-ink2">
                              {s.excerpt}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                    {item.sources.length > 0 && !item.retrieval_only && (
                      <div className="mt-3 flex flex-wrap gap-1.5">
                        {item.sources.map((s) => (
                          <span
                            key={s.ref}
                            title={s.excerpt}
                            className="rounded-full border border-edge px-2 py-0.5 text-[10px] text-mute"
                          >
                            [{s.ref}] {s.source} · {s.locator}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </Panel>

            {reporting && <Spinner label="Writing the executive report…" />}
            {report && (
              <Panel title="Executive report">
                <div className="prose prose-sm prose-invert max-w-none [&_h1]:text-lg [&_h2]:mt-4 [&_h2]:text-base">
                  <ReactMarkdown>{report}</ReactMarkdown>
                </div>
              </Panel>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
