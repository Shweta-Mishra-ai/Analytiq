/**
 * Text a model wrote, set out as what it is.
 *
 * It was wrapped in `prose` classes from a Tailwind plugin that was never
 * installed. Headings looked like sentences, lists had no bullets and a
 * table was a row of pipes, on the screen of somebody deciding whether
 * the PDF of the same words was worth sending to a client.
 */
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'

const heading = (className: string) =>
  function Heading({ children }: { children?: React.ReactNode }) {
    // One level for all of them: the page has headings of its own above.
    return (
      <h3 className={`mb-1.5 font-bold text-ink first:mt-0 ${className}`}>
        {children}
      </h3>
    )
  }

const PARTS: Components = {
  h1: heading('mt-6 text-lg'),
  h2: heading('mt-5 text-base'),
  h3: heading('mt-4 text-sm'),
  h4: heading('mt-3 text-sm'),
  h5: heading('mt-3 text-sm'),
  h6: heading('mt-3 text-sm'),
  p: ({ children }) => <p className="my-2 first:mt-0 last:mb-0">{children}</p>,
  ul: ({ children }) => (
    <ul className="my-2 list-disc space-y-1 pl-5 marker:text-mute">
      {children}
    </ul>
  ),
  ol: ({ children, start }) => (
    <ol
      start={start}
      className="my-2 list-decimal space-y-1 pl-5 marker:text-mute"
    >
      {children}
    </ol>
  ),
  blockquote: ({ children }) => (
    <blockquote className="my-3 border-l-2 border-edge2 pl-3 text-mute">
      {children}
    </blockquote>
  ),
  hr: () => <hr className="my-4 border-edge" />,
  code: ({ children }) => (
    <code className="rounded bg-panel2 px-1 py-0.5 font-mono text-[0.9em]">
      {children}
    </code>
  ),
  pre: ({ children }) => (
    <pre className="my-3 overflow-x-auto rounded-lg bg-panel2 p-3 text-xs">
      {children}
    </pre>
  ),
  table: ({ children }) => (
    <div className="my-3 overflow-x-auto">
      <table className="w-full border-collapse text-left text-[0.92em]">
        {children}
      </table>
    </div>
  ),
  th: ({ children }) => (
    <th className="border-b border-edge2 py-1.5 pr-4 font-semibold text-ink">
      {children}
    </th>
  ),
  td: ({ children }) => (
    <td className="border-b border-edge py-1.5 pr-4 align-top">{children}</td>
  ),
  a: ({ children, href }) => (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer nofollow"
      className="text-accent hover:underline"
    >
      {children}
    </a>
  ),
  // Never fetched. The documents behind the words can be anybody's, and
  // one can ask the model for a picture whose address carries what else
  // it has read. A browser would open that by itself.
  img: ({ alt }) => (alt ? <em>{alt}</em> : null),
}

export default function Markdown({
  children,
  className = 'text-sm',
}: {
  children: string
  className?: string
}) {
  return (
    <div className={`leading-relaxed text-ink2 ${className}`}>
      <ReactMarkdown
        // "~2,000 now, ~3,000 before" is two estimates, not a deletion.
        remarkPlugins={[[remarkGfm, { singleTilde: false }]]}
        components={PARTS}
      >
        {children}
      </ReactMarkdown>
    </div>
  )
}
