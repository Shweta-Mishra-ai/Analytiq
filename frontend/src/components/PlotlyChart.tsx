import { lazy, Suspense } from 'react'
import type { Figure } from '../types'

// The factory with our own partial Plotly build (see ../plotly.ts), not
// react-plotly's default entry, which bundles every Plotly trace type.
// Both load lazily, so pages without charts never fetch Plotly at all.
const Plot = lazy(async () => {
  const [{ default: createPlotlyComponent }, { default: Plotly }] = await Promise.all([
    import('react-plotly.js/factory'),
    import('../plotly'),
  ])
  return { default: createPlotlyComponent(Plotly) }
})

interface Props {
  figure: Figure
  onClickPoint?: (point: Record<string, unknown>) => void
}

const GRID = '#232d3f'

export default function PlotlyChart({ figure, onClickPoint }: Props) {
  // Plotly's own grid is almost white, for a white page.
  const axes = Object.entries({ xaxis: {}, yaxis: {}, ...figure.layout })
    .filter(([name]) => /^[xy]axis\d*$/.test(name))
    .map(([name, axis]) => [name, { gridcolor: GRID, zerolinecolor: GRID, ...(axis as object) }])
  const layout = {
    ...figure.layout,
    ...Object.fromEntries(axes),
    autosize: true,
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    margin: { l: 45, r: 15, t: 40, b: 40 },
    font: { ...(figure.layout?.font ?? {}), color: '#8b97a8', size: 11 },
  }
  return (
    <Suspense
      fallback={<div className="p-6 text-center text-xs text-mute">Loading chart…</div>}
    >
      <Plot
        data={figure.data}
        layout={layout}
        config={{ displayModeBar: false, responsive: true }}
        style={{ width: '100%', height: '100%' }}
        useResizeHandler
        onClick={(e: { points?: Record<string, unknown>[] }) => {
          if (onClickPoint && e.points?.length) onClickPoint(e.points[0])
        }}
      />
    </Suspense>
  )
}
