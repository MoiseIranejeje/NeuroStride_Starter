import { useEffect, useRef, useState, type ReactNode } from 'react'
import {
  baseline, energy, finalWalks, heightNetwork, kneeCurve, names, steering, tracks, type Key,
} from './data'

const keys: Key[] = ['original', 'taller', 'retrained']
const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))

/** Charts are drawn at the real pixel width, so text keeps its size on a phone. */
function useWidth() {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(680)
  useEffect(() => {
    const node = ref.current
    if (!node) return
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(260, entry.contentRect.width)))
    observer.observe(node)
    return () => observer.disconnect()
  }, [])
  return [ref, width] as const
}

type Tip = { x: number; y: number; title: string; text: string } | null

function Plot({ height, label, tip, children }: {
  height: number | ((width: number) => number)
  label: string
  tip: Tip
  children: (width: number, height: number) => ReactNode
}) {
  const [ref, width] = useWidth()
  const h = typeof height === 'function' ? height(width) : height
  return (
    <div className="plot" ref={ref}>
      <svg width={width} height={h} viewBox={`0 0 ${width} ${h}`} role="img" aria-label={label}>{children(width, h)}</svg>
      {tip && (
        <div className="tip" style={{ left: clamp(tip.x, 80, width - 80), top: tip.y }}>
          <strong>{tip.title}</strong><span>{tip.text}</span>
        </div>
      )}
    </div>
  )
}

export function Figure({ id, title, children, caption, head, rows }: {
  id: string; title: string; children: ReactNode; caption: ReactNode
  head: string[]; rows: (string | number)[][]
}) {
  return (
    <figure className="figure" id={id}>
      <h4>{title}</h4>
      {children}
      <figcaption>{caption}</figcaption>
      <details className="numbers">
        <summary>Show the numbers</summary>
        <div className="table-scroll" tabIndex={0} role="region" aria-label={title}>
          <table>
            <thead><tr>{head.map(cell => <th scope="col" key={cell}>{cell}</th>)}</tr></thead>
            <tbody>{rows.map((row, index) => (
              <tr key={index}>{row.map((cell, column) => column === 0
                ? <th scope="row" key={column}>{cell}</th> : <td key={column}>{cell}</td>)}</tr>
            ))}</tbody>
          </table>
        </div>
      </details>
    </figure>
  )
}

export function Legend({ items }: { items: { name: string; tone: string }[] }) {
  return <ul className="legend">{items.map(item => <li key={item.name}><i className={'key ' + item.tone} />{item.name}</li>)}</ul>
}

// ------------------------------------------------------------------ first walks
const firstWalks = [
  { name: 'Version 1', seconds: 3.632, metres: 0.94, tone: 'muted' },
  { name: 'Version 2', seconds: 5.174, metres: 1.21, tone: 'muted' },
  { name: 'Version 3', seconds: 8, metres: 2.31, tone: 'original' },
]

export function FirstWalks() {
  return (
    <Figure id="figure-first-walks" title="How long each version kept walking"
      caption="One walk per version. Each walk was stopped at 8 seconds, or when the body sank below 18 cm. Version 1 was asked for 0.50 m/s, the other two for 0.45 m/s."
      head={['Version', 'Seconds', 'Metres forward']} rows={firstWalks.map(w => [w.name, w.seconds.toFixed(1), w.metres.toFixed(2)])}>
      <div className="bars">
        {firstWalks.map(walk => (
          <div className="bar-row" key={walk.name}>
            <span>{walk.name}</span>
            <div className="bar-track"><i className={walk.tone} style={{ width: walk.seconds / 8 * 100 + '%' }} /></div>
            <b>{walk.seconds.toFixed(1)} s</b>
          </div>
        ))}
      </div>
    </Figure>
  )
}

// ------------------------------------------------------------------ steering
export function SteeringChart() {
  const [tip, setTip] = useState<Tip>(null)
  const label = (mode: string) => mode === 'original' ? 'First steering network' : 'Second steering network'
  return (
    <Figure id="figure-steering" title="Largest turn away from straight ahead, on ten new starts"
      caption="Each dot is one 8-second walk. The ten starts were not used to build either network."
      head={['Start', 'First network', 'Second network']}
      rows={steering[0].runs.map((run, i) => [run.start, run.turn.toFixed(1) + '°', steering[1].runs[i].turn.toFixed(1) + '°'])}>
      <Legend items={[{ name: 'First steering network', tone: 'muted' }, { name: 'Second steering network', tone: 'original' }]} />
      <Plot height={250} tip={tip} label="Largest turn on ten starts. The first network turned 12 to 14 degrees every time. The second stayed below 8 degrees.">
        {(w, h) => {
          const left = 34, right = 12, bottom = h - 34, top = 12
          const y = (value: number) => bottom - value / 15 * (bottom - top)
          const x = (i: number) => left + 18 + i * (w - left - right - 36) / 9
          return <>
            {[0, 5, 15].map(v => <g key={v}><line className="grid" x1={left} x2={w - right} y1={y(v)} y2={y(v)} /><text className="tick" x={left - 8} y={y(v) + 4} textAnchor="end">{v}°</text></g>)}
            <line className="limit" x1={left} x2={w - right} y1={y(10)} y2={y(10)} />
            <text className="tick" x={w - right} y={y(10) + 17} textAnchor="end">Limit: 10°</text>
            <text className="tick" x={left - 8} y={y(10) + 4} textAnchor="end">10°</text>
            {steering.map(({ mode, runs }) => runs.map((run, i) => (
              <g key={mode + run.start} onPointerEnter={() => setTip({ x: x(i), y: y(run.turn), title: run.turn.toFixed(1) + '°', text: `${label(mode)}, start ${run.start}` })} onPointerLeave={() => setTip(null)}>
                <circle cx={x(i)} cy={y(run.turn)} r={14} fill="transparent" />
                <circle className={'mark ' + (mode === 'original' ? 'muted' : 'original')} cx={x(i)} cy={y(run.turn)} r={5.5} />
              </g>
            )))}
            {steering[0].runs.map((run, i) => (w > 480 || i % 3 === 0) && <text key={run.start} className="tick" x={x(i)} y={h - 12} textAnchor="middle">{run.start}</text>)}
          </>
        }}
      </Plot>
    </Figure>
  )
}

// ------------------------------------------------------------------ two measurements
export function TwoMeasures() {
  const sets = [
    { title: 'Largest turn', unit: '°', limit: 10, max: 12, values: [baseline.mean_peak_yaw_deg, heightNetwork.mean_peak_yaw_deg], note: 'Lower is better. It improved.' },
    { title: 'Distance from the line at the end', unit: ' cm', limit: 25, max: 75, values: [baseline.mean_abs_final_y_m * 100, heightNetwork.mean_abs_final_y_m * 100], note: 'Lower is better. It got about seven times worse.' },
  ]
  return (
    <Figure id="figure-two-measures" title="The same walks, measured two ways"
      caption="Averages of the same three starts (7601 to 7603). The dashed mark is the pass limit."
      head={['Measurement', 'Original', 'Made taller', 'Limit']}
      rows={sets.map(s => [s.title, s.values[0].toFixed(1) + s.unit, s.values[1].toFixed(1) + s.unit, s.limit + s.unit])}>
      <div className="two">
        {sets.map(set => (
          <div key={set.title}>
            <h5>{set.title}</h5>
            <div className="bars with-limit">
              {set.values.map((value, i) => (
                <div className="bar-row" key={i}>
                  <span>{i ? 'Made taller' : 'Original'}</span>
                  <div className="bar-track">
                    <i className={i ? 'taller' : 'original'} style={{ width: value / set.max * 100 + '%' }} />
                    <em style={{ left: set.limit / set.max * 100 + '%' }} />
                  </div>
                  <b>{value.toFixed(1)}{set.unit}</b>
                </div>
              ))}
            </div>
            <p>{set.note}</p>
          </div>
        ))}
      </div>
    </Figure>
  )
}

// ------------------------------------------------------------------ knees
export function KneeChart() {
  const [tip, setTip] = useState<Tip>(null)
  const network = heightNetwork.mean_abs_final_y_m * 100
  return (
    <Figure id="figure-knees" title="Straighter knees, bigger slide"
      caption="Each dot is the average of three walks with the knees straightened by a fixed amount and no height network. The orange dot is the height network, which settled at about 0.20 rad."
      head={['Knee setting', 'Distance from the line']}
      rows={[...kneeCurve.map(p => ['+' + p.rad.toFixed(2) + ' rad', p.side.toFixed(1) + ' cm']), ['Height network, about +0.20 rad', network.toFixed(1) + ' cm']]}>
      <Plot height={280} tip={tip} label="Distance from the line grows from 9 cm with the original knees to 91 cm at plus 0.24 radians. The height network lies on the same curve.">
        {(w, h) => {
          const left = 58, right = 20, bottom = h - 46, top = 14
          const x = (rad: number) => left + rad / .25 * (w - left - right)
          const y = (cm: number) => bottom - cm / 100 * (bottom - top)
          const dots = [...kneeCurve.map(p => ({ ...p, tone: 'ink', text: p.rad ? `Knees +${p.rad.toFixed(2)} rad` : 'Original knees' })), { rad: .2007, side: network, tone: 'taller', text: 'Height network' }]
          return <>
            {[0, 50, 75, 100].map(v => <g key={v}><line className="grid" x1={left} x2={w - right} y1={y(v)} y2={y(v)} /><text className="tick" x={left - 8} y={y(v) + 4} textAnchor="end">{v}{v === 100 ? ' cm' : ''}</text></g>)}
            <line className="limit" x1={left} x2={w - right} y1={y(25)} y2={y(25)} />
            <text className="tick" x={left - 8} y={y(25) + 4} textAnchor="end">25</text>
            <text className="tick" x={w - right} y={y(25) + 17} textAnchor="end">Limit: 25 cm</text>
            <polyline className="line ink" points={kneeCurve.map(p => `${x(p.rad)},${y(p.side)}`).join(' ')} />
            {dots.map(d => (
              <g key={d.text} onPointerEnter={() => setTip({ x: x(d.rad), y: y(d.side), title: d.side.toFixed(1) + ' cm', text: d.text })} onPointerLeave={() => setTip(null)}>
                <circle cx={x(d.rad)} cy={y(d.side)} r={14} fill="transparent" />
                <circle className={'mark ' + d.tone} cx={x(d.rad)} cy={y(d.side)} r={d.tone === 'ink' ? 4.5 : 7} />
              </g>
            ))}
            <text className="tag" x={x(.2007) - 14} y={y(network) - 8} textAnchor="end">Height network</text>
            {[0, .08, .16, .24].map(v => <text key={v} className="tick" x={x(v)} y={bottom + 18} textAnchor="middle">{v ? '+' + v.toFixed(2) : '0'}</text>)}
            <text className="tick" x={(left + w - right) / 2} y={h - 8} textAnchor="middle">How far the knees were straightened (radians)</text>
          </>
        }}
      </Plot>
    </Figure>
  )
}

// ------------------------------------------------------------------ paths seen from above
export function PathChart() {
  const [tip, setTip] = useState<Tip>(null)
  const [only, setOnly] = useState<Key | null>(null)
  const last = (key: Key, start: string) => tracks[key][start].at(-1)!
  const starts = Object.keys(tracks.original)
  return (
    <Figure id="figure-paths" title="Thirty walks seen from above"
      caption="Ten new starts (9201 to 9210) for each robot. All walks begin at the left and should follow the centre line. The retrained paths are from one of the five networks. The dashed lines are the 25 cm limit."
      head={['Start', ...keys.map(key => names[key])]}
      rows={starts.map(start => [start, ...keys.map(key => Math.abs(last(key, start)[1] * 100).toFixed(1) + ' cm')])}>
      <div className="legend" role="group" aria-label="Highlight one robot">
        {keys.map(key => (
          <button type="button" key={key} aria-pressed={only === key} onClick={() => setOnly(only === key ? null : key)}>
            <i className={'key ' + key} />{names[key]}
          </button>
        ))}
      </div>
      <Plot height={w => Math.max(270, Math.round((w - 64) / 3.7 * 1.15) + 46)} tip={tip}
        label="The made-taller walks curve away and end about 65 cm from the line. The original walks end about 11 cm away and the retrained walks about 3 cm away.">
        {(w, h) => {
          const left = 48, right = 16, bottom = h - 36, top = 10
          const x = (m: number) => left + m / 3.7 * (w - left - right)
          const y = (m: number) => bottom - (m + .32) / 1.15 * (bottom - top)
          return <>
            <line className="grid" x1={left} x2={w - right} y1={y(.5)} y2={y(.5)} /><text className="tick" x={left - 8} y={y(.5) + 4} textAnchor="end">50</text>
            <text className="tick" x={left - 8} y={y(.75) + 4} textAnchor="end">75 cm</text><line className="grid" x1={left} x2={w - right} y1={y(.75)} y2={y(.75)} />
            {[.25, -.25].map(v => <g key={v}><line className="limit" x1={left} x2={w - right} y1={y(v)} y2={y(v)} /><text className="tick" x={left - 8} y={y(v) + 4} textAnchor="end">25</text></g>)}
            <line className="centre" x1={left} x2={w - right} y1={y(0)} y2={y(0)} /><text className="tick" x={left - 8} y={y(0) + 4} textAnchor="end">0</text>
            {keys.map(key => <g key={key} className={only && only !== key ? 'faded' : ''}>{starts.map(start => {
              const track = tracks[key][start], end = track.at(-1)!
              return (
                <g key={start} onPointerEnter={() => setTip({ x: x(end[0]), y: y(end[1]), title: Math.abs(end[1] * 100).toFixed(1) + ' cm off the line', text: `${names[key]}, start ${start}` })} onPointerLeave={() => setTip(null)}>
                  <polyline className={'path ' + key} points={track.map(p => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(' ')} />
                  <circle cx={x(end[0])} cy={y(end[1])} r={11} fill="transparent" />
                  <circle className={'mark ' + key} cx={x(end[0])} cy={y(end[1])} r={4} />
                </g>
              )
            })}</g>)}
            {[0, 1, 2, 3].map(v => <text key={v} className="tick" x={x(v)} y={h - 12} textAnchor="middle">{v} m</text>)}
          </>
        }}
      </Plot>
    </Figure>
  )
}

// ------------------------------------------------------------------ every final walk
export function FinalDots() {
  const [tip, setTip] = useState<Tip>(null)
  const networks = [...new Set(finalWalks.filter(w => w.controller === 'retrained').map(w => w.network))]
  const rows = [
    { label: 'Original', tone: 'original' as Key, walks: finalWalks.filter(w => w.controller === 'original') },
    { label: 'Made taller', tone: 'taller' as Key, walks: finalWalks.filter(w => w.controller === 'taller') },
    ...networks.map((n, i) => ({ label: `Retrained ${i + 1}`, tone: 'retrained' as Key, walks: finalWalks.filter(w => w.network === n && w.controller === 'retrained') })),
  ]
  return (
    <Figure id="figure-final" title="Where every walk in the final test ended"
      caption="Distance from the line after 8 seconds. Each row is one controller walking the same ten new starts. The five retrained rows are five networks, each trained from scratch with a different random seed."
      head={['Controller', 'Average', 'Worst', 'Passed']}
      rows={rows.map(r => [r.label, (r.walks.reduce((s, w) => s + w.side, 0) / r.walks.length).toFixed(1) + ' cm', Math.max(...r.walks.map(w => w.side)).toFixed(1) + ' cm', `${r.walks.filter(w => w.passed).length} of ${r.walks.length}`])}>
      <Plot height={300} tip={tip} label="All fifty retrained walks end within 6 cm of the line. The original ends 9 to 14 cm away. Made taller ends 63 to 68 cm away.">
        {(w, h) => {
          const left = 92, right = 18, top = 20, bottom = h - 34
          const x = (cm: number) => left + cm / 75 * (w - left - right)
          const y = (i: number) => top + 8 + i * (bottom - top - 16) / (rows.length - 1)
          return <>
            {[0, 50, 75].map(v => <g key={v}><line className="grid" x1={x(v)} x2={x(v)} y1={top - 8} y2={bottom + 6} /><text className="tick" x={x(v)} y={h - 10} textAnchor={v === 75 ? 'end' : 'middle'}>{v} cm</text></g>)}
            <line className="limit" x1={x(25)} x2={x(25)} y1={top - 8} y2={bottom + 6} /><text className="tick" x={x(25)} y={h - 10} textAnchor="middle">Limit: 25 cm</text>
            {rows.map((row, i) => <g key={row.label}>
              <text className="row-label" x={0} y={y(i) + 4}>{row.label}</text>
              {row.walks.map(walk => (
                <g key={walk.start} onPointerEnter={() => setTip({ x: x(walk.side), y: y(i), title: walk.side.toFixed(1) + ' cm', text: `${row.label}, start ${walk.start}` })} onPointerLeave={() => setTip(null)}>
                  <circle cx={x(walk.side)} cy={y(i)} r={11} fill="transparent" />
                  <circle className={'mark ' + row.tone} cx={x(walk.side)} cy={y(i)} r={5} />
                </g>
              ))}
            </g>)}
          </>
        }}
      </Plot>
    </Figure>
  )
}

// ------------------------------------------------------------------ energy
export function EnergyChart() {
  const top = Math.max(...energy.map(e => e.microjoules))
  return (
    <Figure id="figure-energy" title="Estimated energy for one decision"
      caption="Microjoules, from counting additions and multiplications at published 32-bit prices for a 45 nm chip. This is an estimate. No chip was measured, and moving data in and out of memory is left out."
      head={['Network', 'Energy per decision', 'Walks passed']}
      rows={energy.map(e => [e.label, e.microjoules.toFixed(3) + ' µJ', `${e.passed} of ${e.walks}`])}>
      <Legend items={[{ name: 'Spiking', tone: 'retrained' }, { name: 'Standard', tone: 'muted' }]} />
      <div className="bars energy">
        {energy.map(e => (
          <div className="bar-row" key={e.setup}>
            <span>{e.label}<small>Passed {e.passed} of {e.walks}</small></span>
            <div className="bar-track"><i className={e.spiking ? 'retrained' : 'muted'} style={{ width: e.microjoules / top * 100 + '%' }} /></div>
            <b>{e.microjoules.toFixed(2)}</b>
          </div>
        ))}
      </div>
    </Figure>
  )
}

// ------------------------------------------------------------------ one spiking neuron
export function Neuron() {
  const [input, setInput] = useState(0.3)
  const steps = 60, threshold = 0.8, leak = 0.7
  let level = 0
  const trace: { level: number; spike: boolean }[] = []
  for (let i = 0; i < steps; i++) {
    const total = leak * level + input
    const spike = total >= threshold
    trace.push({ level: total, spike })
    level = spike ? total - threshold : total
  }
  const spikes = trace.filter(t => t.spike).length
  return (
    <div className="neuron">
      <div className="neuron-head">
        <label htmlFor="neuron-input">Input to the neuron</label>
        <input id="neuron-input" type="range" min="0.05" max="0.7" step="0.01" value={input} onChange={event => setInput(Number(event.target.value))} />
        <output htmlFor="neuron-input">{spikes === 0 ? 'No pulses' : `${spikes} pulses in ${steps} steps`}</output>
      </div>
      <Plot height={170} tip={null} label={`With this input the neuron sends ${spikes} pulses in ${steps} steps.`}>
        {(w, h) => {
          const x = (i: number) => 4 + i / (steps - 1) * (w - 8)
          const y = (v: number) => h - 14 - v / 1.5 * (h - 66)
          return <>
            <line className="limit" x1={0} x2={w} y1={y(threshold)} y2={y(threshold)} />
            <text className="tick" x={w} y={y(threshold) - 7} textAnchor="end">Threshold</text>
            <polyline className="line ink" points={trace.map((t, i) => `${x(i)},${y(t.level)}`).join(' ')} />
            {trace.map((t, i) => t.spike && <line key={i} className="pulse" x1={x(i)} x2={x(i)} y1={8} y2={30} />)}
          </>
        }}
      </Plot>
      <p>A toy neuron with the same threshold and leak as the walking network. The line is its running total. Each mark above is a pulse.</p>
    </div>
  )
}
