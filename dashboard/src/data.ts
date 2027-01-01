import scan from './evidence/extension_scan-summary.json'
import upright from './evidence/development-summary.json'
import paths from './evidence/paths-9201-9210.json'
import finalCsv from './evidence/walk-tall-final.csv?raw'
import originalCsv from './evidence/walk-tall-original-networks.csv?raw'
import steeringCsv from './evidence/steering-holdout-6901-6910.csv?raw'
import energyCsv from './evidence/energy-walks.csv?raw'

export type Row = Record<string, string>
export type Key = 'original' | 'taller' | 'retrained'

/** The exports are plain CSV: no quotes and no commas inside a field. */
export function readCsv(csv: string): Row[] {
  const [header, ...lines] = csv.trim().split(/\r?\n/)
  const fields = header.split(',')
  return lines.map(line => {
    const values = line.split(',')
    return Object.fromEntries(fields.map((field, index) => [field, values[index]]))
  })
}

export const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length

export const names: Record<Key, string> = {
  original: 'Original',
  taller: 'Made taller',
  retrained: 'Retrained',
}

// ---- Final test: ten new starts, 9201 to 9210 ----
export type Walk = { controller: Key; network: string; start: string; side: number; turn: number; height: number; forward: number; passed: boolean }

const before: Walk[] = readCsv(originalCsv)
  .filter(row => row.mode === 'baseline' || row.mode === 'neural')
  .map(row => ({
    controller: row.mode === 'baseline' ? 'original' : 'taller',
    network: '',
    start: row.seed,
    side: Math.abs(Number(row.sideways_m)) * 100,
    turn: Number(row.max_abs_yaw_deg),
    height: Number(row.mean_visual_top_height_m) * 100,
    forward: Number(row.forward_m),
    passed: row.pass_10deg === 'True',
  }))

const after: Walk[] = readCsv(finalCsv).map(row => ({
  controller: 'retrained',
  network: row.seed,
  start: row.start,
  side: Math.abs(Number(row.sideways_m)) * 100,
  turn: Number(row.peak_heading_deg),
  height: Number(row.top_height_m) * 100,
  forward: Number(row.forward_m),
  passed: row.passed === 'True',
}))

export const finalWalks = [...before, ...after]

export function summary(controller: Key) {
  const walks = finalWalks.filter(walk => walk.controller === controller)
  return {
    n: walks.length,
    passed: walks.filter(walk => walk.passed).length,
    side: mean(walks.map(walk => walk.side)),
    worst: Math.max(...walks.map(walk => walk.side)),
    turn: mean(walks.map(walk => walk.turn)),
    height: mean(walks.map(walk => walk.height)),
    forward: mean(walks.map(walk => walk.forward)),
  }
}

// ---- Recorded paths of the final test, one point every 0.16 s ----
export const tracks = paths as unknown as Record<Key, Record<string, [number, number][]>>
export const featuredStart = '9201'

// ---- Steering test: ten starts, 6901 to 6910 ----
export const steering = ['original', 'distilled'].map(mode => ({
  mode,
  runs: readCsv(steeringCsv).filter(row => row.mode === mode)
    .map(row => ({ start: row.seed, turn: Number(row.max_abs_yaw_deg), side: Math.abs(Number(row.sideways_m)) * 100 })),
}))

// ---- Height study: three starts, 7601 to 7603 ----
export const baseline = upright.find(row => row.mode === 'baseline')!
export const heightNetwork = upright.find(row => row.mode === 'neural')!

const fixed = new Map<number, number>()
for (const row of [...scan, ...upright]) {
  if (row.mode === 'neural') continue
  const rad = row.mode === 'baseline' ? 0 : Number(row.mode.slice('fixed'.length)) / 100
  fixed.set(rad, row.mean_abs_final_y_m * 100)
}
export const kneeCurve = [...fixed].sort((a, b) => a[0] - b[0]).map(([rad, side]) => ({ rad, side }))

// ---- Energy estimate, the same sums as energy/estimate.py ----
const sizes: Record<string, [hidden: number, steps: number, label: string]> = {
  N_h32: [32, 0, 'Standard, 2 × 32 neurons'],
  N_h64: [64, 0, 'Standard, 2 × 64 neurons'],
  N_standard: [128, 0, 'Standard, 2 × 128 neurons'],
  C_gentle: [128, 16, 'Spiking, 2 × 128 neurons'],
  L_lean: [128, 4, 'Lean spiking, 2 × 128 neurons'],
  L_lean_h64: [64, 4, 'Lean spiking, 2 × 64 neurons'],
}
const energyRows = readCsv(energyCsv)

export const energy = Object.entries(sizes).map(([setup, [hidden, steps, label]]) => {
  const walks = energyRows.filter(row => row.setup === setup)
  let macs = 350 * hidden + hidden * hidden + hidden * 12
  let adds = 0
  if (steps) {
    const events = (field: string) => mean(walks.map(row => Number(row[field])))
    macs = 2 * hidden * steps + 3 * 350 * 3
    adds = (events('input_events') + events('layer1_events')) * hidden + events('layer2_events') * 12 + 350 * 3 * steps
  }
  return {
    setup, label, spiking: steps > 0, walks: walks.length,
    passed: walks.filter(row => row.passed === 'True').length,
    microjoules: (macs * 4.6 + adds * 0.9) / 1e6,
  }
})
