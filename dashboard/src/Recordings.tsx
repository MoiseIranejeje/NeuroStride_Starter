import { useState } from 'react'
import scanCsv from './evidence/extension_scan-episodes.csv?raw'
import uprightCsv from './evidence/development-episodes.csv?raw'
import scanEpisodes from './evidence/extension_scan-episodes.csv?url'
import uprightEpisodes from './evidence/development-episodes.csv?url'
import episodeVideos from './evidence/episode-videos.json'
import { readCsv, type Row } from './data'

const studies = {
  development: { title: 'Height network', rows: readCsv(uprightCsv), csv: uprightEpisodes },
  extension_scan: { title: 'Fixed knee settings', rows: readCsv(scanCsv), csv: scanEpisodes },
} as const

type StudyId = keyof typeof studies

const videos: Record<string, { path: string }> = episodeVideos
// The simulator exports unquoted scalar fields and relative replay paths.
const keyOf = (study: StudyId, row: Row) => study + '/' + row.replay

function modeLabel(mode: string) {
  if (mode === 'baseline') return 'Original'
  if (mode === 'neural') return 'Height network'
  return 'Knees +' + (Number(mode.slice('fixed'.length)) / 100).toFixed(2) + ' rad'
}

const describe = (row: Row) => `${Math.abs(Number(row.sideways_m) * 100).toFixed(1)} cm from the line, largest turn ${Number(row.max_abs_yaw_deg).toFixed(1)}°`

export function Recordings() {
  const [studyId, setStudyId] = useState<StudyId>('development')
  const [start, setStart] = useState('')
  const [outcome, setOutcome] = useState('')
  const [chosen, setChosen] = useState('development/replays/neural_v0.45_seed7601.npz')

  const study = studies[studyId]
  const starts = [...new Set(study.rows.map(row => row.seed))]
  const visible = study.rows.filter(row => (!start || row.seed === start) && (!outcome || row.pass_10deg === outcome))
  const all = (Object.keys(studies) as StudyId[]).flatMap(id => studies[id].rows.map(row => ({ key: keyOf(id, row), row })))
  const active = all.find(item => item.key === chosen)
  const url = videos[chosen] && '/media/' + videos[chosen].path

  return (
    <div className="recordings">
      <div className="player" id="player">
        {active && url && <>
          <video key={url} controls playsInline preload="metadata" src={url} aria-label={`Recording of ${modeLabel(active.row.mode)}, start ${active.row.seed}`} />
          <p><strong>{modeLabel(active.row.mode)}, start {active.row.seed}.</strong> {describe(active.row)}. {active.row.pass_10deg === 'True' ? 'Passed.' : 'Failed.'}</p>
        </>}
      </div>
      <div>
        <div className="filters">
          <label>Study
            <select value={studyId} onChange={event => { setStudyId(event.target.value as StudyId); setStart('') }}>
              {(Object.keys(studies) as StudyId[]).map(id => <option key={id} value={id}>{studies[id].title}</option>)}
            </select>
          </label>
          <label>Start
            <select value={start} onChange={event => setStart(event.target.value)}>
              <option value="">All</option>{starts.map(value => <option key={value}>{value}</option>)}
            </select>
          </label>
          <label>Result
            <select value={outcome} onChange={event => setOutcome(event.target.value)}>
              <option value="">All</option><option value="True">Passed</option><option value="False">Failed</option>
            </select>
          </label>
        </div>
        <p role="status" className="count">{visible.length} of {study.rows.length} recordings</p>
        <ul className="runs">
          {visible.map(row => {
            const key = keyOf(studyId, row)
            return (
              <li key={key}>
                <button type="button" aria-pressed={key === chosen} disabled={!videos[key]} onClick={() => {
                  setChosen(key)
                  document.getElementById('player')?.scrollIntoView({ block: 'nearest' })
                }}>
                  <span>{modeLabel(row.mode)}<small>Start {row.seed}</small></span>
                  <span>{Math.abs(Number(row.sideways_m) * 100).toFixed(1)} cm<small>{row.pass_10deg === 'True' ? 'Passed' : 'Failed'}</small></span>
                </button>
              </li>
            )
          })}
        </ul>
        <a href={study.csv} download>Download this study (CSV)</a>
      </div>
    </div>
  )
}
