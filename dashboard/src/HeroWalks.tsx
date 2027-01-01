import { useEffect, useRef, useState } from 'react'
import { featuredStart, names, tracks, type Key } from './data'

const order: Key[] = ['original', 'taller', 'retrained']
const walkSeconds = 8

/** The same three walks as the "9201" lines in the path chart, filmed side by side. */
export function HeroWalks() {
  const video = useRef<HTMLVideoElement>(null)
  const [time, setTime] = useState(walkSeconds)
  const [playing, setPlaying] = useState(false)

  useEffect(() => {
    const node = video.current
    if (!node) return
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let frame = 0
    let pausedByScroll = false
    const tick = () => {
      if (!node.paused) setTime(Math.min(node.currentTime, walkSeconds))
      frame = requestAnimationFrame(tick)
    }
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting && (pausedByScroll || (!calm && node.currentTime === 0))) {
        pausedByScroll = false
        void node.play().catch(() => { /* Autoplay may be blocked. The Play button still works. */ })
      } else if (!entry.isIntersecting && !node.paused) {
        pausedByScroll = true
        node.pause()
      }
    }, { threshold: 0.2 })
    observer.observe(node)
    frame = requestAnimationFrame(tick)
    return () => { observer.disconnect(); cancelAnimationFrame(frame) }
  }, [])

  const offset = (key: Key) => {
    const track = tracks[key][featuredStart]
    const point = track[Math.min(track.length - 1, Math.round(time / 0.16))]
    return Math.round(Math.abs(point[1]) * 100)
  }

  return (
    <div className="walks">
      <ul className="walks-legend">
        {order.map(key => (
          <li key={key}><i className={'key ' + key} /><span>{names[key]}</span><b>{offset(key)} cm</b><small>from its line</small></li>
        ))}
      </ul>
      <video ref={video} src="/media/three-walks.mp4" poster="/media/three-walks-poster.jpg" muted loop playsInline preload="metadata"
        width={1280} height={720} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
        aria-label="Three simulated robot dogs walk forward for eight seconds, each beside its own coloured line. The middle one faces forward but moves steadily away from its line." />
      <button type="button" onClick={() => {
        const node = video.current!
        if (node.paused) void node.play()
        else node.pause()
      }}>{playing ? 'Pause' : 'Play'}</button>
    </div>
  )
}
