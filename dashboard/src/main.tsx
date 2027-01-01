import { createRoot } from 'react-dom/client'
import '@fontsource-variable/schibsted-grotesk'
import scanSummary from './evidence/extension_scan-summary.json?url'
import uprightSummary from './evidence/development-summary.json?url'
import scanEpisodes from './evidence/extension_scan-episodes.csv?url'
import uprightEpisodes from './evidence/development-episodes.csv?url'
import finalCsv from './evidence/walk-tall-final.csv?url'
import originalCsv from './evidence/walk-tall-original-networks.csv?url'
import steeringCsv from './evidence/steering-holdout-6901-6910.csv?url'
import energyCsv from './evidence/energy-walks.csv?url'
import { names, summary, type Key } from './data'
import { EnergyChart, FinalDots, FirstWalks, KneeChart, Neuron, PathChart, SteeringChart, TwoMeasures } from './charts'
import { HeroWalks } from './HeroWalks'
import { Recordings } from './Recordings'
import './styles.css'

const repo = 'https://github.com/MoiseIranejeje/NeuroStride_Starter'
const file = (path: string) => repo + '/blob/main/' + path
const results: Key[] = ['original', 'taller', 'retrained']

const downloads = [
  ['Final test, retrained networks', finalCsv, 'walk-tall-final.csv'],
  ['Final test, original networks', originalCsv, 'walk-tall-original-networks.csv'],
  ['Steering test', steeringCsv, 'steering-holdout-6901-6910.csv'],
  ['Energy test', energyCsv, 'energy-walks.csv'],
  ['Height network, every walk', uprightEpisodes, 'development-episodes.csv'],
  ['Height network, averages', uprightSummary, 'development-summary.json'],
  ['Knee settings, every walk', scanEpisodes, 'extension_scan-episodes.csv'],
  ['Knee settings, averages', scanSummary, 'extension_scan-summary.json'],
] as const

function App() {
  const retrained = summary('retrained')
  return (
    <>
      <a className="skip-link" href="#story">Skip to the story</a>
      <header className="site-header">
        <div className="wide">
          <a href="#top" className="brand">NeuroStride</a>
          <nav aria-label="Sections">
            <a href="#story">Story</a>
            <a href="#results">Results</a>
            <a href="#failed">What failed</a>
            <a href="#recordings">Recordings</a>
            <a href={repo}>Code</a>
          </nav>
        </div>
      </header>

      <main id="top">
        <section className="hero" aria-labelledby="hero-heading">
          <div className="wide hero-copy">
            <h1 id="hero-heading">The robot that faced forward and walked sideways</h1>
            <p>Three walks from the same starting position, in simulation. The robot in the middle turned the least of the three. It also ended 67 cm from its line. This is how we found out why, and how the one on the right learned to do better.</p>
          </div>
          <HeroWalks />
        </section>

        <section className="text intro" id="story">
          <p>NeuroStride is a student project about a simulated robot dog, the Unitree Go2. Its walking and steering come from spiking neural networks. An ordinary artificial neuron passes on a number. A spiking neuron stays silent until enough input has built up, then sends one pulse, a little like the cells in a brain.</p>
          <p>Move the slider. Too little input leaks away and the neuron never fires.</p>
          <Neuron />
          <p>The walking network reads 350 sensor values and uses 256 of these neurons to choose where 12 joints should go, 50 times a second. Here is what happened when we asked it to walk.</p>
        </section>

        <article className="chapter text">
          <p className="date">November 2026</p>
          <h2>A controller that did nothing got the better score</h2>
          <p>Before the robot dog, there was a simpler four-legged simulation called Ant and an ordinary neural network. After 20,480 training steps it scored 491 points on average.</p>
          <p>Then we tested a controller that sends zero to every motor. It stood still for 25 seconds, moved about one millimetre and scored 497.</p>
          <p>The score paid for staying upright, so standing still was worth more than trying to walk. From then on, every test had to measure what the robot did: how long, how far and how straight.</p>
        </article>

        <article className="chapter text">
          <p className="date">14 to 17 November</p>
          <h2>The first walk lasted 3.6 seconds</h2>
          <p>The spiking network learned by imitation. It copied a walking network that someone else had already trained, which we call the teacher. On recorded data the copy looked close. On its own legs it sank to the floor in under four seconds.</p>
          <p>A small copying mistake puts the robot in a position the teacher never showed it, and the next mistake is bigger. So we let the robot walk, recorded the positions it got itself into, and asked the teacher what it would have done there. Version 3 finished all 8 seconds.</p>
          <FirstWalks />
        </article>

        <article className="chapter text">
          <p className="date">21 November</p>
          <h2>Learning to face forward</h2>
          <p>It walked, but it curved. A second spiking network was given one job: notice when the robot is turning away from straight ahead, and turn it back. The first one that worked still let it turn about 13 degrees. Its replacement kept every one of ten new walks under 8.</p>
          <SteeringChart />
          <p>It copied a hand-written steering formula and did about as well as the formula. The same test also held a clue. The robot now turned less, but it ended 11 cm from its line instead of 2.</p>
        </article>

        <article className="chapter text">
          <p className="date">24 November</p>
          <h2>Then we made it taller</h2>
          <p>The robot walked with bent knees, about 36 cm tall. A third spiking network straightened them, and the robot rose to 39.5 cm. It went farther. It turned less than half as much as before. By the measure we had been improving for a week, this was the best walk yet.</p>
          <p>It failed all three tests.</p>
          <TwoMeasures />
          <p>The robot was facing forward while sliding sideways, like a shopping trolley with a bad wheel. The steering network only sees which way the robot is facing, so it had nothing to correct.</p>
        </article>

        <article className="chapter text">
          <p className="date">24 November, the same day</p>
          <h2>Was it the network, or the knees?</h2>
          <p>We took the height network out and straightened the knees by fixed amounts instead. The slide came back. The smallest change did no harm, but after that the slide grew with every increase, and the height network landed close to the same curve. Changing the posture was enough to cause the slide.</p>
          <KneeChart />
        </article>

        <article className="chapter text">
          <p className="date">1 January 2027</p>
          <h2>The teacher was sliding too</h2>
          <p>We asked the teacher to walk straight ahead and watched where it ended: about 18 cm to the left. Our network had copied the walk, and the slide came with it.</p>
          <p>So we changed the lesson. During practice, whenever the robot was off its line, the teacher was told to step back towards it. The robot also practised standing tall from the first round, instead of having its knees straightened after it had learned to walk. Then we trained it again, more gently.</p>
          <PathChart />
        </article>

        <section className="results" id="results">
          <div className="text">
            <h2>The final test</h2>
            <p>The pass rules were written down before the test. A walk passes if the robot stays up for 8 seconds, goes at least 1.5 m, ends within 25 cm of its line and never turns more than 10 degrees. We trained five networks from scratch and gave each one ten starts that no network had seen.</p>
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Final test results">
              <table className="result-table">
                <thead><tr><th scope="col">Averages</th>{results.map(key => <th scope="col" key={key}><i className={'key ' + key} />{names[key]}</th>)}</tr></thead>
                <tbody>
                  <tr><th scope="row">Walks passed</th>{results.map(key => <td key={key}><b>{summary(key).passed} of {summary(key).n}</b></td>)}</tr>
                  <tr><th scope="row">Distance from the line</th>{results.map(key => <td key={key}>{summary(key).side.toFixed(1)} cm</td>)}</tr>
                  <tr><th scope="row">Height</th>{results.map(key => <td key={key}>{summary(key).height.toFixed(1)} cm</td>)}</tr>
                  <tr><th scope="row">Largest turn</th>{results.map(key => <td key={key}>{summary(key).turn.toFixed(1)}°</td>)}</tr>
                  <tr><th scope="row">Distance forward</th>{results.map(key => <td key={key}>{summary(key).forward.toFixed(1)} m</td>)}</tr>
                </tbody>
              </table>
            </div>
            <p>The retrained robot stands about 3.5 cm taller than the original. Its worst walk ended {retrained.worst.toFixed(1)} cm from the line. Walks by the same network are alike, so this is closer to five independent trials than to fifty.</p>
            <FinalDots />
            <p>Five networks matter more than one good run. Earlier the same day, we retrained the older walking network 12 times and added the height network to each. Four of those fell at least once, six drifted too far on every start, and only two passed.</p>
          </div>
        </section>

        <section className="text" id="failed">
          <h2>What did not work</h2>
          <h3>Saving energy</h3>
          <p>Spiking networks are often studied because they might use less energy. Ours does not. By our estimate it needs about four times the energy of a standard network of the same size, and about twenty times that of the smallest standard network that did the same walk. Those standard networks also walked a little straighter.</p>
          <EnergyChart />
          <p>About 90% of the work is turning the 350 sensor values into pulses. When we cut those pulses to save energy, the walk became unreliable.</p>
          <h3>Other dead ends</h3>
          <ul className="plain">
            <li><strong>Steering back to the line.</strong> A small extra network cut the slide from 65.5 to 12.5 cm, but only by turning the robot past the 10 degree limit. It also missed its target on newly trained walking networks, with 19 of 24 passes when the rule asked for 20.</li>
            <li><strong>Correcting for speed.</strong> A speed-aware version passed its safety rule on 10 of 10 walks at 0.55 m/s and only 5 of 10 at 0.35 m/s.</li>
            <li><strong>Raising the body in small steps.</strong> It passed 0 of 50 walks. Part of that was our own setup mistake. A corrected version passed 20 of 30.</li>
            <li><strong>Slopes.</strong> In November the robot could not hold its heading on a 2 degree slope. The teacher could. The new networks have not been tried on one.</li>
          </ul>
          <h3>What we cannot claim</h3>
          <p>Everything here happened in simulation, on flat ground, in walks of 8 seconds. The robot covers about 2.5 m when it is asked for 3.6. Its body still rocks by about 6 degrees. Position and heading come from the simulator, and a real robot would have to estimate them. No real robot has run any of this.</p>
        </section>

        <section className="wide" id="recordings">
          <h2>Watch the walks from the height study</h2>
          <p className="lede">Every recording from the November tests, including the failures.</p>
          <Recordings />
        </section>

        <section className="text" id="check">
          <h2>Check it yourself</h2>
          <p>Every number on this page comes from files in the public repository, in <a href={repo + '/tree/main/evidence'}>evidence</a> and in the folder of each test. The rules for the later tests were written before the runs they judge: <a href={file('tall_walk/PROTOCOL.md')}>retraining</a>, <a href={file('energy/PROTOCOL.md')}>energy</a>, <a href={file('speed_aware/PROTOCOL.md')}>speed</a>.</p>
          <ul className="downloads">{downloads.map(([label, url, name]) => <li key={name}><a href={url} download={name}>{label}</a></li>)}</ul>
        </section>
      </main>

      <footer>
        <div className="text">
          <h2>Who did what</h2>
          <p>I brought the ideas, guided the work, judged the results and ran the original experiments myself. The code for the original study was written by AI, mainly OpenAI Codex, under my direction. The tests and retraining of 1 January 2027 were coded and run by Claude, an AI assistant, at my direction. Claude also built this page with me. You can find me on <a href="https://github.com/MoiseIranejeje">GitHub</a>.</p>
          <p>I did not build everything from zero. The teacher network comes from <a href="https://github.com/Ashfak-Kausik/rl-locomotion-learning">rl-locomotion-learning</a>, based on <a href="https://github.com/Improbable-AI/walk-these-ways">walk-these-ways</a>. I did not train it. The robot model comes from <a href="https://github.com/google-deepmind/mujoco_menagerie">MuJoCo Menagerie</a>. My starting point for reading was Jiang et al., <a href="https://arxiv.org/html/2310.05022v2">Fully Spiking Neural Network for Legged Robots</a>.</p>
        </div>
      </footer>
    </>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
