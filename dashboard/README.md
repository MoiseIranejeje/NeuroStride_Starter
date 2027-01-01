# NeuroStride website

The public results page: Vite, React, TypeScript and Tailwind. It tells the story of the project in order and draws every chart from the files in `src/evidence/`.

| File in `src/evidence/` | Source |
| --- | --- |
| `walk-tall-final.csv` | `tall_walk/evidence/round2.csv` (copy) |
| `walk-tall-original-networks.csv` | `tall_walk/evidence/original-networks-same-starts.csv` (copy) |
| `energy-walks.csv` | `energy/evidence/walks.csv` (copy) |
| `steering-holdout-6901-6910.csv` | `evidence/steering-holdout-6901-6910.csv` (copy) |
| `paths-9201-9210.json` | `tall_walk/record_paths.py` |
| `development-*` | `go2_snn_upright_walk.py`, starts 7601 to 7603 |
| `extension_scan-*` | `go2_knee_extension_probe.py`, starts 7601 to 7603 |

The averages, pass counts and energy estimates of the later tests are calculated in `src/data.ts` when the page loads. The three numbers in the "first walk" chart are typed in, from `evidence/first-walks.csv`. Numbers in the running text are typed in too, so check them if a data file changes.

See the [Iterate evidence manifest](ITERATE_EVIDENCE.md) for episode identifiers, data fields and recording provenance.

## Run locally

From `dashboard/`, use Node 24 and pnpm 11.25.0.

```sh
pnpm install --frozen-lockfile
pnpm dev
pnpm build
pnpm preview
```

## Vercel deployment and GitHub pull requests

The site is hosted through Vercel, connected to the repository's `main` branch.
The root directory for the Vite project is `dashboard`, build command
`pnpm run build`, and published output is `dist`.

Keep development on feature branches and inspect Vercel PR previews before
merging to `main`. Do not merge unverified dashboard changes into production.

## The video at the top

`public/media/three-walks.mp4` shows three separate simulations from start 9201, drawn in one picture. Make it again with `tall_walk/record_paths.py` and then `tall_walk/film_three_walks.py`. Both need the trained networks, which are not in this repository.

The counters above the video read `paths-9201-9210.json`. Replace the video and that file together.

`go2-hero.*` and the PNG charts in `public/media/` belong to the previous version of the page and the main README.
