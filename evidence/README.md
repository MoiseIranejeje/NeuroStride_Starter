# Evidence files

Copied from the original results folder. Only the column with local file paths was removed.

| File | What it holds |
| --- | --- |
| `ant-controllers-seed1000.csv` | Early Ant simulation, ten walks each: first trained controller (`ann_v1`), second (`ann_v2`), random and zero commands. `zero` scores 497.0 on average, `ann_v1` 491.4. |
| `first-walks.csv` | The first Go2 walks with spiking networks V1, V2 and V3, one walk each. |
| `steering-holdout-6901-6910.csv` | Ten new starts for three steering controllers: `original` (first spiking network), `distilled` (second spiking network) and `diagnostic` (the formula it copied). |
| `slope-2-degrees.csv` | Spiking networks V5 and V6 and the teacher (`ann`), flat and on a 2 degree slope, two starts. Here `passed_strict` allows turns up to 15 degrees. |
| `gait-retraining-episodes.csv` | 12 retrained walking networks, with and without the height network. |
