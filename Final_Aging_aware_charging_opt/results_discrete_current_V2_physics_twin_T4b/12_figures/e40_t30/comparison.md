# 40% in 30 min: GP-BO vs random search vs CCCV

Energy target 40% of nominal energy within 30 min, from 20% SOC at T_bat(0) = 24 °C, T_env = 24 °C.

- **GP-BO (shown)**: one current shape for all cells, **Three-stage charging** (the shape with a feasible trial on the most cells; CCCV-searched trials last); each cell's best feasible trial of it.
- **GP-BO (best)**: best feasible trial of this case's GP-BO search, any shape.
- **Random**: best main random-search trial of the same shape (same energy target) that finishes within the time limit.
- **CCCV 1.0 A, no time limit**: the reward reference (reward 0), run with the main search's 150 min limit instead of this case's limit. Where its row is marked infeasible, the twin reaches the voltage limit at 1.0 A before the energy target, so reward 0 is a partial charge.
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).
- `validation_table.md` compares the shown profiles with CCCV 1.0 A under this case's own limits.

## RW9

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 49.03 | 24.21 | 0.0 | 1.6102e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.0 A | 17.63 | 28.45 | 648.1 | 1.3208e-04 | 83.59% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 17.27 | 28.45 | 664.7 | 1.3072e-04 | 83.76% |
| Random | Three-stage charging, 4.5 → 3.0 → 2.0 A | 16.65 | 28.70 | 658.7 | 1.3289e-04 | 83.49% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible three-stage charging trial (shape shared by all cells where feasible).

## RW10

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 49.05 | 23.61 | 0.0 | 1.5494e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 18.00 | 27.86 | 635.2 | 1.2903e-04 | 83.34% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 17.05 | 27.86 | 673.3 | 1.2602e-04 | 83.73% |
| Random | Three-stage charging, 4.5 → 3.0 → 2.0 A | 16.53 | 28.02 | 666.7 | 1.2801e-04 | 83.48% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible three-stage charging trial (shape shared by all cells where feasible).

## RW11

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 48.97 | 24.78 | 0.0 | 1.6340e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 18.20 | 28.57 | 613.9 | 1.3555e-04 | 83.41% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 17.87 | 28.71 | 622.1 | 1.3504e-04 | 83.47% |
| Random | Three-stage charging, 4.5 → 3.0 → 2.0 A | 17.43 | 28.82 | 613.8 | 1.3700e-04 | 83.23% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible three-stage charging trial (shape shared by all cells where feasible).

## RW12

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 48.95 | 24.53 | 0.0 | 1.6292e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 19.65 | 28.50 | 523.6 | 1.4228e-04 | 82.53% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 19.63 | 28.51 | 524.6 | 1.4222e-04 | 82.54% |
| Random | Three-stage charging, 3.0 → 2.0 → 1.0 A | 19.68 | 28.50 | 521.8 | 1.4243e-04 | 82.52% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible three-stage charging trial (shape shared by all cells where feasible).

