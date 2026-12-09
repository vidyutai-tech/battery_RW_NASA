# 60% in 45 min: GP-BO vs random search vs CCCV

Energy target 60% of nominal energy within 45 min, from 20% SOC at T_bat(0) = 24 °C, T_env = 24 °C.

- **GP-BO (shown)**: one current shape for all cells, **Four-stage charging** (the shape with a feasible trial on the most cells; CCCV-searched trials last); each cell's best feasible trial of it.
- **GP-BO (best)**: best feasible trial of this case's GP-BO search, any shape.
- **Random**: not shown (no random search with this energy target).
- **CCCV 1.0 A, no time limit**: the reward reference (reward 0), run with the main search's 150 min limit instead of this case's limit. Where its row is marked infeasible, the twin reaches the voltage limit at 1.0 A before the energy target, so reward 0 is a partial charge.
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).
- `validation_table.md` compares the shown profiles with CCCV 1.0 A under this case's own limits.

## RW9

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.75 | 24.97 | 0.0 | 2.2795e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 32.40 | 28.38 | 523.7 | 2.0958e-04 | 81.61% |
| GP-BO (best) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 32.07 | 28.31 | 561.9 | 2.0519e-04 | 82.00% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 74.20 | 24.00 | 0.0 | 2.2072e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 28.73 | 27.90 | 591.2 | 1.9764e-04 | 82.09% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 30.93 | 27.56 | 607.4 | 1.9264e-04 | 82.54% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 28.98 | 25.87 | 0.0 | 1.1896e-04 | infeasible |
| GP-BO (shown) | Pulsed charging, 3.0 A | 36.40 | 26.94 | 73.6 | 2.0856e-04 | 64.94% |
| GP-BO (best) | Pulsed charging, 3.0 A | 36.40 | 26.94 | 73.6 | 2.0856e-04 | 64.94% |

GP-BO (shown) selection: no feasible four-stage charging trial on RW11; best feasible trial overall. Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 77.80 | 24.00 | 0.0 | 2.1993e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 34.68 | 28.96 | 392.7 | 2.0751e-04 | 81.13% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 34.73 | 28.93 | 398.0 | 2.0684e-04 | 81.19% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

