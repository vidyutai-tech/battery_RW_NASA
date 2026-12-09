# 40% in 30 min: GP-BO vs random search vs CCCV

Energy target 40% of nominal energy within 30 min, from 20% SOC at T_bat(0) = 24 °C, T_env = 24 °C.

- **GP-BO (shown)**: one current shape for all cells, **Four-stage charging** (the shape with a feasible trial on the most cells; CCCV-searched trials last); each cell's best feasible trial of it.
- **GP-BO (best)**: best feasible trial of this case's GP-BO search, any shape.
- **Random**: best main random-search trial of the same shape (same energy target) that finishes within the time limit.
- **CCCV 1.0 A, no time limit**: the reward reference (reward 0), run with the main search's 150 min limit instead of this case's limit. Where its row is marked infeasible, the twin reaches the voltage limit at 1.0 A before the energy target, so reward 0 is a partial charge.
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).
- `validation_table.md` compares the shown profiles with CCCV 1.0 A under this case's own limits.

## RW9

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 48.97 | 24.75 | 0.0 | 1.6570e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 17.90 | 28.87 | 541.6 | 1.4263e-04 | 82.78% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 18.15 | 28.07 | 578.7 | 1.3819e-04 | 83.32% |
| Random | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 17.58 | 28.93 | 554.7 | 1.4157e-04 | 82.91% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible four-stage charging trial (shape shared by all cells where feasible).

## RW10

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 49.65 | 24.00 | 0.0 | 1.6167e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.0 A | 17.08 | 27.72 | 593.8 | 1.3337e-04 | 83.50% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 17.08 | 27.72 | 594.2 | 1.3340e-04 | 83.50% |
| Random | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.0 A | 17.08 | 27.72 | 593.8 | 1.3337e-04 | 83.50% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible four-stage charging trial (shape shared by all cells where feasible).

## RW11

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 28.98 | 25.87 | 0.0 | 1.1896e-04 | infeasible |
| GP-BO (shown) | Pulsed charging, 3.0 A | 23.58 | 27.49 | 244.4 | 1.4564e-04 | 75.51% |
| GP-BO (best) | Pulsed charging, 3.0 A | 23.58 | 27.49 | 244.4 | 1.4564e-04 | 75.51% |
| Random | Pulsed charging, 3.0 A | 29.03 | 27.39 | 36.9 | 1.6201e-04 | 72.76% |

GP-BO (shown) selection: no feasible four-stage charging trial on RW11; best feasible trial overall. Random selection: no feasible four-stage charging trial on RW11; best feasible trial overall.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 51.83 | 24.00 | 0.0 | 1.5896e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 23.28 | 28.93 | 359.5 | 1.4538e-04 | 81.71% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 23.02 | 28.92 | 374.5 | 1.4399e-04 | 81.88% |
| Random | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 23.12 | 28.94 | 366.6 | 1.4478e-04 | 81.78% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible four-stage charging trial (shape shared by all cells where feasible).

