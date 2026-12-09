# 50% in 30 min: GP-BO vs random search vs CCCV

Energy target 50% of nominal energy within 30 min, from 20% SOC at T_bat(0) = 24 °C, T_env = 24 °C.

- **GP-BO (shown)**: one current shape for all cells, **Four-stage charging** (the shape with a feasible trial on the most cells; CCCV-searched trials last); each cell's best feasible trial of it.
- **GP-BO (best)**: best feasible trial of this case's GP-BO search, any shape.
- **Random**: not shown (no random search with this energy target).
- **CCCV 1.0 A, no time limit**: the reward reference (reward 0), run with the main search's 150 min limit instead of this case's limit. Where its row is marked infeasible, the twin reaches the voltage limit at 1.0 A before the energy target, so reward 0 is a partial charge.
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).
- `validation_table.md` compares the shown profiles with CCCV 1.0 A under this case's own limits.

## RW9

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 60.92 | 24.87 | 0.0 | 1.9655e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 25.68 | 28.64 | 501.9 | 1.7843e-04 | 81.84% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 23.95 | 28.28 | 591.4 | 1.7065e-04 | 82.64% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 61.95 | 24.00 | 0.0 | 1.9100e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 23.02 | 27.80 | 589.5 | 1.6560e-04 | 82.66% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 25.15 | 27.26 | 596.3 | 1.6160e-04 | 83.08% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 28.98 | 25.87 | 0.0 | 1.1896e-04 | infeasible |
| GP-BO (shown) | Pulsed charging, 3.0 A | 29.57 | 27.39 | 155.8 | 1.7741e-04 | 70.17% |
| GP-BO (best) | Pulsed charging, 3.0 A | 29.57 | 27.39 | 155.8 | 1.7741e-04 | 70.17% |

GP-BO (shown) selection: no feasible four-stage charging trial on RW11; best feasible trial overall. Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 64.80 | 24.00 | 0.0 | 1.8870e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 28.88 | 28.96 | 375.5 | 1.7622e-04 | 81.32% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 28.82 | 28.96 | 378.3 | 1.7598e-04 | 81.35% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

