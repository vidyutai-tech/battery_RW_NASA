# 30% in 20 min: GP-BO vs random search vs CCCV

Energy target 30% of nominal energy within 20 min, from 20% SOC at T_bat(0) = 24 °C, T_env = 24 °C.

- **GP-BO (shown)**: one current shape for all cells, **Two-stage charging** (the shape with a feasible trial on the most cells; CCCV-searched trials last); each cell's best feasible trial of it.
- **GP-BO (best)**: best feasible trial of this case's GP-BO search, any shape.
- **Random**: not shown (no random search with this energy target).
- **CCCV 1.0 A, no time limit**: the reward reference (reward 0), run with the main search's 150 min limit instead of this case's limit. Where its row is marked infeasible, the twin reaches the voltage limit at 1.0 A before the energy target, so reward 0 is a partial charge.
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).
- `validation_table.md` compares the shown profiles with CCCV 1.0 A under this case's own limits.

## RW9

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 36.92 | 24.58 | 0.0 | 1.3492e-04 | 80.00% |
| GP-BO (shown) | Two-stage charging, 3.0 → 2.0 A | 14.33 | 27.80 | 525.6 | 1.0576e-04 | 84.32% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 11.37 | 28.58 | 585.2 | 1.0519e-04 | 84.41% |

GP-BO (shown) selection: best feasible two-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 37.33 | 24.00 | 0.0 | 1.3232e-04 | 80.00% |
| GP-BO (shown) | Two-stage charging, 3.0 → 2.0 A | 14.98 | 26.64 | 522.1 | 1.0235e-04 | 84.53% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 11.20 | 27.70 | 598.7 | 1.0096e-04 | 84.74% |

GP-BO (shown) selection: best feasible two-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 28.98 | 25.87 | 0.0 | 1.1896e-04 | infeasible |
| GP-BO (shown) | Two-stage charging, 2.0 → 1.5 A | 17.92 | 27.11 | 398.2 | 1.0634e-04 | 82.12% |
| GP-BO (best) | Three-stage charging, 4.5 → 2.0 → 1.5 A | 14.12 | 27.32 | 466.7 | 1.0595e-04 | 82.19% |

GP-BO (shown) selection: best feasible two-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 38.92 | 24.00 | 0.0 | 1.3014e-04 | 80.00% |
| GP-BO (shown) | Two-stage charging, 2.0 → 1.5 A | 19.75 | 27.86 | 280.6 | 1.1865e-04 | 81.77% |
| GP-BO (best) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 17.22 | 28.50 | 367.6 | 1.1261e-04 | 82.69% |

GP-BO (shown) selection: best feasible two-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

