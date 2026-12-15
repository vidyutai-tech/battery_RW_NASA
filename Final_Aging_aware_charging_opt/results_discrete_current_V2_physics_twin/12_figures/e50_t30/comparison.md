# 50% in 30 min: GP-BO vs random search vs CCCV

Energy target 50% of nominal energy within 30 min, from 20% SOC at T_bat(0) = 24 °C, T_env = 24 °C.

- **GP-BO (shown)**: one current shape for all cells, **Three-stage charging** (the shape with a feasible trial on the most cells; CCCV-searched trials last); each cell's best feasible trial of it.
- **GP-BO (best)**: best feasible trial of this case's GP-BO search, any shape.
- **Random**: not shown (no random search with this energy target).
- **CCCV 1.0 A, no time limit**: the reward reference (reward 0), run with the main search's 150 min limit instead of this case's limit. Where its row is marked infeasible, the twin reaches the voltage limit at 1.0 A before the energy target, so reward 0 is a partial charge.
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).
- `validation_table.md` compares the shown profiles with CCCV 1.0 A under this case's own limits.

## RW9

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 61.00 | 24.79 | 0.0 | 1.9616e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 23.15 | 28.45 | 645.6 | 1.6487e-04 | 83.19% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 23.10 | 28.45 | 648.1 | 1.6464e-04 | 83.21% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 61.02 | 24.65 | 0.0 | 1.9404e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 22.88 | 27.94 | 678.5 | 1.5875e-04 | 83.64% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 22.87 | 27.94 | 679.2 | 1.5869e-04 | 83.64% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 60.90 | 24.94 | 0.0 | 1.9735e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 23.68 | 28.87 | 606.8 | 1.6953e-04 | 82.82% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 23.65 | 28.87 | 608.5 | 1.6939e-04 | 82.83% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 60.88 | 24.96 | 0.0 | 1.9835e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 25.55 | 28.72 | 539.5 | 1.7603e-04 | 82.25% |
| GP-BO (best) | Constant-current charging, 2.0 A | 29.52 | 28.22 | 571.7 | 1.6577e-04 | 83.28% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

