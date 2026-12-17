# 60% in 30 min: GP-BO vs random search vs CCCV

Energy target 60% of nominal energy within 30 min, from 20% SOC at T_bat(0) = 24 °C, T_env = 24 °C.

- **GP-BO (shown)**: one current shape for all cells, **Four-stage charging** (the shape with a feasible trial on the most cells; CCCV-searched trials last); each cell's best feasible trial of it.
- **GP-BO (best)**: best feasible trial of this case's GP-BO search, any shape.
- **Random**: not shown (no random search with this energy target).
- **CCCV 1.0 A, no time limit**: the reward reference (reward 0), run with the main search's 150 min limit instead of this case's limit. Where its row is marked infeasible, the twin reaches the voltage limit at 1.0 A before the energy target, so reward 0 is a partial charge.
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).
- `validation_table.md` compares the shown profiles with CCCV 1.0 A under this case's own limits.

## RW9

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.82 | 24.73 | 0.0 | 2.2154e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 29.62 | 28.70 | 572.0 | 2.0631e-04 | 81.37% |
| GP-BO (best) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 29.40 | 28.70 | 580.2 | 2.0566e-04 | 81.43% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.83 | 24.24 | 0.0 | 2.1330e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 29.55 | 28.07 | 616.2 | 1.9897e-04 | 81.34% |
| GP-BO (best) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 29.52 | 28.04 | 646.8 | 1.9499e-04 | 81.72% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.70 | 25.27 | 0.0 | 2.2670e-04 | 80.00% |

GP-BO (shown) selection: no feasible trial. Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.68 | 25.17 | 0.0 | 2.2513e-04 | 80.00% |

GP-BO (shown) selection: no feasible trial. Random selection: not available.

