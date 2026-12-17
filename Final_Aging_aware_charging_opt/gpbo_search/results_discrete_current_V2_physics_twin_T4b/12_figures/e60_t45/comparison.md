# 60% in 45 min: GP-BO vs random search vs CCCV

Energy target 60% of nominal energy within 45 min, from 20% SOC at T_bat(0) = 24 °C, T_env = 24 °C.

- **GP-BO (shown)**: one current shape for all cells, **Three-stage charging** (the shape with a feasible trial on the most cells; CCCV-searched trials last); each cell's best feasible trial of it.
- **GP-BO (best)**: best feasible trial of this case's GP-BO search, any shape.
- **Random**: not shown (no random search with this energy target).
- **CCCV 1.0 A, no time limit**: the reward reference (reward 0), run with the main search's 150 min limit instead of this case's limit. Where its row is marked infeasible, the twin reaches the voltage limit at 1.0 A before the energy target, so reward 0 is a partial charge.
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).
- `validation_table.md` compares the shown profiles with CCCV 1.0 A under this case's own limits.

## RW9

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.82 | 24.73 | 0.0 | 2.2154e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 33.68 | 27.77 | 605.9 | 1.9791e-04 | 82.13% |
| GP-BO (best) | Two-stage charging, 2.0 → 1.5 A | 36.65 | 27.57 | 622.8 | 1.9125e-04 | 82.74% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.83 | 24.24 | 0.0 | 2.1330e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 29.68 | 28.00 | 645.3 | 1.9498e-04 | 81.72% |
| GP-BO (best) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 29.52 | 28.04 | 646.8 | 1.9499e-04 | 81.72% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.70 | 25.27 | 0.0 | 2.2670e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 33.88 | 28.28 | 583.7 | 2.0407e-04 | 82.00% |
| GP-BO (best) | Two-stage charging, 2.0 → 1.5 A | 36.87 | 28.03 | 604.0 | 1.9646e-04 | 82.67% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.68 | 25.17 | 0.0 | 2.2513e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 34.02 | 28.55 | 484.8 | 2.1093e-04 | 81.26% |
| GP-BO (best) | Two-stage charging, 2.0 → 1.5 A | 37.17 | 28.24 | 529.7 | 2.0166e-04 | 82.09% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

