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
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 36.95 | 24.44 | 0.0 | 1.3510e-04 | 80.00% |
| GP-BO (shown) | Two-stage charging, 3.0 → 2.0 A | 12.15 | 27.99 | 629.6 | 9.8193e-05 | 85.46% |
| GP-BO (best) | Constant-current charging, 3.0 A | 11.77 | 28.23 | 647.1 | 9.6926e-05 | 85.65% |

GP-BO (shown) selection: best feasible two-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 36.95 | 24.23 | 0.0 | 1.3365e-04 | 80.00% |
| GP-BO (shown) | Two-stage charging, 3.0 → 2.0 A | 11.87 | 27.47 | 650.1 | 9.4615e-05 | 85.84% |
| GP-BO (best) | Constant-current charging, 3.0 A | 11.75 | 27.54 | 655.5 | 9.4255e-05 | 85.90% |

GP-BO (shown) selection: best feasible two-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 36.88 | 24.55 | 0.0 | 1.3568e-04 | 80.00% |
| GP-BO (shown) | Two-stage charging, 3.0 → 2.0 A | 12.30 | 28.42 | 608.9 | 1.0064e-04 | 85.17% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 12.00 | 28.60 | 621.6 | 9.9605e-05 | 85.32% |

GP-BO (shown) selection: best feasible two-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 36.88 | 24.63 | 0.0 | 1.3657e-04 | 80.00% |
| GP-BO (shown) | Two-stage charging, 3.0 → 2.0 A | 14.08 | 28.15 | 517.3 | 1.0918e-04 | 84.01% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 13.78 | 28.30 | 524.9 | 1.0886e-04 | 84.06% |

GP-BO (shown) selection: best feasible two-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

