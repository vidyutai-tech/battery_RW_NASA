# 50% in 30 min: GP-BO vs random search vs CCCV (Transformer temperature)

Energy target 50% of nominal energy within 30 min. Temperature plotted as **physics + Transformer residual**; reward / Q_loss / current / voltage from the saved GP-BO search (not re-optimized).

- **GP-BO (shown)**: shared shape **Three-stage charging**.
- **CCCV 1.0 A, no time limit**: reward reference (reward 0).
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).

## RW9

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 61.00 | 24.79 | 24.79 | 0.0 | 1.9616e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 23.15 | 28.72 | 28.45 | 645.6 | 1.6487e-04 | 83.19% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 23.10 | 28.55 | 28.45 | 648.1 | 1.6464e-04 | 83.21% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 61.02 | 24.65 | 24.65 | 0.0 | 1.9404e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 23.03 | 27.27 | 27.93 | 678.5 | 1.5933e-04 | 83.58% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 22.85 | 27.26 | 27.94 | 679.2 | 1.5863e-04 | 83.65% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 60.90 | 24.94 | 24.94 | 0.0 | 1.9735e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 23.68 | 28.58 | 28.87 | 606.8 | 1.6953e-04 | 82.82% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 23.65 | 28.59 | 28.88 | 608.5 | 1.6940e-04 | 82.83% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 60.88 | 24.96 | 24.96 | 0.0 | 1.9835e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 25.55 | 29.10 | 28.72 | 539.5 | 1.7602e-04 | 82.25% |
| GP-BO (best) | Constant-current charging, 2.0 A | 29.52 | 28.41 | 28.21 | 571.7 | 1.6577e-04 | 83.29% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

