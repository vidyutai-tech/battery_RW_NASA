# 40% in 30 min: GP-BO vs random search vs CCCV (Transformer temperature)

Energy target 40% of nominal energy within 30 min. Temperature plotted as **physics + Transformer residual**; reward / Q_loss / current / voltage from the saved GP-BO search (not re-optimized).

- **GP-BO (shown)**: shared shape **Three-stage charging**.
- **CCCV 1.0 A, no time limit**: reward reference (reward 0).
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).

## RW9

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 49.03 | 24.62 | 24.62 | 0.0 | 1.6554e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 4.5 → 3.0 → 2.0 A | 16.85 | 28.13 | 28.59 | 636.7 | 1.3322e-04 | 83.90% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 17.27 | 28.01 | 28.45 | 649.7 | 1.3073e-04 | 84.21% |
| Random | Three-stage charging, 4.5 → 3.0 → 2.0 A | 16.65 | 28.26 | 28.70 | 642.1 | 1.3289e-04 | 83.94% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible three-stage charging trial (shape shared by all cells where feasible).

## RW10

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 49.05 | 24.44 | 24.44 | 0.0 | 1.6372e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 17.80 | 27.03 | 27.86 | 643.0 | 1.2844e-04 | 84.31% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 17.03 | 27.01 | 27.86 | 674.3 | 1.2595e-04 | 84.61% |
| Random | Three-stage charging, 4.5 → 3.0 → 2.0 A | 16.53 | 27.19 | 28.02 | 666.6 | 1.2801e-04 | 84.36% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible three-stage charging trial (shape shared by all cells where feasible).

## RW11

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 48.97 | 24.75 | 24.75 | 0.0 | 1.6645e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.0 A | 18.18 | 28.19 | 28.70 | 595.4 | 1.3628e-04 | 83.62% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 17.87 | 28.20 | 28.71 | 610.5 | 1.3505e-04 | 83.77% |
| Random | Three-stage charging, 4.5 → 3.0 → 2.0 A | 17.43 | 28.28 | 28.82 | 601.2 | 1.3700e-04 | 83.54% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible three-stage charging trial (shape shared by all cells where feasible).

## RW12

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 48.95 | 24.80 | 24.80 | 0.0 | 1.6740e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 19.65 | 28.53 | 28.50 | 534.3 | 1.4228e-04 | 83.00% |
| GP-BO (best) | Two-stage charging, 3.0 → 2.0 A | 19.63 | 28.47 | 28.50 | 535.2 | 1.4221e-04 | 83.01% |
| Random | Three-stage charging, 3.0 → 2.0 → 1.0 A | 19.68 | 28.59 | 28.50 | 532.5 | 1.4242e-04 | 82.98% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: best feasible three-stage charging trial (shape shared by all cells where feasible).

