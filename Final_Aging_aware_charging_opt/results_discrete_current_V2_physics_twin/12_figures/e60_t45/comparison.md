# 60% in 45 min: GP-BO vs random search vs CCCV (Transformer temperature)

Energy target 60% of nominal energy within 45 min. Temperature plotted as **physics + Transformer residual**; reward / Q_loss / current / voltage from the saved GP-BO search (not re-optimized).

- **GP-BO (shown)**: shared shape **Three-stage charging**.
- **CCCV 1.0 A, no time limit**: reward reference (reward 0).
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).

## RW9

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.82 | 24.95 | 24.95 | 0.0 | 2.2742e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 33.70 | 27.96 | 27.77 | 601.8 | 1.9797e-04 | 82.59% |
| GP-BO (best) | Two-stage charging, 2.0 → 1.5 A | 36.65 | 27.67 | 27.57 | 620.7 | 1.9125e-04 | 83.18% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.83 | 24.87 | 24.87 | 0.0 | 2.2511e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 29.68 | 27.50 | 27.99 | 649.1 | 1.9496e-04 | 82.68% |
| GP-BO (best) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 29.52 | 27.56 | 28.04 | 650.7 | 1.9503e-04 | 82.67% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.70 | 25.13 | 25.13 | 0.0 | 2.2898e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 2.0 → 1.5 → 1.0 A | 37.43 | 27.83 | 28.03 | 564.7 | 1.9837e-04 | 82.67% |
| GP-BO (best) | Two-stage charging, 2.0 → 1.5 A | 36.88 | 27.83 | 28.03 | 585.2 | 1.9653e-04 | 82.83% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.68 | 25.12 | 25.12 | 0.0 | 2.2996e-04 | 80.00% |
| GP-BO (shown) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 34.75 | 28.80 | 28.44 | 514.2 | 2.0944e-04 | 81.78% |
| GP-BO (best) | Two-stage charging, 2.0 → 1.5 A | 37.17 | 28.56 | 28.24 | 548.9 | 2.0165e-04 | 82.46% |

GP-BO (shown) selection: best feasible three-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

