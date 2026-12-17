# 60% in 30 min: GP-BO vs random search vs CCCV (Transformer temperature)

Energy target 60% of nominal energy within 30 min. Temperature plotted as **physics + Transformer residual**; reward / Q_loss / current / voltage from the saved GP-BO search (not re-optimized).

- **GP-BO (shown)**: shared shape **Four-stage charging**.
- **CCCV 1.0 A, no time limit**: reward reference (reward 0).
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).

## RW9

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.82 | 24.95 | 24.95 | 0.0 | 2.2742e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 29.90 | 28.95 | 28.46 | 585.2 | 2.0547e-04 | 81.93% |
| GP-BO (best) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 29.40 | 29.14 | 28.70 | 589.1 | 2.0566e-04 | 81.91% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.83 | 24.87 | 24.87 | 0.0 | 2.2511e-04 | 80.00% |
| GP-BO (shown) | Four-stage charging, 4.5 → 3.0 → 2.0 → 1.5 A | 29.55 | 27.48 | 28.06 | 619.4 | 1.9896e-04 | 82.32% |
| GP-BO (best) | Three-stage charging, 3.0 → 2.0 → 1.5 A | 29.52 | 27.56 | 28.04 | 650.7 | 1.9503e-04 | 82.67% |

GP-BO (shown) selection: best feasible four-stage charging trial (shape shared by all cells where feasible). Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.70 | 25.13 | 25.13 | 0.0 | 2.2898e-04 | 80.00% |

GP-BO (shown) selection: no feasible trial. Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 72.68 | 25.12 | 25.12 | 0.0 | 2.2996e-04 | 80.00% |

GP-BO (shown) selection: no feasible trial. Random selection: not available.

