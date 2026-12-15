# 50% in 20 min: GP-BO vs random search vs CCCV (Transformer temperature)

Energy target 50% of nominal energy within 20 min. Temperature plotted as **physics + Transformer residual**; reward / Q_loss / current / voltage from the saved GP-BO search (not re-optimized).

- **GP-BO (shown)**: shared shape **none**.
- **CCCV 1.0 A, no time limit**: reward reference (reward 0).
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).

## RW9

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 61.00 | 24.79 | 24.79 | 0.0 | 1.9616e-04 | 80.00% |

GP-BO (shown) selection: no feasible trial. Random selection: not available.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 61.02 | 24.65 | 24.65 | 0.0 | 1.9404e-04 | 80.00% |

GP-BO (shown) selection: no feasible trial. Random selection: not available.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 60.90 | 24.94 | 24.94 | 0.0 | 1.9735e-04 | 80.00% |

GP-BO (shown) selection: no feasible trial. Random selection: not available.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 60.88 | 24.96 | 24.96 | 0.0 | 1.9835e-04 | 80.00% |

GP-BO (shown) selection: no feasible trial. Random selection: not available.

