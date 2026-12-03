# 40% in 30 min: GP-BO vs random search vs CCCV

Energy target 40% of nominal energy within 30 min, from 20% SOC at 24 °C.

- **GP-BO (two-step)**: best feasible trial of this case's GP-BO search whose current is a real two-step.
- **GP-BO (best)**: best feasible trial of this case's GP-BO search, any family.
- **Random**: best main random-search trial (same energy target) that finishes within the time limit.
- **CCCV 1.0 A, no time limit**: the reward reference; it needs more than the time limit.
- **Index @ 600**: relative capacity index after 600 sessions. Index: cumulative session Q_loss, scaled so CCCV 1.0 A reaches 80% at 600 cycles (an assumed anchor, not a fitted capacity fade).

## RW9

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 51.93 | 24.11 | 0.0 | 1.6782e-04 | 80.00% |
| CCCV 2.0 A | CCCV, 2.0/1.5 A | 26.25 | 27.80 | 443.1 | 1.4464e-04 | 82.76% |
| GP-BO (two-step) | Two-step, 3.0/2.0/1.5/1.0 A | 24.48 | 28.12 | 414.0 | 1.5088e-04 | 82.02% |
| GP-BO (best) | CCCV, 2.0/1.5 A | 26.25 | 27.80 | 443.1 | 1.4464e-04 | 82.76% |
| Random | Two-step, 2.0/1.5 A | 26.25 | 27.80 | 443.1 | 1.4464e-04 | 82.76% |

GP-BO (two-step) selection: best feasible trial whose current is a real two-step. Random selection: best feasible trial whose current is a real two-step.

## RW10

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 52.30 | 24.00 | 0.0 | 1.6538e-04 | 80.00% |
| CCCV 2.0 A | CCCV, 2.0 A | 24.92 | 26.81 | 524.5 | 1.3476e-04 | 83.70% |
| GP-BO (two-step) | Two-step, 2.0/1.5 A | 25.05 | 26.79 | 519.3 | 1.3517e-04 | 83.65% |
| GP-BO (best) | CCCV, 2.0 A | 24.92 | 26.81 | 524.5 | 1.3476e-04 | 83.70% |
| Random | Two-step, 2.0/1.5 A | 25.05 | 26.79 | 519.3 | 1.3517e-04 | 83.65% |

GP-BO (two-step) selection: best feasible trial whose current is a real two-step. Random selection: best feasible trial whose current is a real two-step.

## RW11

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 51.07 | 25.09 | 0.0 | 1.7263e-04 | 80.00% |
| CCCV 2.0 A | CCCV, 2.0 A | 25.33 | 26.23 | 608.7 | 1.3340e-04 | 84.54% |
| GP-BO (two-step) | Two-step, 3.0/2.0 A | 16.62 | 28.37 | 773.4 | 1.2798e-04 | 85.17% |
| GP-BO (best) | CCCV, 3.0 A | 16.58 | 28.38 | 774.9 | 1.2791e-04 | 85.18% |
| Random | Two-step, 4.5/3.0/2.0 A | 16.80 | 28.54 | 725.8 | 1.3334e-04 | 84.55% |

GP-BO (two-step) selection: best feasible trial whose current is a real two-step. Random selection: best feasible trial whose current is a real two-step.

## RW12

| Method | Profile (levels used) | Time (min) | Peak T (°C) | Reward | Q_loss | Index @ 600 |
|---|---|---:|---:|---:|---:|---:|
| CCCV 1.0 A, no time limit | CCCV, 1.0 A | 55.83 | 24.00 | 0.0 | 1.6596e-04 | 80.00% |
| CCCV 2.0 A | CCCV, 2.0 A | 25.02 | 27.15 | 442.9 | 1.4259e-04 | 82.82% |
| GP-BO (two-step) | Two-step, 2.0/1.5 A | 25.18 | 27.15 | 436.5 | 1.4308e-04 | 82.76% |
| GP-BO (best) | CCCV, 4.5/2.0 A | 25.03 | 27.04 | 461.0 | 1.4053e-04 | 83.06% |
| Random | Two-step, 2.0/1.5 A | 25.18 | 27.15 | 436.5 | 1.4308e-04 | 82.76% |

GP-BO (two-step) selection: best feasible trial whose current is a real two-step. Random selection: best feasible trial whose current is a real two-step.

