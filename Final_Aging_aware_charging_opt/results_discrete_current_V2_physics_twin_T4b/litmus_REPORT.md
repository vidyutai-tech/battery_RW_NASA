# Top-6 cross-cell litmus test

Frozen per-cell digital twins and the saved main GP-BO search (80 evaluations
per family per cell). Same operating box for every cell: SOC₀ = 20 %,
T₀ = 24 °C, T_env = 24 °C, energy target = 40 % of available capacity
energy, V_max = 4.20 V, current levels 1.0, 1.5, 2.0, 3.0, 4.5 A, same reward. Only the cell twin changes.
Each cell contributes its 6 best **distinct** feasible profiles (trials with identical current,
duration and Q_loss are counted once), labelled by the family the current actually followed.

This analysis does **not** force the four elite sets to match. It measures whether they do.

## Level 1 — charging family in each Top-6

| Family | RW9 | RW10 | RW11 | RW12 |
| --- | ---: | ---: | ---: | ---: |
| CCCV | 3 | 4 | 3 | 4 |
| Two-step | 3 | 2 | 2 | 2 |
| Three-step | 0 | 0 | 1 | 0 |
| Pulsed | 0 | 0 | 0 | 0 |

Families in every cell's Top-6: CCCV, Two-step. Three-step appears only for RW11.

## Level 2 — elite profiles (native-twin replay)

| Cell | Rank | Family | t (min) | Q_loss | Reward | V_peak | I_mean (A) | I_max (A) | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RW9 | 1 | CCCV | 17.27 | 1.3072e-04 | -602.3463 | 4.198 | 2.72 | 3.00 | I=3.00A Vcv=4.200 |
| RW9 | 2 | CCCV | 17.47 | 1.3112e-04 | -607.8199 | 4.192 | 2.69 | 3.00 | I=3.00A Vcv=4.192 |
| RW9 | 3 | CCCV | 16.65 | 1.3289e-04 | -609.9585 | 4.200 | 2.81 | 4.50 | I=4.50A Vcv=4.200 |
| RW9 | 4 | Two-step | 17.50 | 1.3116e-04 | -608.7412 | 4.192 | 2.69 | 3.00 | I1=3.00 I2=2.00 |
| RW9 | 5 | Two-step | 17.63 | 1.3208e-04 | -618.6424 | 4.198 | 2.66 | 3.00 | I1=3.00 I2=1.00 |
| RW9 | 6 | Two-step | 17.12 | 1.3359e-04 | -622.1398 | 4.199 | 2.74 | 4.50 | I1=4.50 I2=2.00 |
| RW10 | 1 | CCCV | 17.05 | 1.2602e-04 | -562.6694 | 4.200 | 2.75 | 3.00 | I=3.00A Vcv=4.200 |
| RW10 | 2 | Two-step | 17.12 | 1.2623e-04 | -565.7646 | 4.200 | 2.74 | 3.00 | I1=3.00 I2=1.50 |
| RW10 | 3 | CCCV | 17.15 | 1.2619e-04 | -565.7096 | 4.198 | 2.74 | 3.00 | I=3.00A Vcv=4.198 |
| RW10 | 4 | CCCV | 17.27 | 1.2644e-04 | -569.0332 | 4.190 | 2.72 | 3.00 | I=3.00A Vcv=4.193 |
| RW10 | 5 | CCCV | 16.53 | 1.2801e-04 | -570.3796 | 4.200 | 2.83 | 4.50 | I=4.50A Vcv=4.200 |
| RW10 | 6 | Two-step | 16.55 | 1.2805e-04 | -571.2590 | 4.200 | 2.83 | 4.50 | I1=4.50 I2=3.00 I3=1.50 |
| RW11 | 1 | CCCV | 17.87 | 1.3504e-04 | -647.2112 | 4.200 | 2.62 | 3.00 | I=3.00A Vcv=4.200 |
| RW11 | 2 | CCCV | 17.98 | 1.3518e-04 | -649.9818 | 4.198 | 2.60 | 3.00 | I=3.00A Vcv=4.198 |
| RW11 | 3 | Three-step | 18.20 | 1.3555e-04 | -656.1527 | 4.196 | 2.57 | 3.00 | I1=3.00 I2=2.00 I3=1.50 |
| RW11 | 4 | CCCV | 17.43 | 1.3700e-04 | -656.4907 | 4.200 | 2.68 | 4.50 | I=4.50A Vcv=4.200 |
| RW11 | 5 | Two-step | 18.42 | 1.3559e-04 | -659.5110 | 4.196 | 2.54 | 3.00 | I1=3.00 I2=2.00 |
| RW11 | 6 | Two-step | 17.52 | 1.3731e-04 | -660.4093 | 4.200 | 2.66 | 4.50 | I1=4.50 I2=3.00 I3=1.50 |
| RW12 | 1 | CCCV | 19.63 | 1.4216e-04 | -729.5787 | 4.199 | 2.38 | 3.00 | I=3.00A Vcv=4.200 |
| RW12 | 2 | CCCV | 19.63 | 1.4222e-04 | -729.6505 | 4.200 | 2.39 | 3.00 | I=3.00A Vcv=4.200 |
| RW12 | 3 | Two-step | 19.67 | 1.4219e-04 | -730.0367 | 4.198 | 2.38 | 3.00 | I1=3.00 I2=2.00 |
| RW12 | 4 | CCCV | 19.67 | 1.4225e-04 | -730.0944 | 4.199 | 2.38 | 3.00 | I=3.00A Vcv=4.199 |
| RW12 | 5 | CCCV | 19.70 | 1.4223e-04 | -730.5107 | 4.191 | 2.38 | 3.00 | I=4.50A Vcv=4.196 |
| RW12 | 6 | Two-step | 19.65 | 1.4228e-04 | -730.6063 | 4.200 | 2.38 | 3.00 | I1=3.00 I2=2.00 I3=1.50 |

## Parameter / outcome spread across the native elites

| Quantity | Mean | Std | CV % | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| I_mean (A) | 2.62 | 0.1571 | 6.0 | 2.378 | 2.832 |
| I_max (A) | 3.375 | 0.6635 | 19.7 | 3 | 4.5 |
| Time (min) | 17.94 | 1.108 | 6.2 | 16.53 | 19.7 |
| Q_loss | 0.0001342 | 5.814e-06 | 4.3 | 0.000126 | 0.0001423 |
| Reward | -641 | 61.46 | 9.6 | -730.6 | -562.7 |
| V_peak (V) | 4.198 | 0.00313 | 0.1 | 4.19 | 4.2 |

A small CV means the elite set is a shared neighbourhood. A large CV on current or time
means the independently optimized elites are not the same protocol.

## Trajectory similarity (time-normalized RMSE of I(t))

Mean pairwise RMSE **within** a cell's own Top-6:

| Cell | Mean within-cell RMSE (A) |
| --- | ---: |
| RW9 | 0.318 |
| RW10 | 0.265 |
| RW11 | 0.290 |
| RW12 | 0.069 |

Mean pairwise RMSE **between different cells**: 0.480 A.

## Cross-cell validation (every elite profile on all four twins)

A profile is counted as pack-feasible if it meets the energy target on **every** twin
(the simulator never lets the voltage exceed 4.20 V).

Profiles feasible on all four twins: **24 / 24**
— RW9-P1, RW9-P2, RW9-P3, RW9-P4, RW9-P5, RW9-P6, RW10-P1, RW10-P2, RW10-P3, RW10-P4, RW10-P5, RW10-P6, RW11-P1, RW11-P2, RW11-P3, RW11-P4, RW11-P5, RW11-P6, RW12-P1, RW12-P2, RW12-P3, RW12-P4, RW12-P5, RW12-P6

## Voltage headroom of the twins (main-search baselines)

These numbers describe **predicted** restrictiveness, not measured impedance.

| Cell | CCCV 1.0 A V_peak | Headroom to 4.20 V (mV) | CCCV 1.0 A feasible? |
| --- | ---: | ---: | ---: |
| RW9 | 4.024 | 176 | True |
| RW10 | 4.018 | 182 | True |
| RW11 | 4.021 | 179 | True |
| RW12 | 4.027 | 173 | True |

The figures `litmus_family_counts.png`, `litmus_current_overlay.png`, `litmus_similarity_24x24.png`
and `litmus_cross_feasible.png` are the visual version of this test.
