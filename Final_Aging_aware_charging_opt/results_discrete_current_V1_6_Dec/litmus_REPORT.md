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
| CCCV | 2 | 1 | 0 | 2 |
| Two-step | 3 | 5 | 0 | 4 |
| Three-step | 1 | 0 | 0 | 0 |
| Pulsed | 0 | 0 | 6 | 0 |

Families in every cell's Top-6: none. CCCV appears only for RW9, RW10, RW12; Two-step appears only for RW9, RW10, RW12; Three-step appears only for RW9; Pulsed appears only for RW11.

## Level 2 — elite profiles (native-twin replay)

| Cell | Rank | Family | t (min) | Q_loss | Reward | V_peak | I_mean (A) | I_max (A) | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RW9 | 1 | Two-step | 18.15 | 1.3819e-04 | -675.0925 | 4.200 | 2.58 | 4.50 | I1=4.50 I2=2.00 |
| RW9 | 2 | Three-step | 18.42 | 1.3860e-04 | -683.9234 | 4.200 | 2.54 | 4.50 | I1=4.50 I2=2.00 I3=1.50 |
| RW9 | 3 | CCCV | 17.90 | 1.3940e-04 | -684.2777 | 4.198 | 2.61 | 4.50 | I=4.50A Vcv=4.198 |
| RW9 | 4 | Two-step | 19.18 | 1.3781e-04 | -688.5089 | 4.200 | 2.45 | 4.50 | I1=4.50 I2=2.00 |
| RW9 | 5 | CCCV | 19.65 | 1.3722e-04 | -693.8958 | 4.200 | 2.38 | 3.00 | I=3.00A Vcv=4.200 |
| RW9 | 6 | Two-step | 19.68 | 1.3736e-04 | -695.5396 | 4.200 | 2.38 | 3.00 | I1=3.00 I2=2.00 I3=1.50 |
| RW10 | 1 | CCCV | 17.08 | 1.3340e-04 | -622.1372 | 4.200 | 2.74 | 4.50 | I=4.50A Vcv=4.200 |
| RW10 | 2 | Two-step | 17.08 | 1.3338e-04 | -622.3285 | 4.200 | 2.74 | 4.50 | I1=4.50 I2=1.50 |
| RW10 | 3 | Two-step | 17.08 | 1.3337e-04 | -622.5198 | 4.200 | 2.73 | 4.50 | I1=4.50 I2=1.00 |
| RW10 | 4 | Two-step | 17.88 | 1.3340e-04 | -634.8102 | 4.199 | 2.62 | 4.50 | I1=4.50 I2=2.00 |
| RW10 | 5 | Two-step | 17.42 | 1.3442e-04 | -635.9443 | 4.200 | 2.68 | 4.50 | I1=4.50 I2=2.00 I3=1.50 |
| RW10 | 6 | Two-step | 19.33 | 1.3167e-04 | -638.6908 | 4.199 | 2.44 | 4.50 | I1=4.50 I2=2.00 |
| RW11 | 1 | Pulsed | 23.23 | 1.4619e-04 | -810.0516 | 4.198 | 2.03 | 3.00 | Ion=3.00 on=1.0 rest=0.5 |
| RW11 | 2 | Pulsed | 24.30 | 1.4602e-04 | -815.1142 | 4.156 | 1.96 | 3.00 | Ion=3.00 on=1.1 rest=0.6 |
| RW11 | 3 | Pulsed | 24.87 | 1.4763e-04 | -837.7293 | 4.157 | 1.91 | 3.00 | Ion=3.00 on=1.0 rest=0.6 |
| RW11 | 4 | Pulsed | 36.37 | 1.5266e-04 | -1010.4723 | 4.022 | 1.34 | 2.00 | Ion=2.00 on=1.0 rest=0.5 |
| RW11 | 5 | Pulsed | 36.70 | 1.5262e-04 | -1014.3217 | 4.048 | 1.33 | 2.00 | Ion=2.00 on=1.2 rest=0.6 |
| RW11 | 6 | Pulsed | 38.58 | 1.5428e-04 | -1041.5817 | 3.994 | 1.27 | 2.00 | Ion=2.00 on=1.0 rest=0.6 |
| RW12 | 1 | CCCV | 23.02 | 1.4399e-04 | -801.1218 | 4.192 | 2.03 | 4.50 | I=4.50A Vcv=4.196 |
| RW12 | 2 | CCCV | 23.00 | 1.4435e-04 | -803.6263 | 4.198 | 2.03 | 4.50 | I=4.50A Vcv=4.200 |
| RW12 | 3 | Two-step | 23.12 | 1.4478e-04 | -808.9545 | 4.198 | 2.02 | 4.50 | I1=4.50 I2=1.50 |
| RW12 | 4 | Two-step | 23.28 | 1.4538e-04 | -816.0613 | 4.198 | 2.00 | 4.50 | I1=4.50 I2=2.00 I3=1.50 |
| RW12 | 5 | Two-step | 23.35 | 1.4564e-04 | -819.3328 | 4.198 | 2.00 | 4.50 | I1=4.50 I2=1.00 |
| RW12 | 6 | Two-step | 23.45 | 1.4596e-04 | -822.9486 | 4.198 | 1.99 | 4.50 | I1=4.50 I2=3.00 I3=1.50 |

## Parameter / outcome spread across the native elites

| Quantity | Mean | Std | CV % | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| I_mean (A) | 2.2 | 0.4484 | 20.4 | 1.274 | 2.736 |
| I_max (A) | 3.875 | 0.947 | 24.4 | 2 | 4.5 |
| Time (min) | 22.59 | 6.234 | 27.6 | 17.08 | 38.58 |
| Q_loss | 0.0001416 | 6.761e-06 | 4.8 | 0.0001317 | 0.0001543 |
| Reward | -762.5 | 126.8 | 16.6 | -1042 | -622.1 |
| V_peak (V) | 4.173 | 0.06025 | 1.4 | 3.994 | 4.2 |

A small CV means the elite set is a shared neighbourhood. A large CV on current or time
means the independently optimized elites are not the same protocol.

## Trajectory similarity (time-normalized RMSE of I(t))

Mean pairwise RMSE **within** a cell's own Top-6:

| Cell | Mean within-cell RMSE (A) |
| --- | ---: |
| RW9 | 0.493 |
| RW10 | 0.320 |
| RW11 | 1.643 |
| RW12 | 0.116 |

Mean pairwise RMSE **between different cells**: 1.226 A.

## Cross-cell validation (every elite profile on all four twins)

A profile is counted as pack-feasible if it meets the energy target on **every** twin
(the simulator never lets the voltage exceed 4.20 V).

Profiles feasible on all four twins: **2 / 24**
— RW11-P5, RW11-P6

## Voltage headroom of the twins (main-search baselines)

These numbers describe **predicted** restrictiveness, not measured impedance.

| Cell | CCCV 1.0 A V_peak | Headroom to 4.20 V (mV) | CCCV 1.0 A feasible? |
| --- | ---: | ---: | ---: |
| RW9 | 4.033 | 167 | True |
| RW10 | 3.927 | 273 | True |
| RW11 | 4.199 | 1 | False |
| RW12 | 3.795 | 405 | True |

The figures `litmus_family_counts.png`, `litmus_current_overlay.png`, `litmus_similarity_24x24.png`
and `litmus_cross_feasible.png` are the visual version of this test.
