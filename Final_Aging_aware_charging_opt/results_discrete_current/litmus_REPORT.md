# Top-6 cross-cell litmus test

Frozen per-cell digital twins and the saved main GP-BO search (80 evaluations
per family per cell). Same operating box for every cell: SOC₀ = 20 %,
T₀ = T_env = 24 °C, energy target = 40 % of nominal
energy, V_max = 4.20 V, current levels 1.0, 1.5, 2.0, 3.0, 4.5 A, same reward. Only the cell twin changes.
Each cell contributes its 6 best **distinct** feasible profiles (trials with identical current,
duration and Q_loss are counted once), labelled by the family the current actually followed.

This analysis does **not** force the four elite sets to match. It measures whether they do.

## Level 1 — charging family in each Top-6

| Family | RW9 | RW10 | RW11 | RW12 |
| --- | ---: | ---: | ---: | ---: |
| CCCV | 4 | 5 | 2 | 6 |
| Two-step | 0 | 1 | 4 | 0 |
| Three-step | 0 | 0 | 0 | 0 |
| Pulsed | 2 | 0 | 0 | 0 |

Families in every cell's Top-6: CCCV. Two-step appears only for RW10, RW11; Pulsed appears only for RW9.

## Level 2 — elite profiles (native-twin replay)

| Cell | Rank | Family | t (min) | Q_loss | Reward | V_peak | I_mean (A) | I_max (A) | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RW9 | 1 | CCCV | 26.25 | 1.4464e-04 | -847.9318 | 4.199 | 1.88 | 2.00 | I=2.00A Vcv=4.200 |
| RW9 | 2 | CCCV | 26.58 | 1.4533e-04 | -857.6334 | 4.194 | 1.86 | 2.00 | I=2.00A Vcv=4.194 |
| RW9 | 3 | Pulsed | 24.52 | 1.5150e-04 | -870.1866 | 4.154 | 2.02 | 3.00 | Ion=3.00 on=1.0 rest=0.5 |
| RW9 | 4 | CCCV | 27.13 | 1.4628e-04 | -871.6181 | 4.181 | 1.82 | 2.00 | I=2.00A Vcv=4.182 |
| RW9 | 5 | CCCV | 24.48 | 1.5089e-04 | -876.8121 | 4.200 | 2.00 | 3.00 | I=3.00A Vcv=4.200 |
| RW9 | 6 | Pulsed | 23.70 | 1.5291e-04 | -877.7922 | 4.194 | 2.07 | 3.00 | Ion=3.00 on=2.1 rest=1.0 |
| RW10 | 1 | CCCV | 24.92 | 1.3476e-04 | -745.2480 | 4.112 | 2.00 | 2.00 | I=2.00A Vcv=4.200 |
| RW10 | 2 | CCCV | 24.00 | 1.3650e-04 | -747.1552 | 4.124 | 2.07 | 4.50 | I=4.50A Vcv=4.126 |
| RW10 | 3 | CCCV | 23.75 | 1.3706e-04 | -748.4615 | 4.142 | 2.09 | 4.50 | I=4.50A Vcv=4.143 |
| RW10 | 4 | CCCV | 24.00 | 1.3669e-04 | -749.9821 | 4.139 | 2.07 | 3.00 | I=3.00A Vcv=4.140 |
| RW10 | 5 | Two-step | 25.05 | 1.3517e-04 | -750.4737 | 4.112 | 1.99 | 2.00 | I1=2.00 I2=1.50 |
| RW10 | 6 | CCCV | 22.48 | 1.4012e-04 | -758.2906 | 4.200 | 2.19 | 4.50 | I=4.50A Vcv=4.200 |
| RW11 | 1 | CCCV | 16.58 | 1.2791e-04 | -559.3498 | 4.163 | 3.00 | 3.00 | I=3.00A Vcv=4.200 |
| RW11 | 2 | Two-step | 16.62 | 1.2798e-04 | -560.7998 | 4.163 | 2.99 | 3.00 | I1=3.00 I2=2.00 |
| RW11 | 3 | Two-step | 16.67 | 1.2815e-04 | -562.6514 | 4.163 | 2.98 | 3.00 | I1=3.00 I2=1.50 |
| RW11 | 4 | Two-step | 16.73 | 1.2832e-04 | -565.4351 | 4.163 | 2.97 | 3.00 | I1=3.00 I2=1.00 |
| RW11 | 5 | Two-step | 16.88 | 1.2876e-04 | -570.8314 | 4.158 | 2.95 | 3.00 | I1=3.00 I2=2.00 |
| RW11 | 6 | CCCV | 17.18 | 1.2955e-04 | -581.7646 | 4.149 | 2.90 | 3.00 | I=3.00A Vcv=4.151 |
| RW12 | 1 | CCCV | 25.03 | 1.4053e-04 | -783.5466 | 4.140 | 2.00 | 4.50 | I=4.50A Vcv=4.143 |
| RW12 | 2 | CCCV | 25.02 | 1.4063e-04 | -783.8703 | 4.146 | 2.01 | 4.50 | I=4.50A Vcv=4.155 |
| RW12 | 3 | CCCV | 24.98 | 1.4073e-04 | -784.5760 | 4.158 | 2.01 | 4.50 | I=4.50A Vcv=4.161 |
| RW12 | 4 | CCCV | 25.03 | 1.4214e-04 | -797.6509 | 4.093 | 2.00 | 3.00 | I=4.50A Vcv=4.104 |
| RW12 | 5 | CCCV | 25.00 | 1.4243e-04 | -800.2283 | 4.106 | 2.00 | 3.00 | I=4.50A Vcv=4.113 |
| RW12 | 6 | CCCV | 25.00 | 1.4263e-04 | -801.4169 | 4.118 | 2.00 | 3.00 | I=4.50A Vcv=4.124 |

## Parameter / outcome spread across the native elites

| Quantity | Mean | Std | CV % | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| I_mean (A) | 2.245 | 0.4319 | 19.2 | 1.822 | 3 |
| I_max (A) | 3.167 | 0.8805 | 27.8 | 2 | 4.5 |
| Time (min) | 22.82 | 3.684 | 16.1 | 16.58 | 27.13 |
| Q_loss | 0.0001388 | 7.74e-06 | 5.6 | 0.0001279 | 0.0001529 |
| Reward | -743.9 | 113.2 | 15.2 | -877.8 | -559.3 |
| V_peak (V) | 4.153 | 0.03163 | 0.8 | 4.093 | 4.2 |

A small CV means the elite set is a shared neighbourhood. A large CV on current or time
means the independently optimized elites are not the same protocol.

## Trajectory similarity (time-normalized RMSE of I(t))

Mean pairwise RMSE **within** a cell's own Top-6:

| Cell | Mean within-cell RMSE (A) |
| --- | ---: |
| RW9 | 1.008 |
| RW10 | 0.323 |
| RW11 | 0.232 |
| RW12 | 0.090 |

Mean pairwise RMSE **between different cells**: 0.834 A.

## Cross-cell validation (every elite profile on all four twins)

A profile is counted as pack-feasible if it meets the energy target on **every** twin
(the simulator never lets the voltage exceed 4.20 V).

Profiles feasible on all four twins: **16 / 24**
— RW9-P1, RW9-P2, RW9-P3, RW9-P4, RW9-P5, RW10-P1, RW10-P5, RW10-P6, RW11-P1, RW11-P2, RW11-P3, RW11-P4, RW11-P5, RW11-P6, RW12-P2, RW12-P3

## Voltage headroom of the twins (main-search baselines)

These numbers describe **predicted** restrictiveness, not measured impedance.

| Cell | CCCV 2.0 A V_peak | Headroom to 4.20 V (mV) | CCCV 4.5 A feasible? |
| --- | ---: | ---: | ---: |
| RW9 | 4.199 | 1 | True |
| RW10 | 4.112 | 88 | True |
| RW11 | 4.082 | 118 | True |
| RW12 | 4.099 | 101 | True |

The figures `litmus_family_counts.png`, `litmus_current_overlay.png`, `litmus_similarity_24x24.png`
and `litmus_cross_feasible.png` are the visual version of this test.
