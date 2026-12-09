# RW9 comparison (main search: 40% energy, no extra time limit)

| Method | Profile (levels used) | Time (min) | $T_{max}$ (°C) | Reward | $Q_{loss}$ | Feasible |
|---|---|---|---|---|---|---|
| CCCV 1.0 A | CCCV, 1.0 A | 48.97 | 24.75 | 0.0 | 1.6570e-04 | yes |
| CCCV 2.0 A | CCCV, 2.0 A | 23.58 | 27.92 | 519.8 | 1.3503e-04 | yes |
| CCCV 4.5 A | CCCV, 4.5/3.0/2.0/1.5 A | 17.58 | 28.93 | 554.7 | 1.4157e-04 | yes |
| Random | Two-step, 4.5/3.0/2.0 A | 18.15 | 28.07 | 578.7 | 1.3819e-04 | yes |
| GP-BO | Two-step, 4.5/3.0/2.0 A | 18.15 | 28.07 | 578.7 | 1.3819e-04 | yes |
| GP-BO (shown) | Pulsed charging, 3.0 A | 23.13 | 28.08 | -823.5 | 1.4718e-04 | yes |
| Random (shown) | Pulsed charging, 3.0 → 2.0 A | 24.75 | 27.55 | -861.1 | 1.4930e-04 | yes |
