# RW10 comparison (main search: 40% energy, no extra time limit)

| Method | Profile (levels used) | Time (min) | $T_{max}$ (°C) | Reward | $Q_{loss}$ | Feasible |
|---|---|---|---|---|---|---|
| CCCV 1.0 A | CCCV, 1.0 A | 49.05 | 24.44 | 0.0 | 1.6372e-04 | yes |
| CCCV 2.0 A | CCCV, 2.0 A | 23.88 | 26.42 | 561.6 | 1.2835e-04 | yes |
| CCCV 4.5 A | CCCV, 4.5/3.0/2.0 A | 16.53 | 28.02 | 666.6 | 1.2801e-04 | yes |
| Random | CCCV, 3.0/2.0 A | 17.05 | 27.86 | 674.3 | 1.2602e-04 | yes |
| GP-BO | CCCV, 3.0/2.0 A | 17.05 | 27.86 | 674.3 | 1.2602e-04 | yes |
| GP-BO (shown) | Two-stage charging, 3.0 → 2.0 A | 17.05 | 27.86 | -562.7 | 1.2602e-04 | yes |
| Random (shown) | Two-stage charging, 3.0 → 2.0 A | 18.55 | 27.26 | -602.1 | 1.2827e-04 | yes |
