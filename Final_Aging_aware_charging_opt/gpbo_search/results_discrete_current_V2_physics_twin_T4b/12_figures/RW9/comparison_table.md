# RW9 comparison (main search: 40% energy, no extra time limit)

| Method | Profile (levels used) | Time (min) | $T_{max}$ (°C) | Reward | $Q_{loss}$ | Feasible |
|---|---|---|---|---|---|---|
| CCCV 1.0 A | CCCV, 1.0 A | 49.03 | 24.21 | 0.0 | 1.6102e-04 | yes |
| CCCV 2.0 A | CCCV, 2.0 A | 23.90 | 26.28 | 564.1 | 1.2540e-04 | yes |
| CCCV 4.5 A | CCCV, 4.5/3.0/2.0 A | 16.65 | 28.26 | 658.7 | 1.2616e-04 | yes |
| Random | CCCV, 3.0/2.0 A | 17.27 | 28.01 | 664.7 | 1.2420e-04 | yes |
| GP-BO | CCCV, 3.0/2.0 A | 17.27 | 28.01 | 664.7 | 1.2420e-04 | yes |
| GP-BO (shown) | Two-stage charging, 3.0 → 2.0 A | 17.27 | 28.45 | -602.3 | 1.3072e-04 | yes |
| Random (shown) | Two-stage charging, 3.0 → 2.0 A | 18.57 | 27.83 | -634.4 | 1.3248e-04 | yes |
