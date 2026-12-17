# RW11 comparison (main search: 40% energy, no extra time limit)

| Method | Profile (levels used) | Time (min) | $T_{max}$ (°C) | Reward | $Q_{loss}$ | Feasible |
|---|---|---|---|---|---|---|
| CCCV 1.0 A | CCCV, 1.0 A | 48.97 | 24.75 | 0.0 | 1.6645e-04 | yes |
| CCCV 2.0 A | CCCV, 2.0 A | 23.78 | 27.32 | 544.6 | 1.3311e-04 | yes |
| CCCV 4.5 A | CCCV, 4.5/3.0/2.0 A | 17.43 | 28.82 | 601.2 | 1.3700e-04 | yes |
| Random | CCCV, 3.0/2.0 A | 17.87 | 28.71 | 610.5 | 1.3504e-04 | yes |
| GP-BO | CCCV, 3.0/2.0 A | 17.87 | 28.71 | 610.5 | 1.3504e-04 | yes |
| GP-BO (shown) | Two-stage charging, 3.0 → 2.0 A | 17.87 | 28.71 | -647.2 | 1.3504e-04 | yes |
| Random (shown) | Two-stage charging, 3.0 → 2.0 A | 18.42 | 28.46 | -659.5 | 1.3559e-04 | yes |
