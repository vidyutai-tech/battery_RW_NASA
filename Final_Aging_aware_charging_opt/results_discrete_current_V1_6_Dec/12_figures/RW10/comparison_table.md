# RW10 comparison (main search: 40% energy, no extra time limit)

| Method | Profile (levels used) | Time (min) | $T_{max}$ (°C) | Reward | $Q_{loss}$ | Feasible |
|---|---|---|---|---|---|---|
| CCCV 1.0 A | CCCV, 1.0 A | 49.65 | 24.00 | 0.0 | 1.6167e-04 | yes |
| CCCV 2.0 A | CCCV, 2.0 A | 23.58 | 27.37 | 515.7 | 1.3074e-04 | yes |
| CCCV 4.5 A | CCCV, 4.5/3.0/2.0 A | 17.08 | 27.72 | 594.2 | 1.3340e-04 | yes |
| Random | CCCV, 4.5/3.0/2.0 A | 17.08 | 27.72 | 594.2 | 1.3340e-04 | yes |
| GP-BO | CCCV, 4.5/3.0/2.0 A | 17.08 | 27.72 | 594.2 | 1.3340e-04 | yes |
| GP-BO (shown) | Pulsed charging, 4.5 → 3.0 → 2.0 A | 19.28 | 28.03 | -744.7 | 1.4415e-04 | yes |
| Random (shown) | Pulsed charging, 4.5 → 3.0 A | 20.90 | 27.94 | -804.1 | 1.4861e-04 | yes |
