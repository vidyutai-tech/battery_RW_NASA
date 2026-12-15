# RW11 comparison (main search: 40% energy, no extra time limit)

| Method | Profile (levels used) | Time (min) | $T_{max}$ (°C) | Reward | $Q_{loss}$ | Feasible |
|---|---|---|---|---|---|---|
| CCCV 1.0 A | CCCV, 1.0 A | 48.97 | 24.78 | 0.0 | 1.6340e-04 | yes |
| CCCV 2.0 A | CCCV, 2.0 A | 23.78 | 26.94 | 550.4 | 1.2930e-04 | yes |
| CCCV 4.5 A | CCCV, 4.5/3.0/2.0 A | 17.43 | 28.28 | 613.8 | 1.3228e-04 | yes |
| Random | CCCV, 3.0/2.0 A | 17.87 | 28.20 | 622.1 | 1.3045e-04 | yes |
| GP-BO | CCCV, 3.0/2.0 A | 17.87 | 28.20 | 622.1 | 1.3045e-04 | yes |
| GP-BO (shown) | Two-stage charging, 3.0 → 2.0 A | 17.87 | 28.71 | -647.2 | 1.3504e-04 | yes |
| Random (shown) | Two-stage charging, 3.0 → 2.0 A | 18.42 | 28.46 | -659.5 | 1.3559e-04 | yes |
