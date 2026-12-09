# RW11 comparison (main search: 40% energy, no extra time limit)

| Method | Profile (levels used) | Time (min) | $T_{max}$ (°C) | Reward | $Q_{loss}$ | Feasible |
|---|---|---|---|---|---|---|
| CCCV 1.0 A | CCCV, 1.0 A | 28.98 | 25.87 | 0.0 | 1.1896e-04 | no |
| CCCV 2.0 A | CCCV, 2.0/1.0 A | 22.78 | 27.41 | 284.1 | 1.2750e-04 | no |
| CCCV 4.5 A | CCCV, 4.5/3.0/2.0/1.0 A | 12.80 | 28.11 | 449.2 | 1.0520e-04 | no |
| Random | Pulsed, 3.0 A | 29.03 | 27.39 | 36.9 | 1.6201e-04 | yes |
| GP-BO | Pulsed, 3.0 A | 23.23 | 27.60 | 242.7 | 1.4619e-04 | yes |
| GP-BO (shown) | Pulsed charging, 3.0 A | 23.23 | 27.60 | -810.1 | 1.4619e-04 | yes |
| Random (shown) | Pulsed charging, 3.0 A | 29.03 | 27.39 | -1015.8 | 1.6201e-04 | yes |
