# RW12 comparison (main search: 40% energy, no extra time limit)

| Method | Profile (levels used) | Time (min) | $T_{max}$ (°C) | Reward | $Q_{loss}$ | Feasible |
|---|---|---|---|---|---|---|
| CCCV 1.0 A | CCCV, 1.0 A | 51.83 | 24.00 | 0.0 | 1.5896e-04 | yes |
| CCCV 2.0 A | CCCV, 2.0/1.5 A | 27.43 | 27.90 | 250.6 | 1.5228e-04 | yes |
| CCCV 4.5 A | CCCV, 4.5/3.0/2.0 A | 23.00 | 28.95 | 372.0 | 1.4435e-04 | yes |
| Random | CCCV, 4.5/3.0/2.0 A | 23.02 | 28.92 | 374.5 | 1.4399e-04 | yes |
| GP-BO | CCCV, 4.5/3.0/2.0 A | 23.02 | 28.92 | 374.5 | 1.4399e-04 | yes |
| GP-BO (shown) | Pulsed charging, 4.5 → 3.0 → 2.0 → 1.5 A | 32.87 | 28.18 | -1116.1 | 1.6779e-04 | yes |
| Random (shown) | Pulsed charging, 4.5 → 3.0 → 2.0 → 1.5 A | 36.67 | 27.88 | -1206.9 | 1.7310e-04 | yes |
