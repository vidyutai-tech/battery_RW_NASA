# Validation: 60% in 30 min (Transformer T), shown shape: Four-stage charging

Every row is re-simulated from the saved parameters with the current code. Rows of one cell share the start state, ambient, age, available capacity, energy target and voltage limit with CCCV 1.0 A (column *Same cond.*). Current is negative on charge (NASA convention); the plots show the charge magnitude. No battery temperature limit is configured in the optimizer, so T_max is reported, not checked. *V<OCV* is the share of charging samples where the twin's terminal voltage is below the OCV at the same SOC, which is not physical on charge; the irreversible heat is clipped to zero there.

| Cell | Method | Profile | SOC₀ → SOC_end (%) | E del / req (Wh) | Time (min) | V₀ → first sample (V) | V_max ≤ limit (V) | T₀ / T_env → T_max (°C) | Unstable steps | V<OCV (%) | Q_cal | Q_cyc | Q_total | Feasible | Same cond. |
|---|---|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| RW9 | GP-BO (shown) | Four-stage charging (4.5 → 3.0 → 2.0 → 1.5 A) | 20.0 → 75.7 | 4.841 / 4.840 | 29.9 | 3.737 → 4.094 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.95 | 0 | 0.0 | 1.838e-04 | 2.162e-05 | 2.055e-04 | yes | yes |
| RW9 | GP-BO (best) | Four-stage charging (4.5 → 3.0 → 2.0 → 1.5 A) | 20.0 → 75.7 | 4.841 / 4.840 | 29.4 | 3.737 → 4.094 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 29.14 | 0 | 0.0 | 1.836e-04 | 2.210e-05 | 2.057e-04 | yes | yes |
| RW9 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 43.8 | 1.961 / 4.840 | 30.0 | 3.737 → 3.817 | 3.962 ≤ 4.20 | 24.0 / 24.0 → 23.90 | 0 | 0.0 | 1.164e-04 | 1.072e-06 | 1.175e-04 | no (time limit) | yes |
| RW9 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 77.9 | 4.840 / 4.840 | 72.8 | 3.737 → 3.817 | 4.121 ≤ 4.20 | 24.0 / 24.0 → 24.73 | 0 | 0.0 | 2.236e-04 | 3.827e-06 | 2.274e-04 | yes | NO |
| RW10 | GP-BO (shown) | Four-stage charging (4.5 → 3.0 → 2.0 → 1.5 A) | 20.0 → 75.7 | 4.834 / 4.833 | 29.6 | 3.736 → 4.106 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 27.48 | 0 | 0.0 | 1.780e-04 | 2.093e-05 | 1.990e-04 | yes | yes |
| RW10 | GP-BO (best) | Three-stage charging (3.0 → 2.0 → 1.5 A) | 20.0 → 75.8 | 4.834 / 4.833 | 29.5 | 3.736 → 3.983 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 27.56 | 0 | 0.0 | 1.744e-04 | 2.065e-05 | 1.950e-04 | yes | yes |
| RW10 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 43.9 | 1.958 / 4.833 | 30.0 | 3.736 → 3.819 | 3.952 ≤ 4.20 | 24.0 / 24.0 → 23.29 | 0 | 0.0 | 1.152e-04 | 1.057e-06 | 1.163e-04 | no (time limit) | yes |
| RW10 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 77.9 | 4.833 / 4.833 | 72.8 | 3.736 → 3.819 | 4.114 ≤ 4.20 | 24.0 / 24.0 → 24.24 | 0 | 0.0 | 2.213e-04 | 3.772e-06 | 2.251e-04 | yes | NO |
| RW11 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 43.9 | 1.959 / 4.827 | 30.0 | 3.729 → 3.814 | 3.957 ≤ 4.20 | 24.0 / 24.0 → 24.16 | 0 | 0.0 | 1.170e-04 | 1.079e-06 | 1.180e-04 | no (time limit) | yes |
| RW11 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 77.9 | 4.828 / 4.827 | 72.7 | 3.729 → 3.814 | 4.121 ≤ 4.20 | 24.0 / 24.0 → 25.27 | 0 | 0.0 | 2.251e-04 | 3.859e-06 | 2.290e-04 | yes | NO |
| RW12 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 43.9 | 1.963 / 4.836 | 30.0 | 3.740 → 3.850 | 3.961 ≤ 4.20 | 24.0 / 24.0 → 24.12 | 0 | 0.0 | 1.177e-04 | 1.088e-06 | 1.188e-04 | no (time limit) | yes |
| RW12 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 77.9 | 4.836 / 4.836 | 72.7 | 3.740 → 3.850 | 4.128 ≤ 4.20 | 24.0 / 24.0 → 25.16 | 0 | 0.0 | 2.261e-04 | 3.881e-06 | 2.300e-04 | yes | NO |
