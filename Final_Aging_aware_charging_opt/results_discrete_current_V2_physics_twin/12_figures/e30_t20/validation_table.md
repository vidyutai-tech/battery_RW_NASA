# Validation: 30% in 20 min (Transformer T), shown shape: Two-stage charging

Every row is re-simulated from the saved parameters with the current code. Rows of one cell share the start state, ambient, age, available capacity, energy target and voltage limit with CCCV 1.0 A (column *Same cond.*). Current is negative on charge (NASA convention); the plots show the charge magnitude. No battery temperature limit is configured in the optimizer, so T_max is reported, not checked. *V<OCV* is the share of charging samples where the twin's terminal voltage is below the OCV at the same SOC, which is not physical on charge; the irreversible heat is clipped to zero there.

| Cell | Method | Profile | SOC₀ → SOC_end (%) | E del / req (Wh) | Time (min) | V₀ → first sample (V) | V_max ≤ limit (V) | T₀ / T_env → T_max (°C) | Unstable steps | V<OCV (%) | Q_cal | Q_cyc | Q_total | Feasible | Same cond. |
|---|---|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| RW9 | GP-BO (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 48.0 | 2.421 / 2.420 | 12.2 | 3.737 → 3.975 | 4.182 ≤ 4.20 | 24.0 / 24.0 → 27.38 | 0 | 0.0 | 8.763e-05 | 1.056e-05 | 9.819e-05 | yes | yes |
| RW9 | GP-BO (best) | Constant-current charging (3.0 A) | 20.0 → 48.0 | 2.423 / 2.420 | 11.8 | 3.737 → 3.975 | 4.189 ≤ 4.20 | 24.0 / 24.0 → 27.47 | 0 | 0.0 | 8.555e-05 | 1.137e-05 | 9.693e-05 | yes | yes |
| RW9 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 35.9 | 1.303 / 2.420 | 20.0 | 3.737 → 3.817 | 3.942 ≤ 4.20 | 24.0 / 24.0 → 23.76 | 0 | 0.0 | 9.048e-05 | 6.028e-07 | 9.108e-05 | no (time limit) | yes |
| RW9 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 49.4 | 2.421 / 2.420 | 37.0 | 3.737 → 3.817 | 3.983 ≤ 4.20 | 24.0 / 24.0 → 24.00 | 0 | 0.0 | 1.337e-04 | 1.442e-06 | 1.351e-04 | yes | NO |
| RW10 | GP-BO (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 48.0 | 2.416 / 2.416 | 11.9 | 3.736 → 3.983 | 4.177 ≤ 4.20 | 24.0 / 24.0 → 26.56 | 0 | 0.0 | 8.393e-05 | 1.068e-05 | 9.461e-05 | yes | yes |
| RW10 | GP-BO (best) | Constant-current charging (3.0 A) | 20.0 → 48.0 | 2.418 / 2.416 | 11.8 | 3.736 → 3.983 | 4.181 ≤ 4.20 | 24.0 / 24.0 → 26.55 | 0 | 0.0 | 8.330e-05 | 1.095e-05 | 9.425e-05 | yes | yes |
| RW10 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 35.9 | 1.301 / 2.416 | 20.0 | 3.736 → 3.819 | 3.933 ≤ 4.20 | 24.0 / 24.0 → 23.27 | 0 | 0.0 | 8.976e-05 | 5.961e-07 | 9.036e-05 | no (time limit) | yes |
| RW10 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 49.4 | 2.417 / 2.416 | 37.0 | 3.736 → 3.819 | 3.974 ≤ 4.20 | 24.0 / 24.0 → 23.40 | 0 | 0.0 | 1.322e-04 | 1.421e-06 | 1.337e-04 | yes | NO |
| RW11 | GP-BO (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 47.9 | 2.415 / 2.413 | 12.3 | 3.729 → 3.983 | 4.197 ≤ 4.20 | 24.0 / 24.0 → 27.91 | 0 | 0.0 | 9.029e-05 | 1.035e-05 | 1.006e-04 | yes | yes |
| RW11 | GP-BO (best) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 47.9 | 2.413 / 2.413 | 12.0 | 3.729 → 3.983 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.11 | 0 | 0.0 | 8.873e-05 | 1.087e-05 | 9.961e-05 | yes | yes |
| RW11 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 35.9 | 1.301 / 2.413 | 20.0 | 3.729 → 3.814 | 3.937 ≤ 4.20 | 24.0 / 24.0 → 23.90 | 0 | 0.0 | 9.083e-05 | 6.060e-07 | 9.144e-05 | no (time limit) | yes |
| RW11 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 49.4 | 2.414 / 2.413 | 36.9 | 3.729 → 3.814 | 3.974 ≤ 4.20 | 24.0 / 24.0 → 24.36 | 0 | 0.0 | 1.342e-04 | 1.449e-06 | 1.357e-04 | yes | NO |
| RW12 | GP-BO (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 48.0 | 2.418 / 2.418 | 14.1 | 3.740 → 4.062 | 4.187 ≤ 4.20 | 24.0 / 24.0 → 27.89 | 0 | 0.0 | 1.008e-04 | 8.334e-06 | 1.092e-04 | yes | yes |
| RW12 | GP-BO (best) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 48.0 | 2.419 / 2.418 | 13.8 | 3.740 → 4.062 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.06 | 0 | 0.0 | 1.002e-04 | 8.661e-06 | 1.089e-04 | yes | yes |
| RW12 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 35.9 | 1.306 / 2.418 | 20.0 | 3.740 → 3.850 | 3.943 ≤ 4.20 | 24.0 / 24.0 → 23.93 | 0 | 0.0 | 9.139e-05 | 6.112e-07 | 9.201e-05 | no (time limit) | yes |
| RW12 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 49.4 | 2.419 / 2.418 | 36.9 | 3.740 → 3.850 | 3.982 ≤ 4.20 | 24.0 / 24.0 → 24.25 | 0 | 0.0 | 1.351e-04 | 1.462e-06 | 1.366e-04 | yes | NO |
