# Validation: 50% in 20 min (Transformer T), shown shape: none

Every row is re-simulated from the saved parameters with the current code. Rows of one cell share the start state, ambient, age, available capacity, energy target and voltage limit with CCCV 1.0 A (column *Same cond.*). Current is negative on charge (NASA convention); the plots show the charge magnitude. No battery temperature limit is configured in the optimizer, so T_max is reported, not checked. *V<OCV* is the share of charging samples where the twin's terminal voltage is below the OCV at the same SOC, which is not physical on charge; the irreversible heat is clipped to zero there.

| Cell | Method | Profile | SOC₀ → SOC_end (%) | E del / req (Wh) | Time (min) | V₀ → first sample (V) | V_max ≤ limit (V) | T₀ / T_env → T_max (°C) | Unstable steps | V<OCV (%) | Q_cal | Q_cyc | Q_total | Feasible | Same cond. |
|---|---|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| RW9 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 35.9 | 1.303 / 4.033 | 20.0 | 3.737 → 3.817 | 3.942 ≤ 4.20 | 24.0 / 24.0 → 23.76 | 0 | 0.0 | 9.048e-05 | 6.028e-07 | 9.108e-05 | no (time limit) | yes |
| RW9 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 68.5 | 4.034 / 4.033 | 61.0 | 3.737 → 3.817 | 4.068 ≤ 4.20 | 24.0 / 24.0 → 24.45 | 0 | 0.0 | 1.932e-04 | 2.962e-06 | 1.962e-04 | yes | NO |
| RW10 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 35.9 | 1.301 / 4.027 | 20.0 | 3.736 → 3.819 | 3.933 ≤ 4.20 | 24.0 / 24.0 → 23.27 | 0 | 0.0 | 8.976e-05 | 5.961e-07 | 9.036e-05 | no (time limit) | yes |
| RW10 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 68.5 | 4.028 / 4.027 | 61.0 | 3.736 → 3.819 | 4.061 ≤ 4.20 | 24.0 / 24.0 → 23.90 | 0 | 0.0 | 1.911e-04 | 2.917e-06 | 1.940e-04 | yes | NO |
| RW11 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 35.9 | 1.301 / 4.022 | 20.0 | 3.729 → 3.814 | 3.937 ≤ 4.20 | 24.0 / 24.0 → 23.90 | 0 | 0.0 | 9.083e-05 | 6.060e-07 | 9.144e-05 | no (time limit) | yes |
| RW11 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 68.5 | 4.023 / 4.022 | 60.9 | 3.729 → 3.814 | 4.067 ≤ 4.20 | 24.0 / 24.0 → 25.09 | 0 | 0.0 | 1.944e-04 | 2.983e-06 | 1.974e-04 | yes | NO |
| RW12 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 35.9 | 1.306 / 4.030 | 20.0 | 3.740 → 3.850 | 3.943 ≤ 4.20 | 24.0 / 24.0 → 23.93 | 0 | 0.0 | 9.139e-05 | 6.112e-07 | 9.201e-05 | no (time limit) | yes |
| RW12 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 68.5 | 4.030 / 4.030 | 60.9 | 3.740 → 3.850 | 4.073 ≤ 4.20 | 24.0 / 24.0 → 24.83 | 0 | 0.0 | 1.953e-04 | 3.004e-06 | 1.983e-04 | yes | NO |
