# Validation: 50% in 30 min, shown shape: Three-stage charging

Every row is re-simulated from the saved parameters with the current code. Rows of one cell share the start state, ambient, age, available capacity, energy target and voltage limit with CCCV 1.0 A (column *Same cond.*). Current is negative on charge (NASA convention); the plots show the charge magnitude. No battery temperature limit is configured in the optimizer, so T_max is reported, not checked. *V<OCV* is the share of charging samples where the twin's terminal voltage is below the OCV at the same SOC, which is not physical on charge; the irreversible heat is clipped to zero there.

| Cell | Method | Profile | SOC₀ → SOC_end (%) | E del / req (Wh) | Time (min) | V₀ → first sample (V) | V_max ≤ limit (V) | T₀ / T_env → T_max (°C) | Unstable steps | V<OCV (%) | Q_cal | Q_cyc | Q_total | Feasible | Same cond. |
|---|---|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| RW9 | GP-BO (shown) | Three-stage charging (3.0 → 2.0 → 1.5 A) | 20.0 → 66.6 | 4.035 / 4.033 | 23.1 | 3.737 → 3.975 | 4.198 ≤ 4.20 | 24.0 / 24.0 → 28.45 | 0 | 0.0 | 1.471e-04 | 1.781e-05 | 1.649e-04 | yes | yes |
| RW9 | GP-BO (best) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 66.6 | 4.034 / 4.033 | 23.1 | 3.737 → 3.975 | 4.197 ≤ 4.20 | 24.0 / 24.0 → 28.45 | 0 | 0.0 | 1.468e-04 | 1.786e-05 | 1.646e-04 | yes | yes |
| RW9 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 43.8 | 1.961 / 4.033 | 30.0 | 3.737 → 3.817 | 3.962 ≤ 4.20 | 24.0 / 24.0 → 24.33 | 0 | 0.0 | 1.164e-04 | 1.072e-06 | 1.175e-04 | no (time limit) | yes |
| RW9 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 68.5 | 4.034 / 4.033 | 61.0 | 3.737 → 3.817 | 4.068 ≤ 4.20 | 24.0 / 24.0 → 24.79 | 0 | 0.0 | 1.932e-04 | 2.962e-06 | 1.962e-04 | yes | NO |
| RW10 | GP-BO (shown) | Three-stage charging (3.0 → 2.0 → 1.5 A) | 20.0 → 66.6 | 4.029 / 4.027 | 22.9 | 3.736 → 3.983 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 27.94 | 0 | 0.0 | 1.414e-04 | 1.731e-05 | 1.588e-04 | yes | yes |
| RW10 | GP-BO (best) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 66.6 | 4.029 / 4.027 | 22.9 | 3.736 → 3.983 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 27.94 | 0 | 0.0 | 1.414e-04 | 1.733e-05 | 1.587e-04 | yes | yes |
| RW10 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 43.9 | 1.958 / 4.027 | 30.0 | 3.736 → 3.819 | 3.952 ≤ 4.20 | 24.0 / 24.0 → 24.11 | 0 | 0.0 | 1.152e-04 | 1.057e-06 | 1.163e-04 | no (time limit) | yes |
| RW10 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 68.5 | 4.028 / 4.027 | 61.0 | 3.736 → 3.819 | 4.061 ≤ 4.20 | 24.0 / 24.0 → 24.65 | 0 | 0.0 | 1.911e-04 | 2.917e-06 | 1.940e-04 | yes | NO |
| RW11 | GP-BO (shown) | Three-stage charging (3.0 → 2.0 → 1.5 A) | 20.0 → 66.4 | 4.023 / 4.022 | 23.7 | 3.729 → 3.983 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.87 | 0 | 0.0 | 1.520e-04 | 1.750e-05 | 1.695e-04 | yes | yes |
| RW11 | GP-BO (best) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 66.4 | 4.023 / 4.022 | 23.6 | 3.729 → 3.983 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.87 | 0 | 0.0 | 1.518e-04 | 1.754e-05 | 1.694e-04 | yes | yes |
| RW11 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 43.9 | 1.959 / 4.022 | 30.0 | 3.729 → 3.814 | 3.957 ≤ 4.20 | 24.0 / 24.0 → 24.43 | 0 | 0.0 | 1.170e-04 | 1.079e-06 | 1.180e-04 | no (time limit) | yes |
| RW11 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 68.5 | 4.023 / 4.022 | 60.9 | 3.729 → 3.814 | 4.067 ≤ 4.20 | 24.0 / 24.0 → 24.94 | 0 | 0.0 | 1.944e-04 | 2.983e-06 | 1.974e-04 | yes | NO |
| RW12 | GP-BO (shown) | Three-stage charging (3.0 → 2.0 → 1.5 A) | 20.0 → 66.5 | 4.031 / 4.030 | 25.6 | 3.740 → 4.062 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.72 | 0 | 0.0 | 1.594e-04 | 1.666e-05 | 1.760e-04 | yes | yes |
| RW12 | GP-BO (best) | Constant-current charging (2.0 A) | 20.0 → 67.0 | 4.030 / 4.030 | 29.5 | 3.740 → 3.956 | 4.195 ≤ 4.20 | 24.0 / 24.0 → 28.22 | 0 | 0.0 | 1.540e-04 | 1.176e-05 | 1.658e-04 | yes | yes |
| RW12 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 43.9 | 1.963 / 4.030 | 30.0 | 3.740 → 3.850 | 3.961 ≤ 4.20 | 24.0 / 24.0 → 24.53 | 0 | 0.0 | 1.177e-04 | 1.088e-06 | 1.188e-04 | no (time limit) | yes |
| RW12 | CCCV 1.0 A, no time limit | Constant-current charging (1.0 A) | 20.0 → 68.5 | 4.030 / 4.030 | 60.9 | 3.740 → 3.850 | 4.073 ≤ 4.20 | 24.0 / 24.0 → 24.96 | 0 | 0.0 | 1.953e-04 | 3.004e-06 | 1.983e-04 | yes | NO |
