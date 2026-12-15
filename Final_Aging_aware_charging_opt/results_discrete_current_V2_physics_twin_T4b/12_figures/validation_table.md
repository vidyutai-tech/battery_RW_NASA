# Validation: main search (40% energy), shown shape: Two-stage charging

Every row is re-simulated from the saved parameters with the current code. Rows of one cell share the start state, ambient, age, available capacity, energy target and voltage limit with CCCV 1.0 A (column *Same cond.*). Current is negative on charge (NASA convention); the plots show the charge magnitude. No battery temperature limit is configured in the optimizer, so T_max is reported, not checked. *V<OCV* is the share of charging samples where the twin's terminal voltage is below the OCV at the same SOC, which is not physical on charge; the irreversible heat is clipped to zero there.

| Cell | Method | Profile | SOC₀ → SOC_end (%) | E del / req (Wh) | Time (min) | V₀ → first sample (V) | V_max ≤ limit (V) | T₀ / T_env → T_max (°C) | Unstable steps | V<OCV (%) | Q_cal | Q_cyc | Q_total | Feasible | Same cond. |
|---|---|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| RW9 | GP-BO (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.3 | 3.227 / 3.227 | 17.3 | 3.737 → 3.975 | 4.198 ≤ 4.20 | 24.0 / 24.0 → 28.45 | 0 | 0.0 | 1.163e-04 | 1.442e-05 | 1.307e-04 | yes | yes |
| RW9 | GP-BO (max R) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.3 | 3.227 / 3.227 | 17.3 | 3.737 → 3.975 | 4.198 ≤ 4.20 | 24.0 / 24.0 → 28.45 | 0 | 0.0 | 1.163e-04 | 1.442e-05 | 1.307e-04 | yes | yes |
| RW9 | Random (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.4 | 3.227 / 3.227 | 18.6 | 3.737 → 3.975 | 4.173 ≤ 4.20 | 24.0 / 24.0 → 27.83 | 0 | 0.0 | 1.200e-04 | 1.252e-05 | 1.325e-04 | yes | yes |
| RW9 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 59.0 | 3.227 / 3.227 | 49.0 | 3.737 → 3.817 | 4.024 ≤ 4.20 | 24.0 / 24.0 → 24.62 | 0 | 0.0 | 1.634e-04 | 2.163e-06 | 1.655e-04 | yes | yes |
| RW10 | GP-BO (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.3 | 3.223 / 3.222 | 17.1 | 3.736 → 3.983 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 27.86 | 0 | 0.0 | 1.119e-04 | 1.415e-05 | 1.260e-04 | yes | yes |
| RW10 | GP-BO (max R) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.3 | 3.223 / 3.222 | 17.1 | 3.736 → 3.983 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 27.86 | 0 | 0.0 | 1.119e-04 | 1.415e-05 | 1.260e-04 | yes | yes |
| RW10 | Random (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.5 | 3.222 / 3.222 | 18.6 | 3.736 → 3.983 | 4.167 ≤ 4.20 | 24.0 / 24.0 → 27.26 | 0 | 0.0 | 1.163e-04 | 1.199e-05 | 1.283e-04 | yes | yes |
| RW10 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 59.0 | 3.223 / 3.222 | 49.0 | 3.736 → 3.819 | 4.018 ≤ 4.20 | 24.0 / 24.0 → 24.44 | 0 | 0.0 | 1.616e-04 | 2.130e-06 | 1.637e-04 | yes | yes |
| RW11 | GP-BO (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.2 | 3.220 / 3.218 | 17.9 | 3.729 → 3.983 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.71 | 0 | 0.0 | 1.213e-04 | 1.370e-05 | 1.350e-04 | yes | yes |
| RW11 | GP-BO (max R) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.2 | 3.220 / 3.218 | 17.9 | 3.729 → 3.983 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.71 | 0 | 0.0 | 1.213e-04 | 1.370e-05 | 1.350e-04 | yes | yes |
| RW11 | Random (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.3 | 3.219 / 3.218 | 18.4 | 3.729 → 3.983 | 4.196 ≤ 4.20 | 24.0 / 24.0 → 28.46 | 0 | 0.0 | 1.227e-04 | 1.292e-05 | 1.356e-04 | yes | yes |
| RW11 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 59.0 | 3.219 / 3.218 | 49.0 | 3.729 → 3.814 | 4.021 ≤ 4.20 | 24.0 / 24.0 → 24.75 | 0 | 0.0 | 1.643e-04 | 2.177e-06 | 1.665e-04 | yes | yes |
| RW12 | GP-BO (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.3 | 3.225 / 3.224 | 19.6 | 3.740 → 4.062 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.51 | 0 | 0.0 | 1.299e-04 | 1.228e-05 | 1.422e-04 | yes | yes |
| RW12 | GP-BO (max R) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.3 | 3.224 / 3.224 | 19.6 | 3.740 → 4.062 | 4.199 ≤ 4.20 | 24.0 / 24.0 → 28.50 | 0 | 0.0 | 1.299e-04 | 1.226e-05 | 1.422e-04 | yes | yes |
| RW12 | Random (shown) | Two-stage charging (3.0 → 2.0 A) | 20.0 → 57.3 | 3.225 / 3.224 | 19.6 | 3.740 → 4.062 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.51 | 0 | 0.0 | 1.299e-04 | 1.228e-05 | 1.422e-04 | yes | yes |
| RW12 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 59.0 | 3.224 / 3.224 | 49.0 | 3.740 → 3.850 | 4.027 ≤ 4.20 | 24.0 / 24.0 → 24.80 | 0 | 0.0 | 1.652e-04 | 2.194e-06 | 1.674e-04 | yes | yes |
