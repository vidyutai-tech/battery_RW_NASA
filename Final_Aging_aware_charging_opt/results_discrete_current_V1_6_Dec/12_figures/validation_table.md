# Validation: main search (40% energy), shown shape: Pulsed charging

Every row is re-simulated from the saved parameters with the current code. Rows of one cell share the start state, ambient, age, available capacity, energy target and voltage limit with CCCV 1.0 A (column *Same cond.*). Current is negative on charge (NASA convention); the plots show the charge magnitude. No battery temperature limit is configured in the optimizer, so T_max is reported, not checked. *V<OCV* is the share of charging samples where the twin's terminal voltage is below the OCV at the same SOC, which is not physical on charge; the irreversible heat is clipped to zero there.

| Cell | Method | Profile | SOC₀ → SOC_end (%) | E del / req (Wh) | Time (min) | V₀ → first sample (V) | V_max ≤ limit (V) | T₀ / T_env → T_max (°C) | Unstable steps | V<OCV (%) | Q_cal | Q_cyc | Q_total | Feasible | Same cond. |
|---|---|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| RW9 | GP-BO (shown) | Pulsed charging (3.0 A) | 20.0 → 57.3 | 3.227 / 3.227 | 23.1 | 3.737 → 3.981 | 4.176 ≤ 4.20 | 24.0 / 24.0 → 28.08 | 0 | 0.0 | 1.296e-04 | 1.754e-05 | 1.472e-04 | yes | yes |
| RW9 | GP-BO (max R) | Three-stage charging (4.5 → 3.0 → 2.0 A) | 20.0 → 57.2 | 3.228 / 3.227 | 18.1 | 3.737 → 4.030 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.07 | 0 | 0.0 | 1.247e-04 | 1.348e-05 | 1.382e-04 | yes | yes |
| RW9 | Random (shown) | Pulsed charging (3.0 → 2.0 A) | 20.0 → 57.4 | 3.228 / 3.227 | 24.8 | 3.737 → 3.981 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 27.55 | 0 | 0.0 | 1.379e-04 | 1.136e-05 | 1.493e-04 | yes | yes |
| RW9 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 58.9 | 3.228 / 3.227 | 49.0 | 3.737 → 3.765 | 4.033 ≤ 4.20 | 24.0 / 24.0 → 24.75 | 0 | 0.0 | 1.635e-04 | 2.165e-06 | 1.657e-04 | yes | yes |
| RW10 | GP-BO (shown) | Pulsed charging (4.5 → 3.0 → 2.0 A) | 20.0 → 57.0 | 3.224 / 3.222 | 19.3 | 3.736 → 4.028 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 28.03 | 0 | 0.0 | 1.242e-04 | 1.999e-05 | 1.442e-04 | yes | yes |
| RW10 | GP-BO (max R) | Three-stage charging (4.5 → 3.0 → 2.0 A) | 20.0 → 57.2 | 3.224 / 3.222 | 17.1 | 3.736 → 4.028 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 27.72 | 0 | 0.0 | 1.187e-04 | 1.466e-05 | 1.334e-04 | yes | yes |
| RW10 | Random (shown) | Pulsed charging (4.5 → 3.0 A) | 20.0 → 57.1 | 3.222 / 3.222 | 20.9 | 3.736 → 4.028 | 4.200 ≤ 4.20 | 24.0 / 24.0 → 27.94 | 0 | 0.0 | 1.258e-04 | 2.278e-05 | 1.486e-04 | yes | yes |
| RW10 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 59.5 | 3.222 / 3.222 | 49.6 | 3.736 → 3.771 | 3.927 ≤ 4.20 | 24.0 / 24.0 → 24.00 | 0 | 0.0 | 1.596e-04 | 2.103e-06 | 1.617e-04 | yes | yes |
| RW11 | GP-BO (shown) | Pulsed charging (3.0 A) | 20.0 → 57.6 | 3.219 / 3.218 | 23.2 | 3.729 → 3.980 | 4.198 ≤ 4.20 | 24.0 / 24.0 → 27.60 | 0 | 0.0 | 1.288e-04 | 1.744e-05 | 1.462e-04 | yes | yes |
| RW11 | GP-BO (max R) | Pulsed charging (3.0 A) | 20.0 → 57.6 | 3.219 / 3.218 | 23.2 | 3.729 → 3.980 | 4.198 ≤ 4.20 | 24.0 / 24.0 → 27.60 | 0 | 0.0 | 1.288e-04 | 1.744e-05 | 1.462e-04 | yes | yes |
| RW11 | Random (shown) | Pulsed charging (3.0 A) | 20.0 → 57.5 | 3.219 / 3.218 | 29.0 | 3.729 → 3.980 | 4.197 ≤ 4.20 | 24.0 / 24.0 → 27.39 | 0 | 0.0 | 1.447e-04 | 1.728e-05 | 1.620e-04 | yes | yes |
| RW11 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 43.1 | 1.943 / 3.218 | 29.0 | 3.729 → 3.731 | 4.199 ≤ 4.20 | 24.0 / 24.0 → 25.87 | 0 | 0.0 | 1.179e-04 | 1.071e-06 | 1.190e-04 | no (voltage limit at minimum current) | yes |
| RW12 | GP-BO (shown) | Pulsed charging (4.5 → 3.0 → 2.0 → 1.5 A) | 20.0 → 57.3 | 3.225 / 3.224 | 32.9 | 3.740 → 4.163 | 4.198 ≤ 4.20 | 24.0 / 24.0 → 28.18 | 0 | 0.0 | 1.608e-04 | 7.038e-06 | 1.678e-04 | yes | yes |
| RW12 | GP-BO (max R) | Three-stage charging (4.5 → 3.0 → 2.0 A) | 20.0 → 57.1 | 3.224 / 3.224 | 23.0 | 3.740 → 4.163 | 4.192 ≤ 4.20 | 24.0 / 24.0 → 28.92 | 0 | 0.0 | 1.347e-04 | 9.276e-06 | 1.440e-04 | yes | yes |
| RW12 | Random (shown) | Pulsed charging (4.5 → 3.0 → 2.0 → 1.5 A) | 20.0 → 57.2 | 3.224 / 3.224 | 36.7 | 3.740 → 4.163 | 4.198 ≤ 4.20 | 24.0 / 24.0 → 27.88 | 0 | 0.0 | 1.668e-04 | 6.340e-06 | 1.731e-04 | yes | yes |
| RW12 | CCCV 1.0 A | CCCV (discrete step-down) (1.0 A) | 20.0 → 61.3 | 3.224 / 3.224 | 51.8 | 3.740 → 3.732 | 3.795 ≤ 4.20 | 24.0 / 24.0 → 24.00 | 0 | 96.6 | 1.569e-04 | 2.089e-06 | 1.590e-04 | yes | yes |
