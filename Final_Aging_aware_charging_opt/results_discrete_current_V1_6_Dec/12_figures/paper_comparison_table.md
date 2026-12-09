# GP-BO comparison table (main search)

Every column describes the GP-BO reward maximiser (the profile the search selects). Percent columns use **CCCV 1.0 A** (0.45C) as the reference. Positive Time ↓ / Deg. ↓ means GP-BO is faster / lower $Q_{loss}$. A percentage is given only when both profiles deliver the energy target (n/a otherwise).

| Cell | GP-BO profile | Time (min) | Time ↓ vs CCCV 1.0 A | Deg. ↓ vs CCCV 1.0 A | Time ↓ vs Random | Deg. ↓ vs Random | Reward |
|---|---|---|---|---|---|---|---|
| RW9 | Two-step, 4.5/3.0/2.0 A | 18.15 | +62.9% | +16.6% | +0.0% | +0.0% | 578.7 |
| RW10 | CCCV, 4.5/3.0/2.0 A | 17.08 | +65.6% | +17.5% | +0.0% | +0.0% | 594.2 |
| RW11 | Pulsed, 3.0 A | 23.23 | n/a | n/a | +20.0% | +9.8% | 242.7 |
| RW12 | CCCV, 4.5/3.0/2.0 A | 23.02 | +55.6% | +9.4% | +0.0% | +0.0% | 374.5 |

Lifetime figures show a relative capacity index: the session $Q_{\mathrm{loss}}$ accumulated linearly over cycles and scaled so CCCV 1.0 A reaches 80% at 600 cycles. This is an assumed anchor for ranking, not a fitted capacity fade. GP-BO (min Q) is the lowest-Q feasible GP-BO trial; GP-BO (max R) is the reward maximiser.
