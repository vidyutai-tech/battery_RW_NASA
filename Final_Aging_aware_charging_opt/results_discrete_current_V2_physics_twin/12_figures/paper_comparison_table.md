# GP-BO comparison table (main search)

Every column describes the GP-BO reward maximiser (the profile the search selects). Percent columns use **CCCV 1.0 A** (0.45C) as the reference. Positive Time ↓ / Deg. ↓ means GP-BO is faster / lower $Q_{loss}$. A percentage is given only when both profiles deliver the energy target (n/a otherwise).

| Cell | GP-BO profile | Time (min) | Time ↓ vs CCCV 1.0 A | Deg. ↓ vs CCCV 1.0 A | Time ↓ vs Random | Deg. ↓ vs Random | Reward |
|---|---|---|---|---|---|---|---|
| RW9 | CCCV, 3.0/2.0 A | 17.27 | +64.8% | +21.0% | +0.0% | +0.0% | 649.7 |
| RW10 | CCCV, 3.0/2.0 A | 17.05 | +65.2% | +23.0% | +0.0% | +0.0% | 674.3 |
| RW11 | CCCV, 3.0/2.0 A | 17.87 | +63.5% | +18.9% | +0.0% | +0.0% | 610.5 |
| RW12 | CCCV, 3.0/2.0 A | 19.63 | +59.9% | +15.1% | +0.0% | +0.0% | 535.3 |

Lifetime figures show a relative capacity index: the session $Q_{\mathrm{loss}}$ accumulated linearly over cycles and scaled so CCCV 1.0 A reaches 80% at 600 cycles. This is an assumed anchor for ranking, not a fitted capacity fade. GP-BO (min Q) is the lowest-Q feasible GP-BO trial; GP-BO (max R) is the reward maximiser.
