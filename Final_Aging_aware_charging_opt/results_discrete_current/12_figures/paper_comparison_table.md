# GP-BO comparison table (main search)

Every column describes the GP-BO reward maximiser (the profile the search selects). Percent columns use **CCCV 1.0 A** (0.45C) as the reference. Positive Time ↓ / Deg. ↓ means GP-BO is faster / lower $Q_{loss}$.

| Cell | GP-BO profile | Time (min) | Time ↓ vs CCCV 1.0 A | Deg. ↓ vs CCCV 1.0 A | Time ↓ vs Random | Deg. ↓ vs Random | Reward |
|---|---|---|---|---|---|---|---|
| RW9 | CCCV, 2.0/1.5 A | 26.25 | +49.5% | +13.8% | +0.0% | +0.0% | 443.1 |
| RW10 | CCCV, 2.0 A | 24.92 | +52.4% | +18.5% | +0.0% | +0.0% | 524.5 |
| RW11 | CCCV, 3.0 A | 16.58 | +67.5% | +25.9% | +0.0% | +0.0% | 774.9 |
| RW12 | CCCV, 4.5/2.0 A | 25.03 | +55.2% | +15.3% | +0.0% | +0.0% | 461.0 |

Lifetime figures show a relative capacity index: the session $Q_{\mathrm{loss}}$ accumulated linearly over cycles and scaled so CCCV 1.0 A reaches 80% at 600 cycles. This is an assumed anchor for ranking, not a fitted capacity fade. GP-BO (min Q) is the lowest-Q feasible GP-BO trial; GP-BO (max R) is the reward maximiser.
