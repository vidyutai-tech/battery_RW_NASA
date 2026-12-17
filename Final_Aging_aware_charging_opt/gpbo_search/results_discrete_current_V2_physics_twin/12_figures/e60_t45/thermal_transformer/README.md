# e60_t45: temperature Transformer overlay

Method: `T_hat = T_physics + residual` (transfer Transformer on top of lumped thermal).
GP-BO current / voltage / SOC / reward / Q_loss are unchanged.

| Cell | Peak T lumped (°C) | Peak T Transformer (°C) | Lumped vs physics RMSE (°C) |
|---|---:|---:|---:|
| RW9 | 27.77 | 27.96 | 0.0000 |
| RW10 | 27.99 | 27.50 | 0.0000 |
| RW11 | 28.03 | 27.83 | 0.0000 |
| RW12 | 28.44 | 28.80 | 0.0000 |

Checkpoints: `/data/battery_RW_NASA/Final_Aging_aware_charging_opt/temperature_twin/twins_thermal_tl_v1/thermal_tl_*.pt`.

