# e30_t20: temperature Transformer overlay

Method: `T_hat = T_physics + residual` (transfer Transformer on top of lumped thermal).
GP-BO current / voltage / SOC / reward / Q_loss are unchanged.

| Cell | Peak T lumped (°C) | Peak T Transformer (°C) | Lumped vs physics RMSE (°C) |
|---|---:|---:|---:|
| RW9 | 27.99 | 27.38 | 0.0000 |
| RW10 | 27.47 | 26.56 | 0.0000 |
| RW11 | 28.42 | 27.91 | 0.0000 |
| RW12 | 28.15 | 27.89 | 0.0000 |

Checkpoints: `/data/battery_RW_NASA/Final_Aging_aware_charging_opt/temperature_twin/twins_thermal_tl_v1/thermal_tl_*.pt`.

