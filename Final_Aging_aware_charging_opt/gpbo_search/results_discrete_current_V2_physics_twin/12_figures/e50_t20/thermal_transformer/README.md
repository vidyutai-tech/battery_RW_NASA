# e50_t20: temperature Transformer overlay

Method: `T_hat = T_physics + residual` (transfer Transformer on top of lumped thermal).
GP-BO current / voltage / SOC / reward / Q_loss are unchanged.

| Cell | Peak T lumped (°C) | Peak T Transformer (°C) | Lumped vs physics RMSE (°C) |
|---|---:|---:|---:|

Checkpoints: `/data/battery_RW_NASA/Final_Aging_aware_charging_opt/temperature_twin/twins_thermal_tl_v1/thermal_tl_*.pt`.

