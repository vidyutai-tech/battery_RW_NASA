# Aging-aware charging (RW9–RW12)

Optimization of charging profiles with discrete charging search on Battery twins. Current is one of **1.0, 1.5, 2.0, 3.0, 4.5 A** or rest. Voltage comes from the physics-informed twin. Temperature comes from the lumped model, optionally plus a residual Transformer.

Use the repo virtualenv: `source venv/bin/activate`. Commands below are from `Final_Aging_aware_charging_opt/`.

NASA `.mat` files are only needed to **retrain**. Put them at `NASA_RW/dataset/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/.../data/Matlab` (the `MATLAB_DIR` in `config.py`). The search uses the checkpoints already in the tree.

## Where things are

| Path | What it is |
|------|------------|
| `config.py`, `twin.py`, `ocv_curves.npz` | Shared settings, twin loader, OCV curves |
| `voltage_twin/voltage_physics.py` | Circuit-model fit |
| `voltage_twin/voltage_physics_params.json` | Fitted circuit parameters |
| `voltage_twin/twin_physics.py` | Physics-informed voltage twin |
| `voltage_twin/twins_physics_v1/pi_twin_RW*.pt` | Voltage-twin checkpoints the search loads |
| `temperature_twin/thermal.py` | Lumped temperature fit |
| `temperature_twin/thermal_params.json` | Fitted thermal parameters |
| `temperature_twin/thermal_transformer.py` | Temperature residual Transformer |
| `temperature_twin/twins_thermal_tl_v1/thermal_tl_RW*.pt` | Residual checkpoints |
| `gpbo_search/optimization.py` | Charging search (GP-BO and random) |
| `gpbo_search/visualization.py` | Figures from a finished search |
| `gpbo_search/results_discrete_current_V2_physics_twin/` | Search output, lumped temperature |
| `gpbo_search/results_discrete_current_V2_physics_twin_T4b/` | Same search, residual temperature in the reward |

## Train

Order matters. Each step writes into its own folder. A voltage-twin checkpoint that is already present is skipped; delete `pi_twin_<cell>.pt` to retrain that cell. GPU is recommended.

```bash
cd Final_Aging_aware_charging_opt
python voltage_twin/voltage_physics.py          # → voltage_twin/voltage_physics_params.json
python voltage_twin/twin_physics.py             # → voltage_twin/twins_physics_v1/pi_twin_RW*.pt
python temperature_twin/thermal.py              # → temperature_twin/thermal_params.json
python temperature_twin/thermal_transformer.py train
                                                # → temperature_twin/twins_thermal_tl_v1/thermal_tl_RW*.pt
```

`twin_physics.py` scores with `twin_rollout_finetune.py`, which is not in this tree, so a full retrain stops when scoring starts. The checkpoints already in `twins_physics_v1/` are what the search loads.

## Run on the saved models

Check that the four voltage twins load:

```bash
python twin.py
```

Held-out voltage and temperature plots (nothing is trained):

```bash
python voltage_twin/twins_physics_v1/digital_twin_validation/make_figures.py
python voltage_twin/twins_physics_v1/digital_twin_validation/make_full_charge_figures.py
```

Charging search. With no `--no-resume`, a saved result is reused when the checkpoint and parameter files are unchanged.

```bash
python gpbo_search/optimization.py              # main search, 80 evals per family
python gpbo_search/optimization.py --requirements   # six energy/time cases, 40 evals
python gpbo_search/optimization.py --top6
python gpbo_search/visualization.py
```

One command for the whole lumped-temperature search, then the residual-temperature search:

```bash
python gpbo_search/run_all_results.py results_discrete_current_V2_physics_twin
python gpbo_search/run_all_results_t4b.py
```

Add `--thermal-model lumped_residual` on `optimization.py` to put the residual temperature into the reward. Add `--results-dir <name>` to write a different folder under `gpbo_search/`.

## Output

| Run | Writes |
|-----|--------|
| Voltage twin | `voltage_twin/twins_physics_v1/` (`pi_twin_RW*.pt`, `validation_report.json`, `test_rollouts_RW*.png`) |
| Short-window and full-charge checks | `voltage_twin/twins_physics_v1/digital_twin_validation/` (`RW*.png`, `mape_summary.json`, `full_charge_mape.json`) |
| Lumped thermal | `temperature_twin/thermal_params.json` |
| Residual temperature | `temperature_twin/twins_thermal_tl_v1/thermal_tl_RW*.pt` and `validation_report.json` |
| Lumped-temperature search | `gpbo_search/results_discrete_current_V2_physics_twin/` |
| Residual-temperature search | `gpbo_search/results_discrete_current_V2_physics_twin_T4b/` |

Inside a results folder:

- `gp_bo_<cell>_<family>.json`, `gp_bo_<cell>_summary.json` — main search (same names for `random_search`)
- `requirements/` — energy/time cases, top-6 tables
- `12_figures/` — comparison plots, case posters, litmus test
- `run.log` — log from `run_all_results.py` or `run_all_results_t4b.py`
