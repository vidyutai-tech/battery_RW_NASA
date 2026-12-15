# Full methodological architecture

How `results_discrete_current_V2_physics_twin` (and the optional temperature Transformer overlays) are derived.

```mermaid
flowchart TD
    subgraph DATA["1. Data — NASA PCoE Randomized Battery Usage (RW9–RW12)"]
        D1["Raw .mat: I, V, T"]
        D2["1 s timeline per cell<br/>relative age, Q from reference discharge"]
        D3["Session blocks: pulsed / ref charge / random walk<br/>split: test j%4==1, val j%4==3, else train"]
        D4["OCV–SOC curve (0.04 A discharge sweep)"]
        D1 --> D2 --> D3
        D1 --> D4
    end

    subgraph PHYS["2. Circuit model — voltage_physics.py"]
        P1["2RC Thevenin + Plett hysteresis + aging R<br/>V = OCV(SOC) − R0·I − V1 − V2 + h"]
        P2["1800 s warm-up of V1,V2,h; SOC0 from first V"]
        P3["Identify 10 params/cell (Adam, MSE on train)"]
        P4[("voltage_physics_params.json")]
        P1 --> P2 --> P3 --> P4
    end

    subgraph TWIN["3. Physics-informed voltage twin — twin_physics.py"]
        T0["Transformer decoder, 150 s window, causal<br/>outputs states V1,V2,h → V from circuit eq."]
        T1["Phase 1 (RW9): physics pretrain<br/>synthetic + real I windows, no measured V"]
        T2["Phase 2 source (RW9): freeze core<br/>train head + 10 params on measured V"]
        T3["Phase 2 targets (RW10–12): transfer from RW9<br/>setting chosen on validation only"]
        T4["Held-out test gates vs inherited Transformer"]
        T5[("twins_physics_v1/pi_twin_RW*.pt")]
        T0 --> T1 --> T2 --> T3 --> T4
        T2 --> T5
        T3 --> T5
    end

    subgraph THERM["4a. Lumped thermal — thermal.py  (used in search)"]
        H1["C_th dT/dt = Bernardi heat − G_th (T − T_env)<br/>heat = I(Uocv−Vt) + I·T·(b0+b1·SOC)"]
        H2["LS fit on rest-anchored windows<br/>first 70% by date fit / last 30% test"]
        H3[("thermal_params.json")]
        H1 --> H2 --> H3
    end

    subgraph THERMTL["4b. Temperature residual Transformer — thermal_transformer.py  (optional, post-search)"]
        X1["Frozen T_physics from 4a"]
        X2["Causal Transformer residual<br/>r̂(I, V−Uocv, SOC, T_physics−T0, age)"]
        X3["T_hat = T_physics + r̂"]
        X4["Train: RW9 scratch → RW10–12 transfer<br/>same 70/30 thermal windows"]
        X5[("twins_thermal_tl_v1/thermal_tl_RW*.pt")]
        X1 --> X2 --> X3
        X4 --> X5 --> X2
    end

    subgraph SIM["5. Charging simulator — optimization.py"]
        S1["Session: 20% SOC rest, 24 °C, 4.2 V limit<br/>decision every 30 s; levels 1.0–4.5 A"]
        S2["Twin rollout: chained 150 s windows"]
        S3["Voltage limit → step down current / end"]
        S4["Temperature in search = lumped model (4a)<br/>driven by twin voltage"]
        S5["Q_loss = Q_cal + Q_cyc<br/>reward vs CCCV 1.0 A reference"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    subgraph OPT["6. Search — optimization.py"]
        O1["Families: CCCV, two-step, three-step, pulsed"]
        O2["Main: GP-BO (EI, seed 42, 80 evals/family)<br/>+ random-search baseline"]
        O3["Requirement cases (40 evals/family):<br/>e30_t20, e40_t30, e50_t30, e50_t20, e60_t30, e60_t45"]
        O4["Top-6 distinct + cross-cell litmus"]
        O1 --> O2
        O1 --> O3 --> O4
    end

    subgraph OUT["7. Outputs — results_discrete_current_V2_physics_twin"]
        R1["gp_bo_* / random_search_* JSON"]
        R2["requirements/ summaries, top6"]
        R3["12_figures/: posters, fig9, validation tables<br/>(T from 4a in search; optional posters re-plotted with 4b)"]
        R4["12_figures/*/thermal_transformer/: T overlays"]
    end

    D2 --> P3
    D3 --> P3
    D4 --> P1
    D3 --> T2
    D3 --> T3
    P4 --> T1
    P4 --> T2
    D1 --> H2
    D4 --> H1
    H3 --> X1
    D3 --> X4
    T5 --> S2
    H3 --> S4
    D4 --> S2
    S5 --> O2
    S5 --> O3
    O2 --> R1
    O3 --> R2
    O4 --> R2
    R1 --> R3
    R2 --> R3
    X5 --> R3
    X5 --> R4
    R1 --> R4
```

## Reading order

1. **Data** — NASA RW on a 1 s timeline; train / val / test blocks.
2. **Circuit** — ten physical parameters identified per cell.
3. **Voltage twin** — Transformer learns circuit physics (Phase 1), adapts to measured V on RW9, transfers to RW10–12 (Phase 2).
4a. **Lumped thermal** — Bernardi energy balance fitted by LS; this is the temperature used **inside** GP-BO.
4b. **Thermal residual Transformer** — learns \(r = T_\text{meas} - T_\text{physics}\); \(T_\text{hat} = T_\text{physics} + \hat{r}\). Optional / post-search; does not change saved rewards or currents.
5. **Simulator** — twin voltage + lumped T + V-limit + aging reward.
6. **Search** — GP-BO over profile families for main and energy/time cases.
7. **Outputs** — JSON results and `12_figures` posters.

## Residual temperature (4b) in one line

\[
T_\text{hat} = T_\text{physics} + \hat{r}(I,\ V-U_\text{ocv},\ \mathrm{SOC},\ T_\text{physics}-T_0,\ \text{age})
\]

\(\hat{r}\) is the learned correction to the lumped model (sensor/packaging bias, unmodeled heat paths, cell/age mismatch)—not a second full thermal model.
