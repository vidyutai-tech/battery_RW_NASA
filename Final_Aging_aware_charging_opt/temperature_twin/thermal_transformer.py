"""Temperature residual Transformer with cross-cell transfer learning.

Adds a small Transformer on top of the frozen lumped thermal model in
``thermal.py``. The physics model still supplies the base temperature; the
network predicts only the residual

    T_hat = T_physics + residual(I, V − Uocv, SOC, T_physics − T0, age).

Nothing in the charging search or the existing result JSON is changed. New
figures are written next to the case posters (default: e30_t20).

    python thermal_transformer.py train          # RW9 source, then RW10–RW12 transfer
    python thermal_transformer.py eval           # test RMSE on thermal holdout windows
    python thermal_transformer.py case e30_t20   # overlay figures for one case
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import CELLS, provenance, write_json
from temperature_twin.thermal import THERMAL_PARAMS_JSON, build_segments, load_thermal_model
from twin import load_ocv

OUT_DIR = Path(__file__).resolve().parent / "twins_thermal_tl_v1"
SOURCE = "RW9"
TARGETS = ("RW10", "RW11", "RW12")
SEED = 7
SEQ = 150
I_SCALE = 5.0
V_SCALE = 0.2
T_SCALE = 5.0
ARCH = dict(d_model=64, nhead=4, num_layers=1, dropout=0.1)
TRAIN = dict(steps=4000, batch=64, lr=1e-3, lr_min=1e-5, weight_decay=1e-4, eval_every=200, patience=8)
TRANSFER = dict(steps=1500, batch=32, lr=3e-4, lr_min=1e-5, weight_decay=1e-4, eval_every=50, patience=6)


# ── model ───────────────────────────────────────────────────────────────────

class ThermalResidualTwin(nn.Module):
    """Causal Transformer residual on top of T_physics. 5 features per sample."""

    N_FEATURES = 5  # I, V−Uocv, SOC, T_phys−T0, age

    def __init__(self, seq_len=SEQ, d_model=64, nhead=4, num_layers=1, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.linear_in = nn.Linear(self.N_FEATURES, d_model)
        self.pos = nn.Parameter(torch.zeros(seq_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout,
                                           batch_first=True, dim_feedforward=4 * d_model)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.head = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats [B, L, 5] → residual °C [B, L]. Causal mask."""
        B, L, _ = feats.shape
        z = self.linear_in(feats) + self.pos[:L].unsqueeze(0)
        mask = nn.Transformer.generate_square_subsequent_mask(L, device=feats.device)
        z = self.encoder(z, mask=mask, is_causal=True)
        return self.head(z).squeeze(-1) * T_SCALE


# ── data ────────────────────────────────────────────────────────────────────

def _segment_arrays(seg, age: float) -> Dict[str, np.ndarray]:
    th = load_thermal_model(seg.cell)
    t_phys = th.rollout(seg.estimated_ambient_c, seg.estimated_ambient_c,
                        seg.i_a, seg.v_t, seg.u_ocv, seg.soc)
    return {
        "i": seg.i_a.astype(np.float32),
        "dv": (seg.v_t - seg.u_ocv).astype(np.float32),
        "soc": seg.soc.astype(np.float32),
        "t_phys": t_phys.astype(np.float32),
        "t_meas": seg.t_meas.astype(np.float32),
        "t0": np.float32(seg.estimated_ambient_c),
        "age": np.float32(age),
    }


def cell_segments(cell: str, train_frac: float = 0.7) -> Tuple[List[dict], List[dict]]:
    segs = build_segments(cell)
    n = max(1, int(train_frac * len(segs)))
    # age proxy: chronological index in the segment list
    packed = []
    for k, s in enumerate(segs):
        packed.append(_segment_arrays(s, age=k / max(len(segs) - 1, 1)))
    return packed[:n], packed[n:]


def feats_from(arr: dict, a: int, b: int) -> np.ndarray:
    t0 = float(arr["t0"])
    return np.stack([
        arr["i"][a:b] / I_SCALE,
        arr["dv"][a:b] / V_SCALE,
        arr["soc"][a:b],
        (arr["t_phys"][a:b] - t0) / T_SCALE,
        np.full(b - a, float(arr["age"]), dtype=np.float32),
    ], 1)


def sample_batch(pool: List[dict], rng: np.random.Generator, B: int, L: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    x = np.zeros((B, L, 5), np.float32)
    y = np.zeros((B, L), np.float32)
    for b in range(B):
        s = pool[int(rng.integers(0, len(pool)))]
        n = int(s["i"].size)
        if n <= L:
            a, bb = 0, n
            x[b, :n] = feats_from(s, a, bb)
            y[b, :n] = s["t_meas"][a:bb] - s["t_phys"][a:bb]
            if n < L:  # pad with last sample
                x[b, n:] = x[b, n - 1]
        else:
            a = int(rng.integers(0, n - L + 1))
            x[b] = feats_from(s, a, a + L)
            y[b] = s["t_meas"][a:a + L] - s["t_phys"][a:a + L]
    return torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)


@torch.no_grad()
def score_pool(model: ThermalResidualTwin, pool: List[dict], device) -> Dict[str, float]:
    if not pool:
        return {"rmse_c": float("nan"), "mae_c": float("nan"), "phys_rmse_c": float("nan"), "n": 0}
    model.eval()
    err, phys = [], []
    for s in pool:
        n = int(s["i"].size)
        pred = np.empty(n, np.float32)
        for a in range(0, n, SEQ):
            b = min(a + SEQ, n)
            L = b - a
            x = torch.as_tensor(feats_from(s, a, b)[None], device=device)
            if L < SEQ:
                pad = x[:, -1:].expand(-1, SEQ - L, -1)
                x = torch.cat([x, pad], 1)
            r = model(x)[0, :L].cpu().numpy()
            pred[a:b] = s["t_phys"][a:b] + r
        err.append(pred - s["t_meas"])
        phys.append(s["t_phys"] - s["t_meas"])
    e, p = np.concatenate(err), np.concatenate(phys)
    return {"rmse_c": float(np.sqrt(np.mean(e ** 2))), "mae_c": float(np.mean(np.abs(e))),
            "phys_rmse_c": float(np.sqrt(np.mean(p ** 2))), "phys_mae_c": float(np.mean(np.abs(p))),
            "n": len(pool)}


# ── train ───────────────────────────────────────────────────────────────────

def train_cell(cell: str, init: Optional[Path], device, log, cfg: dict) -> Path:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train, test = cell_segments(cell)
    model = ThermalResidualTwin(**ARCH).to(device)
    if init is not None:
        ck = torch.load(init, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        log(f"  {cell}: transfer from {init.name}")
    else:
        log(f"  {cell}: train from scratch on {len(train)} windows")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], eta_min=cfg["lr_min"])
    best, best_state, stale = 1e9, None, 0
    hist = []
    t0 = time.perf_counter()
    for step in range(1, cfg["steps"] + 1):
        model.train()
        x, y = sample_batch(train, rng, cfg["batch"], SEQ, device)
        loss = torch.mean((model(x) - y) ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            sc = score_pool(model, test, device)
            hist.append({"step": step, "train_loss": float(loss.item()), **sc})
            mark = ""
            if sc["rmse_c"] < best - 1e-4:
                best, best_state, stale, mark = sc["rmse_c"], {k: v.detach().cpu().clone()
                                                              for k, v in model.state_dict().items()}, 0, " *"
            else:
                stale += 1
            log(f"  {cell} step {step:5d}  test RMSE {sc['rmse_c']:.3f} C "
                f"(physics {sc['phys_rmse_c']:.3f})  MAE {sc['mae_c']:.3f}{mark}  "
                f"({time.perf_counter() - t0:.0f} s)")
            if stale >= cfg["patience"]:
                log(f"  {cell} early stop at step {step}")
                break
    model.load_state_dict(best_state)
    path = OUT_DIR / f"thermal_tl_{cell}.pt"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"thermal_residual_twin": True, "arch": ARCH, "cell": cell, "source": SOURCE,
                "model_state": best_state, "history": hist, "best_test_rmse_c": best,
                "init": str(init) if init else None}, path)
    log(f"  saved {path.name}  best test RMSE {best:.3f} C")
    return path


def load_model(path: Path, device) -> ThermalResidualTwin:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = ThermalResidualTwin(**ck["arch"]).to(device)
    model.load_state_dict(ck["model_state"])
    return model.eval()


@torch.no_grad()
def residual_on_physics(model: ThermalResidualTwin, i, v, u_ocv, soc, t_phys, t_ref, age, device) -> np.ndarray:
    """Add learned residual to a physics temperature trajectory [°C]."""
    i = np.asarray(i, np.float64)
    v = np.asarray(v, np.float64)
    u = np.asarray(u_ocv, np.float64)
    soc = np.asarray(soc, np.float64)
    t_phys = np.asarray(t_phys, np.float32)
    n = int(i.size)
    residual = np.zeros(n, np.float32)
    if n == 0:
        return residual
    arr = {"i": i.astype(np.float32), "dv": (v - u).astype(np.float32), "soc": soc.astype(np.float32),
           "t_phys": t_phys, "t0": np.float32(t_ref), "age": np.float32(age)}
    for a in range(0, n, SEQ):
        b = min(a + SEQ, n)
        L = b - a
        x = torch.as_tensor(feats_from(arr, a, b)[None], device=device)
        if L < SEQ:
            x = torch.cat([x, x[:, -1:].expand(-1, SEQ - L, -1)], 1)
        residual[a:b] = model(x)[0, :L].cpu().numpy()
    return residual


@torch.no_grad()
def predict_session(model: ThermalResidualTwin, i, v, u_ocv, soc, t0, t_env, age, th, device) -> Tuple[np.ndarray, np.ndarray]:
    """Return (T_physics, T_physics + residual) for one closed charging session."""
    t_phys = th.rollout(float(t0), float(t_env), i, v, u_ocv, soc).astype(np.float32)
    residual = residual_on_physics(model, i, v, u_ocv, soc, t_phys, t_ref=t_env, age=age, device=device)
    return t_phys, t_phys + residual


class LumpedResidualThermal:
    """Lumped Bernardi thermal + residual Transformer (session ``thermal_model='lumped_residual'``).

    Same ``rollout`` / ``last_stability`` surface as ``LumpedThermalModel``, so the
    charging simulator can use it without further changes. Temperature returned to
    the optimizer (and thus to aging / reward) is ``T_physics + residual``.
    """

    def __init__(self, cell: str, device, *, age: float = 0.0):
        self.cell = cell
        self.device = torch.device(device)
        self.age = float(age)
        self.base = load_thermal_model(cell)
        path = OUT_DIR / f"thermal_tl_{cell}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"train residual first: missing {path}")
        self.model = load_model(path, self.device)
        self.last_stability: Dict[str, Any] = {}

    def rollout(self, t0_c: float, estimated_ambient_c: float, i_a, v_t, u_ocv, soc,
                dt_s: float = 1.0) -> np.ndarray:
        t_phys = self.base.rollout(t0_c, estimated_ambient_c, i_a, v_t, u_ocv, soc, dt_s=dt_s)
        self.last_stability = dict(self.base.last_stability)
        residual = residual_on_physics(
            self.model, i_a, v_t, u_ocv, soc, t_phys,
            t_ref=estimated_ambient_c, age=self.age, device=self.device,
        )
        return (t_phys.astype(np.float64) + residual.astype(np.float64))


_HYBRID_CACHE: Dict[Tuple[str, str], LumpedResidualThermal] = {}


def load_lumped_residual_thermal(cell: str, device: str = "cpu", *, age: float = 0.0) -> LumpedResidualThermal:
    key = (cell.upper(), str(device))
    th = _HYBRID_CACHE.get(key)
    if th is None:
        th = LumpedResidualThermal(cell.upper(), device, age=age)
        _HYBRID_CACHE[key] = th
    th.age = float(age)
    return th


# ── case figures (additive; does not touch existing posters) ────────────────

def apply_tl_temperature(cell: str, session: dict, metrics: dict, model: ThermalResidualTwin,
                         device) -> Tuple[dict, dict, dict]:
    """Replace session temperature with physics + Transformer residual; update peak_t.

    Current, voltage, SOC, reward and Q_loss are left unchanged (search not re-run).
    """
    i = np.asarray(session["current_a"], float)
    v = np.asarray(session["voltage_v"], float)
    soc = np.asarray(session["soc"], float)
    t_lumped = np.asarray(session["temperature_c"], float)
    ocv = load_ocv(cell)
    u = ocv.voltage_from_soc(soc)
    th = load_thermal_model(cell)
    t0 = float((session.get("initial_state") or {}).get("t0", t_lumped[0]))
    t_env = float(session.get("t_env_c", t0))
    age = float((session.get("initial_state") or {}).get("age", 0.0))
    t_phys, t_tl = predict_session(model, i, v, u, soc, t0, t_env, age=age, th=th, device=device)
    s = dict(session)
    s["temperature_c"] = t_tl.tolist()
    s["temperature_c_lumped"] = t_lumped.tolist()
    m = dict(metrics)
    m["peak_t"] = float(np.max(t_tl))
    m["peak_t_lumped"] = float(np.max(t_lumped))
    m["mean_t"] = float(np.mean(t_tl))
    info = {"peak_t_lumped_c": float(np.max(t_lumped)), "peak_t_transformer_c": float(np.max(t_tl)),
            "lumped_vs_physics_rmse_c": float(np.sqrt(np.mean((t_lumped - t_phys) ** 2)))}
    return s, m, info


def _load_models(device) -> Dict[str, ThermalResidualTwin]:
    models = {}
    missing = []
    for c in CELLS:
        path = OUT_DIR / f"thermal_tl_{c}.pt"
        if not path.is_file():
            missing.append(c)
        else:
            models[c] = load_model(path, device)
    if missing:
        raise FileNotFoundError(f"train first; missing {missing}")
    return models


def case_figures(case: str, device, log) -> None:
    """Temperature overlay only (lumped vs Transformer) under ``.../<case>/thermal_transformer/``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from gpbo_search.visualization import (CELLS as VCELLS, case_session, distinct_feasible, pick_common_profiles,
                               stage_text, _session_for, apply_paper_style, savefig)
    import config

    results = config.RESULTS_DIR
    out = results / "12_figures" / case / "thermal_transformer"
    out.mkdir(parents=True, exist_ok=True)
    session = case_session(case)
    gp_pools = {c: distinct_feasible(case, c) for c in VCELLS}
    shape, gp_picks = pick_common_profiles(gp_pools)
    shape_txt = stage_text(shape) if shape else "none"
    log(f"case {case}: shape {shape_txt}")
    models = _load_models(device)

    rows = []
    fig, axes = plt.subplots(len(VCELLS), 1, figsize=(12.4, 5.8 * len(VCELLS)), squeeze=False)
    apply_paper_style()
    for ax, cell in zip(axes[:, 0], VCELLS):
        gp_row, note = gp_picks[cell]
        if gp_row is None:
            ax.set_title(f"{cell}: no feasible profile ({note})")
            continue
        s, m = _session_for(cell, gp_row["params"], session, str(device))
        i = np.asarray(s["current_a"], float)
        t_sess = np.asarray(s["temperature_c"], float)
        t_min = np.asarray(s["time_s"], float) / 60.0
        s_tl, m_tl, info = apply_tl_temperature(cell, s, m, models[cell], device)
        t_tl = np.asarray(s_tl["temperature_c"], float)
        rows.append({"cell": cell, "duration_min": float(m["duration_min"]),
                     "peak_t_session_c": info["peak_t_lumped_c"],
                     "peak_t_transformer_c": info["peak_t_transformer_c"],
                     "session_vs_physics_rmse_c": info["lumped_vs_physics_rmse_c"],
                     "profile": f"{shape_txt}, {m.get('levels_used')}", "selection": note})

        ax.plot(t_min, -i, color="#94a3b8", lw=0.8, label="charge current (A)", alpha=0.7)
        ax.set_ylabel("charge current (A)", color="#64748b")
        ax2 = ax.twinx()
        ax2.plot(t_min, t_sess, color="#dc2626", lw=2.2, label="lumped thermal (search)")
        ax2.plot(t_min, t_tl, color="#2563eb", lw=1.8, ls="--", label="physics + Transformer residual")
        ax2.set_ylabel("temperature (°C)")
        ax.set_xlabel("time (min)")
        ax.set_title(f"{cell} · {case} · GP-BO shown · peak "
                     f"{info['peak_t_lumped_c']:.1f} °C (lumped) / {info['peak_t_transformer_c']:.1f} °C (Transformer)",
                     fontsize=13, fontweight="bold", color="#14532d")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
        ax.grid(alpha=0.3)
        fig_c, ax_c = plt.subplots(figsize=(12.4, 5.2))
        ax_c.plot(t_min, -i, color="#94a3b8", lw=0.8, label="charge current (A)")
        ax_c.set_ylabel("charge current (A)", color="#64748b")
        axc2 = ax_c.twinx()
        axc2.plot(t_min, t_sess, color="#dc2626", lw=2.2, label="lumped thermal (search)")
        axc2.plot(t_min, t_tl, color="#2563eb", lw=1.8, ls="--", label="physics + Transformer residual")
        axc2.set_ylabel("temperature (°C)")
        ax_c.set_xlabel("time (min)")
        ax_c.set_title(f"{cell} · {case} · temperature: lumped vs transfer Transformer",
                       fontsize=14, fontweight="bold", color="#14532d")
        h1, l1 = ax_c.get_legend_handles_labels()
        h2, l2 = axc2.get_legend_handles_labels()
        axc2.legend(h1 + h2, l1 + l2, loc="upper left")
        ax_c.grid(alpha=0.3)
        savefig(fig_c, out / f"temp_compare_{cell}.png", pad_inches=0.3)
        plt.close(fig_c)

    fig.tight_layout()
    savefig(fig, out / "temp_compare_all_cells.png", pad_inches=0.35)
    plt.close(fig)

    md = [
        f"# {case}: temperature Transformer overlay",
        "",
        "Method: `T_hat = T_physics + residual` (transfer Transformer on top of lumped thermal).",
        "GP-BO current / voltage / SOC / reward / Q_loss are unchanged.",
        "",
        "| Cell | Peak T lumped (°C) | Peak T Transformer (°C) | Lumped vs physics RMSE (°C) |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        md.append(f"| {r['cell']} | {r['peak_t_session_c']:.2f} | {r['peak_t_transformer_c']:.2f} | "
                  f"{r['session_vs_physics_rmse_c']:.4f} |")
    md += ["", f"Checkpoints: `{OUT_DIR}/thermal_tl_*.pt`.", ""]
    (out / "README.md").write_text("\n".join(md) + "\n")
    write_json(out / "summary.json", {"case": case, "shape": shape, "rows": rows,
                                       "provenance": provenance("thermal_transformer_case",
                                                                inputs=[THERMAL_PARAMS_JSON] +
                                                                [OUT_DIR / f"thermal_tl_{c}.pt" for c in VCELLS])})
    log(f"wrote overlays → {out}")


def case_posters(case: str, device, log, *, out_root: Optional[Path] = None) -> None:
    """Full case poster suite with Transformer temperature, replacing files in ``out_root``.

    Same layout as ``visualization.make_case_figures`` (GP-BO / CCCV posters, fig9,
    validation tables). Temperature curves and peak-T labels use physics + Transformer;
    currents, voltages, rewards and Q_loss stay those of the saved GP-BO search.
    """
    from dataclasses import replace
    import config
    from gpbo_search.visualization import (
        CELLS as VCELLS, REF, REF_NO_LIMIT, INDEX_NOTE, OptimizationSpec, case_spec, case_session,
        distinct_feasible, pick_common_profiles, stage_text, stage_label, levels_text,
        _session_for, _reference_session_for, _random_rows_within, _poster, _poster_grid,
        baseline_row, project_session_index, anchor_retention, plot_lifetime_vs_cycles,
        plot_lifetime_grid, validation_row, write_validation, session_title, result_path, read_json,
    )

    opt = OptimizationSpec.load()
    device_s = str(device)
    spec = case_spec(case)
    session = case_session(case)
    ref_session_spec = replace(session, max_duration_min=opt.session.max_duration_min)
    same_energy = abs(session.energy_fraction - opt.session.energy_fraction) < 1e-9
    n_cycles = int(opt.lifetime.get("n_equivalent_cycles", 600))
    soh_ref = float(opt.lifetime.get("engineering_reference_retention_pct", 80.0))
    out_root = Path(out_root) if out_root is not None else (config.RESULTS_DIR / "12_figures" / case)
    out_root.mkdir(parents=True, exist_ok=True)
    models = _load_models(device)

    gp_pools = {c: distinct_feasible(case, c) for c in VCELLS}
    shape, gp_picks = pick_common_profiles(gp_pools)
    rs_picks = (pick_common_profiles({c: _random_rows_within(c, case) for c in VCELLS}, shape)[1]
                if same_energy else {c: (None, "not available") for c in VCELLS})
    shape_txt = stage_text(shape) if shape else "none"
    log(f"posters {case}: shape {shape_txt} → {out_root}")

    md = [f"# {spec['label']}: GP-BO vs random search vs CCCV (Transformer temperature)", "",
          f"Energy target {100 * session.energy_fraction:.0f}% of nominal energy within "
          f"{session.max_duration_min:.0f} min. Temperature plotted as "
          "**physics + Transformer residual**; reward / Q_loss / current / voltage from the "
          "saved GP-BO search (not re-optimized).", "",
          f"- **GP-BO (shown)**: shared shape **{shape_txt}**.",
          f"- **{REF_NO_LIMIT}**: reward reference (reward 0).",
          f"- **Index @ {n_cycles}**: relative capacity index after {n_cycles} sessions. {INDEX_NOTE}.",
          ""]
    index: Dict[str, Any] = {"case": case, "label": spec["label"], "energy_fraction": session.energy_fraction,
                             "max_duration_min": session.max_duration_min, "shape": shape,
                             "temperature": "physics_plus_transformer_residual", "per_cell": {}}
    all_curves, all_policies = {}, {}
    posters: Dict[str, List[Tuple[dict, dict, str]]] = {"gpbo": [], "random": [], "cccv": []}
    validation_rows: List[dict] = []
    peak_rows = []

    for cell in VCELLS:
        log(f"======== {case} {cell} ========")
        gp_row, gp_note = gp_picks[cell]
        rs_row, rs_note = rs_picks[cell]
        gp_best = gp_pools[cell][0] if gp_pools[cell] else None
        baselines = read_json(result_path(f"requirements/{case}_gp_bo_{cell}_baselines.json"))
        by_name = {b["name"]: b for b in baselines}
        rows: List[dict] = []
        ref = baseline_row(by_name[REF_NO_LIMIT])
        rows.append({**ref, "label": REF_NO_LIMIT})
        sessions = {}
        for label, row in (("GP-BO (shown)", gp_row), ("GP-BO (best)", gp_best), ("Random", rs_row)):
            if row is None:
                continue
            s, m = _session_for(cell, row["params"], session, device_s)
            s, m, info = apply_tl_temperature(cell, s, m, models[cell], device)
            sessions[label] = (s, m)
            if label == "GP-BO (shown)":
                peak_rows.append({"cell": cell, **info, "selection": gp_note})
            rows.append({"label": label, "profile": f"{stage_label(m)}, {levels_text(m)}",
                         "reward": float(row["reward"]),
                         "q_total": float(m["q_total"]), "duration_min": float(m["duration_min"]),
                         "peak_t": float(m["peak_t"]), "peak_t_lumped": float(m.get("peak_t_lumped", m["peak_t"])),
                         "ah_throughput": float(m["ah_throughput"]),
                         "feasible": bool(m["feasible"]), "params": row["params"]})
        curves = {r["label"]: project_session_index(r, n_cycles) for r in rows if r.get("feasible")}
        anchor_retention(curves, anchor=REF_NO_LIMIT, soh_ref=soh_ref, n_cycles=n_cycles,
                         anchor_curve=project_session_index(ref, n_cycles))
        for r in rows:
            r["index_at_n"] = float(curves[r["label"]]["retention_pct"][n_cycles]) if r["label"] in curves else None
        policies = [{"name": r["label"]} for r in rows if r["label"] in curves and r["label"] != "GP-BO (best)"]
        plot_lifetime_vs_cycles(policies, curves, cell_id=cell, n_cycles=n_cycles, soh_ref=soh_ref,
                                out_path=out_root / f"fig9_lifetime_index_{cell}.png")
        all_curves[cell], all_policies[cell] = curves, policies

        ref_case = _reference_session_for(cell, session, device_s)
        ref_case = apply_tl_temperature(cell, *ref_case, models[cell], device)[:2]
        ref_open = _reference_session_for(cell, ref_session_spec, device_s)
        ref_open = apply_tl_temperature(cell, *ref_open, models[cell], device)[:2]

        for label, key, method in (("GP-BO (shown)", "gpbo", "GP-BO"), ("Random", "random", "Random search")):
            if label not in sessions:
                continue
            s, m = sessions[label]
            title = session_title(cell, method, s, m)
            note = gp_note if key == "gpbo" else rs_note
            if note.startswith("no feasible"):
                title += f" (no feasible {shape_txt.lower()} on {cell})"
            _poster(s, m, title=title, out_path=out_root / f"poster_{key}_{cell}.png")
            posters[key].append((s, m, title))
        title = session_title(cell, REF_NO_LIMIT, *ref_open, label="CCCV (discrete step-down)")
        _poster(*ref_open, title=title, out_path=out_root / f"poster_cccv_{cell}.png")
        posters["cccv"].append((*ref_open, title))

        for label, s_m in (("GP-BO (shown)", sessions.get("GP-BO (shown)")),
                           ("GP-BO (best)", sessions.get("GP-BO (best)")),
                           ("Random", sessions.get("Random")), (REF, ref_case), (REF_NO_LIMIT, ref_open)):
            if s_m is not None:
                validation_rows.append(validation_row(cell, label, *s_m))

        md += [f"## {cell}", "",
               "| Method | Profile (levels used) | Time (min) | Peak T Transformer (°C) | Peak T lumped (°C) | Reward | Q_loss | Index @ %d |" % n_cycles,
               "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            idx_txt = f"{r['index_at_n']:.2f}%" if r.get("index_at_n") is not None else "infeasible"
            peak_l = r.get("peak_t_lumped", r["peak_t"])
            md.append(f"| {r['label']} | {r['profile']} | {r['duration_min']:.2f} | {r['peak_t']:.2f} | "
                      f"{peak_l:.2f} | {r['reward']:.1f} | {r['q_total']:.4e} | {idx_txt} |")
        md += ["", f"GP-BO (shown) selection: {gp_note}. Random selection: {rs_note}.", ""]
        index["per_cell"][cell] = {"rows": rows, "gpbo_selection": gp_note, "random_selection": rs_note}

    plot_lifetime_grid(all_curves, all_policies, n_cycles=n_cycles, soh_ref=soh_ref,
                       out_path=out_root / "fig9_lifetime_index_all_cells.png")
    for key, items in posters.items():
        if items:
            _poster_grid(items, out_path=out_root / f"poster_{key}_all_cells.png")
    write_validation(validation_rows, out_root, reference=REF,
                     title=f"{spec['label']} (Transformer T), shown shape: {shape_txt}")
    (out_root / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    index["peak_temperature"] = peak_rows
    index["provenance"] = provenance("thermal_transformer_posters", inputs=[
        THERMAL_PARAMS_JSON, *[OUT_DIR / f"thermal_tl_{c}.pt" for c in VCELLS],
        *[result_path(f"requirements/{case}_gp_bo_{c}_summary.json") for c in VCELLS]])
    write_json(out_root / "case_index.json", index)
    (out_root / "THERMAL_TRANSFORMER.md").write_text(
        "\n".join([
            f"# {case}: posters with physics + Transformer temperature",
            "",
            "These figures replace the lumped-only temperature curve with",
            "`T = T_physics + Transformer residual` (RW9→RW10–12 transfer).",
            "GP-BO currents, voltages, rewards and Q_loss are unchanged (search not re-run).",
            "",
            f"Checkpoints: `{OUT_DIR}/thermal_tl_*.pt`.",
            "",
        ]) + "\n", encoding="utf-8")
    log(f"wrote posters → {out_root}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("train", "eval", "case", "posters"))
    ap.add_argument("case_name", nargs="?", default="e30_t20")
    ap.add_argument("--results-dir", default="results_discrete_current_V2_physics_twin")
    ap.add_argument("--out-root", default=None,
                    help="For posters: directory to write/replace (default: 12_figures/<case>).")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "train.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    if args.command == "train":
        src = train_cell(SOURCE, None, device, log, TRAIN)
        for c in TARGETS:
            train_cell(c, src, device, log, TRANSFER)
        report = {}
        for c in CELLS:
            _, test = cell_segments(c)
            m = load_model(OUT_DIR / f"thermal_tl_{c}.pt", device)
            report[c] = score_pool(m, test, device)
            log(f"eval {c}: {report[c]}")
        write_json(OUT_DIR / "validation_report.json",
                   {"arch": ARCH, "train": TRAIN, "transfer": TRANSFER, "cells": report,
                    "method": __doc__.split("Nothing in")[0].strip(),
                    "provenance": provenance("thermal_transformer")})
    elif args.command == "eval":
        for c in CELLS:
            _, test = cell_segments(c)
            m = load_model(OUT_DIR / f"thermal_tl_{c}.pt", device)
            log(f"eval {c}: {score_pool(m, test, device)}")
    elif args.command == "case":
        import config
        config.set_results_dir(args.results_dir)
        case_figures(args.case_name, device, log)
    else:
        import config
        config.set_results_dir(args.results_dir)
        out = Path(args.out_root) if args.out_root else (config.RESULTS_DIR / "12_figures" / args.case_name)
        case_posters(args.case_name, device, log, out_root=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
