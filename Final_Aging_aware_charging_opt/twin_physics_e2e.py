"""End-to-end physics-informed electro-thermal twin (v2) with ablations.

Builds on ``twin_physics.py`` (v1): same circuit model (``voltage_physics.py``),
same network (Transformer decoder that outputs circuit states; voltage from
V = OCV(SOC) − R0·I − V1 − V2 + h), same Phase 1 checkpoint
(``twins_physics_v1/pi_twin_phase1.pt``: circuit physics only, no measured voltage).
Changes against v1, fixed before any test scoring:

* Segmentation-consistency loss. A closed-loop rollout chains 150-sample
  windows. In v1 the trained head used its position in the window to bend the
  voltage, which reset at every window edge (3–5 mV steps every 149 s in the
  simulator). Each training draw is now rolled out twice, once with the
  simulator's window edges and once with the first window shortened by a random
  offset, and the two voltages must agree:

      L = mean (V̂ − V_meas)² + λ_phys · mean ‖x̂ − x_exact(θ)‖² + λ_cons · mean (V̂ − V̂_shift)².

* Phase 3 (end to end). After Phase 2 (core frozen; head and θ trained), the
  whole network and θ are trained at small learning rates. The final twin is
  Phase 3 if it lowers the validation score, else Phase 2.

* Validation score = mean of: charge RMSE, |charge bias|, random-walk RMSE,
  pulsed rest-end MAE, and segmentation inconsistency (RMS of V̂ − V̂_shift with
  a 75-sample offset), all on validation blocks (j % 4 == 3).

* Electro-thermal coupling. The lumped thermal model of ``thermal.py``
  (Bernardi heat, exact 1 s integration, parameters from ``thermal_params.json``)
  is driven by the twin's predicted voltage, so the twin predicts voltage and
  temperature from current alone. It is tested on the thermal test segments of
  ``thermal.py`` (last 30% of rest-anchored windows by date).

Jobs (each writes ``twins_physics_v2/runs/<job>.pt`` and ``.json``):

    main:<cell>           RW9: Phase 1 → Phase 2 → Phase 3. Targets: from main:RW9 (transfer).
    nophase1:<cell>       no physics pretraining: random network, everything trained on measured data.
    nohyst:<cell>         no hysteresis state (H fixed ≈ 0, θ re-identified), Phase 2 only.
    noaging:<cell>        no ageing of resistances (g0..g2 fixed ≈ 0, θ re-identified), Phase 2 only.
    notransfer:<target>   target Phase 2 from Phase 1 instead of the RW9 twin.
    frac<f>:<target>      Phase 2 on a fraction f of the target's training sessions, from main:RW9.
    frac<f>nt:<target>    same fraction, from Phase 1 (no transfer).

    python twin_physics_e2e.py train main:RW9 main:RW10 ...
    python twin_physics_e2e.py report          # test scoring, figures, validation_report.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

import twin_physics as tp
from config import CELLS, PACKAGE_DIR, TRANSFORMER_CHECKPOINTS, file_hash, provenance, write_json
from twin import load_ocv
from voltage_physics import (
    IDENTIFY, SOURCE_CELL, VOLTAGE_PHYSICS_JSON, VoltagePhysics, cell_timeline, load_params,
    session_rows, train_draws, window_tensors,
)

OUT_DIR = PACKAGE_DIR / "twins_physics_v2"
RUNS_DIR = OUT_DIR / "runs"
V1_DIR = tp.OUT_DIR
SEED = tp.SEED
TARGET_CELLS = tp.TARGET_CELLS
VAL_SHIFT = 75

# λ_cons chosen on RW9 Phase 2 from {1, 10, 100, 1000}: best validation score among weights whose
# simulator window-edge |ΔV| is ≤ 2× the inside-window |ΔV| (twins_physics_v2/select_lambda/summary.json)
LOSS = dict(lambda_phys=1.0, lambda_cons=1000.0, shift_range=(10, 139))
PHASE2 = dict(tp.PHASE2, max_steps=4000)
PHASE2_LR_THETA = {"source": tp.PHASE2["lr_theta"], "target": tp.PHASE2_TARGET["lr_theta"]}
PHASE3 = dict(lr_core=1e-5, lr_head=1e-4, lr_theta=1e-3, grad_clip=1.0, batch=tp.PHASE2["batch"],
              max_steps=1500, eval_every=50, patience=6)
SCRATCH = dict(lr_core=3e-4, lr_head=3e-4, lr_theta=3e-3, grad_clip=1.0, batch=tp.PHASE2["batch"],
               max_steps=4000, eval_every=50, patience=6)
VARIANTS = {"full": {}, "nohyst": {"H": 1e-6, "gam": None}, "noaging": {"g0": 1e-6, "g1": 1e-6, "g2": 1e-6}}
FRACTIONS = (0.1, 0.3)
FRACTION_SEED = 0


# ── rollouts ────────────────────────────────────────────────────────────────

def rollout(model, phys, w, first: Optional[int] = None, with_physics: bool = False):
    """``twin_physics.chained_rollout`` with the first window holding ``first`` new samples."""
    age, q, cur = w["age"], w["q"], w["cur"]
    x0, soc0 = phys.anchor(age, q, w["v0"], w["warm"])
    last_i = w["i0"]
    step = model.seq_len - 1
    N = cur.shape[1]
    edges = [0, min(first or step, N)]
    while edges[-1] < N:
        edges.append(min(edges[-1] + step, N))
    vs, xs, xps = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        piece = cur[:, a:b]
        n = b - a
        win = torch.cat([last_i[:, None], piece, piece[:, -1:].expand(-1, step - n)], 1)
        x, soc = model(phys, age, q, soc0, x0, win)
        x, soc = x[:, :n], soc[:, :n]
        vs.append(phys.terminal_voltage(age, soc, piece, x))
        if with_physics:
            xs.append(x)
            xps.append(phys.propagate(age, q, x0, piece))
        x0, soc0, last_i = x[:, -1], soc[:, -1], piece[:, -1]
    v = torch.cat(vs, 1)
    if with_physics:
        return v, torch.cat(xs, 1), torch.cat(xps, 1)
    return v


# ── validation ──────────────────────────────────────────────────────────────

@torch.no_grad()
def validation(model, phys, tl, rows, device) -> dict:
    out = tp.validation(model, phys, tl, rows, device)
    d = []
    for kind in ("pulsed", "refcharge"):
        n = tp.VAL_CROP_S[kind]
        anchors = [r["j0"] for r in rows if r["split"] == "val" and r["kind"] == kind and r["n"] > n]
        if anchors:
            w = window_tensors(tl, anchors, n, device)
            d.append((rollout(model, phys, w) - rollout(model, phys, w, first=VAL_SHIFT)).flatten())
    out["seg_inconsistency_mv"] = float(1e3 * torch.sqrt(torch.mean(torch.cat(d) ** 2))) if d else 0.0
    out["score_v1"] = out["score"]
    out["score"] = (out["charge_rmse_mv"] + abs(out["charge_bias_mv"]) + out["rw_rmse_mv"]
                    + out["rest_end_mae_mv"] + out["seg_inconsistency_mv"]) / 5.0
    return out


def val_line(r: dict) -> str:
    return (f"val score {r['score']:6.2f}  charge RMSE {r['charge_rmse_mv']:5.1f} bias {r['charge_bias_mv']:+5.1f}  "
            f"RW {r['rw_rmse_mv']:5.1f}  rest-end {r['rest_end_mae_mv']:5.1f}  seg {r['seg_inconsistency_mv']:4.1f}")


# ── training ────────────────────────────────────────────────────────────────

def freeze_fixed(phys: VoltagePhysics, fixed: Dict[str, Optional[float]]) -> None:
    for k in fixed:
        phys.log_theta[k].requires_grad_(False)


def theta_params(phys: VoltagePhysics) -> List[torch.nn.Parameter]:
    return [p for p in phys.parameters() if p.requires_grad]


def train_stage(cell: str, model, phys, rows, cfg: dict, mode: str, device, log, tag: str):
    """mode 'head': core frozen (Phase 2). mode 'all': everything trained (Phase 3, scratch)."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tl = cell_timeline(cell)
    core = list(model.core_parameters())
    for p in core:
        p.requires_grad_(mode == "all")
    groups = [{"params": list(model.head.parameters()), "lr": cfg["lr_head"]},
              {"params": theta_params(phys), "lr": cfg["lr_theta"]}]
    if mode == "all":
        groups.append({"params": core, "lr": cfg["lr_core"]})
    opt = torch.optim.Adam(groups)
    trainable = [p for g in groups for p in g["params"]]
    res0 = validation(model, phys, tl, rows, device)
    best, best_state, stale = res0["score"], tp.snapshot(model, phys), 0
    hist = [{"step": 0, **res0, "theta": phys.values()}]
    log(f"  [{tag}] {cell} step     0  {val_line(res0)}")
    losses, t0 = [], time.perf_counter()
    lo, hi = LOSS["shift_range"]
    for step in range(1, cfg["max_steps"] + 1):
        # dropout off in every stage: closed-loop rollouts with dropout bias the head and θ
        model.eval()
        loss = 0.0
        for anchors, n in train_draws(rows, rng, cfg["batch"]):
            w = window_tensors(tl, anchors, n, device)
            v, x, xp = rollout(model, phys, w, with_physics=True)
            vs = rollout(model, phys, w, first=int(rng.integers(lo, hi + 1)))
            loss = (loss + torch.mean((v - w["y"]) ** 2)
                    + LOSS["lambda_phys"] * torch.mean(torch.sum((x - xp) ** 2, -1))
                    + LOSS["lambda_cons"] * torch.mean((v - vs) ** 2))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, cfg["grad_clip"])
        opt.step()
        losses.append(loss.item() / len(cfg["batch"]))
        if step % cfg["eval_every"] == 0:
            res = validation(model, phys, tl, rows, device)
            hist.append({"step": step, **res, "train_loss": float(np.mean(losses)), "theta": phys.values()})
            losses = []
            mark = ""
            if res["score"] < best - 1e-6:
                best, best_state, stale, mark = res["score"], tp.snapshot(model, phys), 0, " *"
            else:
                stale += 1
            log(f"  [{tag}] {cell} step {step:5d}  {val_line(res)}{mark}  ({time.perf_counter() - t0:.0f} s)")
            if stale >= cfg["patience"]:
                log(f"  [{tag}] {cell} early stop at step {step}")
                break
    model.load_state_dict(best_state[0])
    phys.load_state_dict(best_state[1])
    best_step = min((h for h in hist if h["score"] == best), key=lambda h: h["step"])["step"]
    return {"history": hist, "best_step": best_step, "best_val_score": best, "val_at_start": res0}


def identify_variant(cell: str, fixed: Dict[str, Optional[float]], device, log) -> Dict[str, float]:
    """θ on the cell's training blocks with ``fixed`` parameters held (``voltage_physics.identify`` otherwise)."""
    path = OUT_DIR / "theta_variants.json"
    blob = json.loads(path.read_text()) if path.is_file() else {}
    key = f"{cell}:{','.join(sorted(fixed))}"
    if key in blob:
        return blob[key]
    init = dict(load_params(cell))
    init.update({k: v for k, v in fixed.items() if v is not None})
    cfg = IDENTIFY
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    tl, rows = cell_timeline(cell), session_rows(cell)
    phys = VoltagePhysics(load_ocv(cell), init).to(device)
    freeze_fixed(phys, fixed)
    opt = torch.optim.Adam(theta_params(phys), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["iters"])
    for it in range(cfg["iters"]):
        loss = 0.0
        for anchors, n in train_draws(rows, rng, cfg["batch"]):
            w = window_tensors(tl, anchors, n, device)
            loss = loss + torch.mean((phys.simulate(w["age"], w["q"], w["v0"], w["warm"], w["cur"]) - w["y"]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 200 == 0 or it == cfg["iters"] - 1:
            log(f"  identify {key} it {it:4d}  train RMSE {1e3 * np.sqrt(loss.item() / len(cfg['batch'])):6.1f} mV")
    blob = json.loads(path.read_text()) if path.is_file() else {}
    blob[key] = phys.values()
    write_json(path, blob)
    return blob[key]


def subset_rows(rows: List[Dict], frac: float) -> List[Dict]:
    """Keep a fraction of each kind's training sessions (fixed seed); the rest become 'unused'."""
    rng = np.random.default_rng(FRACTION_SEED)
    keep = set()
    for kind in sorted({r["kind"] for r in rows}):
        idx = [k for k, r in enumerate(rows) if r["split"] == "train" and r["kind"] == kind]
        if idx:
            keep.update(rng.choice(idx, max(1, int(np.ceil(frac * len(idx)))), replace=False).tolist())
    return [dict(r, split="unused") if r["split"] == "train" and k not in keep else r for k, r in enumerate(rows)]


# ── jobs ────────────────────────────────────────────────────────────────────

def run_path(job: str, suffix: str = ".pt") -> Path:
    return RUNS_DIR / (job.replace(":", "_") + suffix)


def parse_job(job: str):
    kind, cell = job.split(":")
    return kind, cell.upper()


def job_init(kind: str, cell: str, device, log):
    """(init checkpoint or None, θ init, fixed params, rows) for a Phase 2 / scratch job."""
    rows = session_rows(cell)
    fixed: Dict[str, Optional[float]] = {}
    if kind in ("nohyst", "noaging"):
        fixed = VARIANTS[kind]
    if kind.startswith("frac"):
        rows = subset_rows(rows, float(kind[4:].rstrip("nt")))
    if kind == "nophase1":
        return None, load_params(cell), fixed, rows
    if cell == SOURCE_CELL:
        theta = identify_variant(cell, fixed, device, log) if fixed else load_params(cell)
        return tp.PHASE1_PATH, theta, fixed, rows
    if kind == "notransfer" or kind.endswith("nt"):
        return tp.PHASE1_PATH, load_params(SOURCE_CELL), fixed, rows
    src = run_path(f"{kind if kind in ('nohyst', 'noaging') else 'main'}:{SOURCE_CELL}")
    if not src.is_file():
        raise FileNotFoundError(f"{kind}:{cell} needs {src.name}; train the source job first")
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    return src, dict(ckpt["theta"]), fixed, rows


def run_job(job: str, device, log) -> None:
    kind, cell = parse_job(job)
    if run_path(job).is_file():
        log(f"{job}: {run_path(job).name} exists; delete it to retrain")
        return
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    init, theta, fixed, rows = job_init(kind, cell, device, log)
    phys = tp.physics_from_params(cell, theta).to(device)
    freeze_fixed(phys, fixed)
    meta = {"job": job, "init": str(init) if init else None, "theta_init": theta, "fixed": list(fixed),
            "loss": LOSS, "n_train_sessions": sum(r["split"] == "train" for r in rows)}
    if init is None:
        torch.manual_seed(SEED)
        model = tp.PhysicsInformedTwin(**tp.ARCH).to(device)
        log(f"{job}: random network, all parameters trained on measured voltage")
        info = train_stage(cell, model, phys, rows, SCRATCH, "all", device, log, job)
        meta.update(stage="scratch", scratch=info)
    else:
        p2_path = run_path(f"main_p2:{cell}")
        if kind == "main" and p2_path.is_file():
            model, phys, ck = tp.load_twin_physics(p2_path, device, cell)
            meta = ck["meta"]
            p2 = meta["phase2"]
            log(f"{job}: Phase 2 loaded from {p2_path.name}")
        else:
            model, _, _ = tp.load_twin_physics(init, device, cell)
            cfg = dict(PHASE2, lr_theta=PHASE2_LR_THETA["source" if cell == SOURCE_CELL else "target"])
            log(f"{job}: Phase 2 from {Path(init).name} (core frozen)")
            p2 = train_stage(cell, model, phys, rows, cfg, "head", device, log, job + " P2")
            meta.update(stage="phase2", phase2=p2)
        if kind == "main":
            if not p2_path.is_file():
                tp.save_twin(p2_path, model, phys, cell, dict(meta))
            log(f"{job}: Phase 3 (end to end)")
            p3 = train_stage(cell, model, phys, rows, PHASE3, "all", device, log, job + " P3")
            meta["phase3"] = p3
            if p3["best_step"] > 0 and p3["best_val_score"] < p2["best_val_score"] - 1e-6:
                meta["stage"] = "phase3"
            else:
                model, phys, _ = tp.load_twin_physics(run_path(f"main_p2:{cell}"), device, cell)
                meta["stage"] = "phase2"
            log(f"{job}: final = {meta['stage']} (val {p2['best_val_score']:.2f} → {p3['best_val_score']:.2f})")
    meta["seconds"] = time.perf_counter() - t0
    tp.save_twin(run_path(job), model, phys, cell, meta)
    write_json(run_path(job, ".json"), {k: v for k, v in meta.items()})
    log(f"{job}: saved {run_path(job).name} ({meta['seconds'] / 60:.1f} min)")


# ── test-only metrics ───────────────────────────────────────────────────────

@torch.no_grad()
def seg_inconsistency_test(model, phys, cell, device) -> float:
    from voltage_physics import eval_windows
    tl, rows = cell_timeline(cell), session_rows(cell)
    d = []
    for a, n, kind in eval_windows(rows, "test"):
        if kind == "rw":
            continue
        w = window_tensors(tl, [a], n, device)
        d.append((rollout(model, phys, w) - rollout(model, phys, w, first=VAL_SHIFT)).flatten())
    return float(1e3 * torch.sqrt(torch.mean(torch.cat(d) ** 2)))


def simulator_edge_jumps(checkpoint: Path, device: str, i_charge: float = 3.0, total: int = 900) -> dict:
    """CC charge from 20% SOC at age 0 through the simulator wrapper: |ΔV| at window edges vs inside."""
    from thermal import available_capacity_as
    bdt = tp.PhysicsTwinBDT(checkpoint, device)
    q = available_capacity_as(bdt.cell, 0.0)
    v0 = float(bdt.phys.ocv(torch.tensor([0.2], device=bdt.device)))
    state = {"soc": 0.2, "v0": v0, "t0": 24.0, "age": 0.0, "i_last": 0.0, "q_available_as": q}
    vs, done = [], 0
    while done < total:
        n = min(30, bdt.window_room(state), total - done)
        state, v, _, _ = bdt.step_profile(state, np.full(n, -i_charge))
        vs.append(v)
        done += n
    dv = np.abs(np.diff(np.concatenate(vs))) * 1e3
    edges = np.arange(148, total - 1, 149)
    inner = np.setdiff1d(np.arange(5, total - 1), edges)
    return {"edge_abs_dv_mv": float(dv[edges].mean()), "inner_abs_dv_mv": float(dv[inner].mean()),
            "edge_to_inner_ratio": float(dv[edges].mean() / dv[inner].mean())}


@torch.no_grad()
def thermal_coupled(cell: str, predictors: Dict[str, tp.Predictor], device) -> Dict[str, dict]:
    """Thermal test segments of ``thermal.py`` (last 30% by date) that overlap no twin training session:
    temperature from measured V and from each twin's predicted V."""
    from thermal import build_segments, load_thermal_model
    tl = cell_timeline(cell)
    th = load_thermal_model(cell)
    segs = build_segments(cell)
    test = segs[max(1, int(0.7 * len(segs))):]
    train_spans = [(r["j0"], r["j0"] + r["n"]) for r in session_rows(cell) if r["split"] == "train"]

    def overlaps_train(j: int, n: int) -> bool:
        return any(a < j + n and j < b for a, b in train_spans)

    out: Dict[str, dict] = {}
    errs: Dict[str, List[np.ndarray]] = {"measured voltage": []}
    verr: Dict[str, List[np.ndarray]] = {}
    n_used = 0
    for s in test:
        j = int(round(s.start_time_s - float(tl["t"][0])))
        n = int(s.i_a.size)
        if j < 1800 or j + n >= tl["t"].size or np.mean(np.abs(tl["i"][j + 1:j + 1 + n] - s.i_a) > 0.05) > 0.02:
            continue
        if overlaps_train(j, n):
            continue
        n_used += 1
        w = window_tensors(tl, [j], n, device)
        errs["measured voltage"].append(th.rollout(s.estimated_ambient_c, s.estimated_ambient_c,
                                                   s.i_a, s.v_t, s.u_ocv, s.soc) - s.t_meas)
        for name, pred in predictors.items():
            v = pred(w)[0].astype(np.float64)
            errs.setdefault(name, []).append(th.rollout(s.estimated_ambient_c, s.estimated_ambient_c,
                                                        s.i_a, v, s.u_ocv, s.soc) - s.t_meas)
            verr.setdefault(name, []).append(v - s.v_t)
    for name, e in errs.items():
        e = np.concatenate(e) if e else np.zeros(1)
        out[name] = {"temp_rmse_c": float(np.sqrt(np.mean(e ** 2))), "temp_mae_c": float(np.mean(np.abs(e)))}
        if name in verr:
            ve = np.concatenate(verr[name])
            out[name]["voltage_rmse_mv"] = float(1e3 * np.sqrt(np.mean(ve ** 2)))
    out["n_segments"] = n_used
    return out


# ── report ──────────────────────────────────────────────────────────────────

def report(device, log) -> None:
    from twin_rollout_finetune import GATES, gate_report
    path = OUT_DIR / "validation_report.json"
    rep = {"method": __doc__.split("Jobs (")[0].strip(), "loss": LOSS, "phase2": {k: (list(map(list, v)) if k == "batch" else v)
           for k, v in PHASE2.items()}, "phase2_lr_theta": PHASE2_LR_THETA,
           "phase3": {k: (list(map(list, v)) if k == "batch" else v) for k, v in PHASE3.items()},
           "scratch": {k: (list(map(list, v)) if k == "batch" else v) for k, v in SCRATCH.items()},
           "variants": VARIANTS, "fractions": FRACTIONS, "gates": GATES, "seed": SEED,
           "split_rule": "test j%4==1, val j%4==3, else train (twin_rollout_finetune blocks)",
           "cells": {}}
    for cell in CELLS:
        log(f"\n================ {cell} ================")
        entry: Dict[str, object] = {"test": {}, "jobs": {}}
        models = {}
        jobs = ["main", "main_p2", "nophase1", "nohyst", "noaging"]
        if cell != SOURCE_CELL:
            jobs += ["notransfer"] + [f"frac{f:g}" for f in FRACTIONS] + [f"frac{f:g}nt" for f in FRACTIONS]
        for kind in jobs:
            p = run_path(f"{kind}:{cell}")
            if p.is_file():
                models[kind] = tp.load_twin_physics(p, device)[:2]
                j = run_path(f"{kind}:{cell}", ".json")
                if j.is_file():
                    entry["jobs"][kind] = json.loads(j.read_text())
        preds = {"transformer (inherited)": tp.transformer_predictor(TRANSFORMER_CHECKPOINTS[cell], device),
                 "physics only (cell θ)": tp.physics_predictor(tp.physics_from_params(cell, load_params(cell)).to(device))}
        ft = tp.ROLLOUT_FT_DIR / f"twin_{cell}_rollout_ft.pt"
        if ft.is_file():
            preds["transformer (rollout fine-tune)"] = tp.transformer_predictor(ft, device)
        v1 = tp.checkpoint_path(cell)
        if v1.is_file():
            m, ph, _ = tp.load_twin_physics(v1, device)
            preds["PI twin v1"] = tp.pi_predictor(m, ph)
        names = {"main": "PI twin v2 (final)", "main_p2": "PI twin v2 (phase 2)", "nophase1": "ablation: no phase 1",
                 "nohyst": "ablation: no hysteresis", "noaging": "ablation: no ageing", "notransfer": "ablation: no transfer"}
        for kind, (m, ph) in models.items():
            preds[names.get(kind, f"data fraction: {kind}")] = tp.pi_predictor(m, ph)
        for name, pred in preds.items():
            t0 = time.perf_counter()
            entry["test"][name] = tp.score(pred, cell, "test", device)
            log(tp.summary_line(name, entry["test"][name]) + f"  ({time.perf_counter() - t0:.0f} s)")
        entry["seg_inconsistency_test_mv"] = {}
        entry["simulator_edge_jumps"] = {}
        for label, ck in [("PI twin v1", v1)] + [(names.get(k, k), run_path(f"{k}:{cell}")) for k in ("main",) if k in models]:
            if ck.is_file():
                m, ph, _ = tp.load_twin_physics(ck, device)
                entry["seg_inconsistency_test_mv"][label] = seg_inconsistency_test(m, ph, cell, device)
                entry["simulator_edge_jumps"][label] = simulator_edge_jumps(ck, str(device))
        log(f"  segmentation inconsistency (test, mV): {json.dumps({k: round(v, 2) for k, v in entry['seg_inconsistency_test_mv'].items()})}")
        log(f"  simulator edge jumps: {json.dumps({k: round(v['edge_abs_dv_mv'], 2) for k, v in entry['simulator_edge_jumps'].items()})} mV")
        if "main" in models:
            final = run_path(f"main:{cell}")
            sim = tp.simulator_checks(cell, final, str(device))
            entry["simulator"] = {"PI twin v2 (final)": sim}
            entry["gates"] = gate_report(entry["test"]["transformer (inherited)"]["errors"],
                                         entry["test"]["PI twin v2 (final)"]["errors"],
                                         entry["test"]["PI twin v2 (final)"]["ocv"], sim)
            log(f"  gates: {json.dumps({k: v['pass'] for k, v in entry['gates'].items() if isinstance(v, dict)})}"
                f"  all_pass={entry['gates']['all_pass']}")
            entry["thermal_coupled"] = thermal_coupled(cell, {k: preds[k] for k in (
                "PI twin v2 (final)", "PI twin v1", "physics only (cell θ)") if k in preds}, device)
            log(f"  coupled thermal test: {json.dumps(entry['thermal_coupled'])}")
            entry["theta_final"] = models["main"][1].values()
            tp.plot_cell(cell, {k: preds[k] for k in ("transformer (inherited)", "physics only (cell θ)", "PI twin v1",
                                                      "PI twin v2 (final)") if k in preds},
                         device, OUT_DIR / f"test_rollouts_{cell}.png")
        rep["cells"][cell] = entry
        rep["provenance"] = provenance("twin_physics_e2e", inputs=[VOLTAGE_PHYSICS_JSON, tp.PHASE1_PATH] +
                                       sorted(RUNS_DIR.glob("*.pt")))
        write_json(path, rep)
    log(f"\nwrote {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("train", "report"))
    ap.add_argument("jobs", nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--lambda-cons", type=float, default=None, help="override LOSS['lambda_cons'] (selection runs)")
    ap.add_argument("--runs-dir", default=None, help="checkpoint folder instead of twins_physics_v2/runs")
    args = ap.parse_args()
    global RUNS_DIR
    if args.lambda_cons is not None:
        LOSS["lambda_cons"] = args.lambda_cons
    if args.runs_dir:
        RUNS_DIR = Path(args.runs_dir).resolve()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = (RUNS_DIR if args.runs_dir else OUT_DIR) / ("train.log" if args.command == "train" else "report.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    if args.command == "train":
        for job in args.jobs:
            run_job(job, device, log)
    else:
        report(device, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
