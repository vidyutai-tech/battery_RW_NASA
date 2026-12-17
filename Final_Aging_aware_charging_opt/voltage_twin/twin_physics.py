"""Physics-informed voltage twin with two-phase transfer learning.

Method (J. Yeregui et al., IEEE Trans. Ind. Informat. 22 (3) (2026) 1927,
doi:10.1109/TII.2025.3632935, adapted from the single-particle model to the
circuit model in ``voltage_physics.py``):

* The network keeps the v9 twin's core: input projection, learned positional
  encoding, one Transformer decoder layer (d_model 150 ⊕ 150, 20 heads),
  150-sample windows. Both attention masks are causal, so a sample never sees
  later currents. The network no longer outputs voltage directly. It outputs
  the circuit's internal states x = (V1, V2, h), and the terminal voltage is
  computed from the grounded equation (V1) of ``voltage_physics.py``:

      V_j = OCV(SOC_j) − R0(age)·I_j − V1_j − V2_j + h_j,

  with SOC_j Coulomb counted, not learned. The initial state enters through
  its exact zero-input response Φ_j·x0 (the hard initial-condition transform
  of the paper's Eq. (20)), so the network only learns the input-driven part.

* Phase 1, physics only. The network is trained to reproduce the exact
  solution of (V3)–(V4) with the source cell's identified θ, on synthetic
  current profiles and on NASA current windows used as inputs only. No
  measured voltage is used. (The paper uses PDE residuals because the SPM has
  no closed form; this circuit has an exact discrete solution, which is a
  better-conditioned target than its residual: the residual's error grows
  with τ2/Δt ≈ 400.)

* Phase 2, transfer to measured voltage. The input projection, positional
  encoding and decoder are frozen; the output head and the ten physical
  parameters θ are trained on measured voltage, keeping the physics loss
  (the paper's Eq. (23): ∇ frozen = 0, ∇{head, θ} ≠ 0):

      L = mean (V̂ − V_meas)² + λ_phys · mean ‖x̂ − x_exact(θ)‖².

  RW9 is the source: Phase 2 on its training blocks starts from Phase 1.
  RW10–RW12 are targets: Phase 2 on each starts from the RW9 result.

Training and scoring use the rollout fine-tune's blocks (test j % 4 == 1,
validation j % 4 == 3, else train), its error pools, its OCV checks and its
fixed gates (``twin_rollout_finetune.GATES``). Every model in the report is
scored on the same test windows, so the inherited transformer twins are
re-scored here too. Rollouts are closed loop: a window starts from the
previous window's predicted states, as in the charging simulator.

    python twin_physics.py                 # phase 1, phase 2 for all cells, report
    python twin_physics.py --eval-only     # re-score saved checkpoints
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import CELLS, PACKAGE_DIR, TRANSFORMER_CHECKPOINTS, file_hash, provenance, write_json
from twin import load_ocv
from voltage_twin.voltage_physics import (
    REST_A, SOURCE_CELL, VOLTAGE_PHYSICS_JSON, VoltagePhysics, cell_timeline, eval_windows,
    load_params, physics_from_params, session_rows, train_draws, window_tensors,
)

OUT_DIR = Path(__file__).resolve().parent / "twins_physics_v1"
ROLLOUT_FT_DIR = PACKAGE_DIR / "twins_rollout_ft_v1"
SEED = 11
STATE_SCALE_V = (0.1, 0.1, 0.01)
I_SCALE_A = 5.0
ARCH = dict(seq_len=150, d_model=150, nhead=20, num_layers=1, dropout=0.1, head_hidden=(64, 32))

PHASE1 = dict(steps=12000, batch=256, lr=1e-3, lr_min=1e-5, weight_decay=1e-4, grad_clip=1.0,
              real_frac=0.5, eval_every=1000, q_frac=(0.3, 1.0), i_max_a=4.6)
PHASE2 = dict(lr_head=3e-4, lr_theta=3e-3, lambda_phys=1.0, grad_clip=1.0,
              batch=(("pulsed", 6, 1800), ("refcharge", 6, 1800), ("rw", 16, 600)),
              max_steps=1500, eval_every=50, patience=6)
# target cells: chosen on validation blocks only (twins_physics_v1/select_phase2.py, candidates A/B/C)
PHASE2_TARGET = dict(PHASE2, lr_theta=1e-2, max_steps=4000)
SELECTION_DIR = Path(__file__).resolve().parent / "twins_physics_v1" / "selection"
VAL_CROP_S = {"pulsed": 7200, "refcharge": 2400, "rw": 600}
TARGET_CELLS = ("RW10", "RW11", "RW12")


# ── network ─────────────────────────────────────────────────────────────────

class PhysicsInformedTwin(nn.Module):
    """v9 decoder core with causal masks; outputs circuit states, voltage from (V1)."""

    N_FEATURES = 8   # age, SOC0, x0 (3, scaled), SOC_j, I_j, ΔI_j

    def __init__(self, seq_len=150, d_model=150, nhead=20, num_layers=1, dropout=0.1, head_hidden=(64, 32)):
        super().__init__()
        self.seq_len = int(seq_len)
        full = 2 * d_model
        self.linear_in = nn.Linear(self.N_FEATURES, d_model)
        self.linear_in_1 = nn.Linear(d_model, d_model)
        self.positional_encoding = nn.Parameter(torch.zeros(seq_len, d_model))
        nn.init.trunc_normal_(self.positional_encoding, std=0.02)
        layer = nn.TransformerDecoderLayer(d_model=full, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(layer, num_layers)
        h1, h2 = head_hidden
        self.head = nn.Sequential(nn.Linear(full, h1), nn.GELU(), nn.Linear(h1, h2), nn.GELU(), nn.Linear(h2, 3))
        self.register_buffer("state_scale", torch.tensor(STATE_SCALE_V))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def core_modules(self) -> List[nn.Module]:
        return [self.linear_in, self.linear_in_1, self.transformer_decoder]

    def core_parameters(self):
        for m in self.core_modules():
            yield from m.parameters()
        yield self.positional_encoding

    def forward(self, phys: VoltagePhysics, age, q, soc0, x0, cur) -> Tuple[torch.Tensor, torch.Tensor]:
        """States [B, L−1, 3] and SOC [B, L−1] at window slots 1..L−1.

        ``cur`` [B, L]: slot 0 is the anchor sample (state x0, SOC0 known),
        slots 1.. are new samples. Causal: slot j depends on currents 0..j only.
        """
        B, L = cur.shape
        new = cur[:, 1:]
        soc = phys.soc_path(soc0, q, new)
        soc_all = torch.cat([soc0[:, None], soc], 1)
        d_cur = torch.cat([torch.zeros_like(cur[:, :1]), cur[:, 1:] - cur[:, :-1]], 1)
        static = torch.cat([age[:, None], soc0[:, None], x0 / self.state_scale], 1)
        feats = torch.cat([static[:, None, :].expand(B, L, 5), soc_all[..., None],
                           (cur / I_SCALE_A)[..., None], (d_cur / I_SCALE_A)[..., None]], -1)
        z = self.linear_in_1(self.linear_in(feats))
        z = torch.cat([z, self.positional_encoding[:L].unsqueeze(0).expand(B, -1, -1)], -1)
        mask = nn.Transformer.generate_square_subsequent_mask(L, device=cur.device)
        z = self.transformer_decoder(z, z, tgt_mask=mask, memory_mask=mask)
        forced = self.head(z)[:, 1:] * self.state_scale
        x = phys.free_response(q, new) * x0[:, None, :] + forced
        return x, soc


def chained_rollout(model: PhysicsInformedTwin, phys: VoltagePhysics, w: Dict[str, torch.Tensor],
                    with_physics: bool = False):
    """Closed-loop voltage after the anchor, in back-to-back windows of seq_len − 1 new samples.

    The first window starts from ``VoltagePhysics.anchor``; every later one from
    the previous window's predicted states and Coulomb-counted SOC, as in the
    simulator. Returns V [B, N] and, with ``with_physics``, the predicted and
    exact states of every window started from the same x0.
    """
    age, q, cur = w["age"], w["q"], w["cur"]
    x0, soc0 = phys.anchor(age, q, w["v0"], w["warm"])
    last_i = w["i0"]
    step = model.seq_len - 1
    vs, xs, xps = [], [], []
    N = cur.shape[1]
    for s in range(0, N, step):
        piece = cur[:, s:s + step]
        n = piece.shape[1]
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


# ── checkpoints ─────────────────────────────────────────────────────────────

def save_twin(path: Path, model: PhysicsInformedTwin, phys: VoltagePhysics, cell: str, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"physics_twin": True, "arch": ARCH, "cell": cell, "theta": phys.values(),
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "meta": meta}, path)


def load_twin_physics(path: Path, device, cell: Optional[str] = None) -> Tuple[PhysicsInformedTwin, VoltagePhysics, dict]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model = PhysicsInformedTwin(**ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    phys = physics_from_params(cell or ckpt["cell"], ckpt["theta"]).to(device)
    return model.eval(), phys.eval(), ckpt


def checkpoint_path(cell: str) -> Path:
    return OUT_DIR / f"pi_twin_{cell.upper()}.pt"


PHASE1_PATH = OUT_DIR / "pi_twin_phase1.pt"


class PhysicsTwinBDT:
    """Closed-loop wrapper with the ``FrozenBDT`` interface used by the charging simulator.

    Windows are laid out as in ``FrozenBDT``: a window opens on the last
    simulated sample (its states, SOC and current), holds up to seq_len − 1 new
    samples, and every call re-runs it with the currents applied so far plus
    the new block. The network is causal, so earlier samples never change.
    The state carries the circuit states in ``x_pol`` and needs
    ``q_available_as`` (set by ``optimization.make_simulator``). Temperature is
    not predicted: ``t0`` is returned unchanged for the lumped thermal model.
    """

    predicts_temperature = False

    def __init__(self, checkpoint, device: str = "auto"):
        dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else
                           ("cpu" if device == "auto" else device))
        self.checkpoint = Path(checkpoint)
        self.model, self.phys, ckpt = load_twin_physics(self.checkpoint, dev)
        for p in list(self.model.parameters()) + list(self.phys.parameters()):
            p.requires_grad_(False)
        self.device = dev
        self.seq_len = self.model.seq_len
        self.cell = ckpt["cell"]

    def window_room(self, state: Dict[str, object]) -> int:
        win = state.get("twin_window")
        if not win or len(win["i"]) >= self.seq_len:
            return self.seq_len - 1
        return self.seq_len - len(win["i"])

    @torch.no_grad()
    def step_profile(self, state, currents, v_ceiling: float = float("inf")):
        cur = np.asarray(currents, dtype=np.float64).reshape(-1)
        n = int(cur.size)
        if not 0 < n <= self.window_room(state):
            raise ValueError(f"block of {n} samples does not fit the open twin window")
        if "q_available_as" not in state:
            raise KeyError("the physics twin needs state['q_available_as'] for Coulomb counting")
        win = state.get("twin_window")
        if not win or len(win["i"]) >= self.seq_len:
            win = {"x0": list(state.get("x_pol", (0.0, 0.0, 0.0))), "soc0": float(state["soc"]),
                   "i": [float(state.get("i_last", 0.0))]}
        k = len(win["i"])
        window = np.concatenate([win["i"], cur, np.full(self.seq_len - k - n, cur[-1])])

        def t(x):
            return torch.tensor(np.asarray(x, dtype=np.float32), device=self.device)

        age, q = t([float(state["age"])]), t([float(state["q_available_as"])])
        cw = t(window[None])
        x, soc = self.model(self.phys, age, q, t([win["soc0"]]), t([win["x0"]]), cw)
        v = self.phys.terminal_voltage(age, soc, cw[:, 1:], x)
        v_traj = v[0, k - 1:k - 1 + n].double().cpu().numpy()
        x_traj = x[0, k - 1:k - 1 + n].double().cpu().numpy()
        over = np.flatnonzero(v_traj >= v_ceiling)
        terminated = bool(over.size)
        if terminated:
            v_traj, x_traj = v_traj[:int(over[0])], x_traj[:int(over[0])]
        kept = int(v_traj.size)
        t_traj = np.full(kept, float(state["t0"]))
        next_state = dict(state)
        if kept:
            next_state["v0"] = float(v_traj[-1])
            next_state["i_last"] = float(cur[kept - 1])
            next_state["x_pol"] = [float(z) for z in x_traj[-1]]
            # Same Coulomb count the simulator applies afterwards; set here so a caller
            # that does not track SOC still opens the next window at the right SOC.
            next_state["soc"] = float(state["soc"]) - float(np.sum(cur[:kept])) / float(state["q_available_as"])
            next_state["twin_window"] = {"x0": win["x0"], "soc0": win["soc0"], "i": list(win["i"]) + cur[:kept].tolist()}
        return next_state, v_traj, t_traj, terminated

    def single_step(self, state, action_a: float, n_steps: int, v_ceiling: float = 4.2):
        return self.step_profile(state, np.full(int(n_steps), float(action_a)), v_ceiling)


# ── phase 1: physics only ───────────────────────────────────────────────────

def synthetic_currents(rng: np.random.Generator, B: int, L: int, i_max: float) -> np.ndarray:
    """Charge-protocol-like current windows, NASA sign (charge < 0)."""
    out = np.zeros((B, L), dtype=np.float32)
    levels_cc = np.array([1.0, 1.5, 2.0, 3.0, 4.5])
    for b in range(B):
        kind = rng.integers(0, 4)
        if kind == 0:                                   # piecewise constant, incl. rests and dataset levels
            cuts = np.sort(rng.integers(1, L, rng.integers(0, 6)))
            segs = np.split(np.arange(L), cuts)
            for s in segs:
                r = rng.random()
                lvl = 0.0 if r < 0.3 else (-rng.choice(levels_cc) if r < 0.65 else rng.uniform(-i_max, i_max))
                out[b, s] = lvl
        elif kind == 1:                                 # CC then CV-like taper
            i_cc, tc = rng.uniform(0.5, i_max), rng.integers(0, L)
            tau = rng.uniform(30.0, 1500.0)
            tt = np.arange(L, dtype=np.float64)
            out[b] = -np.where(tt < tc, i_cc, np.maximum(i_cc * np.exp(-(tt - tc) / tau), 0.02))
        elif kind == 2:                                 # pulses
            per, duty = rng.integers(10, 300), rng.uniform(0.2, 0.8)
            lvl = -rng.uniform(0.5, i_max) if rng.random() < 0.7 else rng.uniform(0.5, i_max)
            ph = rng.integers(0, per)
            out[b] = np.where(((np.arange(L) + ph) % per) < duty * per, lvl, 0.0)
        else:                                           # random walk, NASA-like
            t, lvl = 0, 0.0
            while t < L:
                d = int(rng.integers(5, 120))
                lvl = 0.0 if rng.random() < 0.25 else rng.uniform(-i_max, i_max)
                out[b, t:t + d] = lvl
                t += d
    return out


class RealCurrentPool:
    """Current-only windows from the training blocks of every cell (no voltage)."""

    def __init__(self, L: int):
        self.L = L
        self.items = []
        for c in CELLS:
            tl, rows = cell_timeline(c), session_rows(c)
            starts = np.concatenate([r["j0"] + np.arange(0, max(r["n"] - L, 1), 7) for r in rows if r["split"] == "train"])
            self.items.append((tl["i"], starts))

    def sample(self, rng: np.random.Generator, B: int) -> np.ndarray:
        out = np.empty((B, self.L), dtype=np.float32)
        for b in range(B):
            i, starts = self.items[rng.integers(0, len(self.items))]
            s = int(starts[rng.integers(0, starts.size)])
            out[b] = i[s:s + self.L]
        return out


def phase1_batch(rng, pool: RealCurrentPool, phys: VoltagePhysics, B: int, L: int, q_bol: float, device):
    cfg = PHASE1
    n_real = int(round(cfg["real_frac"] * B))
    cur = np.concatenate([pool.sample(rng, n_real), synthetic_currents(rng, B - n_real, L, cfg["i_max_a"])])
    age = rng.uniform(0.0, 1.0, B).astype(np.float32)
    q = (q_bol * rng.uniform(*cfg["q_frac"], B)).astype(np.float32)
    soc0 = rng.uniform(0.0, 1.0, B).astype(np.float32)

    def t(x):
        return torch.as_tensor(x, device=device)

    age_t, q_t, cur_t = t(age), t(q), t(cur)
    with torch.no_grad():
        _, R1, R2 = phys.resistances(age_t)
        i_prev = t(rng.uniform(-cfg["i_max_a"], cfg["i_max_a"], (B, 2)).astype(np.float32))
        frac = t(rng.uniform(0.0, 1.0, (B, 2)).astype(np.float32))
        x0 = torch.stack([R1 * i_prev[:, 0] * frac[:, 0], R2 * i_prev[:, 1] * frac[:, 1],
                          phys.theta("H") * t(rng.uniform(0.0, 1.0, B).astype(np.float32))], 1)
        x_exact = phys.propagate(age_t, q_t, x0, cur_t[:, 1:])
    return age_t, q_t, t(soc0), x0, cur_t, x_exact


def phase1(device, log) -> Tuple[PhysicsInformedTwin, dict]:
    cfg = PHASE1
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    phys = physics_from_params(SOURCE_CELL, load_params(SOURCE_CELL)).to(device)
    for p in phys.parameters():
        p.requires_grad_(False)
    from temperature_twin.thermal import available_capacity_as
    q_bol = available_capacity_as(SOURCE_CELL, 0.0)
    model = PhysicsInformedTwin(**ARCH).to(device)
    L = model.seq_len
    pool = RealCurrentPool(L)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], eta_min=cfg["lr_min"])
    val_rng = np.random.default_rng(SEED + 1)
    val = [phase1_batch(val_rng, pool, phys, 512, L, q_bol, device) for _ in range(2)]
    scale = model.state_scale
    hist, losses, t0 = [], [], time.perf_counter()
    for step in range(1, cfg["steps"] + 1):
        model.train()
        age, q, soc0, x0, cur, xe = phase1_batch(rng, pool, phys, cfg["batch"], L, q_bol, device)
        x, _ = model(phys, age, q, soc0, x0, cur)
        loss = torch.mean(((x - xe) / scale) ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            model.eval()
            with torch.no_grad():
                errs = []
                for age, q, soc0, x0, cur, xe in val:
                    x, soc = model(phys, age, q, soc0, x0, cur)
                    v = phys.terminal_voltage(age, soc, cur[:, 1:], x)
                    ve = phys.terminal_voltage(age, soc, cur[:, 1:], xe)
                    errs.append((v - ve).flatten())
                vr = float(1e3 * torch.sqrt(torch.mean(torch.cat(errs) ** 2)))
            row = {"step": step, "train_state_loss": float(np.mean(losses)), "val_voltage_rmse_vs_physics_mv": vr}
            hist.append(row)
            losses = []
            log(f"  phase 1 step {step:6d}  state loss {row['train_state_loss']:.2e}  "
                f"voltage vs exact physics {vr:6.2f} mV  ({time.perf_counter() - t0:.0f} s)")
    model.eval()
    return model, {"history": hist, "theta_source": phys.values(), "q_bol_as": q_bol}


# ── phase 2: transfer to measured voltage ───────────────────────────────────

def freeze_core(model: PhysicsInformedTwin) -> None:
    for p in model.core_parameters():
        p.requires_grad_(False)


def phase2(cell: str, init_path: Path, theta_init: Dict[str, float], device, log) -> Tuple[PhysicsInformedTwin, VoltagePhysics, dict]:
    cfg = PHASE2 if cell == SOURCE_CELL else PHASE2_TARGET
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model, _, _ = load_twin_physics(init_path, device, cell)
    phys = physics_from_params(cell, theta_init).to(device)
    freeze_core(model)
    opt = torch.optim.Adam([{"params": model.head.parameters(), "lr": cfg["lr_head"]},
                            {"params": phys.parameters(), "lr": cfg["lr_theta"]}])
    tl, rows = cell_timeline(cell), session_rows(cell)
    val_score_of = lambda: validation(model, phys, tl, rows, device)  # noqa: E731
    res0 = val_score_of()
    best, best_state, stale = res0["score"], snapshot(model, phys), 0
    hist = [{"step": 0, **res0, "theta": phys.values()}]
    log(f"  {cell} step     0  {val_line(res0)}")
    losses, t0 = [], time.perf_counter()
    for step in range(1, cfg["max_steps"] + 1):
        model.train()
        for m in model.core_modules():
            m.eval()                                   # frozen core: no dropout
        loss = 0.0
        for anchors, n in train_draws(rows, rng, cfg["batch"]):
            w = window_tensors(tl, anchors, n, device)
            v, x, xp = chained_rollout(model, phys, w, with_physics=True)
            loss = loss + torch.mean((v - w["y"]) ** 2) + cfg["lambda_phys"] * torch.mean(torch.sum((x - xp) ** 2, -1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.head.parameters()) + list(phys.parameters()), cfg["grad_clip"])
        opt.step()
        losses.append(loss.item() / len(cfg["batch"]))
        if step % cfg["eval_every"] == 0:
            res = val_score_of()
            row = {"step": step, **res, "train_loss": float(np.mean(losses)), "theta": phys.values()}
            hist.append(row)
            losses = []
            mark = ""
            if res["score"] < best - 1e-6:
                best, best_state, stale, mark = res["score"], snapshot(model, phys), 0, " *"
            else:
                stale += 1
            log(f"  {cell} step {step:5d}  {val_line(res)}{mark}  ({time.perf_counter() - t0:.0f} s)")
            if stale >= cfg["patience"]:
                log(f"  {cell} early stop at step {step}")
                break
    model.load_state_dict(best_state[0])
    phys.load_state_dict(best_state[1])
    best_step = min((h for h in hist if h["score"] == best), key=lambda h: h["step"])["step"]
    return model.eval(), phys.eval(), {"history": hist, "best_step": best_step, "best_val_score": best}


def snapshot(model, phys):
    return ({k: v.detach().clone() for k, v in model.state_dict().items()},
            {k: v.detach().clone() for k, v in phys.state_dict().items()})


def val_line(r: dict) -> str:
    return (f"val score {r['score']:6.2f}  charge RMSE {r['charge_rmse_mv']:6.1f} bias {r['charge_bias_mv']:+6.1f}  "
            f"RW {r['rw_rmse_mv']:6.1f}  rest-end MAE {r['rest_end_mae_mv']:6.1f}")


@torch.no_grad()
def validation(model, phys, tl, rows, device) -> dict:
    """Same score as rollout fine-tune round 2: mean of long-charge charging RMSE, RW RMSE, pulsed rest-end MAE."""
    from twin_rollout_finetune import ErrorPool
    model.eval()
    pools = {"long_charge": ErrorPool(), "rw": ErrorPool(), "pulsed": ErrorPool()}
    for kind in ("pulsed", "refcharge"):
        n = VAL_CROP_S[kind]
        anchors = [r["j0"] for r in rows if r["split"] == "val" and r["kind"] == kind and r["n"] > n]
        if anchors:
            w = window_tensors(tl, anchors, n, device)
            p = chained_rollout(model, phys, w).cpu().numpy()
            for b in range(len(anchors)):
                args = (p[b], w["y"][b].cpu().numpy(), float(w["i0"][b]), w["cur"][b].cpu().numpy())
                pools["long_charge"].add(*args)
                if kind == "pulsed":
                    pools["pulsed"].add(*args)
    rw = [a for a, _, k in eval_windows(rows, "val") if k == "rw"]
    for c in range(0, len(rw), 64):
        w = window_tensors(tl, rw[c:c + 64], VAL_CROP_S["rw"], device)
        p = chained_rollout(model, phys, w).cpu().numpy()
        for b in range(p.shape[0]):
            pools["rw"].add(p[b], w["y"][b].cpu().numpy(), float(w["i0"][b]), w["cur"][b].cpu().numpy())
    s = {k: v.stats() for k, v in pools.items()}
    out = {"charge_rmse_mv": s["long_charge"]["charging"]["rmse_mv"], "charge_bias_mv": s["long_charge"]["charging"]["bias_mv"],
           "rw_rmse_mv": s["rw"]["all"]["rmse_mv"], "rest_end_mae_mv": s["pulsed"]["rest_end"]["mae_mv"]}
    out["score"] = (out["charge_rmse_mv"] + out["rw_rmse_mv"] + out["rest_end_mae_mv"]) / 3.0
    return out


# ── scoring every model on the same test windows ───────────────────────────

Predictor = Callable[[Dict[str, torch.Tensor]], np.ndarray]


def pi_predictor(model, phys) -> Predictor:
    return lambda w: chained_rollout(model, phys, w).cpu().numpy()


def physics_predictor(phys) -> Predictor:
    return lambda w: phys.simulate(w["age"], w["q"], w["v0"], w["warm"], w["cur"]).cpu().numpy()


def transformer_predictor(checkpoint: Path, device) -> Predictor:
    from twin_rollout_finetune import load_trainable, rollout
    model, _ = load_trainable(checkpoint, device)
    model.eval()
    return lambda w: rollout(model, w["age"], w["v0"], w["t0"], w["i0"], w["cur"], w["temp"]).cpu().numpy()


@torch.no_grad()
def score(predict: Predictor, cell: str, split: str, device) -> Dict[str, dict]:
    """Error pools (``twin_rollout_finetune.ErrorPool``) and the OCV checks of ``ocv_checks_pulsed``."""
    from twin_rollout_finetune import BELOW_OCV_TOL_V, ErrorPool, rest_end_index
    tl, rows = cell_timeline(cell), session_rows(cell)
    ocv = load_ocv(cell)
    pools = {k: ErrorPool() for k in ("pulsed", "refcharge", "rw", "long_charge")}
    below = n_ch = 0
    rest_err, gap_p, gap_m, eta_p, eta_m = [], [], [], [], []
    wins = eval_windows(rows, split)
    for a, n, kind in [x for x in wins if x[2] != "rw"]:
        w = window_tensors(tl, [a], n, device)
        p = predict(w)[0]
        y, cur, i0 = w["y"][0].cpu().numpy(), w["cur"][0].cpu().numpy(), float(w["i0"][0])
        for key in (kind, "long_charge"):
            pools[key].add(p, y, i0, cur)
        if kind == "pulsed":
            soc0 = float(ocv.soc_from_voltage(float(w["v0"][0])))
            soc = np.clip(soc0 + np.cumsum(-cur.astype(np.float64)) / float(w["q"][0]), 0.0, 1.0)
            u = ocv.voltage_from_soc(soc)
            ch = cur < -0.05
            below += int(np.sum(p[ch] < u[ch] - BELOW_OCV_TOL_V))
            n_ch += int(ch.sum())
            eta_p.append(p[ch] - u[ch])
            eta_m.append(y[ch] - u[ch])
            for e in rest_end_index(cur):
                rest_err.append(p[e] - y[e])
                gap_p.append(p[e] - u[e])
                gap_m.append(y[e] - u[e])
    rw = [a for a, _, k in wins if k == "rw"]
    for c in range(0, len(rw), 64):
        w = window_tensors(tl, rw[c:c + 64], VAL_CROP_S["rw"], device)
        p = predict(w)
        for b in range(p.shape[0]):
            pools["rw"].add(p[b], w["y"][b].cpu().numpy(), float(w["i0"][b]), w["cur"][b].cpu().numpy())

    def m(x):
        return float(1e3 * np.mean(np.concatenate(x) if isinstance(x[0], np.ndarray) else x)) if x else float("nan")

    ocv_stats = {"n_charging_samples": n_ch, "below_ocv_frac": below / max(n_ch, 1),
                 "charging_overpotential_pred_mv": m(eta_p), "charging_overpotential_meas_mv": m(eta_m),
                 "n_rest_ends": len(rest_err),
                 "rest_end_mae_mv": float(1e3 * np.mean(np.abs(rest_err))) if rest_err else float("nan"),
                 "rest_end_bias_mv": m(rest_err), "rest_end_pred_minus_ocv_mv": m(gap_p),
                 "rest_end_meas_minus_ocv_mv": m(gap_m)}
    return {"errors": {k: v.stats() for k, v in pools.items()}, "ocv": ocv_stats}


def simulator_checks(cell: str, checkpoint: Path, device: str) -> Dict[str, dict]:
    from twin_rollout_finetune import ocv_checks_simulator
    return ocv_checks_simulator(cell, checkpoint, device)


def summary_line(name: str, r: dict) -> str:
    e = r["errors"]
    lc = e["long_charge"]["charging"]
    return (f"  {name:34s} charge RMSE {lc['rmse_mv']:6.1f} bias {lc['bias_mv']:+6.1f} | rest-end MAE "
            f"{r['ocv']['rest_end_mae_mv']:6.1f} | below-OCV {100 * r['ocv']['below_ocv_frac']:5.2f}% | "
            f"RW RMSE {e['rw']['all']['rmse_mv']:6.1f} | RW transitions {e['rw']['transition_30s']['rmse_mv']:6.1f}")


# ── figure ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def plot_cell(cell: str, predictors: Dict[str, Predictor], device, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tl, rows = cell_timeline(cell), session_rows(cell)
    test = [r for r in rows if r["split"] == "test"]
    pulsed = sorted([r for r in test if r["kind"] == "pulsed"], key=lambda r: r["j0"])
    ref = sorted([r for r in test if r["kind"] == "refcharge"], key=lambda r: r["j0"])
    rw = sorted([r for r in test if r["kind"] == "rw" and r["n"] > 1200], key=lambda r: r["j0"])
    panels = []
    if pulsed:
        panels.append((pulsed[0]["j0"], pulsed[0]["n"], None, "pulsed-charge sequence"))
        cur = tl["i"][pulsed[0]["j0"] + 1:pulsed[0]["j0"] + 1 + pulsed[0]["n"]]
        ch = np.flatnonzero(np.abs(np.diff(cur)) > 0.25)
        if ch.size > 3:
            panels.append((pulsed[0]["j0"], pulsed[0]["n"], (max(int(ch[2]) - 300, 0), int(ch[2]) + 2400),
                           "zoom: charge pulse and rest"))
    if ref:
        panels.append((ref[0]["j0"], ref[0]["n"], None, "reference charge"))
    if rw:
        panels.append((rw[0]["j0"], 1200, None, "random-walk stretch"))
    colors = {"transformer (inherited)": "#dc2626", "transformer (rollout fine-tune)": "#f59e0b",
              "physics only (cell θ)": "#16a34a", "PI twin (phase 2)": "#2563eb"}
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 3.2 * len(panels)), squeeze=False)
    for ax, (a, n, win, title) in zip(axes[:, 0], panels):
        w = window_tensors(tl, [a], n, device)
        y, cur = w["y"][0].cpu().numpy(), w["cur"][0].cpu().numpy()
        t = np.arange(1, n + 1) / 60.0
        sl = slice(None) if win is None else slice(win[0], min(win[1], n))
        ax.plot(t[sl], y[sl], color="k", lw=1.8, label="measured")
        for name, pred in predictors.items():
            ax.plot(t[sl], pred(w)[0][sl], color=colors.get(name, None), lw=1.0, label=name)
        ax2 = ax.twinx()
        ax2.plot(t[sl], -cur[sl], color="#94a3b8", lw=0.7)
        ax2.set_ylabel("charge current (A)", color="#64748b")
        ax.set_title(f"{cell} test · {title} · age {float(tl['age'][a]):.3f}")
        ax.set_xlabel("time (min)")
        ax.set_ylabel("voltage (V)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ── main ────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from twin_rollout_finetune import GATES, gate_report
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "train.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    report_path = OUT_DIR / "validation_report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    report.update({"gates": GATES, "arch": ARCH, "phase1": PHASE1,
                   "phase2": {k: (list(map(list, v)) if k == "batch" else v) for k, v in PHASE2.items()},
                   "phase2_target_overrides": {k: v for k, v in PHASE2_TARGET.items() if PHASE2[k] != v},
                   "phase2_target_selection": {
                       "protocol": "one global setting for RW10-RW12 chosen by mean best validation score "
                                   "(val blocks j%4==3); test blocks not used",
                       "candidates": {p.stem: json.loads(p.read_text()) for p in sorted(SELECTION_DIR.glob("candidate_*.json"))}},
                   "state_scale_v": STATE_SCALE_V, "seed": SEED, "source_cell": SOURCE_CELL,
                   "split_rule": "rollout fine-tune blocks: test j%4==1, val j%4==3, else train",
                   "method": __doc__.split("Training and scoring")[0].strip()})
    report.setdefault("cells", {})

    if not args.eval_only and not PHASE1_PATH.is_file():
        log("\n================ phase 1: physics-only pretraining (source θ, no measured voltage) ================")
        model, info = phase1(device, log)
        phys_src = physics_from_params(SOURCE_CELL, load_params(SOURCE_CELL))
        save_twin(PHASE1_PATH, model, phys_src, SOURCE_CELL, {"phase": 1, **info,
                  "voltage_physics_sha256": file_hash(VOLTAGE_PHYSICS_JSON)})
        report["phase1_result"] = info
        write_json(report_path, report)
        log(f"  saved {PHASE1_PATH}")

    order = [c for c in [SOURCE_CELL] + list(TARGET_CELLS) if c in [x.upper() for x in args.cells]]
    for cell in order:
        log(f"\n================ {cell} ================")
        entry = report["cells"].get(cell, {})
        if not args.eval_only and checkpoint_path(cell).is_file() and "history" in entry:
            log(f"  {checkpoint_path(cell).name} exists; delete it to retrain")
        elif not args.eval_only:
            init = PHASE1_PATH if cell == SOURCE_CELL else checkpoint_path(SOURCE_CELL)
            _, phys_init, _ = load_twin_physics(init, device, cell)
            theta_init = phys_init.values() if cell != SOURCE_CELL else load_params(SOURCE_CELL)
            log(f"  phase 2 from {init.name}: decoder frozen; head + θ trained on {cell} train blocks")
            model, phys, info = phase2(cell, init, theta_init, device, log)
            save_twin(checkpoint_path(cell), model, phys, cell, {
                "phase": 2, "init": str(init), "init_sha256": file_hash(init), "theta_init": theta_init,
                "best_step": info["best_step"], "best_val_score": info["best_val_score"]})
            entry["history"] = info["history"]
            entry["theta_init"] = theta_init
            log(f"  saved {checkpoint_path(cell)} (best step {info['best_step']})")
        model, phys, _ = load_twin_physics(checkpoint_path(cell), device)
        m1, _, _ = load_twin_physics(PHASE1_PATH, device, cell)
        phys_src = physics_from_params(cell, load_params(SOURCE_CELL)).to(device)
        predictors = {
            "transformer (inherited)": transformer_predictor(TRANSFORMER_CHECKPOINTS[cell], device),
            "physics only (source θ)": physics_predictor(phys_src),
            "physics only (cell θ)": physics_predictor(physics_from_params(cell, load_params(cell)).to(device)),
            "PI twin (phase 1, source θ)": pi_predictor(m1, phys_src),
            "PI twin (phase 2)": pi_predictor(model, phys),
        }
        ft = ROLLOUT_FT_DIR / f"twin_{cell}_rollout_ft.pt"
        if ft.is_file():
            predictors["transformer (rollout fine-tune)"] = transformer_predictor(ft, device)
        entry["theta_identified_cell"] = load_params(cell)
        entry["theta_phase2"] = phys.values()
        entry["checkpoint"] = str(checkpoint_path(cell))
        entry["test"] = {}
        for name, pred in predictors.items():
            t0 = time.perf_counter()
            entry["test"][name] = score(pred, cell, "test", device)
            log(summary_line(name, entry["test"][name]) + f"  ({time.perf_counter() - t0:.0f} s)")
        entry["simulator"] = {"PI twin (phase 2)": simulator_checks(cell, checkpoint_path(cell), str(device)),
                              "transformer (inherited)": simulator_checks(cell, TRANSFORMER_CHECKPOINTS[cell], str(device))}
        orig, new = entry["test"]["transformer (inherited)"], entry["test"]["PI twin (phase 2)"]
        entry["gates"] = gate_report(orig["errors"], new["errors"], new["ocv"], entry["simulator"]["PI twin (phase 2)"])
        log(f"  gates: {json.dumps({k: v['pass'] for k, v in entry['gates'].items() if isinstance(v, dict)})}"
            f"  all_pass={entry['gates']['all_pass']}")
        plot_cell(cell, {k: v for k, v in predictors.items() if k in (
            "transformer (inherited)", "transformer (rollout fine-tune)", "physics only (cell θ)", "PI twin (phase 2)")},
            device, OUT_DIR / f"test_rollouts_{cell}.png")
        report["cells"][cell] = entry
        report["provenance"] = provenance("twin_physics", inputs=[VOLTAGE_PHYSICS_JSON, PHASE1_PATH] +
                                          [checkpoint_path(c) for c in order if checkpoint_path(c).is_file()])
        write_json(report_path, report)
    log(f"\nwrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
