"""Equivalent-circuit voltage physics for the physics-informed voltage twin.

Terminal voltage (NASA RW sign: I > 0 discharges, I < 0 charges):

    V_j  = OCV(SOC_j) − R0(age)·I_j − V1_j − V2_j + h_j                    (V1)
    SOC_j = SOC_{j−1} − I_j·Δt / Q_available(age)                          (V2)
    V1_j = a1·V1_{j−1} + R1(age)·(1 − a1)·I_j,   a1 = exp(−Δt/τ1)          (V3)
    V2_j = a2·V2_{j−1} + R2(age)·(1 − a2)·I_j,   a2 = exp(−Δt/τ2)          (V3)
    h_j  = ah_j·h_{j−1} + (1 − ah_j)·h∞(I_j),    ah_j = exp(−γ·|I_j|·Δt/Q) (V4)
    R_k(age) = R_k,0·(1 + g_k·age)                                         (V5)

(V1)–(V3) are the second-order Thevenin model, integrated exactly with the
current held over each 1 s sample. (V4) is the one-state hysteresis model of
G. L. Plett, J. Power Sources 134 (2004) 262–276. The OCV curve here is a
0.04 A *discharge* sweep, so the hysteresis voltage is measured from the
discharge branch: h∞ = H on charge, 0 on discharge, and h holds at rest. Age
is the twin's relative age (step index / last step index) and Q_available is
the latest reference-discharge capacity (``thermal.available_capacity_as``).

Sample convention, shared with the simulator: the current recorded at sample j
is the current over the interval that ends at sample j. A NASA step's first
sample already carries the new current, so the interval ending there carries
it for most of the second.

The ten parameters θ = (R0, R1, τ1, R2, τ2, H, γ, g0, g1, g2) are the
"selected physical parameters" of the transfer-learning step in

    J. Yeregui, I. Lopetegi, S. Fernandez, E. Garayalde, U. Iraola, "Onsite
    Estimation of Battery Electrochemical Parameters via Transfer
    Learning-Based Physics-Informed Neural Network Approach", IEEE Trans. Ind.
    Informat. 22 (3) (2026) 1927–1937, doi:10.1109/TII.2025.3632935.

They are identified once on the source cell (RW9) here and then trained
together with the twin's output head in ``twin_physics.py``.

Anchoring on measured data. A long whole-life Coulomb count does not work on
the RW stretches (days without a rest; a few mA of current bias saturates SOC).
Each evaluation window therefore starts like the transformer twin does, from
one measured voltage V0: V1, V2 and h are first propagated from zero over the
previous ``WARM_S`` seconds of *applied current* (inputs only), and SOC0 is
then solved from (V1) at the anchor sample. In the charging simulator the
session starts at rest after discharge, so V1 = V2 = h = 0 and SOC0 is the
session's SOC.

    python voltage_physics.py            # identify θ for every cell, write voltage_physics_params.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import CELLS, MATLAB_DIR, REPO_ROOT, provenance, write_json
from twin import OcvCurve, load_ocv

_HERE = Path(__file__).resolve().parent
VOLTAGE_PHYSICS_JSON = _HERE / "voltage_physics_params.json"
CACHE_DIR = _HERE / "twins_physics_v1" / "cache"
SOURCE_CELL = "RW9"
WARM_S = 1800
REST_A = 0.005
PARAM_NAMES = ("R0", "R1", "tau1", "R2", "tau2", "H", "gam", "g0", "g1", "g2")
UNITS = {"R0": "ohm", "R1": "ohm", "tau1": "s", "R2": "ohm", "tau2": "s", "H": "V",
         "gam": "1 (per capacity throughput)", "g0": "1 (per relative age)",
         "g1": "1 (per relative age)", "g2": "1 (per relative age)"}
INITIAL_GUESS = {"R0": 0.07, "R1": 0.02, "tau1": 30.0, "R2": 0.03, "tau2": 400.0,
                 "H": 0.02, "gam": 40.0, "g0": 1.0, "g1": 1.0, "g2": 1.0}
# τ below this would make a·exp(−Δt/τ) underflow the chunked scan; the fitted τ are ≥ 20 s.
TAU_FLOOR_S = 2.0
IDENTIFY = dict(iters=600, lr=0.03, seed=0, batch=(("pulsed", 6, 3600), ("refcharge", 8, 1800), ("rw", 24, 600)))
RW_WINDOW_S = 600
N_RW_EVAL = 128
EVAL_SEED = 7


# ── linear recursions ───────────────────────────────────────────────────────

def scan(a: torch.Tensor, b: torch.Tensor, x0: torch.Tensor, chunk: int = 32) -> torch.Tensor:
    """x_j = a_j·x_{j−1} + b_j for j = 0..N−1 with x_{−1} = x0; a ∈ (0, 1].

    Closed form inside chunks of ``chunk`` samples, sequential carry between
    chunks. ``chunk`` keeps 1/Π a above underflow for τ ≥ TAU_FLOOR_S.
    """
    B, N = a.shape
    pad = (-N) % chunk
    if pad:
        a = torch.cat([a, a.new_ones(B, pad)], 1)
        b = torch.cat([b, b.new_zeros(B, pad)], 1)
    nc = a.shape[1] // chunk
    a = a.reshape(B, nc, chunk)
    b = b.reshape(B, nc, chunk)
    P = torch.cumprod(a, 2)
    y = P * torch.cumsum(b / P, 2)
    starts, x = [], x0
    for c in range(nc):
        starts.append(x)
        x = P[:, c, -1] * x + y[:, c, -1]
    xs = torch.stack(starts, 1)[:, :, None]
    return (y + P * xs).reshape(B, nc * chunk)[:, :N]


def interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    xc = x.clamp(xp[0], xp[-1])
    idx = torch.searchsorted(xp, xc.detach().contiguous()).clamp(1, xp.numel() - 1)
    w = (xc - xp[idx - 1]) / (xp[idx] - xp[idx - 1])
    return fp[idx - 1] + w * (fp[idx] - fp[idx - 1])


# ── the circuit model ───────────────────────────────────────────────────────

class VoltagePhysics(nn.Module):
    """(V1)–(V5) with θ stored as log-parameters so every value stays positive."""

    def __init__(self, ocv: OcvCurve, params: Optional[Dict[str, float]] = None):
        super().__init__()
        p = dict(INITIAL_GUESS if params is None else params)
        self.log_theta = nn.ParameterDict({k: nn.Parameter(torch.tensor(float(np.log(p[k])))) for k in PARAM_NAMES})
        # OCV grid deduplicated so the inverse lookup is strictly monotone.
        soc, u = np.asarray(ocv.soc_grid, float), np.asarray(ocv.ocv_grid, float)
        keep = np.concatenate([[True], np.diff(u) > 1e-9]) & np.concatenate([[True], np.diff(soc) > 1e-12])
        self.register_buffer("soc_grid", torch.tensor(soc[keep], dtype=torch.float32))
        self.register_buffer("ocv_grid", torch.tensor(u[keep], dtype=torch.float32))

    def theta(self, k: str) -> torch.Tensor:
        return torch.exp(self.log_theta[k])

    def values(self) -> Dict[str, float]:
        return {k: float(self.theta(k).detach().cpu()) for k in PARAM_NAMES}

    def resistances(self, age: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.theta("R0") * (1 + self.theta("g0") * age),
                self.theta("R1") * (1 + self.theta("g1") * age),
                self.theta("R2") * (1 + self.theta("g2") * age))

    def rc_decay(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return (torch.exp(-1.0 / (TAU_FLOOR_S + self.theta("tau1"))),
                torch.exp(-1.0 / (TAU_FLOOR_S + self.theta("tau2"))))

    def tau(self) -> Tuple[float, float]:
        return (TAU_FLOOR_S + float(self.theta("tau1").detach()), TAU_FLOOR_S + float(self.theta("tau2").detach()))

    def ocv(self, soc: torch.Tensor) -> torch.Tensor:
        return interp(soc, self.soc_grid, self.ocv_grid)

    def soc_from_ocv(self, u: torch.Tensor) -> torch.Tensor:
        return interp(u, self.ocv_grid, self.soc_grid)

    def transition(self, q: torch.Tensor, cur: torch.Tensor):
        """Per-sample (a, b) of (V3)–(V4) for every state; ``cur`` [B, N] currents of samples 1..N."""
        a1, a2 = self.rc_decay()
        ah = torch.exp(-self.theta("gam") * cur.abs() / q[:, None])
        h_inf = torch.where(cur < -REST_A, self.theta("H").expand_as(cur), torch.zeros_like(cur))
        return a1, a2, ah, h_inf

    def propagate(self, age: torch.Tensor, q: torch.Tensor, x0: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        """Exact states [B, N, 3] = (V1, V2, h) at samples 1..N from x0 [B, 3] at sample 0."""
        _, R1, R2 = self.resistances(age)
        a1, a2, ah, h_inf = self.transition(q, cur)
        one = torch.ones_like(cur)
        v1 = scan(a1 * one, (R1 * (1 - a1))[:, None] * cur, x0[:, 0])
        v2 = scan(a2 * one, (R2 * (1 - a2))[:, None] * cur, x0[:, 1])
        h = scan(ah, (1 - ah) * h_inf, x0[:, 2])
        return torch.stack([v1, v2, h], -1)

    def free_response(self, q: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        """Φ [B, N, 3]: how much of x0 is left at samples 1..N (the zero-input response)."""
        a1, a2, ah, _ = self.transition(q, cur)
        n = torch.arange(1, cur.shape[1] + 1, device=cur.device, dtype=cur.dtype)
        return torch.stack([a1 ** n[None].expand_as(cur), a2 ** n[None].expand_as(cur), torch.cumprod(ah, 1)], -1)

    def soc_path(self, soc0: torch.Tensor, q: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        """(V2) at samples 1..N. Not clamped: the OCV lookup clamps at the curve ends."""
        return soc0[:, None] - torch.cumsum(cur, 1) / q[:, None]

    def terminal_voltage(self, age, soc, cur, x) -> torch.Tensor:
        """(V1). ``soc``, ``cur`` [B, N]; ``x`` [B, N, 3]."""
        R0, _, _ = self.resistances(age)
        return self.ocv(soc) - R0[:, None] * cur - x[..., 0] - x[..., 1] + x[..., 2]

    def anchor(self, age, q, v0, warm_cur) -> Tuple[torch.Tensor, torch.Tensor]:
        """State (x0, SOC0) at the anchor sample from its measured voltage.

        ``warm_cur`` [B, W] are the currents of the W samples ending with the
        anchor sample (the last column is the anchor's own current).
        """
        B = warm_cur.shape[0]
        x = self.propagate(age, q, warm_cur.new_zeros(B, 3), warm_cur)[:, -1]
        R0, _, _ = self.resistances(age)
        u = v0 + R0 * warm_cur[:, -1] + x[:, 0] + x[:, 1] - x[:, 2]
        return x, self.soc_from_ocv(u)

    def simulate(self, age, q, v0, warm_cur, cur) -> torch.Tensor:
        """Physics-only closed-loop voltage at samples 1..N after the anchor."""
        x0, soc0 = self.anchor(age, q, v0, warm_cur)
        x = self.propagate(age, q, x0, cur)
        return self.terminal_voltage(age, self.soc_path(soc0, q, cur), cur, x)


def physics_from_params(cell: str, params: Dict[str, float]) -> VoltagePhysics:
    return VoltagePhysics(load_ocv(cell), params)


def load_params(cell: str, path: Path = VOLTAGE_PHYSICS_JSON) -> Dict[str, float]:
    blob = json.loads(Path(path).read_text())
    return {k: float(v) for k, v in blob["cells"][cell.upper()]["theta"].items()}


# ── NASA data on one 1 s grid per cell ──────────────────────────────────────

def cell_timeline(cell: str) -> Dict[str, np.ndarray]:
    """Whole-life 1 s grid: current (zero-order hold, 0 A across logging gaps > 11 s),
    voltage and temperature (linear), relative age, Q_available [A·s]."""
    cell = cell.upper()
    path = CACHE_DIR / f"timeline_{cell}.npz"
    if path.is_file():
        blob = np.load(path)
        return {k: blob[k] for k in blob.files}
    sys.path.insert(0, str(REPO_ROOT))
    from rw_transfer.data.mat_loader import load_cell_steps, mat_path_for_cell
    from temperature_twin.thermal import reference_capacity_schedule

    steps = load_cell_steps(mat_path_for_cell(MATLAB_DIR, cell), step_mode="all")
    n = len(steps)
    t = np.concatenate([s.time_s for s in steps])
    i = np.concatenate([s.current_a for s in steps])
    v = np.concatenate([s.voltage_v for s in steps])
    temp = np.concatenate([s.temperature_c for s in steps])
    age = np.concatenate([np.full(s.time_s.size, k / max(n - 1, 1)) for k, s in enumerate(steps)])
    o = np.argsort(t, kind="stable")
    t, i, v, temp, age = t[o], i[o], v[o], temp[o], age[o]
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    t, i, v, temp, age = t[keep], i[keep], v[keep], temp[keep], age[keep]
    g = np.arange(np.floor(t[0]), t[-1], 1.0)
    k = np.clip(np.searchsorted(t, g, side="right") - 1, 0, None)
    ig = np.where(g - t[k] <= 11.0, i[k], 0.0)
    rows = reference_capacity_schedule(cell)
    ra = np.array([r["relative_age"] for r in rows])
    rc = np.array([r["capacity_as"] for r in rows])
    ag = np.interp(g, t, age)
    qg = rc[np.clip(np.searchsorted(ra, ag, side="right") - 1, 0, None)]
    out = {"t": g, "i": ig.astype(np.float32), "v": np.interp(g, t, v).astype(np.float32),
           "temp": np.interp(g, t, temp).astype(np.float32), "age": ag.astype(np.float32),
           "q": qg.astype(np.float32)}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def session_rows(cell: str) -> List[Dict[str, object]]:
    """The rollout fine-tune's sessions and split blocks, as index ranges on ``cell_timeline``."""
    cell = cell.upper()
    path = CACHE_DIR / f"sessions_{cell}.json"
    if path.is_file():
        return json.loads(path.read_text())
    from twin_rollout_finetune import load_sessions, split_of

    tl = cell_timeline(cell)
    sessions, _ = load_sessions(cell)
    rows = []
    for s in sessions:
        j0 = int(round(s.t_abs0 - float(tl["t"][0])))
        if j0 - WARM_S < 0 or j0 + s.n > tl["t"].size:
            continue
        rows.append({"kind": s.kind, "block": int(s.block), "split": split_of(s.block), "j0": j0, "n": int(s.n - 1)})
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def eval_windows(rows: Sequence[Dict], split: str) -> List[Tuple[int, int, str]]:
    """(anchor index, samples after it, kind): whole pulsed / reference-charge sessions,
    and up to N_RW_EVAL random-walk windows of RW_WINDOW_S (fixed seed), as in the rollout fine-tune."""
    long = [(r["j0"], r["n"], r["kind"]) for r in rows if r["split"] == split and r["kind"] in ("pulsed", "refcharge")]
    rw = [(r["j0"] + a, RW_WINDOW_S, "rw") for r in rows if r["split"] == split and r["kind"] == "rw"
          for a in range(0, r["n"] - RW_WINDOW_S, RW_WINDOW_S)]
    if len(rw) > N_RW_EVAL:
        rng = np.random.default_rng(EVAL_SEED)
        rw = [rw[k] for k in sorted(rng.choice(len(rw), N_RW_EVAL, replace=False))]
    return long + rw


def window_tensors(tl: Dict[str, np.ndarray], anchors: Sequence[int], n: int, device) -> Dict[str, torch.Tensor]:
    """Anchor values, the WARM_S currents ending at each anchor, and the n samples after it."""
    a = np.asarray(anchors, dtype=np.int64)
    warm = a[:, None] + np.arange(-WARM_S + 1, 1)[None]
    nxt = a[:, None] + np.arange(1, n + 1)[None]

    def t(x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)

    return {"age": t(tl["age"][a]), "q": t(tl["q"][a]), "v0": t(tl["v"][a]), "t0": t(tl["temp"][a]),
            "i0": t(tl["i"][a]), "warm": t(tl["i"][warm]), "cur": t(tl["i"][nxt]), "y": t(tl["v"][nxt]),
            "temp": t(tl["temp"][nxt])}


def train_draws(rows: Sequence[Dict], rng: np.random.Generator, plan, split: str = "train") -> List[Tuple[List[int], int]]:
    """Random training crops: (anchors, length) per session kind."""
    out = []
    for kind, nb, n in plan:
        pool = [r for r in rows if r["split"] == split and r["kind"] == kind and r["n"] > n + 1]
        if not pool:
            continue
        pick = [pool[j] for j in rng.choice(len(pool), nb)]
        out.append(([int(r["j0"] + rng.integers(0, r["n"] - n)) for r in pick], n))
    return out


# ── identification on measured voltage ─────────────────────────────────────

def identify(cell: str, device, log=print, cfg: dict = IDENTIFY,
             init: Optional[Dict[str, float]] = None) -> VoltagePhysics:
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    tl, rows = cell_timeline(cell), session_rows(cell)
    phys = VoltagePhysics(load_ocv(cell), init).to(device)
    opt = torch.optim.Adam(phys.parameters(), lr=cfg["lr"])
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
        if it % 100 == 0 or it == cfg["iters"] - 1:
            log(f"  {cell} it {it:4d}  train RMSE {1e3 * np.sqrt(loss.item() / len(cfg['batch'])):6.1f} mV")
    return phys.eval()


@torch.no_grad()
def physics_predict(phys: VoltagePhysics, tl, anchors: Sequence[int], n: int, device) -> np.ndarray:
    w = window_tensors(tl, anchors, n, device)
    return phys.simulate(w["age"], w["q"], w["v0"], w["warm"], w["cur"]).cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    blob = json.loads(VOLTAGE_PHYSICS_JSON.read_text()) if VOLTAGE_PHYSICS_JSON.is_file() else {}
    blob.update({
        "equations": __doc__.split("Sample convention")[0].strip(),
        "units": UNITS, "tau_floor_s": TAU_FLOOR_S, "warm_s": WARM_S, "rest_a": REST_A,
        "identify": {k: (list(map(list, v)) if k == "batch" else v) for k, v in IDENTIFY.items()},
        "source_cell": SOURCE_CELL,
        "split_rule": "rollout fine-tune blocks: test j%4==1, val j%4==3, else train; fitted on train only",
    })
    blob.setdefault("cells", {})
    for cell in [c.upper() for c in args.cells]:
        t0 = time.time()
        print(f"identifying θ on {cell} train blocks", flush=True)
        phys = identify(cell, device)
        theta = phys.values()
        theta_eff = {"tau1_s": phys.tau()[0], "tau2_s": phys.tau()[1]}
        blob["cells"][cell] = {"theta": theta, "effective": theta_eff, "fit_seconds": time.time() - t0}
        print(f"  θ {json.dumps({k: round(v, 5) for k, v in theta.items()})}", flush=True)
    blob["provenance"] = provenance("voltage_physics")
    write_json(VOLTAGE_PHYSICS_JSON, blob)
    print(f"wrote {VOLTAGE_PHYSICS_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
