"""Closed-loop fine-tuning of the RW10–RW12 voltage twins on measured long charges.

The charging simulator chains the twin's 150-sample windows: each new window
starts from the twin's own last voltage, not a measurement. The inherited
fine-tunes were trained one window at a time from measured V0, so an error
made in one window is carried into the next. Over a 20–50 min charge this
drifts by 0.1–0.3 V on RW10–RW12 (``check_twin_rollout.py``).

Here the loss is the voltage error of the same chained rollout the simulator
runs (``twin.FrozenBDT.step_profile``: 30 s blocks, split at window edges, the
rest of the open window filled with the block's last current). Gradients flow
through the chained V0. The twin, its inputs and its window layout are
unchanged, and no offset or correction term is added: only the weights move.

Data, all on a 1 s grid, NASA sign (charge < 0):

* pulsed-charge sequences (1 A for 10 min, then rest, from empty to full),
* reference charges (2 A CC to 4.2 V, then CV; logged every 10 s, so the
  current is held and voltage and temperature are interpolated),
* random-walk stretches (currents up to ±4.5 A, rests, every transition).

Sessions never cross a split. Each cell's life is cut into blocks at the start
of every pulsed-charge sequence; block j is test if j % 4 == 1, validation if
j % 4 == 3, else training. Block 1 holds the first pulsed sequence (relative
age ≈ 0.03), so the early-life charge closest to the simulator's age-0
session is never trained on. Validation picks the stopping point; test is
read only for the final report.

Age is the inherited twins' training age: step index / number of steps of the
full .mat file. New windows take T0 from the measured temperature, which is
the role the lumped thermal model plays in the simulator.

The acceptance gates are fixed below before any training (``GATES``). The
thermal parameters, Experiment C and the existing checkpoints are not touched.

    python twin_rollout_finetune.py              # fine-tune RW10–RW12, validate, write report
    python twin_rollout_finetune.py --eval-only  # re-evaluate saved fine-tunes
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.utils.checkpoint

from config import CELLS, PACKAGE_DIR, REPO_ROOT, Paths, file_hash, provenance, write_json
from config import TRANSFORMER_CHECKPOINTS as CHECKPOINTS
from thermal import available_capacity_as
from twin import BatteryDigitalTwin, FrozenBDT, load_ocv

sys.path.insert(0, str(REPO_ROOT))
from rw_transfer.data.mat_loader import load_cell_steps, mat_path_for_cell  # noqa: E402

OUT_DIR = PACKAGE_DIR / "twins_rollout_ft_v1"
TARGET_CELLS = ("RW10", "RW11", "RW12")
SEED = 7
BLOCK_S = 30

TRAIN = dict(
    lr=3e-5,
    batch=(12, 6, 14),          # pulsed, reference charge, random walk per step
    horizon_s=900,              # six chained windows per training rollout
    max_steps=1500,
    eval_every=100,
    patience=6,
    grad_clip=1.0,
)
# Second round, from the first round's best weights. A pulsed cycle is 10 min
# of charge and 20 min of rest, so 900 s rollouts rarely held a whole
# relaxation; on the validation split the first round relaxed below the OCV
# curve after charging. One hour holds two full cycles.
TRAIN_ROUND2 = dict(
    lr=1e-5,
    batch=(6, 3, 7),
    horizon_s=3600,
    max_steps=800,
    eval_every=50,
    patience=6,
    grad_clip=1.0,
)
REST_A = 0.005                  # rest is zero current, not the CV taper
REST_END_MIN_S = 600
VAL_CROP_S = {"pulsed": 7200, "refcharge": 2400, "rw": 600}
N_RW_EVAL = 128

# Fixed before training. A twin passes only if every gate holds on the test split.
GATES = {
    "charge_bias_mv_max": 30.0,       # |mean error| during charging, long-charge test sessions
    "charge_rmse_mv_max": 50.0,       # RMSE during charging, long-charge test sessions
    "rw_rmse_ratio_max": 1.10,        # random-walk test RMSE ≤ 1.10 × original
    "transition_rmse_ratio_max": 1.10,  # 30 s after current changes, test, ≤ 1.10 × original
    "below_ocv_frac_max": 0.01,       # charging samples with V < OCV(SOC) − 10 mV
    "rest_end_mae_mv_max": 30.0,      # |V_pred − V_meas| at the end of ≥10 min rests
}
BELOW_OCV_TOL_V = 0.010


# ── data ────────────────────────────────────────────────────────────────────

@dataclass
class Session:
    kind: str                # "pulsed" | "refcharge" | "rw"
    block: int
    age: float
    t_abs0: float
    i: np.ndarray            # 1 s grid, A, NASA sign
    v: np.ndarray
    temp: np.ndarray
    meta: Dict[str, float] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.i.size)


def split_of(block: int) -> str:
    return "test" if block % 4 == 1 else ("val" if block % 4 == 3 else "train")


def _grid(t: np.ndarray, i: np.ndarray, v: np.ndarray, temp: np.ndarray):
    order = np.argsort(t, kind="stable")
    t, i, v, temp = t[order], i[order], v[order], temp[order]
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    t, i, v, temp = t[keep], i[keep], v[keep], temp[keep]
    g = np.arange(t[0], t[-1] + 1e-9, 1.0)
    ig = i[np.clip(np.searchsorted(t, g, side="right") - 1, 0, None)]
    return g, ig.astype(np.float32), np.interp(g, t, v).astype(np.float32), np.interp(g, t, temp).astype(np.float32)


def load_sessions(cell: str) -> Tuple[List[Session], List[float]]:
    steps = load_cell_steps(mat_path_for_cell(Paths.load().matlab_dir, cell), step_mode="all")
    n_steps = len(steps)
    seqs, cur = [], []
    for k, s in enumerate(steps + [None]):
        if s is not None and s.comment.startswith("pulsed charge"):
            cur.append(k)
            continue
        if len(cur) >= 10:
            seqs.append(cur)
        cur = []
    bounds = [float(steps[q[0]].time_s[0]) for q in seqs]

    def block_of(t0: float) -> int:
        return int(np.searchsorted(bounds, t0, side="right"))

    out: List[Session] = []
    for q in seqs:
        cat = [steps[k] for k in q]
        g, ig, vg, tg = _grid(np.concatenate([s.time_s for s in cat]), np.concatenate([s.current_a for s in cat]),
                              np.concatenate([s.voltage_v for s in cat]), np.concatenate([s.temperature_c for s in cat]))
        out.append(Session("pulsed", block_of(g[0]), q[0] / n_steps, float(g[0]), ig, vg, tg))
    for k, s in enumerate(steps):
        if s.comment == "reference charge" and s.time_s.size > 20:
            g, ig, vg, tg = _grid(s.time_s, s.current_a, s.voltage_v, s.temperature_c)
            if g.size > 600:
                out.append(Session("refcharge", block_of(g[0]), k / n_steps, float(g[0]), ig, vg, tg))

    rw_names = {"charge (random walk)", "discharge (random walk)", "rest (random walk)"}
    run: List[int] = []

    def flush(run_idx: List[int]) -> None:
        if not run_idx:
            return
        cat = [steps[k] for k in run_idx]
        t = np.concatenate([s.time_s for s in cat])
        if t[-1] - t[0] < 700:
            return
        g, ig, vg, tg = _grid(t, np.concatenate([s.current_a for s in cat]),
                              np.concatenate([s.voltage_v for s in cat]), np.concatenate([s.temperature_c for s in cat]))
        out.append(Session("rw", block_of(g[0]), run_idx[0] / n_steps, float(g[0]), ig, vg, tg))

    last_t = None
    for k, s in enumerate(steps):
        ok = s.comment in rw_names and s.time_s.size > 0
        if ok and run:
            gap = float(s.time_s[0] - last_t)
            same_block = block_of(float(s.time_s[0])) == block_of(float(steps[run[0]].time_s[0]))
            if gap > 5.0 or not same_block:
                flush(run)
                run = []
        if ok:
            # A long sampling gap inside a step also breaks the stretch.
            if s.time_s.size > 1 and np.max(np.diff(s.time_s)) > 5.0:
                flush(run)
                run = []
                continue
            run.append(k)
            last_t = float(s.time_s[-1])
        else:
            flush(run)
            run = []
    flush(run)
    return out, bounds


# ── the simulator's rollout, batched and differentiable ─────────────────────

def piece_schedule(n_new: int, seq_len: int, block: int = BLOCK_S) -> List[Tuple[int, int, bool, int]]:
    """(offset, length, opens a new window, slot) exactly as FrozenBDT.step_profile chains blocks."""
    pieces, k_in, pos = [], seq_len, 0
    for b0 in range(0, n_new, block):
        left = min(block, n_new - b0)
        while left > 0:
            new = k_in >= seq_len
            if new:
                k_in = 1
            n = min(left, seq_len - k_in)
            pieces.append((pos, n, new, k_in))
            k_in += n
            pos += n
            left -= n
    return pieces


def rollout(model: BatteryDigitalTwin, age, v0, t0, i0, cur, t_meas=None) -> torch.Tensor:
    """Closed-loop voltage for ``cur`` [B, N] after the start sample (age, v0, t0, i0 are [B]).

    New windows take V0 from the rollout. T0 comes from ``t_meas`` when given,
    else from the twin (as ``check_twin_rollout.anchored_rollout`` does).
    """
    B, N = cur.shape
    L = model.seq_len
    out = []
    last_v, last_t, last_i = v0, t0, i0
    win_v0 = win_t0 = win_i = None
    for pos, n, new, k in piece_schedule(N, L):
        if new:
            win_v0, win_t0, win_i = last_v, last_t, last_i[:, None]
        piece = cur[:, pos:pos + n]
        window = torch.cat([win_i, piece, piece[:, -1:].expand(B, L - k - n)], dim=1)
        if torch.is_grad_enabled():
            # every 30 s block is a full-window forward; long rollouts exceed GPU memory without this
            v_hat, t_hat = torch.utils.checkpoint.checkpoint(model, age, win_v0, win_t0, window, use_reentrant=False)
        else:
            v_hat, t_hat = model(age, win_v0, win_t0, window)
        vv = v_hat[:, k:k + n]
        out.append(vv)
        win_i = torch.cat([win_i, piece], dim=1)
        last_v = vv[:, -1]
        last_t = t_meas[:, pos + n - 1] if t_meas is not None else t_hat[:, k + n - 1]
        last_i = piece[:, -1]
    return torch.cat(out, dim=1)


def _tensors(sessions: List[Session], starts: List[int], n: int, device):
    def stack(get):
        return torch.tensor(np.stack([get(s, a) for s, a in zip(sessions, starts)]), dtype=torch.float32, device=device)
    age = torch.tensor([s.age for s in sessions], dtype=torch.float32, device=device)
    v0 = stack(lambda s, a: s.v[a])
    t0 = stack(lambda s, a: s.temp[a])
    i0 = stack(lambda s, a: s.i[a])
    cur = stack(lambda s, a: s.i[a + 1:a + 1 + n])
    y = stack(lambda s, a: s.v[a + 1:a + 1 + n])
    tm = stack(lambda s, a: s.temp[a + 1:a + 1 + n])
    return age, v0, t0, i0, cur, y, tm


@torch.no_grad()
def predict_session(model, s: Session, device, start: int = 0, n: Optional[int] = None,
                    measured_t0: bool = True) -> np.ndarray:
    n = (s.n - 1 - start) if n is None else n
    age, v0, t0, i0, cur, _, tm = _tensors([s], [start], n, device)
    model.eval()
    return rollout(model, age, v0, t0, i0, cur, tm if measured_t0 else None)[0].cpu().numpy()


# ── metrics ─────────────────────────────────────────────────────────────────

def condition_masks(i0: float, cur: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
    full = np.concatenate([[i0], cur])
    change = np.flatnonzero(np.abs(np.diff(full)) > 0.25)
    trans = np.zeros(cur.size, dtype=bool)
    for c in change:
        trans[c:c + 30] = True
    return {
        "all": np.ones(cur.size, dtype=bool),
        "charging": cur < -0.05,
        "rest": np.abs(cur) <= REST_A,
        "discharging": cur > 0.05,
        "cv_taper": (cur < -REST_A) & (y >= 4.19),
        "transition_30s": trans,
    }


def rest_end_index(cur: np.ndarray) -> np.ndarray:
    """Last sample of every rest of at least REST_END_MIN_S that is followed by current."""
    rest = np.abs(cur) <= REST_A
    ends = np.flatnonzero(rest[:-1] & ~rest[1:])
    starts = np.concatenate([[0] if rest[0] else [], np.flatnonzero(~rest[:-1] & rest[1:]) + 1]).astype(int)
    out = []
    for e in ends:
        st = starts[starts <= e]
        if st.size and e - st[-1] + 1 >= REST_END_MIN_S:
            out.append(e)
    return np.asarray(out, dtype=int)


def error_stats(err: np.ndarray) -> Dict[str, float]:
    if err.size == 0:
        return {"n": 0, "rmse_mv": float("nan"), "mae_mv": float("nan"), "bias_mv": float("nan"), "max_abs_mv": float("nan")}
    return {
        "n": int(err.size),
        "rmse_mv": float(1e3 * np.sqrt(np.mean(err ** 2))),
        "mae_mv": float(1e3 * np.mean(np.abs(err))),
        "bias_mv": float(1e3 * np.mean(err)),
        "max_abs_mv": float(1e3 * np.max(np.abs(err))),
    }


class ErrorPool:
    def __init__(self):
        self.parts: Dict[str, List[np.ndarray]] = {}

    def add(self, pred: np.ndarray, y: np.ndarray, i0: float, cur: np.ndarray) -> None:
        err = pred - y
        for name, m in condition_masks(i0, cur, y).items():
            self.parts.setdefault(name, []).append(err[m])
        self.parts.setdefault("rest_end", []).append(err[rest_end_index(cur)])

    def stats(self) -> Dict[str, Dict[str, float]]:
        return {k: error_stats(np.concatenate(v) if v else np.empty(0)) for k, v in self.parts.items()}


def rw_eval_windows(sessions: List[Session], n: int, cap: int, seed: int) -> List[Tuple[Session, int]]:
    rows = [(s, a) for s in sessions for a in range(0, s.n - n - 1, n)]
    rng = np.random.default_rng(seed)
    if len(rows) > cap:
        rows = [rows[k] for k in sorted(rng.choice(len(rows), cap, replace=False))]
    return rows


@torch.no_grad()
def evaluate_split(model, sessions: List[Session], device, *, crop: bool) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Closed-loop errors by session kind and condition. ``crop`` uses the fast validation crops."""
    model.eval()
    res = {}
    pools = {"pulsed": ErrorPool(), "refcharge": ErrorPool(), "rw": ErrorPool(), "long_charge": ErrorPool()}
    for kind in ("pulsed", "refcharge"):
        ss = [s for s in sessions if s.kind == kind]
        if crop:
            n = VAL_CROP_S[kind]
            ss = [s for s in ss if s.n > n + 1]
            if ss:
                age, v0, t0, i0, cur, y, tm = _tensors(ss, [0] * len(ss), n, device)
                p = rollout(model, age, v0, t0, i0, cur, tm).cpu().numpy()
                for b, s in enumerate(ss):
                    for key in (kind, "long_charge"):
                        pools[key].add(p[b], y[b].cpu().numpy(), float(s.i[0]), s.i[1:1 + n])
        else:
            for s in ss:
                p = predict_session(model, s, device)
                for key in (kind, "long_charge"):
                    pools[key].add(p, s.v[1:], float(s.i[0]), s.i[1:])
    rows = rw_eval_windows([s for s in sessions if s.kind == "rw"], VAL_CROP_S["rw"], N_RW_EVAL, SEED)
    for k in range(0, len(rows), 64):
        chunk = rows[k:k + 64]
        age, v0, t0, i0, cur, y, tm = _tensors([r[0] for r in chunk], [r[1] for r in chunk], VAL_CROP_S["rw"], device)
        p = rollout(model, age, v0, t0, i0, cur, tm).cpu().numpy()
        for b, (s, a) in enumerate(chunk):
            pools["rw"].add(p[b], y[b].cpu().numpy(), float(s.i[a]), s.i[a + 1:a + 1 + VAL_CROP_S["rw"]])
    for k, pool in pools.items():
        res[k] = pool.stats()
    return res


def val_score(res, with_rest_end: bool = False) -> float:
    if with_rest_end:
        return (res["long_charge"]["charging"]["rmse_mv"] + res["rw"]["all"]["rmse_mv"]
                + res["pulsed"]["rest_end"]["mae_mv"]) / 3.0
    return 0.5 * res["long_charge"]["charging"]["rmse_mv"] + 0.5 * res["rw"]["all"]["rmse_mv"]


# ── OCV consistency ─────────────────────────────────────────────────────────

def ocv_checks_pulsed(model, sessions: List[Session], cell: str, rw_age_of, device) -> Dict[str, float]:
    """Charging overpotential sign and rest relaxation on test pulsed sequences."""
    ocv = load_ocv(cell)
    below, n_ch, rest_err, rest_pred_gap, rest_meas_gap, eta_p, eta_m = 0, 0, [], [], [], [], []
    for s in sessions:
        if s.kind != "pulsed":
            continue
        p = predict_session(model, s, device)
        q_as = available_capacity_as(cell, relative_age=float(rw_age_of(s.t_abs0)))
        soc0 = float(ocv.soc_from_voltage(float(s.v[0])))
        soc = np.clip(soc0 + np.cumsum(-s.i[1:].astype(np.float64)) / q_as, 0.0, 1.0)
        u = ocv.voltage_from_soc(soc)
        ch = s.i[1:] < -0.05
        below += int(np.sum(p[ch] < u[ch] - BELOW_OCV_TOL_V))
        n_ch += int(ch.sum())
        eta_p.append(p[ch] - u[ch])
        eta_m.append(s.v[1:][ch] - u[ch])
        for e in rest_end_index(s.i[1:]):
            rest_err.append(p[e] - s.v[1:][e])
            rest_pred_gap.append(p[e] - u[e])
            rest_meas_gap.append(s.v[1:][e] - u[e])
    return {
        "n_charging_samples": n_ch,
        "below_ocv_frac": below / max(n_ch, 1),
        "charging_overpotential_pred_mv": float(1e3 * np.mean(np.concatenate(eta_p))) if eta_p else float("nan"),
        "charging_overpotential_meas_mv": float(1e3 * np.mean(np.concatenate(eta_m))) if eta_m else float("nan"),
        "n_rest_ends": len(rest_err),
        "rest_end_mae_mv": float(1e3 * np.mean(np.abs(rest_err))) if rest_err else float("nan"),
        "rest_end_bias_mv": float(1e3 * np.mean(rest_err)) if rest_err else float("nan"),
        "rest_end_pred_minus_ocv_mv": float(1e3 * np.mean(rest_pred_gap)) if rest_pred_gap else float("nan"),
        "rest_end_meas_minus_ocv_mv": float(1e3 * np.mean(rest_meas_gap)) if rest_meas_gap else float("nan"),
    }


def ocv_checks_simulator(cell: str, checkpoint: Path, device: str) -> Dict[str, Dict[str, float]]:
    """CC charges from 20% SOC at age 0, as the optimizer starts them, through the simulator's own twin path."""
    import config
    from optimization import cccv_params, make_simulator

    saved = dict(config.CHECKPOINTS)
    config.CHECKPOINTS[cell] = Path(checkpoint)
    try:
        sim, state = make_simulator(cell, device=device)
    finally:
        config.CHECKPOINTS.clear()
        config.CHECKPOINTS.update(saved)
    out = {}
    for i_cc in (1.0, 2.0, 4.5):
        sess = sim.simulate(state, cccv_params(i_cc))
        v = np.asarray(sess["voltage_v"])
        soc = np.asarray(sess["soc"])
        u = sim.ocv.voltage_from_soc(soc)
        out[f"cc_{i_cc:.1f}A"] = {
            "duration_min": float(v.size / 60.0),
            "soc_end": float(soc[-1]),
            "end_reason": sess["end_reason"],
            "below_ocv_frac": float(np.mean(v < u - BELOW_OCV_TOL_V)),
            "overpotential_mean_mv": float(1e3 * np.mean(v - u)),
            "overpotential_min_mv": float(1e3 * np.min(v - u)),
            "v_first": float(v[0]),
        }
    return out


# ── training ────────────────────────────────────────────────────────────────

def load_trainable(checkpoint: Path, device) -> Tuple[BatteryDigitalTwin, dict]:
    ckpt = torch.load(Path(checkpoint), map_location=device, weights_only=False)
    model = BatteryDigitalTwin(
        seq_len=int(ckpt.get("seq_len", 150)),
        d_model=int(ckpt.get("twin_d_model", 150)),
        nhead=int(ckpt.get("twin_nhead", 20)),
        num_layers=int(ckpt.get("twin_num_layers", 1)),
        dropout=float(ckpt.get("twin_dropout", 0.1)),
        temp_delta_scale=float(ckpt.get("temp_delta_scale", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt


def finetune_cell(cell: str, sessions: List[Session], device, log, *, init: Path, cfg: dict,
                  with_rest_end: bool = False) -> Tuple[BatteryDigitalTwin, dict]:
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    model, ckpt = load_trainable(init, device)
    train = {k: [s for s in sessions if split_of(s.block) == "train" and s.kind == k and s.n > cfg["horizon_s"] + 2]
             for k in ("pulsed", "refcharge", "rw")}
    val = [s for s in sessions if split_of(s.block) == "val"]
    w_rw = np.array([s.n for s in train["rw"]], dtype=np.float64)
    w_rw /= w_rw.sum()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n = cfg["horizon_s"]

    def row_of(step, res, score, train_mv):
        return {"step": step, "val_score": score,
                "val_long_charge_charging_rmse_mv": res["long_charge"]["charging"]["rmse_mv"],
                "val_long_charge_charging_bias_mv": res["long_charge"]["charging"]["bias_mv"],
                "val_rw_rmse_mv": res["rw"]["all"]["rmse_mv"],
                "val_pulsed_rest_end_mae_mv": res["pulsed"]["rest_end"]["mae_mv"],
                "val_pulsed_rest_end_bias_mv": res["pulsed"]["rest_end"]["bias_mv"],
                "train_loss_mv": train_mv}

    def line(row, mark=""):
        return (f"train {row['train_loss_mv']:6.1f} mV  val score {row['val_score']:7.2f}  "
                f"charge RMSE {row['val_long_charge_charging_rmse_mv']:6.1f} bias {row['val_long_charge_charging_bias_mv']:+6.1f}  "
                f"RW {row['val_rw_rmse_mv']:6.1f}  rest-end MAE {row['val_pulsed_rest_end_mae_mv']:6.1f} "
                f"bias {row['val_pulsed_rest_end_bias_mv']:+6.1f}{mark}")

    res0 = evaluate_split(model, val, device, crop=True)
    best = val_score(res0, with_rest_end)
    best_state, stale = {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
    history = [row_of(0, res0, best, float("nan"))]
    log(f"  step     0  {line(history[0])}")
    losses = []
    t_start = time.perf_counter()
    for step in range(1, cfg["max_steps"] + 1):
        model.train()
        picks: List[Session] = []
        for kind, nb in zip(("pulsed", "refcharge", "rw"), cfg["batch"]):
            pool = train[kind]
            if not pool:
                continue
            idx = rng.choice(len(pool), nb, p=w_rw if kind == "rw" else None)
            picks += [pool[j] for j in idx]
        starts = [int(rng.integers(0, s.n - n - 1)) for s in picks]
        age, v0, t0, i0, cur, y, tm = _tensors(picks, starts, n, device)
        pred = rollout(model, age, v0, t0, i0, cur, tm)
        loss = torch.mean((pred - y) ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        losses.append(float(loss.item()))
        if step % cfg["eval_every"] == 0:
            res = evaluate_split(model, val, device, crop=True)
            score = val_score(res, with_rest_end)
            row = row_of(step, res, score, float(1e3 * np.sqrt(np.mean(losses))))
            history.append(row)
            losses = []
            mark = ""
            if score < best - 1e-6:
                best, stale, mark = score, 0, " *"
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            log(f"  step {step:5d}  {line(row, mark)}  ({time.perf_counter() - t_start:.0f} s)")
            if stale >= cfg["patience"]:
                log(f"  early stop at step {step}")
                break
    model.load_state_dict(best_state)
    model.eval()
    info = {"history": history, "best_val_score": best,
            "best_step": min((h for h in history if h["val_score"] == best), key=lambda h: h["step"])["step"],
            "n_train_sessions": {k: len(v) for k, v in train.items()},
            "n_val_sessions": {k: sum(1 for s in val if s.kind == k) for k in ("pulsed", "refcharge", "rw")}}
    return model, {"ckpt": ckpt, **info}


def save_checkpoint(model: BatteryDigitalTwin, base_ckpt: dict, path: Path, meta: dict) -> None:
    payload = {k: v for k, v in base_ckpt.items() if k != "model_state"}
    payload["model_state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload["rollout_finetune"] = meta
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def checkpoint_path(cell: str, round1: bool = False) -> Path:
    return OUT_DIR / f"twin_{cell}_rollout_ft{'_round1' if round1 else ''}.pt"


# ── report ──────────────────────────────────────────────────────────────────

def gate_report(orig: dict, ft: dict, ocv_ft: dict, sim_ft: dict) -> Dict[str, dict]:
    lc_ft = ft["long_charge"]["charging"]
    g = {
        "charge_bias": {"value_mv": lc_ft["bias_mv"], "limit_mv": GATES["charge_bias_mv_max"],
                        "pass": abs(lc_ft["bias_mv"]) <= GATES["charge_bias_mv_max"]},
        "charge_rmse": {"value_mv": lc_ft["rmse_mv"], "limit_mv": GATES["charge_rmse_mv_max"],
                        "pass": lc_ft["rmse_mv"] <= GATES["charge_rmse_mv_max"]},
        "rw_rmse_ratio": {"value": ft["rw"]["all"]["rmse_mv"] / orig["rw"]["all"]["rmse_mv"],
                          "limit": GATES["rw_rmse_ratio_max"]},
        "transition_rmse_ratio": {"value": _trans_rmse(ft) / _trans_rmse(orig), "limit": GATES["transition_rmse_ratio_max"]},
        "below_ocv_test_pulsed": {"value": ocv_ft["below_ocv_frac"], "limit": GATES["below_ocv_frac_max"]},
        "below_ocv_simulator": {"value": max(r["below_ocv_frac"] for r in sim_ft.values()), "limit": GATES["below_ocv_frac_max"]},
        "rest_end_mae": {"value_mv": ocv_ft["rest_end_mae_mv"], "limit_mv": GATES["rest_end_mae_mv_max"],
                         "pass": ocv_ft["rest_end_mae_mv"] <= GATES["rest_end_mae_mv_max"]},
    }
    for k in ("rw_rmse_ratio", "transition_rmse_ratio", "below_ocv_test_pulsed", "below_ocv_simulator"):
        g[k]["pass"] = g[k]["value"] <= g[k]["limit"]
    g["all_pass"] = all(v["pass"] for v in g.values() if isinstance(v, dict))
    return g


def _trans_rmse(res: dict) -> float:
    errs = [res[k]["transition_30s"] for k in ("pulsed", "refcharge", "rw")]
    num = sum(e["n"] * e["rmse_mv"] ** 2 for e in errs if e["n"])
    den = sum(e["n"] for e in errs if e["n"])
    return float(np.sqrt(num / den)) if den else float("nan")


def plot_cell(cell: str, models: Dict[str, BatteryDigitalTwin], test: List[Session], device, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pulsed = sorted([s for s in test if s.kind == "pulsed"], key=lambda s: s.age)
    ref = sorted([s for s in test if s.kind == "refcharge"], key=lambda s: s.age)
    rw = sorted([s for s in test if s.kind == "rw" and s.n > 1200], key=lambda s: s.age)
    panels = [(pulsed[0], None, "pulsed-charge sequence"), (ref[0], None, "reference charge")] if pulsed and ref else []
    if pulsed:
        p0 = pulsed[0]
        k = int(np.flatnonzero(np.abs(np.diff(p0.i)) > 0.25)[2]) if np.sum(np.abs(np.diff(p0.i)) > 0.25) > 3 else 0
        panels.append((p0, (max(k - 300, 0), k + 900), "zoom: charge/rest transitions"))
    if rw:
        panels.append((rw[0], (0, 1200), "random-walk stretch"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 3.2 * len(panels)), squeeze=False)
    colors = {"original": "#dc2626", "fine-tuned": "#2563eb"}
    for ax, (s, win, title) in zip(axes[:, 0], panels):
        preds = {name: predict_session(m, s, device) for name, m in models.items()}
        t = np.arange(1, s.n) / 60.0
        sl = slice(None) if win is None else slice(win[0], min(win[1], s.n - 1))
        ax.plot(t[sl], s.v[1:][sl], color="k", lw=1.8, label="measured")
        for name, p in preds.items():
            ax.plot(t[sl], p[sl], color=colors[name], lw=1.1, label=name)
        ax2 = ax.twinx()
        ax2.plot(t[sl], -s.i[1:][sl], color="#94a3b8", lw=0.8)
        ax2.set_ylabel("charge current (A)", color="#64748b")
        ax.set_title(f"{cell} test · {title} · age {s.age:.3f}")
        ax.set_ylabel("Voltage (V)")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    axes[-1, 0].set_xlabel("Time (min, closed-loop rollout from the first sample)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def rw_age_function(cell: str):
    from rw_transfer.data.series import load_battery_series
    series = load_battery_series(Paths.load().matlab_dir, cell, step_mode="rw_operational")
    st, sa = np.asarray(series.time_s, float), np.asarray(series.age, float)
    return lambda t: float(np.interp(t, st, sa))


def equivalence_check(cell: str, sessions: List[Session], device) -> float:
    """Max |batched rollout − FrozenBDT.step_profile rollout| on one session, twin T0 in both."""
    from check_twin_rollout import anchored_rollout
    s = next(s for s in sessions if s.kind == "pulsed")
    n = 3000
    bdt = FrozenBDT(CHECKPOINTS[cell], device=str(device))
    ref = anchored_rollout(bdt, s.age, float(s.v[0]), float(s.temp[0]), float(s.i[0]), s.i[1:1 + n].astype(np.float64))
    mine = predict_session(bdt.model, s, device, n=n, measured_t0=False)
    return float(np.max(np.abs(mine - ref)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cells", nargs="+", default=list(TARGET_CELLS))
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "train.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    report_path = OUT_DIR / "validation_report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    report.update({"gates": GATES, "train": {k: list(v) if isinstance(v, tuple) else v for k, v in TRAIN.items()},
                   "train_round2": {k: list(v) if isinstance(v, tuple) else v for k, v in TRAIN_ROUND2.items()},
                   "protocol_note": ("Round 1 was scored once on the test split. Round 2 was motivated by the "
                                     "validation split only (rest relaxation below OCV, CV-tail drift); test was "
                                     "not used to choose its settings or stopping point."),
                   "split_rule": "block j (cut at each pulsed-charge sequence start): test j%4==1, val j%4==3, else train",
                   "seed": SEED})
    report.setdefault("cells", {})
    for cell in [c.upper() for c in args.cells]:
        log(f"\n================ {cell} ================")
        sessions, bounds = load_sessions(cell)
        counts = {sp: {k: sum(1 for s in sessions if split_of(s.block) == sp and s.kind == k)
                       for k in ("pulsed", "refcharge", "rw")} for sp in ("train", "val", "test")}
        log(f"  sessions by split: {counts}")
        eq = equivalence_check(cell, sessions, device)
        log(f"  batched rollout vs simulator step_profile, max |ΔV| = {1e3 * eq:.4f} mV")
        orig, _ = load_trainable(CHECKPOINTS[cell], device)
        orig.eval()
        if cell in TARGET_CELLS and not args.eval_only:
            hist = {}
            r1 = checkpoint_path(cell, round1=True)
            if not r1.is_file():
                log("  round 1: 900 s rollouts from the inherited checkpoint")
                model, info = finetune_cell(cell, sessions, device, log, init=CHECKPOINTS[cell], cfg=TRAIN)
                save_checkpoint(model, info["ckpt"], r1, {
                    "source_checkpoint": str(CHECKPOINTS[cell]), "source_sha256": file_hash(CHECKPOINTS[cell]),
                    "train": report["train"], "split_rule": report["split_rule"], "seed": SEED,
                    "best_step": info["best_step"], "best_val_score": info["best_val_score"]})
                log(f"  saved {r1} (best step {info['best_step']})")
                hist["round1"] = info["history"]
            else:
                hist["round1"] = report["cells"].get(cell, {}).get("history", {}).get("round1") \
                    if isinstance(report["cells"].get(cell, {}).get("history"), dict) \
                    else report["cells"].get(cell, {}).get("history", [])
            log("  round 2: 3600 s rollouts from the round-1 weights, rest-end error in the validation score")
            model, info = finetune_cell(cell, sessions, device, log, init=r1, cfg=TRAIN_ROUND2, with_rest_end=True)
            save_checkpoint(model, info["ckpt"], checkpoint_path(cell), {
                "source_checkpoint": str(CHECKPOINTS[cell]), "source_sha256": file_hash(CHECKPOINTS[cell]),
                "round1_checkpoint": str(r1), "round1_sha256": file_hash(r1),
                "train_round1": report["train"],
                "train_round2": {k: list(v) if isinstance(v, tuple) else v for k, v in TRAIN_ROUND2.items()},
                "split_rule": report["split_rule"], "seed": SEED,
                "best_step": info["best_step"], "best_val_score": info["best_val_score"]})
            log(f"  saved {checkpoint_path(cell)} (best step {info['best_step']})")
            hist["round2"] = info["history"]
        elif checkpoint_path(cell).is_file():
            model, _ = load_trainable(checkpoint_path(cell), device)
            model.eval()
            hist = report["cells"].get(cell, {}).get("history", [])
        else:
            model, hist = None, []
        test = [s for s in sessions if split_of(s.block) == "test"]
        rw_age_of = rw_age_function(cell)
        entry = {"sessions_by_split": counts, "block_bounds_t_abs": bounds, "rollout_equivalence_max_abs_mv": 1e3 * eq,
                 "original_checkpoint": str(CHECKPOINTS[cell]), "history": hist}
        entry["test_original"] = evaluate_split(orig, test, device, crop=False)
        entry["ocv_original"] = ocv_checks_pulsed(orig, test, cell, rw_age_of, device)
        entry["simulator_original"] = ocv_checks_simulator(cell, CHECKPOINTS[cell], str(device))
        models = {"original": orig}
        r1 = checkpoint_path(cell, round1=True)
        if r1.is_file():
            m1, _ = load_trainable(r1, device)
            m1.eval()
            entry["round1_checkpoint"] = str(r1)
            entry["test_round1"] = evaluate_split(m1, test, device, crop=False)
            entry["ocv_round1"] = ocv_checks_pulsed(m1, test, cell, rw_age_of, device)
        if model is not None:
            entry["finetuned_checkpoint"] = str(checkpoint_path(cell))
            entry["test_finetuned"] = evaluate_split(model, test, device, crop=False)
            entry["ocv_finetuned"] = ocv_checks_pulsed(model, test, cell, rw_age_of, device)
            entry["simulator_finetuned"] = ocv_checks_simulator(cell, checkpoint_path(cell), str(device))
            entry["gates"] = gate_report(entry["test_original"], entry["test_finetuned"],
                                         entry["ocv_finetuned"], entry["simulator_finetuned"])
            models["fine-tuned"] = model
            log(f"  gates: {json.dumps({k: v['pass'] for k, v in entry['gates'].items() if isinstance(v, dict)})}"
                f"  all_pass={entry['gates']['all_pass']}")
        else:
            entry["gates_original_only"] = gate_report(entry["test_original"], entry["test_original"],
                                                       entry["ocv_original"], entry["simulator_original"])
        for name, key in (("original", "test_original"), ("round 1", "test_round1"), ("fine-tuned", "test_finetuned")):
            if key in entry:
                r = entry[key]
                log(f"  {name:10s} test: long-charge charging RMSE {r['long_charge']['charging']['rmse_mv']:6.1f} mV "
                    f"bias {r['long_charge']['charging']['bias_mv']:+6.1f} max {r['long_charge']['charging']['max_abs_mv']:6.0f} | "
                    f"rest RMSE {r['long_charge']['rest']['rmse_mv']:6.1f} | RW RMSE {r['rw']['all']['rmse_mv']:6.1f} | "
                    f"transitions {_trans_rmse(r):6.1f}")
        plot_cell(cell, models, test, device, OUT_DIR / f"test_rollouts_{cell}.png")
        report["cells"][cell] = entry
        report["provenance"] = provenance("twin_rollout_finetune", inputs=[CHECKPOINTS[c] for c in CELLS])
        write_json(report_path, report)
    log(f"\nwrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
