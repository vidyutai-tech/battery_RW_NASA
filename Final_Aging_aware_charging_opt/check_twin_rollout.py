"""Does the simulator's closed-loop twin rollout follow measured voltage?

The charging simulator advances the twin in 30 s decision blocks and chains
blocks, so the twin is run far beyond one training window. This script replays
measured NASA current through two rollouts and compares the voltage with the
measurement. Each rollout sees only the measured state at the first sample
(V0, T0, the current at that sample) and the measured current after it.

* ``legacy``: the rollout used up to SIM_VERSION "2026-12-03 ...". Every 30 s
  block was a fresh twin call that started from the last simulated voltage.
  The call held only that block's current (plus 5 samples of the previous
  current after a change), and the rest of the 150-sample window was zero
  current. Re-implemented here, for comparison only.
* ``anchored``: the current rollout, ``twin.FrozenBDT.step_profile`` (the code
  the simulator runs). The twin runs in its 150-sample training windows. Each
  30 s block re-runs the open window with the currents already applied in it,
  then the new current held to the window's end, and keeps only the new block.

Three kinds of measured data, all at one sample per second:

* ``cc_1a``: every "pulsed charge (charge)" step, which is 10 min at a constant
  1 A charge. Its voltage rises throughout, so the share of 30 s steps in
  which the simulated voltage falls is also reported (measured: 0%).
* ``rw_tail``: 10 min stretches from the last 10% of the random-walk
  operating data, kept only if at least 95% of intervals are 1 s and no gap
  exceeds 60 s (as in ``check_twin_timestep.py``).
* ``pulsed_seq``: whole pulsed-charge sequences (10 min at 1 A, then a rest,
  repeated from empty to full; 3 to 5.5 h each), replayed from the first
  sample. This is the closest measured case to a full charging session. Four
  sequences per cell, spread over its life, are used. Rests are logged more
  sparsely, so the sequence is put on a 1 s grid (current held, voltage
  linearly interpolated). Reported: RMSE over the sequence and, during the
  1 A pulses, RMSE and mean bias (simulated minus measured; > 0 means the
  rollout reaches the voltage limit too early).

It first checks which window layout the checkpoints follow (``layout``), on
150-sample windows from the same random-walk test tail:

* ``first_sample_v0`` (``rw_transfer.data.windows``): V0 = V[a],
  I[a:a+150] -> V[a:a+150], so output 0 is the V0 sample itself;
* ``sample_before_v0`` (``rw_transfer.data.author_dataset``): V0 = V[a],
  I[a+1:a+151] -> V[a+1:a+151].

The rollout uses the first layout; the check reports both RMSEs.

The twins saw parts of all kinds of data in training, so this isolates the
error the rollout adds, not the twins' generalisation. ``age`` is the twin's
age input at the stretch start, taken from the random-walk series as in
training (step index over the number of operating steps), interpolated in time.

    python check_twin_rollout.py
    # writes results_discrete_current/twin_rollout_check.json and twin_rollout_check.png
"""

from __future__ import annotations

import sys
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from config import CELLS, TRANSFORMER_CHECKPOINTS, Paths, REPO_ROOT, result_path, write_json  # noqa: E402
from twin import FrozenBDT  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))
from rw_transfer.data.mat_loader import load_cell_steps, mat_path_for_cell  # noqa: E402
from rw_transfer.data.series import load_battery_series  # noqa: E402

HORIZON_S = 600            # rollout length per stretch
BLOCK_S = 30               # decision interval of the simulator
LEGACY_SWITCH_PAD = 5      # old SessionSpec.bdt_switch_pad
TEST_TAIL = 0.10
MAX_RW_STRETCHES = 60
N_SEQUENCES = 4


def legacy_rollout(bdt: FrozenBDT, age: float, v0: float, t0: float, i0: float,
                   currents: np.ndarray) -> np.ndarray:
    """Old chaining: 30 s calls, zero-padded window, 5-sample switch pad."""
    model, L = bdt.model, bdt.seq_len
    out: List[np.ndarray] = []
    v, t, prev = float(v0), float(t0), float(i0)
    for k in range(0, currents.size, BLOCK_S):
        blk = currents[k:k + BLOCK_S]
        pad = LEGACY_SWITCH_PAD if abs(prev - blk[0]) > 1e-9 else 0
        prof = np.concatenate([np.full(pad, prev), blk])
        window = np.concatenate([prof, np.zeros(L - prof.size)])
        vv, tt = model.predict_window(age, v, t, window)
        vv, tt = vv[pad:prof.size], tt[pad:prof.size]
        out.append(vv.astype(np.float64))
        v, t, prev = float(vv[-1]), float(tt[-1]), float(blk[-1])
    return np.concatenate(out)


def anchored_rollout(bdt: FrozenBDT, age: float, v0: float, t0: float, i0: float,
                     currents: np.ndarray) -> np.ndarray:
    """The simulator's rollout: 30 s blocks, split only at twin-window edges."""
    state: Dict[str, object] = {"v0": float(v0), "t0": float(t0), "age": float(age), "i_last": float(i0)}
    out: List[np.ndarray] = []
    for k in range(0, currents.size, BLOCK_S):
        blk = currents[k:k + BLOCK_S]
        while blk.size:
            n = min(blk.size, bdt.window_room(state))
            state, vv, _, _ = bdt.step_profile(state, blk[:n])
            out.append(vv)
            blk = blk[n:]
    return np.concatenate(out)


ROLLOUTS = {"legacy": legacy_rollout, "anchored": anchored_rollout}


def _cc_stretches(matlab_dir, cell: str, age_of) -> List[Tuple[float, float, float, float, np.ndarray, np.ndarray]]:
    rows = []
    for s in load_cell_steps(mat_path_for_cell(matlab_dir, cell), step_mode="all"):
        if s.comment != "pulsed charge (charge)" or s.current_a.size < HORIZON_S + 1:
            continue
        dt = np.diff(s.time_s[:HORIZON_S + 1])
        if np.mean(np.abs(dt - 1.0) < 0.25) < 0.95 or dt.max() > 60.0:
            continue
        rows.append((float(age_of(s.time_s[0])), float(s.voltage_v[0]), float(s.temperature_c[0]),
                     float(s.current_a[0]), s.current_a[1:HORIZON_S + 1].astype(np.float64),
                     s.voltage_v[1:HORIZON_S + 1].astype(np.float64)))
    return rows


def _rw_stretches(series) -> List[Tuple[float, float, float, float, np.ndarray, np.ndarray]]:
    t = np.asarray(series.time_s, dtype=np.float64)
    v = np.asarray(series.voltage_v, dtype=np.float64)
    i = np.asarray(series.current_a, dtype=np.float64)
    temp = np.asarray(series.temperature_c, dtype=np.float64)
    age = np.asarray(series.age, dtype=np.float64)
    rows = []
    for a in range(int((1.0 - TEST_TAIL) * t.size), t.size - HORIZON_S - 1, HORIZON_S):
        dt = np.diff(t[a:a + HORIZON_S + 1])
        if np.mean(np.abs(dt - 1.0) < 0.25) < 0.95 or dt.max() > 60.0:
            continue
        rows.append((float(age[a]), float(v[a]), float(temp[a]), float(i[a]),
                     i[a + 1:a + HORIZON_S + 1], v[a + 1:a + HORIZON_S + 1]))
        if len(rows) >= MAX_RW_STRETCHES:
            break
    return rows


def _pulsed_sequences(matlab_dir, cell: str, age_of) -> List[Tuple[float, float, float, float, np.ndarray, np.ndarray]]:
    steps = load_cell_steps(mat_path_for_cell(matlab_dir, cell), step_mode="all")
    seqs, cur = [], []
    for s in steps + [None]:
        if s is not None and s.comment.startswith("pulsed charge"):
            cur.append(s)
            continue
        if len(cur) >= 10:
            seqs.append(cur)
        cur = []
    pick = np.unique(np.linspace(0, len(seqs) - 1, N_SEQUENCES).round().astype(int)) if seqs else []
    rows = []
    for k in pick:
        seq = seqs[k]
        t = np.concatenate([s.time_s for s in seq])
        v = np.concatenate([s.voltage_v for s in seq]).astype(np.float64)
        i = np.concatenate([s.current_a for s in seq]).astype(np.float64)
        temp = np.concatenate([s.temperature_c for s in seq]).astype(np.float64)
        g = np.arange(t[0], t[-1], 1.0)
        ig = i[np.clip(np.searchsorted(t, g, side="right") - 1, 0, None)]
        vg = np.interp(g, t, v)
        rows.append((float(age_of(t[0])), float(vg[0]), float(temp[0]), float(ig[0]), ig[1:], vg[1:]))
    return rows


def _score_sequences(bdt: FrozenBDT, rows) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, float]] = {}
    example: Dict[str, np.ndarray] = {}
    pick = len(rows) // 2
    for name, fn in ROLLOUTS.items():
        sq, sq_on, bias_on = [], [], []
        for j, (age, v0, t0, i0, cur, y) in enumerate(rows):
            p = fn(bdt, age, v0, t0, i0, cur)
            on = cur < -0.5
            sq.append(np.mean((p - y) ** 2))
            sq_on.append(np.mean((p[on] - y[on]) ** 2))
            bias_on.append(np.mean(p[on] - y[on]))
            if j == pick:
                example[name] = p
        out[name] = {"rmse_v": float(np.sqrt(np.mean(sq))),
                     "rmse_v_charging": float(np.sqrt(np.mean(sq_on))),
                     "bias_v_charging": float(np.mean(bias_on))}
    if rows:
        example["measured"] = rows[pick][5]
    return out, example


def _layout_check(bdt: FrozenBDT, series) -> Dict[str, float]:
    t = np.asarray(series.time_s, dtype=np.float64)
    v = np.asarray(series.voltage_v, dtype=np.float64)
    i = np.asarray(series.current_a, dtype=np.float64)
    temp = np.asarray(series.temperature_c, dtype=np.float64)
    age = np.asarray(series.age, dtype=np.float64)
    L = bdt.seq_len
    xa, ya, xb, yb = [], [], [], []
    for a in range(int((1.0 - TEST_TAIL) * t.size), t.size - L - 1, L):
        dt = np.diff(t[a:a + L + 1])
        if np.mean(np.abs(dt - 1.0) < 0.25) < 0.95 or dt.max() > 60.0:
            continue
        xa.append(np.r_[age[a], v[a], temp[a], i[a:a + L]])
        ya.append(v[a:a + L])
        xb.append(np.r_[age[a], v[a], temp[a], i[a + 1:a + L + 1]])
        yb.append(v[a + 1:a + L + 1])
    if not xa:
        return {"n_windows": 0}
    pa, _ = bdt.predict_windows(np.asarray(xa, dtype=np.float32))
    pb, _ = bdt.predict_windows(np.asarray(xb, dtype=np.float32))
    ya, yb = np.asarray(ya), np.asarray(yb)
    return {
        "n_windows": len(xa),
        "first_sample_v0_rmse_v": float(np.sqrt(np.mean((pa - ya) ** 2))),
        "first_sample_v0_rmse_v_sample0": float(np.sqrt(np.mean((pa[:, 0] - ya[:, 0]) ** 2))),
        "sample_before_v0_rmse_v": float(np.sqrt(np.mean((pb - yb) ** 2))),
        "sample_before_v0_rmse_v_sample0": float(np.sqrt(np.mean((pb[:, 0] - yb[:, 0]) ** 2))),
    }


def _score(bdt: FrozenBDT, rows, monotone: bool) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, float]] = {}
    example: Dict[str, np.ndarray] = {}
    pick = len(rows) // 2  # an example from the middle of the cell's life
    for name, fn in ROLLOUTS.items():
        sq, falls = [], []
        for j, (age, v0, t0, i0, cur, y) in enumerate(rows):
            p = fn(bdt, age, v0, t0, i0, cur)
            sq.append(np.mean((p - y) ** 2))
            if monotone:
                ends = p[BLOCK_S - 1::BLOCK_S]
                falls.append(np.mean(np.diff(ends) < 0.0))
            if j == pick:
                example[name] = p
        out[name] = {"rmse_v": float(np.sqrt(np.mean(sq)))}
        if monotone:
            out[name]["share_30s_steps_falling"] = float(np.mean(falls))
    if rows:
        example["measured"] = rows[pick][5]
        if monotone:
            ends = np.stack([r[5][BLOCK_S - 1::BLOCK_S] for r in rows])
            out["measured"] = {"share_30s_steps_falling": float(np.mean(np.diff(ends, axis=1) < 0.0))}
    return out, example


def main() -> int:
    torch.set_grad_enabled(False)
    paths = Paths.load()
    report: Dict[str, Dict[str, object]] = {}
    fig, axs = plt.subplots(2, len(CELLS), figsize=(4.8 * len(CELLS), 8.0), squeeze=False)
    for col, cell in enumerate(CELLS):
        ax, ax2 = axs[0, col], axs[1, col]
        bdt = FrozenBDT(TRANSFORMER_CHECKPOINTS[cell], device="auto")
        series = load_battery_series(paths.matlab_dir, cell, step_mode="rw_operational")
        st, sa = np.asarray(series.time_s, dtype=np.float64), np.asarray(series.age, dtype=np.float64)
        age_of = lambda t: np.interp(t, st, sa)  # noqa: E731
        lay = _layout_check(bdt, series)
        if lay["n_windows"]:
            print(f"{cell}  layout ({lay['n_windows']} windows): V0 = first sample RMSE "
                  f"{1e3 * lay['first_sample_v0_rmse_v']:5.1f} mV (sample 0: {1e3 * lay['first_sample_v0_rmse_v_sample0']:5.1f}), "
                  f"V0 = sample before RMSE {1e3 * lay['sample_before_v0_rmse_v']:5.1f} mV "
                  f"(sample 0: {1e3 * lay['sample_before_v0_rmse_v_sample0']:5.1f})", flush=True)
        cc = _cc_stretches(paths.matlab_dir, cell, age_of)
        rw = _rw_stretches(series)
        seq = _pulsed_sequences(paths.matlab_dir, cell, age_of)
        cc_scores, cc_example = _score(bdt, cc, monotone=True)
        rw_scores, _ = _score(bdt, rw, monotone=False)
        seq_scores, seq_example = _score_sequences(bdt, seq)
        report[cell] = {"layout": lay, "cc_1a": {"n_stretches": len(cc), **cc_scores},
                        "rw_tail": {"n_stretches": len(rw), **rw_scores},
                        "pulsed_seq": {"n_sequences": len(seq),
                                       "ages": [round(r[0], 3) for r in seq], **seq_scores}}
        for name in ROLLOUTS:
            c, r, q = cc_scores.get(name, {}), rw_scores.get(name, {}), seq_scores.get(name, {})
            print(f"{cell}  {name:8s}  1 A charges (n={len(cc)}): RMSE {1e3 * c.get('rmse_v', np.nan):6.1f} mV, "
                  f"30 s steps falling {100 * c.get('share_30s_steps_falling', np.nan):5.1f}%  |  "
                  f"random-walk tail (n={len(rw)}): RMSE {1e3 * r.get('rmse_v', np.nan):6.1f} mV  |  "
                  f"pulsed sequences (n={len(seq)}): RMSE {1e3 * q.get('rmse_v', np.nan):6.1f} mV, "
                  f"during pulses {1e3 * q.get('rmse_v_charging', np.nan):6.1f} mV, "
                  f"bias {1e3 * q.get('bias_v_charging', np.nan):+6.1f} mV", flush=True)
        if cc_example:
            tm = np.arange(1, HORIZON_S + 1) / 60.0
            ax.plot(tm, cc_example["measured"], color="k", lw=2.0, label="measured")
            ax.plot(tm, cc_example["legacy"], color="tab:red", lw=1.2, label="legacy 30 s chaining")
            ax.plot(tm, cc_example["anchored"], color="tab:blue", lw=1.2, label="anchored 150 s windows")
        ax.set_title(f"{cell} · measured 1 A charge")
        ax.set_xlabel("Time (min)")
        ax.grid(alpha=0.3)
        if seq_example:
            tm = np.arange(1, seq_example["measured"].size + 1) / 60.0
            ax2.plot(tm, seq_example["measured"], color="k", lw=1.6, label="measured")
            ax2.plot(tm, seq_example["legacy"], color="tab:red", lw=1.0, label="legacy 30 s chaining")
            ax2.plot(tm, seq_example["anchored"], color="tab:blue", lw=1.0, label="anchored 150 s windows")
        ax2.set_title(f"{cell} · measured pulsed-charge sequence")
        ax2.set_xlabel("Time (min)")
        ax2.grid(alpha=0.3)
    for r in range(2):
        axs[r, 0].set_ylabel("Voltage (V)")
    axs[0, 0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    png = result_path("twin_rollout_check.png")
    fig.savefig(png, dpi=120)
    plt.close(fig)
    path = result_path("twin_rollout_check.json")
    write_json(path, {"horizon_s": HORIZON_S, "block_s": BLOCK_S, "test_tail": TEST_TAIL,
                      "n_sequences": N_SEQUENCES, "by_cell": report})
    print(f"wrote {path}\nwrote {png}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
