"""Voltage twin check plus lumped-thermal temperature on the senior's windows.

The four windows are the ones in the shared RW11/RW9 voltage figure
(relative ages 0.291, 0.301, 0.295, 0.558). Temperature is the lumped
energy balance in thermal.py, not the twin's temperature head.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG))

from config import TRANSFORMER_CHECKPOINTS as CHECKPOINTS, MATLAB_DIR  # noqa: E402
from rw_transfer.data.author_dataset import AuthorChunkDataset  # noqa: E402
from rw_transfer.data.author_loader import load_author_stitched_series  # noqa: E402
from rw_transfer.training.twin_trainer import TwinTrainer  # noqa: E402
from thermal import available_capacity_as, load_thermal_model  # noqa: E402
from twin import load_ocv  # noqa: E402

# cell, relative age, voltage MAPE (%) reported on the shared figure
TARGETS = [
    ("RW11", 0.291, 0.07),
    ("RW11", 0.301, 0.09),
    ("RW9", 0.295, 0.01),
    ("RW9", 0.558, 0.02),
]
BURN_IN = 5
GREY = "#6B7280"
ACCENT = "#2563EB"
THERM = "#B45309"


def _mape(pred, ref) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    return float(np.mean(np.abs(pred - ref) / (np.abs(ref) + 1e-8)) * 100.0)


def _smooth(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    n = arr.size
    if n < 5:
        return arr
    wl = min(21, n if n % 2 else n - 1)
    wl = max(wl, 5)
    return savgol_filter(arr, window_length=wl, polyorder=min(3, wl - 2))


def _soc_from_rest(series, ocv, q_as: float, end: int) -> np.ndarray:
    """Coulomb count from the latest low-current sample at or before ``end``."""
    i = np.asarray(series.current_a[: end + 1], dtype=np.float64)
    v = np.asarray(series.voltage_v[: end + 1], dtype=np.float64)
    t = np.asarray(series.non_relative_time_s[: end + 1], dtype=np.float64)
    rest = np.flatnonzero(np.abs(i) <= 0.05)
    anchor = int(rest[-1]) if rest.size else 0
    # Do not jump a logging gap: the anchor must be in the same contiguous record.
    if anchor < end and t[anchor + 1 : end + 1].size:
        gaps = np.diff(t[anchor : end + 1])
        if np.any(gaps > 11.0):
            anchor = int(anchor + 1 + np.flatnonzero(gaps > 11.0)[-1])
    soc0 = float(np.clip(ocv.soc_from_voltage(v[anchor]), 0.0, 1.0))
    soc = np.empty(end - anchor + 1, dtype=np.float64)
    soc[0] = soc0
    if soc.size > 1:
        dt = np.diff(t[anchor : end + 1])
        dt = np.clip(dt, 0.0, 11.0)
        soc[1:] = soc0 - np.cumsum(i[anchor + 1 : end + 1] * dt) / q_as
    return np.clip(soc, 0.0, 1.0)


def _predict(trainer: TwinTrainer, state, action):
    trainer.model.eval()
    with torch.no_grad():
        out = trainer.model.forward_author(
            state.unsqueeze(0).to(trainer.device),
            action.unsqueeze(0).to(trainer.device),
        )
    return out[0, :, 0].cpu().numpy(), out[0, :, 1].cpu().numpy()


def _pick(cell: str, rel_age: float, mape_target: float, trainer, series, dataset):
    ages = series.age
    cs = dataset.chunk_size
    candidates = []
    for idx in range(len(dataset)):
        start = idx * cs
        age = float(ages[start])
        if abs(age - rel_age) > 0.0015:
            continue
        state, action, nxt = dataset[idx]
        v_hat, t_hat = _predict(trainer, state, action)
        v_act = nxt[:, 0].numpy()
        i_act = action.squeeze(-1).numpy()
        st = BURN_IN
        if float(np.mean(i_act[st:])) > -0.3:
            continue
        if float(v_act[-1] - v_act[st]) <= 0.0:
            continue
        mape_v = _mape(v_hat[st:], v_act[st:])
        candidates.append((abs(mape_v - mape_target), mape_v, idx))
    if not candidates:
        raise RuntimeError(f"no charging window for {cell} at age {rel_age}")
    candidates.sort()
    return candidates[0]


def _window(cell, rel_age, mape_target, trainer, series, dataset, thermal, ocv):
    _, mape_v, idx = _pick(cell, rel_age, mape_target, trainer, series, dataset)
    cs = dataset.chunk_size
    start = idx * cs
    end = start + cs  # last predicted sample is inclusive index start+cs
    state, action, nxt = dataset[idx]
    v_hat, t_twin = _predict(trainer, state, action)
    v_act = nxt[:, 0].numpy()
    t_act = nxt[:, 1].numpy()
    i_act = action.squeeze(-1).numpy()
    time = series.non_relative_time_s[start : end + 1]
    t_min = (time - time[0]) / 60.0
    dt = float(np.median(np.diff(time)))
    q_as = available_capacity_as(cell, rel_age)
    soc_through = _soc_from_rest(series, ocv, q_as, end)
    soc = soc_through[-(cs):]
    u_ocv = np.asarray(ocv.voltage_from_soc(soc), dtype=np.float64)
    t0 = float(series.temperature_c[start])
    # Ambient is the cell's fitted rest temperature, not this window's T0.
    import json
    blob = json.loads((PKG / "thermal_params.json").read_text())
    t_env = float(blob["cells"][cell]["t_env_c_median"])
    t_lumped = thermal.rollout(t0, t_env, i_act, v_act, u_ocv, soc, dt_s=dt)
    st = BURN_IN
    return {
        "cell": cell,
        "rel_age": float(series.age[start]),
        "mape_v": mape_v,
        "mape_t": _mape(t_lumped[st:], t_act[st:]),
        "mape_t_twin": _mape(t_twin[st:], t_act[st:]),
        "t_axis": t_min[1:][st:],
        "v_act": v_act[st:],
        "v_hat": v_hat[st:],
        "t_act": t_act[st:],
        "t_lumped": t_lumped[st:],
        "t_twin": t_twin[st:],
        "i_mean": float(np.mean(i_act[st:])),
        "t0": t0,
        "t_env": t_env,
        "dt": dt,
        "dT_meas": float(t_act[-1] - t_act[st]),
        "dT_lumped": float(t_lumped[-1] - t_lumped[st]),
        "dT_twin": float(t_twin[-1] - t_twin[st]),
    }


def main() -> None:
    cache = {}
    rows = []
    for cell, age, mape in TARGETS:
        if cell not in cache:
            print(f"loading {cell}", flush=True)
            series = load_author_stitched_series(MATLAB_DIR, cell, decimation=1)
            dataset = AuthorChunkDataset(series, chunk_size=150)
            trainer = TwinTrainer.load(CHECKPOINTS[cell], device="cpu")
            thermal = load_thermal_model(cell)
            ocv = load_ocv(cell)
            cache[cell] = (series, dataset, trainer, thermal, ocv)
        series, dataset, trainer, thermal, ocv = cache[cell]
        print(f"  window {cell} age {age}", flush=True)
        rows.append(_window(cell, age, mape, trainer, series, dataset, thermal, ocv))

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.2), sharex="col")
    for col, w in enumerate(rows):
        ax = axes[0, col]
        ax.plot(w["t_axis"], _smooth(w["v_act"]), color=GREY, ls="--", lw=2.0, label="Measured")
        ax.plot(w["t_axis"], _smooth(w["v_hat"]), color=ACCENT, lw=2.2, label="Digital twin")
        ax.set_title(
            f"{w['cell']}\nRelative age = {w['rel_age']:.3f}\nVoltage MAPE = {w['mape_v']:.2f}%",
            fontsize=11,
        )
        if col == 0:
            ax.set_ylabel("Voltage (V)")
            ax.legend(fontsize=8, loc="lower right")

        ax = axes[1, col]
        ax.plot(w["t_axis"], _smooth(w["t_act"]), color=GREY, ls="--", lw=2.0, label="Measured")
        ax.plot(w["t_axis"], _smooth(w["t_lumped"]), color=THERM, lw=2.2, label="Lumped thermal model")
        ax.plot(w["t_axis"], _smooth(w["t_twin"]), color=ACCENT, ls=":", lw=1.6, label="Twin temperature head")
        ax.set_title(f"Thermal MAPE = {w['mape_t']:.2f}%", fontsize=11)
        ax.set_xlabel("Time (min)")
        if col == 0:
            ax.set_ylabel("Temperature (°C)")
            ax.legend(fontsize=8, loc="best")
        print(
            f"{w['cell']} age {w['rel_age']:.3f}  V MAPE {w['mape_v']:.3f}%  "
            f"I {w['i_mean']:.2f} A  dT meas {w['dT_meas']:+.3f}  "
            f"lumped {w['dT_lumped']:+.3f}  twin {w['dT_twin']:+.3f}  "
            f"T MAPE lumped {w['mape_t']:.3f}% twin {w['mape_t_twin']:.3f}%  "
            f"T0 {w['t0']:.2f} Tenv {w['t_env']:.2f}",
            flush=True,
        )

    fig.suptitle(
        "Same NASA windows as the voltage figure. Temperature uses the lumped model "
        "(measured current and voltage); the dotted line is the twin temperature head.",
        fontsize=11,
    )
    fig.tight_layout()
    out = PKG / "thermal_validation_RW9_RW11.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
