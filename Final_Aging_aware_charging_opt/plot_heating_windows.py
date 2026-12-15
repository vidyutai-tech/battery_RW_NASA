"""One charging window per cell where measured temperature rises.

Same layout as thermal_validation_RW9_RW11.png: voltage is the digital twin,
temperature is the lumped model, and the dotted line is the twin temperature head.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG))

from config import TRANSFORMER_CHECKPOINTS as CHECKPOINTS, MATLAB_DIR  # noqa: E402
from plot_thermal_windows import (  # noqa: E402
    ACCENT,
    BURN_IN,
    GREY,
    THERM,
    _mape,
    _predict,
    _smooth,
)
from rw_transfer.data.author_loader import load_author_stitched_series  # noqa: E402
from rw_transfer.training.twin_trainer import TwinTrainer  # noqa: E402
from thermal import available_capacity_as, load_thermal_model  # noqa: E402
from twin import load_ocv  # noqa: E402

CELLS = ["RW9", "RW10", "RW11", "RW12"]
CHUNK = 150
STRIDE = 50


def _candidates(series) -> list:
    i_all = np.asarray(series.current_a, dtype=np.float64)
    v_all = np.asarray(series.voltage_v, dtype=np.float64)
    T_all = np.asarray(series.temperature_c, dtype=np.float64)
    t_all = np.asarray(series.non_relative_time_s, dtype=np.float64)
    age = np.asarray(series.age, dtype=np.float64)
    n = i_all.size
    found = []
    for start in range(0, n - CHUNK - 1, STRIDE):
        sl = slice(start + 1, start + 1 + CHUNK)
        i = i_all[sl]
        v = v_all[sl]
        T = T_all[sl]
        tt = t_all[start : start + 1 + CHUNK]
        dt = np.diff(tt)
        if dt.size < 2 or np.median(dt) < 0.5 or np.median(dt) > 2.0 or np.max(dt) > 5.0:
            continue
        st = BURN_IN
        i_w, v_w, T_w = i[st:], v[st:], T[st:]
        if float(np.mean(i_w)) > -1.0:
            continue
        if float(np.mean(i_w < -0.5)) < 0.85:
            continue
        dV = float(v_w[-1] - v_w[0])
        dT = float(T_w[-1] - T_w[0])
        if dV <= 0.01 or dT < 0.4:
            continue
        mid = T_w[T_w.size // 2]
        if not (T_w[-1] > mid > T_w[0]):
            continue
        step = float(np.max(np.abs(np.diff(T_w))))
        if step > 0.6 * dT:
            continue
        found.append({
            "start": start,
            "rel_age": float(age[start]),
            "dT": dT,
            "dV": dV,
            "i_mean": float(np.mean(i_w)),
            "t0": float(T_all[start]),
            "score": dT * abs(float(np.mean(i_w))),
        })
    return found


def _soc_window(series, ocv, q_as: float, start: int, end: int) -> np.ndarray:
    """SOC at samples start+1 .. end, counted from the latest rest in this record."""
    i = np.asarray(series.current_a, dtype=np.float64)
    v = np.asarray(series.voltage_v, dtype=np.float64)
    t = np.asarray(series.non_relative_time_s, dtype=np.float64)
    anchor = start
    k = start
    while k > 0 and float(t[start] - t[k]) < 7200.0 and float(t[k] - t[k - 1]) <= 11.0:
        if abs(i[k]) <= 0.05:
            anchor = k
            break
        k -= 1
    soc0 = float(np.clip(ocv.soc_from_voltage(v[anchor]), 0.0, 1.0))
    soc = np.empty(end - anchor + 1, dtype=np.float64)
    soc[0] = soc0
    if soc.size > 1:
        dt = np.clip(np.diff(t[anchor : end + 1]), 0.0, 11.0)
        soc[1:] = soc0 - np.cumsum(i[anchor + 1 : end + 1] * dt) / q_as
    soc = np.clip(soc, 0.0, 1.0)
    return soc[(start + 1) - anchor : (end + 1) - anchor]


def _build(cell: str, start: int, series, trainer, thermal, ocv) -> dict:
    cs = CHUNK
    end = start + cs
    state_age = float(series.age[start])
    v0 = float(series.voltage_v[start])
    t0_state = float(series.temperature_c[start])
    import torch
    state = torch.tensor([state_age, v0, t0_state], dtype=torch.float32)
    action = torch.tensor(series.current_a[start + 1 : end + 1], dtype=torch.float32).unsqueeze(1)
    v_hat, t_twin = _predict(trainer, state, action)
    v_act = np.asarray(series.voltage_v[start + 1 : end + 1], dtype=np.float64)
    t_act = np.asarray(series.temperature_c[start + 1 : end + 1], dtype=np.float64)
    i_act = np.asarray(series.current_a[start + 1 : end + 1], dtype=np.float64)
    time = np.asarray(series.non_relative_time_s[start : end + 1], dtype=np.float64)
    t_min = (time - time[0]) / 60.0
    dt = float(np.median(np.diff(time)))
    q_as = available_capacity_as(cell, state_age)
    soc = _soc_window(series, ocv, q_as, start, end)
    u_ocv = np.asarray(ocv.voltage_from_soc(soc), dtype=np.float64)
    blob = json.loads((PKG / "thermal_params.json").read_text())
    t_env = float(blob["cells"][cell]["t_env_c_median"])
    t_lumped = thermal.rollout(t0_state, t_env, i_act, v_act, u_ocv, soc, dt_s=dt)
    st = BURN_IN
    return {
        "cell": cell,
        "rel_age": state_age,
        "mape_v": _mape(v_hat[st:], v_act[st:]),
        "mape_t": _mape(t_lumped[st:], t_act[st:]),
        "mape_t_twin": _mape(t_twin[st:], t_act[st:]),
        "t_axis": t_min[1:][st:],
        "v_act": v_act[st:],
        "v_hat": v_hat[st:],
        "t_act": t_act[st:],
        "t_lumped": t_lumped[st:],
        "t_twin": t_twin[st:],
        "i_mean": float(np.mean(i_act[st:])),
        "t0": t0_state,
        "t_env": t_env,
        "dT_meas": float(t_act[-1] - t_act[st]),
        "dT_lumped": float(t_lumped[-1] - t_lumped[st]),
        "dT_twin": float(t_twin[-1] - t_twin[st]),
        "dV": float(v_act[-1] - v_act[st]),
    }


def main() -> None:
    chosen = []
    for cell in CELLS:
        print(f"scanning {cell}", flush=True)
        series = load_author_stitched_series(MATLAB_DIR, cell, decimation=1)
        hits = _candidates(series)
        if not hits:
            raise RuntimeError(f"no heating charge window for {cell}")
        hits.sort(key=lambda r: r["score"], reverse=True)
        pick = hits[len(hits) // 5] if len(hits) > 10 else hits[0]
        print(
            f"  {len(hits)} windows with rising T on charge; "
            f"using age {pick['rel_age']:.3f}  dT {pick['dT']:+.2f} °C  "
            f"I {pick['i_mean']:.2f} A",
            flush=True,
        )
        trainer = TwinTrainer.load(CHECKPOINTS[cell], device="cpu")
        thermal = load_thermal_model(cell)
        ocv = load_ocv(cell)
        chosen.append(_build(cell, pick["start"], series, trainer, thermal, ocv))
        del series, trainer

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.2), sharex="col")
    for col, w in enumerate(chosen):
        ax = axes[0, col]
        ax.plot(w["t_axis"], _smooth(w["v_act"]), color=GREY, ls="--", lw=2.0, label="Measured")
        ax.plot(w["t_axis"], _smooth(w["v_hat"]), color=ACCENT, lw=2.2, label="Digital twin")
        ax.set_title(
            f"{w['cell']}\nRelative age = {w['rel_age']:.3f}\n"
            f"Voltage MAPE = {w['mape_v']:.2f}%\nI = {w['i_mean']:.2f} A",
            fontsize=11,
        )
        if col == 0:
            ax.set_ylabel("Voltage (V)")
            ax.legend(fontsize=8, loc="best")

        ax = axes[1, col]
        ax.plot(w["t_axis"], _smooth(w["t_act"]), color=GREY, ls="--", lw=2.0, label="Measured")
        ax.plot(w["t_axis"], _smooth(w["t_lumped"]), color=THERM, lw=2.2, label="Lumped thermal model")
        ax.plot(w["t_axis"], _smooth(w["t_twin"]), color=ACCENT, ls=":", lw=1.6, label="Twin temperature head")
        ax.set_title(
            f"Measured ΔT = {w['dT_meas']:+.2f} °C\nThermal MAPE = {w['mape_t']:.2f}%",
            fontsize=11,
        )
        ax.set_xlabel("Time (min)")
        if col == 0:
            ax.set_ylabel("Temperature (°C)")
            ax.legend(fontsize=8, loc="best")
        print(
            f"{w['cell']} age {w['rel_age']:.3f}  I {w['i_mean']:.2f} A  "
            f"dV {w['dV']:+.3f} V  dT meas {w['dT_meas']:+.3f}  "
            f"lumped {w['dT_lumped']:+.3f}  twin {w['dT_twin']:+.3f}  "
            f"V MAPE {w['mape_v']:.3f}%  T MAPE lumped {w['mape_t']:.3f}% "
            f"twin {w['mape_t_twin']:.3f}%",
            flush=True,
        )

    fig.suptitle(
        "Charging windows where measured temperature rises. "
        "Brown is the lumped thermal model; dotted blue is the twin temperature head.",
        fontsize=11,
    )
    fig.tight_layout()
    out = PKG / "thermal_validation_heating_all_cells.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
