"""Full held-out reference charges for the saved twins.

No training. Voltage is the phase-2 physics-informed twin, closed loop over
the whole session. Temperature is the lumped model plus the thermal residual
twin, driven by that predicted voltage. MAPE is on the raw 1 s samples.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import savgol_filter

PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG))

from temperature_twin.thermal import load_thermal_model  # noqa: E402
from temperature_twin.thermal_transformer import load_model, predict_session  # noqa: E402
from voltage_twin.twin_physics import load_twin_physics  # noqa: E402
from voltage_twin.voltage_physics import cell_timeline, session_rows, window_tensors  # noqa: E402

OUT = Path(__file__).resolve().parent
TWIN_DIR = Path(__file__).resolve().parents[1]
THERM_DIR = PKG / "temperature_twin" / "twins_thermal_tl_v1"
CELLS = ("RW9", "RW10", "RW11", "RW12")
GREY = "#6B7280"
BLUE = "#2563EB"
ORANGE = "#E07A3D"
CHARGE_A = -0.05  # same charging mask as the twin error pools
REST_A = 0.05
MIN_REST_S = 1800


def mape(pred, ref) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    return float(np.mean(np.abs(pred - ref) / (np.abs(ref) + 1e-8)) * 100.0)


def smooth(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    n = arr.size
    if n < 5:
        return arr
    wl = min(61, n if n % 2 else n - 1)
    wl = max(wl, 5)
    return savgol_filter(arr, window_length=wl, polyorder=min(3, wl - 2))


@torch.no_grad()
def rollout(model, phys, w):
    """Closed-loop voltage, SOC and OCV for every sample after the anchor."""
    age, q, cur = w["age"], w["q"], w["cur"]
    x0, soc0 = phys.anchor(age, q, w["v0"], w["warm"])
    last_i = w["i0"]
    step = model.seq_len - 1
    vs, socs, us = [], [], []
    n_tot = cur.shape[1]
    for s in range(0, n_tot, step):
        piece = cur[:, s:s + step]
        n = piece.shape[1]
        win = torch.cat([last_i[:, None], piece, piece[:, -1:].expand(-1, step - n)], 1)
        x, soc = model(phys, age, q, soc0, x0, win)
        x, soc = x[:, :n], soc[:, :n]
        vs.append(phys.terminal_voltage(age, soc, piece, x))
        socs.append(soc)
        us.append(phys.ocv(soc))
        x0, soc0, last_i = x[:, -1], soc[:, -1], piece[:, -1]
    return torch.cat(vs, 1), torch.cat(socs, 1), torch.cat(us, 1)


def rest_table(tl, min_s: int = MIN_REST_S):
    """End index and tail temperature of every rest of at least 30 min."""
    rest = np.abs(np.asarray(tl["i"])) <= REST_A
    temp = np.asarray(tl["temp"])
    d = np.diff(np.concatenate([[0], rest.view(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    ok = (ends - starts) >= min_s
    starts, ends = starts[ok], ends[ok]
    tails = np.array(
        [float(np.mean(temp[max(int(s), int(e) - 300):int(e)])) for s, e in zip(starts, ends)],
        dtype=np.float64,
    )
    return ends.astype(np.int64), tails


def ambient_before(ends, tails, anchor: int, fallback: float) -> float:
    """Temperature at the end of the last long rest before ``anchor``."""
    k = int(np.searchsorted(ends, int(anchor), side="right")) - 1
    if k < 0:
        return float(fallback)
    return float(tails[k])


def score_session(model, phys, thermal, therm_net, tl, anchor, n, t_env, device):
    w = window_tensors(tl, [anchor], n, device)
    v_hat, soc, u = rollout(model, phys, w)
    v_hat = v_hat[0].double().cpu().numpy()
    soc = soc[0].double().cpu().numpy()
    u = u[0].double().cpu().numpy()
    i_act = w["cur"][0].double().cpu().numpy()
    v_act = w["y"][0].double().cpu().numpy()
    t_act = w["temp"][0].double().cpu().numpy()
    _, t_hat = predict_session(
        therm_net, i_act, v_hat, u, soc,
        float(w["t0"][0]), t_env, float(w["age"][0]), thermal, device,
    )
    t_hat = np.asarray(t_hat, dtype=np.float64)
    charging = i_act < CHARGE_A
    return {
        "anchor": int(anchor),
        "n": int(n),
        "t_env_c": float(t_env),
        "age": float(w["age"][0]),
        "minutes": n / 60.0,
        "v_act": v_act,
        "v_hat": v_hat,
        "t_act": t_act,
        "t_hat": t_hat,
        "t_min": np.arange(n, dtype=np.float64) / 60.0,
        "mape_v": mape(v_hat, v_act),
        "mape_t": mape(t_hat, t_act),
        "mape_v_charge": mape(v_hat[charging], v_act[charging]),
        "mape_t_charge": mape(t_hat[charging], t_act[charging]),
        "mae_v_mv": float(np.mean(np.abs(v_hat - v_act)) * 1e3),
        "mae_t_c": float(np.mean(np.abs(t_hat - t_act))),
        "n_charge": int(charging.sum()),
        "_abs_frac_v": np.abs(v_hat - v_act) / (np.abs(v_act) + 1e-8),
        "_abs_frac_t": np.abs(t_hat - t_act) / (np.abs(t_act) + 1e-8),
        "_charging": charging,
    }


def plot_cell(cell, early, late, pooled, path):
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 6.4), sharex="col")
    for col, w in enumerate((early, late)):
        t = w["t_min"]
        ax = axes[0, col]
        ax.plot(t, smooth(w["v_act"]), color=GREY, ls="--", lw=1.8, label="Measured")
        ax.plot(t, smooth(w["v_hat"]), color=BLUE, lw=1.8, label="Digital Twin predicted")
        ax.set_title(
            f"Entire reference charge\nRelative age at start = {w['age']:.3f}\n"
            f"Voltage MAPE = {w['mape_v']:.2f}%",
            fontsize=13, fontweight="bold",
        )
        ax.grid(True, color="#E5E7EB")
        ax.tick_params(labelsize=11)
        if col == 0:
            ax.set_ylabel("Voltage (V)", fontsize=13)
            ax.legend(fontsize=10, loc="lower right", framealpha=0.92)

        ax = axes[1, col]
        ax.plot(t, smooth(w["t_act"]), color=GREY, ls="--", lw=1.8, label="Measured")
        ax.plot(t, smooth(w["t_hat"]), color=ORANGE, lw=1.8, label="Digital Twin predicted")
        ax.set_title(f"Temperature MAPE = {w['mape_t']:.2f}%", fontsize=13, fontweight="bold")
        ax.set_xlabel("Time from start of charge (min)", fontsize=12)
        ax.grid(True, color="#E5E7EB")
        ax.tick_params(labelsize=11)
        if col == 0:
            ax.set_ylabel("Temperature (°C)", fontsize=13)
            ax.legend(fontsize=10, loc="best", framealpha=0.92)

    fig.suptitle(
        f"{cell}  ·  all {pooled['n_sessions']} held-out reference charges  ·  "
        f"ambient = preceding rest  ·  "
        f"pooled voltage MAPE {pooled['mape_v']:.2f}%  ·  "
        f"pooled temperature MAPE {pooled['mape_t']:.2f}%",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _public(w):
    return {k: v for k, v in w.items() if not k.startswith("_") and k not in ("v_act", "v_hat", "t_act", "t_hat", "t_min")}


def main():
    device = torch.device("cpu")
    blob = json.loads((PKG / "temperature_twin" / "thermal_params.json").read_text())
    summary = {
        "what": "full held-out reference-charge sessions, not short age windows",
        "ambient": "temperature at the end of the last rest of at least 30 min before the charge",
        "mape": "mean(|pred-meas|/|meas|)*100 on every raw 1 s sample of the session",
        "cells": {},
    }
    for cell in CELLS:
        print(f"loading {cell}", flush=True)
        tl = cell_timeline(cell)
        model, phys, _ = load_twin_physics(TWIN_DIR / f"pi_twin_{cell}.pt", device, cell)
        thermal = load_thermal_model(cell)
        therm_net = load_model(THERM_DIR / f"thermal_tl_{cell}.pt", device)
        t_fallback = float(blob["cells"][cell]["t_env_c_median"])
        rest_ends, rest_tails = rest_table(tl)
        sessions = sorted(
            [r for r in session_rows(cell) if r["split"] == "test" and r["kind"] == "refcharge"],
            key=lambda r: r["j0"],
        )
        acc_v = acc_t = 0.0
        n_all = 0
        plotted = []
        for k, r in enumerate(sessions):
            t_env = ambient_before(rest_ends, rest_tails, r["j0"], t_fallback)
            row = score_session(model, phys, thermal, therm_net, tl, r["j0"], r["n"], t_env, device)
            acc_v += float(np.sum(row["_abs_frac_v"]))
            acc_t += float(np.sum(row["_abs_frac_t"]))
            n_all += row["n"]
            if k == 0 or k == len(sessions) - 1:
                plotted.append(row)
            else:
                del row
            print(f"  {cell} session {k + 1}/{len(sessions)}", flush=True)
        pooled = {"n_sessions": len(sessions), "n_samples": n_all,
                  "mape_v": 100.0 * acc_v / n_all, "mape_t": 100.0 * acc_t / n_all}
        path = OUT / f"{cell}_full_reference_charge.png"
        plot_cell(cell, plotted[0], plotted[1], pooled, path)
        summary["cells"][cell] = {
            "figure": str(path),
            "pooled_over_all_test_reference_charges": pooled,
            "plotted_entire_sessions": [_public(w) for w in plotted],
        }
        print(
            f"{cell} pooled V {pooled['mape_v']:.3f}% T {pooled['mape_t']:.3f}%  "
            f"plotted {plotted[0]['age']:.3f}/{plotted[1]['age']:.3f}  "
            f"V {plotted[0]['mape_v']:.3f}/{plotted[1]['mape_v']:.3f}  "
            f"T {plotted[0]['mape_t']:.3f}/{plotted[1]['mape_t']:.3f}",
            flush=True,
        )
    (OUT / "full_charge_mape.json").write_text(json.dumps(summary, indent=2))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
