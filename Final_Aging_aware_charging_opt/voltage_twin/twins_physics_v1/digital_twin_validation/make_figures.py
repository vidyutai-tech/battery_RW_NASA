"""Held-out validation figures for the saved physics-informed twins.

Loads the existing checkpoints only. Nothing is trained and no twin code is
modified. Voltage is the phase-2 physics-informed twin. Temperature is the
lumped model plus the thermal residual twin, driven by that predicted voltage.

MAPE is the mean absolute percentage error on the raw 1 s samples that are
plotted. The lines on the figure are lightly smoothed for display only.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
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
N = 149  # one causal window: anchor + 149 new samples (~2.5 min)
STRIDE = 60
AGE_EARLY = 0.295
AGE_LATE = 0.558
BATCH = 48
GREY = "#6B7280"
BLUE = "#2563EB"
ORANGE = "#E07A3D"


def rest_table(tl, min_s: int = 1800):
    """End index and tail temperature of every rest of at least 30 min."""
    i = np.asarray(tl["i"])
    temp = np.asarray(tl["temp"])
    rest = np.abs(i) <= 0.05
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
    k = int(np.searchsorted(ends, int(anchor), side="right")) - 1
    if k < 0:
        return float(fallback)
    return float(tails[k])


def mape(pred, ref) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    return float(np.mean(np.abs(pred - ref) / (np.abs(ref) + 1e-8)) * 100.0)


def smooth(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    n = arr.size
    if n < 5:
        return arr
    wl = min(11, n if n % 2 else n - 1)
    wl = max(wl, 5)
    return savgol_filter(arr, window_length=wl, polyorder=min(3, wl - 2))


@torch.no_grad()
def predict_window(model, phys, w):
    """Voltage, SOC and OCV on the samples after the anchor. One forward pass."""
    age, q, cur = w["age"], w["q"], w["cur"]
    x0, soc0 = phys.anchor(age, q, w["v0"], w["warm"])
    win = torch.cat([w["i0"][:, None], cur], 1)
    x, soc = model(phys, age, q, soc0, x0, win)
    v = phys.terminal_voltage(age, soc, cur, x)
    u = phys.ocv(soc)
    return v, soc, u


def candidate_anchors(rows):
    out = []
    for r in rows:
        if r["split"] != "test":
            continue
        if r["kind"] not in ("pulsed", "refcharge", "rw"):
            continue
        last = int(r["j0"]) + int(r["n"]) - N
        if last < int(r["j0"]):
            continue
        for a in range(int(r["j0"]), last + 1, STRIDE):
            out.append((a, r["kind"]))
    return out


def keep_mask(tl, anchors):
    """Steady charge with a visible voltage rise, same shape as the old figure."""
    keep = []
    for a, kind in anchors:
        i = tl["i"][a + 1 : a + 1 + N]
        v = tl["v"][a + 1 : a + 1 + N]
        if not np.isfinite(i).all() or not np.isfinite(v).all():
            keep.append(False)
            continue
        charging = float(np.mean(i < -0.3)) >= 0.85 and float(np.mean(i)) < -0.8
        rising = float(v[-1] - v[0]) >= 0.015
        keep.append(bool(charging and rising))
    return np.asarray(keep, dtype=bool)


def score_cell(cell, device):
    print(f"loading {cell}", flush=True)
    tl = cell_timeline(cell)
    rows = session_rows(cell)
    model, phys, _ = load_twin_physics(TWIN_DIR / f"pi_twin_{cell}.pt", device, cell)
    thermal = load_thermal_model(cell)
    therm_net = load_model(THERM_DIR / f"thermal_tl_{cell}.pt", device)
    blob = json.loads((PKG / "temperature_twin" / "thermal_params.json").read_text())
    t_env = float(blob["cells"][cell]["t_env_c_median"])
    rest_ends, rest_tails = rest_table(tl)

    anchors = candidate_anchors(rows)
    mask = keep_mask(tl, anchors)
    chosen = [anchors[k] for k in np.flatnonzero(mask)]
    print(f"  {cell}: {len(chosen)} held-out charging windows", flush=True)

    records = []
    for b0 in range(0, len(chosen), BATCH):
        batch = chosen[b0 : b0 + BATCH]
        idx = [a for a, _ in batch]
        w = window_tensors(tl, idx, N, device)
        v_hat, soc, u_ocv = predict_window(model, phys, w)
        v_hat = v_hat.double().cpu().numpy()
        soc_np = soc.double().cpu().numpy()
        u_np = u_ocv.double().cpu().numpy()
        v_act = w["y"].double().cpu().numpy()
        t_act = w["temp"].double().cpu().numpy()
        i_act = w["cur"].double().cpu().numpy()
        ages = w["age"].double().cpu().numpy()
        t0s = w["t0"].double().cpu().numpy()
        for j, (_, kind) in enumerate(batch):
            t_env_w = ambient_before(rest_ends, rest_tails, int(idx[j]), t_env)
            t_phys, t_hat = predict_session(
                therm_net, i_act[j], v_hat[j], u_np[j], soc_np[j],
                float(t0s[j]), t_env_w, float(ages[j]), thermal, device,
            )
            records.append({
                "anchor": int(idx[j]),
                "kind": kind,
                "age": float(ages[j]),
                "age_key": round(float(ages[j]), 3),
                "mape_v": mape(v_hat[j], v_act[j]),
                "mape_t": mape(t_hat, t_act[j]),
                "mae_v_mv": float(np.mean(np.abs(v_hat[j] - v_act[j])) * 1e3),
                "mae_t_c": float(np.mean(np.abs(t_hat - t_act[j]))),
                "i_mean": float(np.mean(i_act[j])),
                "v_act": v_act[j],
                "v_hat": v_hat[j],
                "t_act": t_act[j],
                "t_hat": np.asarray(t_hat, dtype=np.float64),
                "t_min": np.arange(N, dtype=np.float64) / 60.0,
            })
        print(f"  {cell}: {min(b0 + BATCH, len(chosen))}/{len(chosen)}", flush=True)
    return records, t_env


def pick_pair(records):
    by_age = defaultdict(list)
    for r in records:
        by_age[r["age_key"]].append(r)
    ages = sorted(by_age)
    best = None
    for a in ages:
        for b in ages:
            if b < a + 0.10:
                continue
            cost = abs(a - AGE_EARLY) + abs(b - AGE_LATE)
            if best is None or cost < best[0]:
                best = (cost, a, b)
    if best is None:
        raise RuntimeError("not enough distinct test ages")

    def median_window(age_key):
        recs = by_age[age_key]
        pref = [r for r in recs if r["kind"] in ("pulsed", "refcharge")]
        use = pref if len(pref) >= 3 else recs
        use = sorted(use, key=lambda r: r["mape_v"])
        return use[len(use) // 2], len(use)

    early, n_early = median_window(best[1])
    late, n_late = median_window(best[2])
    return early, late, n_early, n_late


def _ylim(a, b, min_span: float):
    """Open the scale so a small offset is a small fraction of the axis."""
    lo = min(float(np.min(a)), float(np.min(b)))
    hi = max(float(np.max(a)), float(np.max(b)))
    mid = 0.5 * (lo + hi)
    span = max(hi - lo + 0.08 * min_span, min_span)
    return mid - 0.5 * span, mid + 0.5 * span


def plot_cell(cell, early, late, path):
    # Wide, short panels: longer time axis, coarser voltage and temperature scales.
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 6.2), sharex="col")
    for col, w in enumerate((early, late)):
        t = w["t_min"]
        ax = axes[0, col]
        ax.plot(t, smooth(w["v_act"]), color=GREY, ls="--", lw=2.2, label="Measured")
        ax.plot(t, smooth(w["v_hat"]), color=BLUE, lw=2.2, label="Digital Twin predicted")
        ax.set_title(
            f"Relative age = {w['age']:.3f}\nVoltage MAPE = {w['mape_v']:.2f}%",
            fontsize=14, fontweight="bold",
        )
        ax.set_ylim(*_ylim(w["v_act"], w["v_hat"], 0.60))
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
        ax.set_box_aspect(0.38)
        ax.grid(True, color="#E5E7EB")
        ax.tick_params(labelsize=11)
        if col == 0:
            ax.set_ylabel("Voltage (V)", fontsize=13)
            ax.legend(fontsize=10, loc="lower right", framealpha=0.92)

        ax = axes[1, col]
        ax.plot(t, smooth(w["t_act"]), color=GREY, ls="--", lw=2.2, label="Measured")
        ax.plot(t, smooth(w["t_hat"]), color=ORANGE, lw=2.2, label="Digital Twin predicted")
        ax.set_title(f"Temperature MAPE = {w['mape_t']:.2f}%", fontsize=14, fontweight="bold")
        ax.set_ylim(*_ylim(w["t_act"], w["t_hat"], 2.5))
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.5))
        ax.set_box_aspect(0.38)
        ax.set_xlabel("Time (min)", fontsize=13)
        ax.grid(True, color="#E5E7EB")
        ax.tick_params(labelsize=11)
        if col == 0:
            ax.set_ylabel("Temperature (°C)", fontsize=13)
            ax.legend(fontsize=10, loc="best", framealpha=0.92)

    fig.suptitle(
        f"{cell}  ·  held-out test  ·  MAPE on raw 1 s samples (lines smoothed for display)",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def pack(cell, w, t_env, n_at_age):
    return {
        "cell": cell,
        "split": "test",
        "anchor_index": w["anchor"],
        "session_kind": w["kind"],
        "relative_age": w["age"],
        "n_windows_at_this_age": n_at_age,
        "window_s": N,
        "i_mean_a": w["i_mean"],
        "t_env_c": t_env,
        "voltage_mape_pct": w["mape_v"],
        "temperature_mape_pct": w["mape_t"],
        "voltage_mae_mv": w["mae_v_mv"],
        "temperature_mae_c": w["mae_t_c"],
    }


def main():
    device = torch.device("cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "voltage_model": "twins_physics_v1/pi_twin_*.pt (phase 2, not retrained)",
        "temperature_model": "lumped thermal + twins_thermal_tl_v1/thermal_tl_*.pt",
        "temperature_driven_by": "predicted voltage and Coulomb-counted SOC",
        "split": "test (session block j % 4 == 1)",
        "window": "149 s after the anchor (one causal twin window)",
        "selection": (
            "steady charge (mean I < -0.8 A, at least 85% of samples below -0.3 A, "
            "voltage rise >= 15 mV). Two ages closest to 0.295 and 0.558 and at least "
            "0.10 apart. The plotted window is the median voltage-MAPE window at that age, "
            "not the best window."
        ),
        "mape": "mean(|pred-meas|/|meas|) * 100 on the raw samples. Display smoothing is not in the MAPE.",
        "cells": {},
    }
    for cell in CELLS:
        records, t_env = score_cell(cell, device)
        early, late, n_early, n_late = pick_pair(records)
        path = OUT / f"{cell}_test_validation.png"
        plot_cell(cell, early, late, path)
        v_mapes = np.array([r["mape_v"] for r in records])
        t_mapes = np.array([r["mape_t"] for r in records])
        summary["cells"][cell] = {
            "n_test_charging_windows": len(records),
            "all_windows_voltage_mape_pct": {
                "median": float(np.median(v_mapes)),
                "mean": float(np.mean(v_mapes)),
            },
            "all_windows_temperature_mape_pct": {
                "median": float(np.median(t_mapes)),
                "mean": float(np.mean(t_mapes)),
            },
            "plotted": [
                pack(cell, early, t_env, n_early),
                pack(cell, late, t_env, n_late),
            ],
            "figure": str(path),
        }
        print(
            f"{cell} plotted ages {early['age']:.3f} / {late['age']:.3f}  "
            f"V MAPE {early['mape_v']:.3f}% / {late['mape_v']:.3f}%  "
            f"T MAPE {early['mape_t']:.3f}% / {late['mape_t']:.3f}%  "
            f"V MAE {early['mae_v_mv']:.1f} / {late['mae_v_mv']:.1f} mV  "
            f"T MAE {early['mae_t_c']:.3f} / {late['mae_t_c']:.3f} C  "
            f"pool median V {np.median(v_mapes):.3f}% T {np.median(t_mapes):.3f}%",
            flush=True,
        )
        # drop arrays before the next cell
        del records
    (OUT / "mape_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
