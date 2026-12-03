"""Lumped electro-thermal model for the charging simulator.

All equation numbers refer to

    K. Xue, Q. Yuan, B. Zhang, X. Du, "Heat-generation–dissipation-decoupled
    battery thermal modeling across multiple cooling boundaries: A
    physics-constrained transfer learning framework", Journal of Energy
    Storage 180 (2026) 123989. https://doi.org/10.1016/j.est.2026.123989

    Eq. (1)   m·Cp·dT/dt = Φgen − Ψdiss                (lumped energy balance)
    Eq. (2)   Φgen = I·(Uocv − Vt) + I·T·∂Uocv/∂T      (Bernardi heat generation;
              originally D. Bernardi, E. Pawlikowski, J. Newman,
              J. Electrochem. Soc. 132 (1) (1985) 5 — the paper's ref. [14])
    Eq. (3)   Ψdiss = Keff·Asurf·(T − Tenv)            (equivalent dissipation)
    Eq. (1.7) ∂Uocv/∂T = b0 + b1·SOC + … + b4·SOC⁴    (Appendix B, entropic coeff.)
    Eq. (30), (31)  RMSE / MAE used to score the fit.

The paper's current sign is positive on discharge, which is also the NASA RW
sign, so ``I`` from the dataset and the simulator is used unchanged: on charge
I < 0 and Vt > Uocv, so the irreversible term I·(Uocv − Vt) stays ≥ 0.

Only two lumped quantities are identified per cell: the heat capacity
C_th = m·Cp [J/K] and the dissipation conductance G_th = Keff·Asurf [W/K]. Keff
is held constant (the paper's Eq. (5) makes it depend on the Rayleigh number;
with the few-kelvin rises seen here that dependence is not identifiable from
the NASA data). The NASA RW set has no OCV-vs-temperature test, so the paper's
Appendix-B route to ∂Uocv/∂T is not available. Instead the first two Eq. (1.7)
coefficients (b0 + b1·SOC) are fitted from the temperature data. They are an
*effective* coefficient: besides entropic heat they also absorb OCV-curve and
hysteresis error, because those enter Eq. (2) the same way (∝ I).

Eq. (1) is integrated with a zero-order hold on Φgen over each 1 s sample,
i.e. the exact solution of Eq. (1) for constant Φgen within the step.

Run ``python thermal.py`` to fit C_th and G_th on the NASA .mat files and
write ``thermal_params.json``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from config import CELLS, MATLAB_DIR, PACKAGE_DIR

THERMAL_PARAMS_JSON = PACKAGE_DIR / "thermal_params.json"
KELVIN = 273.15
PAPER_REF = (
    "K. Xue, Q. Yuan, B. Zhang, X. Du, J. Energy Storage 180 (2026) 123989, "
    "doi:10.1016/j.est.2026.123989"
)


@dataclass
class LumpedThermalParams:
    c_th_j_per_k: float          # m·Cp in Eq. (1)
    g_th_w_per_k: float          # Keff·Asurf in Eq. (3)
    entropic_poly_v_per_k: List[float] = field(default_factory=lambda: [0.0] * 5)  # b0..b4, Eq. (1.7)

    @property
    def tau_s(self) -> float:
        return self.c_th_j_per_k / self.g_th_w_per_k


class LumpedThermalModel:
    """Eq. (1)–(3) with Eq. (1.7) for the entropic coefficient."""

    def __init__(self, params: LumpedThermalParams):
        self.p = params

    def entropic_coeff(self, soc: np.ndarray) -> np.ndarray:
        """∂Uocv/∂T [V/K], Eq. (1.7)."""
        b = np.asarray(self.p.entropic_poly_v_per_k, dtype=np.float64)
        return np.polynomial.polynomial.polyval(np.asarray(soc, dtype=np.float64), b)

    @staticmethod
    def irreversible_heat(i_a, v_t, u_ocv) -> np.ndarray:
        """First term of Eq. (2), I·(Uocv − Vt), floored at 0 W.

        Appendix B, Eq. (1.5) writes this term as I²·R0, so it cannot be
        negative. A negative value only appears when the voltage fed in sits on
        the wrong side of the OCV (twin voltage error, OCV-curve or hysteresis
        offset), and is clipped so it cannot act as a heat sink.
        """
        i = np.asarray(i_a, dtype=np.float64)
        q = i * (np.asarray(u_ocv, dtype=np.float64) - np.asarray(v_t, dtype=np.float64))
        return np.maximum(q, 0.0)

    def heat_generation(self, i_a, v_t, u_ocv, t_c, soc) -> np.ndarray:
        """Φgen [W], Eq. (2). ``i_a`` positive on discharge (paper and NASA sign)."""
        i = np.asarray(i_a, dtype=np.float64)
        reversible = i * (np.asarray(t_c, dtype=np.float64) + KELVIN) * self.entropic_coeff(soc)
        return self.irreversible_heat(i, v_t, u_ocv) + reversible

    def rollout(
        self,
        t0_c: float,
        t_env_c: float,
        i_a: np.ndarray,
        v_t: np.ndarray,
        u_ocv: np.ndarray,
        soc: np.ndarray,
        dt_s: float = 1.0,
    ) -> np.ndarray:
        """Temperature after each sample, starting from ``t0_c``.

        Exact solution of Eq. (1) with Eq. (3) for Φgen held over ``dt_s``:
        T⁺ = Tenv + (T − Tenv)·e^(−dt/τ) + (Φgen/G)·(1 − e^(−dt/τ)), τ = C/G.
        """
        i = np.asarray(i_a, dtype=np.float64)
        n = i.size
        out = np.empty(n, dtype=np.float64)
        g = float(self.p.g_th_w_per_k)
        decay = float(np.exp(-float(dt_s) / self.p.tau_s))
        gain = (1.0 - decay) / g
        # Eq. (2) split into the part that does not depend on T and the factor on T [K]
        irreversible = self.irreversible_heat(i, v_t, u_ocv).tolist()
        reversible_per_k = (i * self.entropic_coeff(soc)).tolist()
        t = float(t0_c)
        for k in range(n):
            q = irreversible[k] + reversible_per_k[k] * (t + KELVIN)
            t = t_env_c + (t - t_env_c) * decay + q * gain
            out[k] = t
        return out


def load_thermal_model(cell: str, path: Path = THERMAL_PARAMS_JSON) -> LumpedThermalModel:
    blob = json.loads(Path(path).read_text())
    entry = blob["cells"][cell.upper()]["params"]
    return LumpedThermalModel(LumpedThermalParams(**entry))


# ── Calibration on the NASA RW .mat files ────────────────────────────────────


@dataclass
class Segment:
    cell: str
    start_time_s: float
    t_env_c: float               # end-of-rest temperature, taken as Tenv
    q_as: float                  # capacity from the latest reference discharge
    i_a: np.ndarray
    v_t: np.ndarray
    t_meas: np.ndarray
    soc: np.ndarray
    u_ocv: np.ndarray
    first_comment: str
    charge_from_rest: bool


def _reference_capacity_as(steps, upto_idx: int, fallback_as: float) -> float:
    for j in range(upto_idx, -1, -1):
        s = steps[j]
        if s.comment == "reference discharge" and s.time_s.size > 10:
            dt = np.diff(s.time_s, prepend=s.time_s[0])
            return float(np.sum(np.clip(s.current_a, 0.0, None) * dt))
    return fallback_as


def build_segments(
    cell: str,
    matlab_dir: Path = MATLAB_DIR,
    *,
    min_rest_s: float = 1800.0,
    max_len_s: int = 3600,
    max_rest_slope_c_per_min: float = 0.02,
    max_gap_s: float = 11.0,
    q_fallback_as: float = 2.2 * 3600.0,
) -> List[Segment]:
    """Windows that start at the end of a long rest (thermal and OCV equilibrium).

    The rest's last temperature is Tenv (Eq. 3) and T(0); the rest's last
    voltage gives SOC(0) through the cell's OCV curve. SOC is then Coulomb
    counted with the capacity of the latest reference discharge.
    """
    import sys

    sys.path.insert(0, str(PACKAGE_DIR.parent))
    from rw_transfer.data.mat_loader import load_cell_steps, mat_path_for_cell
    from twin import load_ocv

    ocv = load_ocv(cell)
    steps = load_cell_steps(mat_path_for_cell(matlab_dir, cell), step_mode="all")
    segs: List[Segment] = []
    for idx in range(1, len(steps)):
        prev, first = steps[idx - 1], steps[idx]
        if first.time_s.size < 2 or prev.time_s.size < 2:
            continue
        # Equilibrium anchor, case (a): a recorded rest of >= min_rest_s with a flat tail.
        anchor = None
        if (np.max(np.abs(prev.current_a)) <= 0.05
                and prev.time_s[-1] - prev.time_s[0] >= min_rest_s
                and first.time_s[0] - prev.time_s[-1] <= max_gap_s):
            tail = prev.time_s >= prev.time_s[-1] - 300.0
            slope = np.polyfit(prev.time_s[tail] - prev.time_s[-1], prev.temperature_c[tail], 1)[0] * 60.0
            if abs(slope) <= max_rest_slope_c_per_min:
                anchor = (float(prev.time_s[-1]), float(prev.temperature_c[tail].mean()),
                          float(prev.voltage_v[-1]))
        # Case (b): an unlogged pause of >= min_rest_s, then a step that opens at zero current.
        elif (first.time_s[0] - prev.time_s[-1] >= min_rest_s
              and abs(float(first.current_a[0])) <= 0.05):
            anchor = (float(first.time_s[0]), float(first.temperature_c[0]), float(first.voltage_v[0]))
        if anchor is None:
            continue
        t_anchor, t_env, v_rest = anchor
        # contiguous logged data from ``first`` on (1 s random-walk/pulse logs, 10 s reference logs)
        t_list, i_list, v_list, T_list = [], [], [], []
        t_prev = t_anchor
        for nxt in steps[idx:]:
            if nxt.time_s.size == 0:
                continue
            if nxt.time_s[0] - t_prev > max_gap_s or np.any(np.diff(nxt.time_s) > max_gap_s):
                break
            t_list.append(nxt.time_s); i_list.append(nxt.current_a)
            v_list.append(nxt.voltage_v); T_list.append(nxt.temperature_c)
            t_prev = nxt.time_s[-1]
            if t_prev - t_anchor >= max_len_s:
                break
        if not t_list:
            continue
        tt = np.concatenate(t_list)
        keep = (tt - t_anchor <= max_len_s) & (tt >= t_anchor)
        tt = tt[keep]
        if tt.size < 30 or tt[-1] - t_anchor < 600:
            continue
        ii = np.concatenate(i_list)[keep]; vv = np.concatenate(v_list)[keep]; TT = np.concatenate(T_list)[keep]
        order = np.argsort(tt, kind="stable"); tt, ii, vv, TT = tt[order], ii[order], vv[order], TT[order]
        # resample to a uniform 1 s grid (the simulator's step); current is held (ZOH)
        grid = np.arange(t_anchor + 1.0, tt[-1] + 1e-9, 1.0)
        pos = np.clip(np.searchsorted(tt, grid, side="right") - 1, 0, tt.size - 1)
        ii = ii[pos]; vv = np.interp(grid, tt, vv); TT = np.interp(grid, tt, TT)
        q_as = _reference_capacity_as(steps, idx, q_fallback_as)
        soc0 = float(ocv.soc_from_voltage(v_rest))
        soc = soc0 - np.cumsum(ii) / q_as
        if soc.min() < -0.05 or soc.max() > 1.05:
            continue
        soc = np.clip(soc, 0.0, 1.0)
        charging = ii[: min(600, ii.size)]
        segs.append(Segment(
            cell=cell, start_time_s=t_anchor, t_env_c=t_env, q_as=q_as,
            i_a=ii, v_t=vv, t_meas=TT, soc=soc, u_ocv=ocv.voltage_from_soc(soc),
            first_comment=first.comment,
            charge_from_rest=bool(np.mean(charging) < -0.3 and np.all(charging <= 0.05)),
        ))
    return segs


def _simulate_segment(params: LumpedThermalParams, seg: Segment) -> np.ndarray:
    model = LumpedThermalModel(params)
    t_sim = model.rollout(seg.t_env_c, seg.t_env_c, seg.i_a, seg.v_t, seg.u_ocv, seg.soc)
    return np.concatenate([[seg.t_env_c], t_sim[:-1]])  # align: value at the start of each sample


def metrics(params: LumpedThermalParams, segs: Sequence[Segment]) -> Dict[str, float]:
    """RMSE (Eq. 30) and MAE (Eq. 31) over all samples, plus the 30-min ΔT sign check."""
    err, sign_ok = [], []
    for s in segs:
        t_sim = _simulate_segment(params, s)
        err.append(t_sim - s.t_meas)
        k = min(1800, s.t_meas.size - 1)
        sign_ok.append(np.sign(t_sim[k] - t_sim[0]) == np.sign(s.t_meas[k] - s.t_meas[0]))
    e = np.concatenate(err) if err else np.zeros(1)
    return {
        "n_segments": len(segs),
        "rmse_c": float(np.sqrt(np.mean(e ** 2))),
        "mae_c": float(np.mean(np.abs(e))),
        "dT30_sign_agreement": float(np.mean(sign_ok)) if sign_ok else float("nan"),
    }


ENTROPIC_SCALE = 1e-4  # V/K; typical magnitude of ∂Uocv/∂T, used only to condition the fit


def _params_from_x(x: np.ndarray, n_entropic: int) -> LumpedThermalParams:
    b = [0.0] * 5
    for j in range(n_entropic):
        b[j] = float(x[2 + j]) * ENTROPIC_SCALE
    return LumpedThermalParams(float(np.exp(x[0])), float(np.exp(x[1])), b)


def fit_cell(segs: Sequence[Segment], n_entropic: int = 0, x0=(45.0, 0.1)) -> LumpedThermalParams:
    """Least-squares fit of C_th, G_th and the first ``n_entropic`` terms of Eq. (1.7)."""
    from scipy.optimize import least_squares

    def resid(x):
        p = _params_from_x(x, n_entropic)
        # subsample residuals every 10 s to keep the fit fast
        return np.concatenate([(_simulate_segment(p, s) - s.t_meas)[::10] for s in segs])

    start = np.concatenate([np.log(np.asarray(x0, dtype=np.float64)), np.zeros(n_entropic)])
    sol = least_squares(resid, start, method="trf")
    return _params_from_x(sol.x, n_entropic)


def calibrate(cells: Sequence[str] = CELLS, matlab_dir: Path = MATLAB_DIR,
              train_frac: float = 0.7, out: Path = THERMAL_PARAMS_JSON,
              n_entropic: int = 2) -> Dict:
    report: Dict = {
        "reference": PAPER_REF,
        "equations": {
            "energy_balance": "Eq. (1)", "heat_generation": "Eq. (2)",
            "dissipation": "Eq. (3)", "entropic_coefficient": "Eq. (1.7), Appendix B",
            "metrics": "Eq. (30) RMSE, Eq. (31) MAE",
        },
        "data": "NASA PCoE Randomized Battery Usage (RW9-RW12), windows that start "
                "after >= 30 min rest; first 70% of windows (chronological) fit, rest test",
        "n_entropic_terms_fitted": int(n_entropic),
        "cells": {},
    }
    for cell in cells:
        segs = build_segments(cell, matlab_dir)
        n_train = max(1, int(train_frac * len(segs)))
        train, test = segs[:n_train], segs[n_train:]
        params = fit_cell(train, n_entropic=n_entropic)
        test_cfr = [s for s in test if s.charge_from_rest]
        report["cells"][cell] = {
            "params": asdict(params),
            "tau_s": params.tau_s,
            "t_env_c_median": float(np.median([s.t_env_c for s in segs])),
            "train": metrics(params, train),
            "test": metrics(params, test),
            "test_charge_from_rest": metrics(params, test_cfr),
        }
        r = report["cells"][cell]
        print(
            f"{cell}: C_th={params.c_th_j_per_k:.1f} J/K  G_th={params.g_th_w_per_k:.4f} W/K  "
            f"tau={params.tau_s/60:.1f} min  b0,b1={params.entropic_poly_v_per_k[0]*1e3:+.3f},"
            f"{params.entropic_poly_v_per_k[1]*1e3:+.3f} mV/K | train RMSE {r['train']['rmse_c']:.3f} C (n={len(train)})  "
            f"test RMSE {r['test']['rmse_c']:.3f} MAE {r['test']['mae_c']:.3f} C (n={len(test)})  "
            f"charge-from-rest test RMSE {r['test_charge_from_rest']['rmse_c']:.3f} "
            f"sign {r['test_charge_from_rest']['dT30_sign_agreement']:.2f} (n={len(test_cfr)})",
            flush=True,
        )
    Path(out).write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    ap.add_argument("--matlab-dir", type=Path, default=MATLAB_DIR)
    ap.add_argument("--out", type=Path, default=THERMAL_PARAMS_JSON)
    ap.add_argument("--n-entropic", type=int, default=2, choices=range(0, 6),
                    help="number of Eq. (1.7) coefficients to fit (b0..b_{n-1}); 0 = no entropic heat")
    args = ap.parse_args()
    calibrate(args.cells, args.matlab_dir, out=args.out, n_entropic=args.n_entropic)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
