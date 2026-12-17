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
the NASA data). One G_th is one cooling condition.

Two lookups that must not be confused:

* Uocv = OCV(SOC) from the cell's low-current discharge curve. It is used for
  SOC initialization and for the irreversible term. Curves from different dates
  are different aging states, not different temperatures, so their difference
  is not ∂Uocv/∂T. Age dependence of OCV is not identified here.
* b(SOC) = b0 + b1·SOC + … in Φ_rev = I·T·b(SOC). The polynomial has the shape
  of Appendix B Eq. (1.7), but the NASA RW set has no OCV-versus-temperature
  test, so the stored coefficients are an *effective fitted thermal
  coefficient*. They are not a measured entropic coefficient. Fitted this way
  they also absorb OCV-curve and hysteresis error, because those enter Eq. (2)
  the same way (∝ I).

The ambient temperature used in Eq. (3) is an estimate: the battery
temperature at the end of a long rest. The dataset has no ambient sensor.
Callers should treat it as ``estimated_ambient_temperature``.

Eq. (1) is integrated exactly over each 1 s sample with current and SOC held
constant. Irreversible heat is constant on that step; reversible heat stays
linear in absolute temperature, so the update is

    a = I·b(SOC)
    λ = (G_th − a) / C_th
    T_eq = T_env + (Φ_irr + a·(T_env + 273.15)) / (G_th − a)
    T⁺ = T_eq + (T − T_eq)·exp(−λ·Δt)

and the G_th = a limit is the same solution written without the division.
In that limit the a·T terms in reversible heat and in dissipation cancel, so

    dT/dt = (Φ_irr + a·(T_env + 273.15)) / C_th

which does not depend on the battery temperature. Freezing the whole of Φgen,
including its temperature part, is the previous approximation and is not used.

Calibration compares this temperature with the measurement at the same second.
A NASA step's first sample is about 0.04 s after the step starts: the new
current is already set and the temperature is still the rest temperature, so
that sample is the start of the interval. The 1 s grid begins at t_anchor+1,
which is the end of the first step, and ``rollout``'s first value is the
prediction at that same time.

The single temperature is the paper's lumped-temperature assumption. That
paper checked temperature uniformity on a 50 Ah prismatic cell; here the same
assumption is applied to 18650 cells and still needs checks at these rates.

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
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import CELLS, MATLAB_DIR, PACKAGE_DIR

_HERE = Path(__file__).resolve().parent
THERMAL_PARAMS_JSON = _HERE / "thermal_params.json"
KELVIN = 273.15
PAPER_REF = (
    "K. Xue, Q. Yuan, B. Zhang, X. Du, J. Energy Storage 180 (2026) 123989, "
    "doi:10.1016/j.est.2026.123989"
)
# |λ·Δt| below this uses a Taylor step so G_th ≈ a does not divide by zero.
_LAM_DT_SERIES = 1e-8


@dataclass
class LumpedThermalParams:
    c_th_j_per_k: float          # m·Cp in Eq. (1)
    g_th_w_per_k: float          # Keff·Asurf in Eq. (3)
    # b0..b4 of b(SOC). Shape of Eq. (1.7); values are an effective fit, not ∂Uocv/∂T.
    entropic_poly_v_per_k: List[float] = field(default_factory=lambda: [0.0] * 5)

    @property
    def tau_s(self) -> float:
        return self.c_th_j_per_k / self.g_th_w_per_k


class LumpedThermalModel:
    """Eq. (1)–(3). b(SOC) has the shape of Eq. (1.7) and is an effective fit."""

    def __init__(self, params: LumpedThermalParams):
        self.p = params
        self.last_stability: Dict[str, object] = {
            "n_steps": 0, "n_unstable": 0, "n_at_limit": 0,
            "lambda_min_per_s": float("nan"), "unstable_index": [],
        }

    def effective_thermal_coeff(self, soc: np.ndarray) -> np.ndarray:
        """b(SOC) [V/K] in Φ_rev = I·T·b(SOC).

        Same polynomial as Appendix B Eq. (1.7). The numbers are fitted to
        temperature, not measured from OCV at several temperatures. Do not
        read this as ∂Uocv/∂T, and do not build it from OCV curves taken on
        different dates.
        """
        b = np.asarray(self.p.entropic_poly_v_per_k, dtype=np.float64)
        return np.polynomial.polynomial.polyval(np.asarray(soc, dtype=np.float64), b)

    def entropic_coeff(self, soc: np.ndarray) -> np.ndarray:
        """Alias of :meth:`effective_thermal_coeff`. Not a measured ∂Uocv/∂T."""
        return self.effective_thermal_coeff(soc)

    @staticmethod
    def irreversible_heat(i_a, v_t, u_ocv) -> np.ndarray:
        """Φ_irr [W], first term of Eq. (2): I·(Uocv − Vt), floored at 0 W.

        ``i_a`` is positive on discharge and negative on charge (NASA RW and
        the paper). On charge, I < 0 and Vt > Uocv, so the product is ≥ 0.
        Appendix B Eq. (1.5) writes the same term as I²·R0, which cannot be
        negative. A negative value only appears when the voltage sits on the
        wrong side of the OCV (twin voltage error, OCV-curve or hysteresis
        offset), and is clipped so it cannot act as a heat sink.
        """
        i = np.asarray(i_a, dtype=np.float64)
        q = i * (np.asarray(u_ocv, dtype=np.float64) - np.asarray(v_t, dtype=np.float64))
        return np.maximum(q, 0.0)

    def reversible_slope(self, i_a, soc) -> np.ndarray:
        """a = I·b(SOC) [W/K], the absolute-temperature slope of Φ_rev."""
        i = np.asarray(i_a, dtype=np.float64)
        return i * self.effective_thermal_coeff(soc)

    def heat_generation(self, i_a, v_t, u_ocv, t_c, soc) -> np.ndarray:
        """Φgen [W] = Φ_irr + Φ_rev, Eq. (2).

        ``t_c`` is Celsius. Φ_rev uses absolute temperature and the effective
        coefficient b(SOC), not a measured entropic coefficient.
        """
        i = np.asarray(i_a, dtype=np.float64)
        reversible = self.reversible_slope(i, soc) * (np.asarray(t_c, dtype=np.float64) + KELVIN)
        return self.irreversible_heat(i, v_t, u_ocv) + reversible

    def dissipation(self, t_c, estimated_ambient_c: float) -> np.ndarray:
        """Ψdiss [W], Eq. (3): G_th·(T_bat − T_env), G_th = Keff·Asurf.

        ``estimated_ambient_c`` is not a measured ambient temperature.
        """
        return float(self.p.g_th_w_per_k) * (
            np.asarray(t_c, dtype=np.float64) - float(estimated_ambient_c)
        )

    def rollout(
        self,
        t0_c: float,
        estimated_ambient_c: float,
        i_a: np.ndarray,
        v_t: np.ndarray,
        u_ocv: np.ndarray,
        soc: np.ndarray,
        dt_s: float = 1.0,
    ) -> np.ndarray:
        """Temperature [°C] after each sample, starting from ``t0_c``.

        ``estimated_ambient_c`` is T_env in Eq. (3): an estimate, not a sensor.
        Each step holds I, SOC, Uocv and Vt fixed and integrates Eq. (1) with
        Φ_rev linear in absolute temperature. See :func:`temperature_step`.
        """
        i = np.asarray(i_a, dtype=np.float64)
        n = i.size
        out = np.empty(n, dtype=np.float64)
        phi_irr = self.irreversible_heat(i, v_t, u_ocv)
        a = self.reversible_slope(i, soc)
        t = float(t0_c)
        amb = float(estimated_ambient_c)
        c_th = float(self.p.c_th_j_per_k)
        g_th = float(self.p.g_th_w_per_k)
        dt = float(dt_s)
        # λ > 0 requires G_th > a. Equality is the finite limit above; a > G_th
        # is exponential growth. Record it and leave the temperature unclipped.
        lam = (g_th - a) / c_th
        unstable = a > g_th
        at_limit = np.isclose(a, g_th, rtol=0.0, atol=1e-12)
        idx = np.flatnonzero(unstable)
        self.last_stability = {
            "n_steps": int(n),
            "n_unstable": int(idx.size),
            "n_at_limit": int(np.count_nonzero(at_limit)),
            "lambda_min_per_s": float(np.min(lam)) if n else float("nan"),
            "g_th_w_per_k": g_th,
            "a_max_w_per_k": float(np.max(a)) if n else float("nan"),
            "unstable_index": [int(k) for k in idx[:20]],
        }
        for k in range(n):
            t = temperature_step(t, amb, float(phi_irr[k]), float(a[k]), c_th, g_th, dt)
            out[k] = t
        return out


def temperature_step(
    t_c: float,
    estimated_ambient_c: float,
    phi_irr_w: float,
    a_w_per_k: float,
    c_th_j_per_k: float,
    g_th_w_per_k: float,
    dt_s: float,
) -> float:
    """Temperature [°C] after ``dt_s`` at constant current and SOC.

    Exact solution of Eq. (1) when Φ_irr and a = I·b(SOC) are constant and
    reversible heat is a·(T + 273.15):

        C dT/dt = Φ_irr + a·(T + 273.15) − G·(T − T_env)

    For G ≠ a that solution is

        λ = (G − a) / C
        T_eq = T_env + (Φ_irr + a·(T_env + 273.15)) / (G − a)
        T⁺ = T_eq + (T − T_eq)·exp(−λ·Δt)

    The arithmetic below is that expression rewritten with ``expm1``, so the
    G = a limit needs no separate branch. There the a·T parts of reversible
    heat and dissipation cancel, and

        dT/dt = (Φ_irr + a·(T_env + 273.15)) / C

    Predicted temperatures are not clipped. A step with a > G has λ < 0 and
    is reported by :meth:`LumpedThermalModel.rollout` as unstable.
    """
    c_th = float(c_th_j_per_k)
    g_th = float(g_th_w_per_k)
    a = float(a_w_per_k)
    dt = float(dt_s)
    lam = (g_th - a) / c_th
    rhs = (float(phi_irr_w) + a * KELVIN + g_th * float(estimated_ambient_c)) / c_th
    x = lam * dt
    if abs(x) < _LAM_DT_SERIES:
        # exp(−x) ≈ 1 − x + x²/2; (1 − exp(−x))/λ ≈ Δt·(1 − x/2 + x²/6)
        decay = 1.0 - x + 0.5 * x * x
        integ = dt * (1.0 - 0.5 * x + (x * x) / 6.0)
    else:
        decay = float(np.exp(-x))
        integ = dt * float(-np.expm1(-x)) / x
    return float(t_c) * decay + rhs * integ


def load_thermal_model(cell: str, path: Path = THERMAL_PARAMS_JSON) -> LumpedThermalModel:
    blob = json.loads(Path(path).read_text())
    entry = blob["cells"][cell.upper()]["params"]
    return LumpedThermalModel(LumpedThermalParams(**entry))


# ── Calibration on the NASA RW .mat files ────────────────────────────────────


@dataclass
class Segment:
    cell: str
    start_time_s: float
    estimated_ambient_c: float  # end-of-rest temperature; estimated T_env, not a sensor
    q_as: float                  # Q_available from the latest reference discharge [A·s]
    i_a: np.ndarray
    v_t: np.ndarray
    t_meas: np.ndarray
    soc: np.ndarray
    u_ocv: np.ndarray
    first_comment: str
    charge_from_rest: bool


def _trapz(y, x) -> float:
    """∫ y dx. ``numpy.trapezoid`` on new NumPy, ``trapz`` on older builds."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(np.asarray(y, dtype=np.float64), np.asarray(x, dtype=np.float64)))


def reference_discharge_capacity_as(time_s, current_a) -> float:
    """Reference-discharge capacity [A·s], the NASA README integral.

    The README uses ``trapz(relativeTime, current)``. On RW9, ``time`` and
    ``relativeTime`` differ by a constant and every reference-discharge sample
    is already positive, so ``trapz(time, clip(I, 0))`` matches that integral.
    Samples are the value at the logged timestamp (the first is ~0.04 s after
    the step starts), which is the assumption trapezoidal integration uses.
    """
    if np.asarray(time_s).size < 2:
        return 0.0
    return _trapz(np.clip(current_a, 0.0, None), time_s)


def _reference_capacity_as(steps, upto_idx: int, fallback_as: float) -> float:
    for j in range(upto_idx, -1, -1):
        s = steps[j]
        if s.comment == "reference discharge" and s.time_s.size > 10:
            return reference_discharge_capacity_as(s.time_s, s.current_a)
    return fallback_as


def reference_capacity_schedule(cell: str, matlab_dir: Path = MATLAB_DIR) -> List[Dict]:
    """Every reference discharge, with the same relative age the voltage twin uses.

    Age is the step index divided by the last step index, as in
    ``rw_transfer.data.series``.
    """
    import sys

    sys.path.insert(0, str(PACKAGE_DIR.parent))
    from rw_transfer.data.mat_loader import load_cell_steps, mat_path_for_cell

    steps = load_cell_steps(mat_path_for_cell(matlab_dir, cell), step_mode="all")
    n = len(steps)
    rows: List[Dict] = []
    for i, s in enumerate(steps):
        if s.comment != "reference discharge" or s.time_s.size < 2:
            continue
        q_as = reference_discharge_capacity_as(s.time_s, s.current_a)
        rows.append({
            "step_index": int(i),
            "time_s": float(s.time_s[0]),
            "relative_age": float(i / max(n - 1, 1)),
            "capacity_as": q_as,
            "capacity_ah": q_as / 3600.0,
        })
    return rows


def available_capacity_as(
    cell: str,
    relative_age: float = 0.0,
    matlab_dir: Path = MATLAB_DIR,
    fallback_as: float = 2.2 * 3600.0,
) -> float:
    """Latest reference-discharge capacity at or before ``relative_age`` [A·s].

    Age 0 uses the first reference discharge, which is the beginning-of-life
    available capacity. This is the capacity the charging simulator and the
    thermal calibration both use for Coulomb counting.
    """
    rows = reference_capacity_schedule(cell, matlab_dir)
    if not rows:
        return float(fallback_as)
    eligible = [r for r in rows if r["relative_age"] <= float(relative_age) + 1e-12]
    return float((eligible[-1] if eligible else rows[0])["capacity_as"])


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

    The rest's last temperature is ``estimated_ambient_c``: it is used as T_env
    in Eq. (3) and as T(0). That is an equilibration assumption, not a measured
    ambient temperature. The rest's last voltage gives SOC(0) through the
    cell's OCV(SOC) lookup. SOC is then Coulomb counted with the latest
    reference-discharge capacity,

        SOC ← SOC − I·Δt / Q_available

    with the NASA sign (positive I discharges). Uocv = OCV(SOC) from that one
    lookup. It is not aged, and it is not differenced across dates to get b(SOC).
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
        # Uniform 1 s grid from the end of the first second. Current is held from
        # the last logged sample at or before each grid time (the sample near
        # the start of that second). Voltage and temperature are interpolated
        # to the grid time, which is the end of the integration step.
        grid = np.arange(t_anchor + 1.0, tt[-1] + 1e-9, 1.0)
        pos = np.clip(np.searchsorted(tt, grid, side="right") - 1, 0, tt.size - 1)
        ii = ii[pos]; vv = np.interp(grid, tt, vv); TT = np.interp(grid, tt, TT)
        q_as = _reference_capacity_as(steps, idx, q_fallback_as)
        soc0 = float(ocv.soc_from_voltage(v_rest))
        # SOC_k = SOC_0 − Σ I_j Δt / Q_available, Δt = 1 s, I > 0 on discharge.
        soc = soc0 - np.cumsum(ii) / q_as
        if soc.min() < -0.05 or soc.max() > 1.05:
            continue
        soc = np.clip(soc, 0.0, 1.0)
        charging = ii[: min(600, ii.size)]
        segs.append(Segment(
            cell=cell, start_time_s=t_anchor, estimated_ambient_c=t_env, q_as=q_as,
            i_a=ii, v_t=vv, t_meas=TT, soc=soc, u_ocv=ocv.voltage_from_soc(soc),
            first_comment=first.comment,
            charge_from_rest=bool(np.mean(charging) < -0.3 and np.all(charging <= 0.05)),
        ))
    return segs


def _simulate_segment(params: LumpedThermalParams, seg: Segment) -> np.ndarray:
    """Temperature at each grid time, which is the end of that 1 s step.

    ``rollout``'s k-th value is T(t_anchor + k + 1). The segment stores the
    measurement interpolated to that same time, so the series line up.
    Shifting by one sample would compare T(t) with the measurement at t+1 s.
    """
    model = LumpedThermalModel(params)
    return model.rollout(
        seg.estimated_ambient_c, seg.estimated_ambient_c,
        seg.i_a, seg.v_t, seg.u_ocv, seg.soc,
    )


def metrics(params: LumpedThermalParams, segs: Sequence[Segment]) -> Dict[str, float]:
    """RMSE (Eq. 30) and MAE (Eq. 31), peak error, and the 30-min ΔT sign check."""
    err, sign_ok, peak_err, unstable = [], [], [], []
    if not segs:
        return {
            "n_segments": 0, "rmse_c": float("nan"), "mae_c": float("nan"),
            "mean_error_c": float("nan"), "peak_abs_error_c": float("nan"),
            "dT30_sign_agreement": float("nan"), "unstable_fraction": float("nan"),
        }
    b = np.asarray(params.entropic_poly_v_per_k, dtype=np.float64)
    g = float(params.g_th_w_per_k)
    for s in segs:
        t_sim = _simulate_segment(params, s)
        err.append(t_sim - s.t_meas)
        k = min(1800, s.t_meas.size - 1)
        sign_ok.append(np.sign(t_sim[k] - t_sim[0]) == np.sign(s.t_meas[k] - s.t_meas[0]))
        peak_err.append(abs(float(np.max(t_sim)) - float(np.max(s.t_meas))))
        a = s.i_a * np.polynomial.polynomial.polyval(s.soc, b)
        unstable.append(a > g)
    e = np.concatenate(err) if err else np.zeros(1)
    u = np.concatenate(unstable) if unstable else np.zeros(1, dtype=bool)
    return {
        "n_segments": len(segs),
        "rmse_c": float(np.sqrt(np.mean(e ** 2))),
        "mae_c": float(np.mean(np.abs(e))),
        "mean_error_c": float(np.mean(e)),
        "peak_abs_error_c": float(np.mean(peak_err)) if peak_err else float("nan"),
        "dT30_sign_agreement": float(np.mean(sign_ok)) if sign_ok else float("nan"),
        "unstable_fraction": float(np.mean(u)),
    }


ENTROPIC_SCALE = 1e-4  # V/K; typical magnitude of an effective b(SOC), used to condition the fit

# 18650 lumped-parameter bounds. C_th is above the jelly-roll estimate because the
# identified value also absorbs internal gradients. G_th spans natural convection
# through light contact cooling. Each b coefficient stays inside ±2 mV/K.
C_TH_BOUNDS_J_PER_K = (15.0, 150.0)
G_TH_BOUNDS_W_PER_K = (0.01, 0.30)
B_ABS_MAX_V_PER_K = 2.0e-3
IDENTIFIABILITY_STARTS = ((30.0, 0.05), (45.0, 0.10), (80.0, 0.15))
IDENTIFIABILITY_EXPERIMENTS = (("A", 0), ("B", 1), ("C", 2))


def _params_from_x(x: np.ndarray, n_entropic: int) -> LumpedThermalParams:
    b = [0.0] * 5
    for j in range(n_entropic):
        b[j] = float(x[2 + j]) * ENTROPIC_SCALE
    return LumpedThermalParams(float(np.exp(x[0])), float(np.exp(x[1])), b)


def _fit_bounds(n_entropic: int) -> tuple:
    b_lim = B_ABS_MAX_V_PER_K / ENTROPIC_SCALE
    lo = np.concatenate([
        np.log(np.asarray(C_TH_BOUNDS_J_PER_K[:1] + G_TH_BOUNDS_W_PER_K[:1], dtype=np.float64)),
        np.full(n_entropic, -b_lim),
    ])
    hi = np.concatenate([
        np.log(np.asarray(C_TH_BOUNDS_J_PER_K[1:] + G_TH_BOUNDS_W_PER_K[1:], dtype=np.float64)),
        np.full(n_entropic, b_lim),
    ])
    return lo, hi


def _physical_covariance(sol, n_entropic: int) -> np.ndarray:
    """Approximate covariance of (C_th, G_th, b0, ...) from the fit Jacobian."""
    j = np.asarray(sol.jac, dtype=np.float64)
    dof = max(int(j.shape[0] - j.shape[1]), 1)
    sigma2 = float(np.sum(np.asarray(sol.fun, dtype=np.float64) ** 2) / dof)
    jtj = j.T @ j
    try:
        cov_x = sigma2 * np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
        cov_x = sigma2 * np.linalg.pinv(jtj)
    scale = np.concatenate([
        np.exp(np.asarray(sol.x[:2], dtype=np.float64)),
        np.full(n_entropic, ENTROPIC_SCALE),
    ])
    return cov_x * scale[:, None] * scale[None, :]


def fit_cell(segs: Sequence[Segment], n_entropic: int = 0, x0=(45.0, 0.1),
             return_solution: bool = False):
    """Least-squares fit of C_th, G_th and the first ``n_entropic`` terms of b(SOC).

    The polynomial has the shape of Eq. (1.7). Fitted terms are an effective
    thermal coefficient, not a measured ∂Uocv/∂T. Parameters stay inside
    ``C_TH_BOUNDS_J_PER_K``, ``G_TH_BOUNDS_W_PER_K`` and ±``B_ABS_MAX_V_PER_K``.
    """
    from scipy.optimize import least_squares

    def resid(x):
        p = _params_from_x(x, n_entropic)
        # subsample residuals every 10 s to keep the fit fast
        return np.concatenate([(_simulate_segment(p, s) - s.t_meas)[::10] for s in segs])

    lo, hi = _fit_bounds(n_entropic)
    start = np.concatenate([np.log(np.asarray(x0, dtype=np.float64)), np.zeros(n_entropic)])
    start = np.clip(start, lo + 1e-9, hi - 1e-9)
    sol = least_squares(resid, start, bounds=(lo, hi), method="trf")
    params = _params_from_x(sol.x, n_entropic)
    if return_solution:
        return params, sol
    return params


def _correlation(cov: np.ndarray) -> List[List[float]]:
    d = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
    corr = cov / d[:, None] / d[None, :]
    return [[float(v) for v in row] for row in corr]


def identifiability(
    cells: Sequence[str] = ("RW9",),
    matlab_dir: Path = MATLAB_DIR,
    train_frac: float = 0.7,
    starts: Sequence[tuple] = IDENTIFIABILITY_STARTS,
) -> Dict:
    """Experiments A–C: which thermal parameters stay stable across initializations.

    A fits C_th and G_th. B adds b0. C adds b0 and b1. Each start is refit on
    the same chronological training windows. The spread across starts, and the
    correlation at the best start, are the identifiability check.
    """
    names = ["c_th_j_per_k", "g_th_w_per_k", "b0", "b1", "b2", "b3", "b4"]
    report: Dict = {
        "cells": {},
        "bounds": {
            "c_th_j_per_k": list(C_TH_BOUNDS_J_PER_K),
            "g_th_w_per_k": list(G_TH_BOUNDS_W_PER_K),
            "b_abs_max_v_per_k": B_ABS_MAX_V_PER_K,
        },
        "starts": [list(s) for s in starts],
        "experiments": {k: f"n_b_terms={n}" for k, n in IDENTIFIABILITY_EXPERIMENTS},
    }
    for cell in cells:
        segs = build_segments(cell, matlab_dir)
        n_train = max(1, int(train_frac * len(segs)))
        train, test = segs[:n_train], segs[n_train:]
        cell_rep: Dict = {"n_train": len(train), "n_test": len(test), "experiments": {}}
        for label, n_b in IDENTIFIABILITY_EXPERIMENTS:
            runs = []
            for x0 in starts:
                params, sol = fit_cell(train, n_entropic=n_b, x0=x0, return_solution=True)
                cov = _physical_covariance(sol, n_b)
                lo, hi = _fit_bounds(n_b)
                at_bound = [bool(abs(sol.x[j] - lo[j]) < 1e-6 or abs(sol.x[j] - hi[j]) < 1e-6)
                            for j in range(sol.x.size)]
                runs.append({
                    "x0": [float(v) for v in x0],
                    "params": asdict(params),
                    "cost": float(sol.cost),
                    "at_bound": at_bound,
                    "train": metrics(params, train),
                    "test": metrics(params, test),
                    "std": [float(np.sqrt(max(cov[j, j], 0.0))) for j in range(n_b + 2)],
                    "correlation": _correlation(cov),
                    "parameter_names": names[: n_b + 2],
                })
                print(
                    f"{cell} {label} x0={x0}: C={params.c_th_j_per_k:.2f} "
                    f"G={params.g_th_w_per_k:.4f} test RMSE {runs[-1]['test']['rmse_c']:.3f} "
                    f"unstable {runs[-1]['test']['unstable_fraction']:.4f}",
                    flush=True,
                )
            fitted = np.array([
                [r["params"]["c_th_j_per_k"], r["params"]["g_th_w_per_k"],
                 *r["params"]["entropic_poly_v_per_k"][:n_b]]
                for r in runs
            ], dtype=np.float64)
            best = min(runs, key=lambda r: r["test"]["rmse_c"])
            cell_rep["experiments"][label] = {
                "n_b_terms": n_b,
                "runs": runs,
                "best_test_rmse_c": best["test"]["rmse_c"],
                "spread_std": [float(v) for v in fitted.std(axis=0)],
                "spread_mean": [float(v) for v in fitted.mean(axis=0)],
                "best_correlation": best["correlation"],
                "best_parameter_names": best["parameter_names"],
            }
        report["cells"][cell] = cell_rep
    return report


def calibrate(cells: Sequence[str] = CELLS, matlab_dir: Path = MATLAB_DIR,
              train_frac: float = 0.7, out: Path = THERMAL_PARAMS_JSON,
              n_entropic: int = 2) -> Dict:
    report: Dict = {
        "reference": PAPER_REF,
        "equations": {
            "energy_balance": "Eq. (1)", "heat_generation": "Eq. (2)",
            "dissipation": "Eq. (3)",
            "effective_thermal_coefficient": (
                "polynomial shape of Eq. (1.7), Appendix B; fitted, not a measured "
                "entropic coefficient dUocv/dT"
            ),
            "integration": (
                "exact 1 s solution with Phi_irr and b(SOC) held and reversible heat "
                "linear in absolute temperature; G=a limit included"
            ),
            "metrics": "Eq. (30) RMSE, Eq. (31) MAE",
        },
        "assumptions": {
            "current_sign": "NASA RW and Eq. (2): positive current is discharge, negative is charge",
            "ocv": (
                "Uocv = OCV(SOC) from the cell low-current lookup. Not differenced "
                "across dates, and not aged."
            ),
            "estimated_ambient_temperature": (
                "temperature at the end of a rest of at least 30 min with a flat tail; "
                "not an ambient sensor"
            ),
            "capacity": (
                "SOC uses Q_available from the latest reference discharge, "
                "integrated with trapz(time, I) as in the NASA README"
            ),
            "alignment": (
                "predicted temperature at the end of each 1 s step is compared "
                "with the measurement interpolated to that same time"
            ),
            "stability": "a step with I*b(SOC) > G_th is recorded and the temperature is not clipped",
            "parameter_bounds": (
                f"C_th in {C_TH_BOUNDS_J_PER_K} J/K, G_th in {G_TH_BOUNDS_W_PER_K} W/K, "
                f"|b_j| <= {B_ABS_MAX_V_PER_K} V/K"
            ),
            "lumped_temperature": (
                "one T_bat. The paper's uniformity check is on a 50 Ah prismatic cell; "
                "this applies the same assumption to 18650 cells"
            ),
        },
        "data": "NASA PCoE Randomized Battery Usage (RW9-RW12), windows that start "
                "after >= 30 min rest; first 70% of windows (chronological) fit, rest test",
        "n_entropic_terms_fitted": int(n_entropic),
        "coefficient_kind": "effective_fitted",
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
            "estimated_ambient_c_median": float(np.median([s.estimated_ambient_c for s in segs])),
            "train": metrics(params, train),
            "test": metrics(params, test),
            "test_charge_from_rest": metrics(params, test_cfr),
        }
        r = report["cells"][cell]
        print(
            f"{cell}: C_th={params.c_th_j_per_k:.1f} J/K  G_th={params.g_th_w_per_k:.4f} W/K  "
            f"tau={params.tau_s/60:.1f} min  effective b0,b1={params.entropic_poly_v_per_k[0]*1e3:+.3f},"
            f"{params.entropic_poly_v_per_k[1]*1e3:+.3f} mV/K | train RMSE {r['train']['rmse_c']:.3f} C (n={len(train)})  "
            f"test RMSE {r['test']['rmse_c']:.3f} MAE {r['test']['mae_c']:.3f} C (n={len(test)})  "
            f"charge-from-rest test RMSE {r['test_charge_from_rest']['rmse_c']:.3f} "
            f"sign {r['test_charge_from_rest']['dT30_sign_agreement']:.2f} (n={len(test_cfr)})",
            flush=True,
        )
    Path(out).write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return report


def _params_from_dict(entry: Dict) -> LumpedThermalParams:
    return LumpedThermalParams(
        c_th_j_per_k=float(entry["c_th_j_per_k"]),
        g_th_w_per_k=float(entry["g_th_w_per_k"]),
        entropic_poly_v_per_k=[float(v) for v in entry["entropic_poly_v_per_k"]],
    )


def rw9_formulations(path: Path = _HERE / "thermal_identifiability.json") -> Dict[str, LumpedThermalParams]:
    """RW9 experiments B and C. B is the one-coefficient model; C adds b1.

    The three initializations in the identifiability report agree, so the
    first run is the formulation. b0 and b1 in C are an effective
    SOC-dependent thermal representation, not two separately identified
    entropic coefficients.
    """
    blob = json.loads(Path(path).read_text())
    out = {}
    for label in ("B", "C"):
        run = blob["cells"]["RW9"]["experiments"][label]["runs"][0]
        out[label] = _params_from_dict(run["params"])
    return out


def _subset_metrics(params: LumpedThermalParams, segs: Sequence[Segment]) -> Dict:
    cfr = [s for s in segs if s.charge_from_rest]
    scored = metrics(params, segs)
    scored["charge_from_rest"] = metrics(params, cfr)
    return scored


def cross_cell_transfer(
    cells: Sequence[str] = CELLS,
    matlab_dir: Path = MATLAB_DIR,
    train_frac: float = 0.7,
    formulations: Optional[Dict[str, LumpedThermalParams]] = None,
) -> Dict:
    """Apply the RW9 B and C models to every cell, and fit each cell on its own data.

    Transfer uses the RW9 parameters unchanged. The same-cell column is a
    reference: that cell's first 70% of windows, scored on its last 30%.
    It is not a second architecture.
    """
    formulations = formulations or rw9_formulations()
    report: Dict = {
        "source_cell": "RW9",
        "formulation": {
            "B": "C_th, G_th, b0. Effective thermal coefficient, constant in SOC.",
            "C": "C_th, G_th, b0, b1. Effective SOC-dependent thermal representation. "
                 "b0 and b1 are not separately identified (RW9 correlation -0.93).",
        },
        "protocol": (
            "Transfer: RW9 parameters on every cell's chronological hold-out "
            "(last 30% of rest-anchored windows) and on all of that cell's windows. "
            "Same-cell: refit on the first 70%, score the last 30%."
        ),
        "cells": {},
    }
    for cell in cells:
        segs = build_segments(cell, matlab_dir)
        n_train = max(1, int(train_frac * len(segs)))
        train, test = segs[:n_train], segs[n_train:]
        cell_rep: Dict = {
            "n_segments": len(segs),
            "n_train": len(train),
            "n_test": len(test),
            "n_charge_from_rest": sum(1 for s in segs if s.charge_from_rest),
            "transfer_from_rw9": {},
            "same_cell_holdout": {},
        }
        for label, params in formulations.items():
            cell_rep["transfer_from_rw9"][label] = {
                "holdout": _subset_metrics(params, test),
                "all_windows": _subset_metrics(params, segs),
            }
            if cell == "RW9":
                own = params
            else:
                n_b = 1 if label == "B" else 2
                own = fit_cell(train, n_entropic=n_b, x0=(params.c_th_j_per_k, params.g_th_w_per_k))
            hold = _subset_metrics(own, test)
            cell_rep["same_cell_holdout"][label] = {"params": asdict(own), "holdout": hold}
            print(
                f"{cell} {label}: transfer hold-out RMSE {cell_rep['transfer_from_rw9'][label]['holdout']['rmse_c']:.3f} "
                f"peak {cell_rep['transfer_from_rw9'][label]['holdout']['peak_abs_error_c']:.3f} "
                f"| same-cell RMSE {hold['rmse_c']:.3f} "
                f"peak {hold['peak_abs_error_c']:.3f} "
                f"(n_test={len(test)})",
                flush=True,
            )
        report["cells"][cell] = cell_rep
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    ap.add_argument("--matlab-dir", type=Path, default=MATLAB_DIR)
    ap.add_argument("--out", type=Path, default=THERMAL_PARAMS_JSON)
    ap.add_argument("--n-entropic", type=int, default=2, choices=range(0, 6),
                    help="number of effective b(SOC) terms to fit (b0..b_{n-1}); 0 = no reversible heat")
    ap.add_argument("--identifiability", action="store_true",
                    help="run experiments A–C across initializations; does not replace thermal_params.json")
    ap.add_argument("--transfer", action="store_true",
                    help="score RW9 experiments B and C on RW9–RW12; does not replace thermal_params.json")
    args = ap.parse_args()
    if args.identifiability:
        dest = args.out if args.out != THERMAL_PARAMS_JSON else _HERE / "thermal_identifiability.json"
        report = identifiability(args.cells, args.matlab_dir)
        Path(dest).write_text(json.dumps(report, indent=2))
        print(f"wrote {dest}")
        return 0
    if args.transfer:
        dest = args.out if args.out != THERMAL_PARAMS_JSON else _HERE / "thermal_transfer.json"
        report = cross_cell_transfer(args.cells, args.matlab_dir)
        Path(dest).write_text(json.dumps(report, indent=2))
        print(f"wrote {dest}")
        return 0
    calibrate(args.cells, args.matlab_dir, out=args.out, n_entropic=args.n_entropic)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
