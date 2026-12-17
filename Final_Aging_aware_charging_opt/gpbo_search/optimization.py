"""Charging optimization: profile families, degradation, reward, simulator, GP-BO.

Random search uses the same families, budget, and objective as GP-BO. Settings
are in ``config.py``.

Current handling (discrete mode, the default)
---------------------------------------------
Every sample of every profile is at one of ``config.CURRENT_LEVELS_A`` or at
rest (0 A). When the terminal voltage would reach the voltage limit, the
current steps down to the next lower level (4.5 -> 3.0 -> 2.0 -> 1.5 -> 1.0 A)
and stays at or below it for the rest of the session. This is the discrete
version of a constant-voltage stage. If the limit is reached at the family's
lowest allowed current, the session ends ("voltage limit at minimum current");
it is feasible only if the energy target was already met.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
from skopt import gp_minimize
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from config import (
    DEGRADATION, GP_BO_SEED, OCV_NPZ, OptimizationSpec, Paths, REFERENCE_BASELINE,
    REWARD_SCALE, RewardSpec, SIM_VERSION, SearchSpace, SessionSpec,
    discrete_current, file_hash, family_result_name, provenance, read_json,
    result_path, set_discrete_current, set_results_dir, snap_current, write_json,
)
from temperature_twin.thermal import THERMAL_PARAMS_JSON, LumpedThermalModel, available_capacity_as, load_thermal_model
from twin import FrozenBDT, OcvCurve, load_bdt, load_ocv


# ── search space binding ─────────────────────────────────────────────────────

_space: Optional[SearchSpace] = None
_session: Optional[SessionSpec] = None


def bind_search(spec: Optional[OptimizationSpec] = None, *, session: Optional[SessionSpec] = None) -> None:
    """Bind the search space and the session whose energy target sets the SOC bounds."""
    global _space, _session
    spec = spec or OptimizationSpec.load()
    _space = spec.space
    _session = session or spec.session


def space() -> SearchSpace:
    if _space is None:
        bind_search()
    return _space


def session() -> SessionSpec:
    if _session is None:
        bind_search()
    return _session


def _soc_start() -> float:
    return float(session().soc_start)


def _min_nominal_voltage() -> float:
    """Lowest 10-90 % mean OCV across the four cells."""
    blob = np.load(OCV_NPZ)
    vals = []
    for cell in config.CELLS:
        soc = np.asarray(blob[f"{cell}_soc"], dtype=np.float64)
        ocv = np.asarray(blob[f"{cell}_ocv"], dtype=np.float64)
        s = np.linspace(0.1, 0.9, 81)
        vals.append(float(np.mean(np.interp(s, soc, ocv))))
    return min(vals)


V_NOM_MIN = _min_nominal_voltage()


def reachable_soc() -> float:
    """SOC every profile passes before it delivers the energy target.

    The energy target is ``f * Q * V_nom`` and the terminal voltage never exceeds
    ``v_max`` while charging, so the charge delivered is at least
    ``f * Q * V_nom / v_max``. A stage switch below this SOC is always reached by
    a profile that meets the target; a switch above it may never be reached.
    """
    s = session()
    return float(s.soc_start + s.energy_fraction * V_NOM_MIN / s.v_max)


# ── current levels ───────────────────────────────────────────────────────────

_CURRENT_PARAM_NAMES = frozenset({"i_cc", "i1", "i2", "i3", "i_charge", "i_floor"})


def _current_levels() -> Tuple[float, ...]:
    return tuple(sorted(float(level) for level in config.CURRENT_LEVELS_A))


def _levels_in(lo: float, hi: float) -> List[float]:
    return [lv for lv in _current_levels() if lo - 1e-9 <= lv <= hi + 1e-9]


def step_down(i_now: float, floor: float) -> Optional[float]:
    """Next lower allowed current, or ``None`` when ``i_now`` is already at the floor."""
    if discrete_current():
        lower = [lv for lv in _current_levels() if lv < i_now - 1e-9 and lv >= floor - 1e-9]
        return max(lower) if lower else None
    nxt = i_now - space().cv_step_a
    return nxt if nxt >= floor - 1e-9 else None


def _strictly_below(value: float, cap: float, floor: float) -> float:
    """Nearest allowed level strictly below ``cap`` and not below ``floor``."""
    allowed = [lv for lv in _current_levels() if lv < cap - 1e-9 and lv >= floor - 1e-9]
    if not allowed:
        return cap
    return min(allowed, key=lambda lv: (abs(lv - value), lv))


def _sample_current(rng: np.random.Generator, lo: float, hi: float) -> float:
    """Uniform over the allowed levels in ``[lo, hi]`` (discrete) or over the interval."""
    if discrete_current():
        levels = _levels_in(lo, hi) or list(_current_levels())
        return float(rng.choice(levels))
    return float(rng.uniform(lo, hi))


# ── profile families ─────────────────────────────────────────────────────────

@dataclass
class ProfileParams:
    family_id: str
    values: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {"family_id": self.family_id, **self.values}


@dataclass
class SimulationContext:
    cap: float = math.inf          # current ceiling after voltage-limit step-downs
    in_rest: bool = False
    phase_elapsed: int = 0         # samples in the current pulse phase
    stage: int = 0                 # stage index last commanded
    stages_effective: int = 1      # stages whose switch actually lowered the current
    last_applied: float = 0.0      # last non-zero current applied
    extra: Dict[str, float] = field(default_factory=dict)


class ProfileFamily(ABC):
    family_id: ClassVar[str]
    label: ClassVar[str]
    n_stages: ClassVar[int] = 1

    @classmethod
    @abstractmethod
    def param_bounds(cls) -> Dict[str, Tuple[float, float]]:
        ...

    @classmethod
    @abstractmethod
    def from_dict(cls, values: Dict[str, float]) -> ProfileParams:
        ...

    @classmethod
    @abstractmethod
    def sample_random(cls, rng: np.random.Generator) -> ProfileParams:
        ...

    @classmethod
    def seed_params(cls) -> List[ProfileParams]:
        return []

    @classmethod
    def param_names(cls) -> List[str]:
        return list(cls.param_bounds().keys())

    @classmethod
    def search_space(cls):
        from skopt.space import Categorical, Real
        dims = []
        for name, (lo, hi) in cls.param_bounds().items():
            if discrete_current() and name in _CURRENT_PARAM_NAMES:
                dims.append(Categorical(_levels_in(lo, hi) or list(_current_levels()), name=name))
            else:
                dims.append(Real(float(lo), float(hi), name=name))
        return dims

    @classmethod
    def from_vector(cls, x: List[float]) -> ProfileParams:
        names = cls.param_names()
        if len(x) != len(names):
            raise ValueError(f"{cls.family_id}: expected {len(names)} params {names}, got {len(x)}")
        return cls.from_dict({k: float(v) for k, v in zip(names, x)})

    @classmethod
    def to_vector(cls, params: ProfileParams) -> List[float]:
        return [float(params.values[k]) for k in cls.param_names()]

    @classmethod
    def seed_points(cls) -> List[List[float]]:
        return [cls.to_vector(p) for p in cls.seed_params()]

    @classmethod
    def _unique(cls, seeds: List[Dict[str, float]]) -> List[ProfileParams]:
        out, seen = [], set()
        for s in seeds:
            p = cls.from_dict(s)
            key = tuple(sorted(p.values.items()))
            if key not in seen:
                seen.add(key)
                out.append(p)
        return out

    # Simulation hooks -------------------------------------------------------

    def init_context(self, params: ProfileParams) -> SimulationContext:
        return SimulationContext()

    @abstractmethod
    def command(self, state: Dict[str, float], ctx: SimulationContext, params: ProfileParams) -> Tuple[float, int]:
        """Commanded charge current (A, >= 0; 0 = rest) and its stage index."""

    def floor(self, params: ProfileParams) -> float:
        """Lowest current the voltage-limit step-down may use."""
        return float(min(_current_levels())) if discrete_current() else float(space().min_charge_a)

    def v_limit(self, params: ProfileParams, v_max: float) -> float:
        return float(v_max)

    def phase_remaining(self, ctx: SimulationContext) -> Optional[int]:
        """Samples left in a timed phase (pulsed only)."""
        return None

    def advance(self, ctx: SimulationContext, n: int) -> None:
        """Account ``n`` simulated samples."""


def _two_step_soc_bounds() -> Tuple[float, float]:
    b = space()
    lo = _soc_start() + b.min_stage_dsoc
    hi = min(b.soc_switch_max, reachable_soc())
    return lo, max(lo + 1e-3, hi)


def _three_step_soc_bounds():
    b = space()
    start = _soc_start()
    soc_hi = min(b.soc_switch_max, reachable_soc())
    soc1_lo = start + b.min_stage1_dsoc
    soc1_hi = max(soc1_lo + 1e-3, soc_hi - b.min_stage_gap_dsoc)
    soc2_lo = soc1_lo + b.min_stage_gap_dsoc
    soc2_hi = max(soc2_lo + 1e-3, soc_hi)
    return (soc1_lo, soc1_hi), (soc2_lo, soc2_hi)


class CCCVFamily(ProfileFamily):
    """Constant current ``i_cc`` until ``v_cv``, then the discrete CV step-down."""

    family_id = "cccv"
    label = "CCCV"

    @classmethod
    def param_bounds(cls) -> Dict[str, Tuple[float, float]]:
        b = space()
        return {"i_cc": b.i_bounds(), "v_cv": b.v_cv_bounds()}

    @classmethod
    def from_dict(cls, values: Dict[str, float]) -> ProfileParams:
        b = space()
        i_cc = float(np.clip(values["i_cc"], *b.i_bounds()))
        if discrete_current():
            i_cc = snap_current(i_cc)
        v_cv = float(np.clip(values["v_cv"], *b.v_cv_bounds()))
        return ProfileParams(cls.family_id, {"i_cc": i_cc, "v_cv": v_cv})

    @classmethod
    def sample_random(cls, rng):
        b = space()
        return cls.from_dict({"i_cc": _sample_current(rng, *b.i_bounds()),
                              "v_cv": float(rng.uniform(*b.v_cv_bounds()))})

    @classmethod
    def seed_params(cls):
        b = space()
        v_lo, v_hi = b.v_cv_bounds()
        seeds = [{"i_cc": i, "v_cv": v_hi} for i in _levels_in(*b.i_bounds())]
        seeds += [{"i_cc": 2.0, "v_cv": v} for v in (v_lo, 0.5 * (v_lo + v_hi))]
        return cls._unique(seeds)

    def command(self, state, ctx, params):
        return params.values["i_cc"], 0

    def v_limit(self, params, v_max):
        return min(float(v_max), params.values["v_cv"])


class TwoStepFamily(ProfileFamily):
    """``i1`` until ``soc_switch``, then ``i2 < i1``."""

    family_id = "two_step"
    label = "Two-step"
    n_stages = 2

    @classmethod
    def param_bounds(cls) -> Dict[str, Tuple[float, float]]:
        b = space()
        levels = _current_levels()
        i_lo, i_hi = b.i_bounds()
        if discrete_current():
            i1 = (levels[1], i_hi)
            i2 = (i_lo, levels[-2])
        else:
            i1 = (min(i_lo + b.min_step_di_a, i_hi), i_hi)
            i2 = (i_lo, i_hi - b.min_step_di_a)
        return {"i1": i1, "i2": i2, "soc_switch": _two_step_soc_bounds()}

    @classmethod
    def from_dict(cls, values: Dict[str, float]) -> ProfileParams:
        b = space()
        (i1_lo, i1_hi), (i2_lo, _), soc_b = cls.param_bounds().values()
        i1 = float(np.clip(values["i1"], i1_lo, i1_hi))
        if discrete_current():
            i1 = snap_current(i1)
            i1 = max(i1, i1_lo)
            i2 = _strictly_below(float(values["i2"]), i1, min(_current_levels()))
        else:
            i2 = float(np.clip(values["i2"], i2_lo, i1 - b.min_step_di_a))
        soc_sw = float(np.clip(values["soc_switch"], *soc_b))
        return ProfileParams(cls.family_id, {"i1": i1, "i2": i2, "soc_switch": soc_sw})

    @classmethod
    def sample_random(cls, rng):
        (i1_lo, i1_hi), _, soc_b = cls.param_bounds().values()
        i1 = _sample_current(rng, i1_lo, i1_hi)
        i2 = _sample_current(rng, space().i_min_a, i1 - 1e-6)
        return cls.from_dict({"i1": i1, "i2": i2, "soc_switch": float(rng.uniform(*soc_b))})

    @classmethod
    def seed_params(cls):
        soc_lo, soc_hi = _two_step_soc_bounds()
        mid = 0.5 * (soc_lo + soc_hi)
        return cls._unique([
            {"i1": 3.0, "i2": 1.5, "soc_switch": mid},
            {"i1": 2.0, "i2": 1.0, "soc_switch": mid},
            {"i1": 4.5, "i2": 2.0, "soc_switch": soc_lo},
            {"i1": 2.0, "i2": 1.5, "soc_switch": soc_hi},
        ])

    def command(self, state, ctx, params):
        v = params.values
        return (v["i1"], 0) if float(state["soc"]) < v["soc_switch"] else (v["i2"], 1)


class ThreeStepFamily(ProfileFamily):
    """``i1`` until ``soc1``, ``i2`` until ``soc2``, then ``i3``, with ``i1 > i2 > i3``."""

    family_id = "three_step"
    label = "Three-step"
    n_stages = 3

    @classmethod
    def param_bounds(cls) -> Dict[str, Tuple[float, float]]:
        b = space()
        levels = _current_levels()
        i_lo, i_hi = b.i_bounds()
        soc1, soc2 = _three_step_soc_bounds()
        if discrete_current():
            cur = {"i1": (levels[2], i_hi), "i2": (levels[1], levels[-2]), "i3": (i_lo, levels[-3])}
        else:
            d = b.min_step_di_a
            cur = {"i1": (i_lo + 2 * d, i_hi), "i2": (i_lo + d, i_hi - d), "i3": (i_lo, i_hi - 2 * d)}
        return {**cur, "soc1": soc1, "soc2": soc2}

    @classmethod
    def from_dict(cls, values: Dict[str, float]) -> ProfileParams:
        b = space()
        bounds = cls.param_bounds()
        i1 = float(np.clip(values["i1"], *bounds["i1"]))
        if discrete_current():
            lv = _current_levels()
            i1 = max(snap_current(i1), bounds["i1"][0])
            i2 = _strictly_below(float(values["i2"]), i1, lv[1])
            i3 = _strictly_below(float(values["i3"]), i2, lv[0])
        else:
            d = b.min_step_di_a
            i2 = float(np.clip(values["i2"], bounds["i2"][0], i1 - d))
            i3 = float(np.clip(values["i3"], bounds["i3"][0], i2 - d))
        soc1 = float(np.clip(values["soc1"], *bounds["soc1"]))
        soc2 = float(np.clip(values["soc2"], max(bounds["soc2"][0], soc1 + b.min_stage_gap_dsoc),
                             max(bounds["soc2"][1], soc1 + b.min_stage_gap_dsoc)))
        return ProfileParams(cls.family_id, {"i1": i1, "i2": i2, "i3": i3, "soc1": soc1, "soc2": soc2})

    @classmethod
    def sample_random(cls, rng):
        b = space()
        bounds = cls.param_bounds()
        i1 = _sample_current(rng, *bounds["i1"])
        i2 = _sample_current(rng, bounds["i2"][0], min(bounds["i2"][1], i1 - 1e-6))
        i3 = _sample_current(rng, bounds["i3"][0], min(bounds["i3"][1], i2 - 1e-6))
        soc1 = float(rng.uniform(*bounds["soc1"]))
        soc2_lo = max(bounds["soc2"][0], soc1 + b.min_stage_gap_dsoc)
        soc2 = float(rng.uniform(soc2_lo, max(soc2_lo + 1e-6, bounds["soc2"][1])))
        return cls.from_dict({"i1": i1, "i2": i2, "i3": i3, "soc1": soc1, "soc2": soc2})

    @classmethod
    def seed_params(cls):
        b = space()
        (s1_lo, s1_hi), (_, s2_hi) = _three_step_soc_bounds()
        mid1 = 0.5 * (s1_lo + s1_hi)
        return cls._unique([
            {"i1": 3.0, "i2": 2.0, "i3": 1.0, "soc1": mid1, "soc2": mid1 + b.min_stage_gap_dsoc},
            {"i1": 4.5, "i2": 3.0, "i3": 1.5, "soc1": s1_lo, "soc2": s1_lo + b.min_stage_gap_dsoc},
            {"i1": 2.0, "i2": 1.5, "i3": 1.0, "soc1": mid1, "soc2": s2_hi},
        ])

    def command(self, state, ctx, params):
        soc, v = float(state["soc"]), params.values
        if soc < v["soc1"]:
            return v["i1"], 0
        if soc < v["soc2"]:
            return v["i2"], 1
        return v["i3"], 2


class PulsedFamily(ProfileFamily):
    """``pulse_on_min`` at ``i_charge``, then ``pulse_rest_min`` at 0 A, repeated.

    The voltage-limit step-down may go down to ``i_floor``.
    """

    family_id = "pulsed"
    label = "Pulsed"

    @classmethod
    def param_bounds(cls) -> Dict[str, Tuple[float, float]]:
        b = space()
        return {
            "i_charge": b.i_bounds(),
            "pulse_on_min": (b.pulse_on_min_min, b.pulse_on_max_min),
            "rest_fraction": (b.rest_fraction_min, b.rest_fraction_max),
            "i_floor": b.i_bounds(),
        }

    @classmethod
    def from_dict(cls, values: Dict[str, float]) -> ProfileParams:
        b = space()
        i_charge = float(np.clip(values["i_charge"], *b.i_bounds()))
        i_floor = float(np.clip(values["i_floor"], b.i_min_a, i_charge))
        if discrete_current():
            i_charge = snap_current(i_charge)
            allowed = [lv for lv in _current_levels() if lv <= i_charge + 1e-9]
            i_floor = min(allowed, key=lambda lv: (abs(lv - i_floor), lv))
        pulse_on = float(np.clip(values["pulse_on_min"], b.pulse_on_min_min, b.pulse_on_max_min))
        rest_frac = float(np.clip(values["rest_fraction"], b.rest_fraction_min, b.rest_fraction_max))
        return ProfileParams(cls.family_id, {
            "i_charge": i_charge, "pulse_on_min": pulse_on, "rest_fraction": rest_frac,
            "pulse_rest_min": pulse_on * rest_frac, "i_floor": i_floor,
        })

    @classmethod
    def sample_random(cls, rng):
        b = space()
        i_charge = _sample_current(rng, *b.i_bounds())
        return cls.from_dict({
            "i_charge": i_charge,
            "pulse_on_min": float(rng.uniform(b.pulse_on_min_min, b.pulse_on_max_min)),
            "rest_fraction": float(rng.uniform(b.rest_fraction_min, b.rest_fraction_max)),
            "i_floor": _sample_current(rng, b.i_min_a, i_charge),
        })

    @classmethod
    def seed_params(cls):
        base = {"pulse_on_min": 10.0, "rest_fraction": 0.5}
        return cls._unique([
            {**base, "i_charge": 2.0, "i_floor": 1.0},
            {**base, "i_charge": 3.0, "i_floor": 1.5},
            {**base, "i_charge": 4.5, "i_floor": 2.0},
        ])

    def floor(self, params):
        return float(params.values["i_floor"])

    def init_context(self, params):
        ctx = SimulationContext()
        ctx.extra["on_s"] = max(1, int(round(params.values["pulse_on_min"] * 60.0)))
        ctx.extra["rest_s"] = max(1, int(round(params.values["pulse_rest_min"] * 60.0)))
        return ctx

    def command(self, state, ctx, params):
        length = ctx.extra["rest_s"] if ctx.in_rest else ctx.extra["on_s"]
        if ctx.phase_elapsed >= length:
            ctx.in_rest = not ctx.in_rest
            ctx.phase_elapsed = 0
        return (0.0, 0) if ctx.in_rest else (params.values["i_charge"], 0)

    def phase_remaining(self, ctx):
        length = ctx.extra["rest_s"] if ctx.in_rest else ctx.extra["on_s"]
        return int(max(1, length - ctx.phase_elapsed))

    def advance(self, ctx, n):
        ctx.phase_elapsed += int(n)


FAMILY_REGISTRY: Dict[str, Type[ProfileFamily]] = {
    CCCVFamily.family_id: CCCVFamily,
    TwoStepFamily.family_id: TwoStepFamily,
    ThreeStepFamily.family_id: ThreeStepFamily,
    PulsedFamily.family_id: PulsedFamily,
}


def get_family(family_id: str) -> ProfileFamily:
    if family_id not in FAMILY_REGISTRY:
        raise KeyError(f"Unknown family {family_id!r}")
    return FAMILY_REGISTRY[family_id]()


def params_from_dict(raw: Dict[str, Any]) -> ProfileParams:
    """Rebuild saved params (``family_id`` plus values) for the bound session."""
    fid = str(raw["family_id"])
    values = {k: float(v) for k, v in raw.items() if k != "family_id"}
    if fid == "pulsed" and "rest_fraction" not in values:
        values["rest_fraction"] = values["pulse_rest_min"] / max(values["pulse_on_min"], 1e-9)
    return FAMILY_REGISTRY[fid].from_dict(values)


# ── hybrid calendar + cyclic degradation model ──────────────────────────────
#
#     Q_cal(SOC, T, t_h) = A_cal * exp(B_cal*SOC) * exp(-(Ea_cal + C_cal*SOC) / (R*T_K)) * t_h ** z_cal
#     Q_cyc(Ah, T, C)    = B_cyc(C) * exp(-Ea_cyc(C) / (R*T_K)) * Ah ** z_cyc(C)
#     Q_total            = Q_cal + Q_cyc
#
# Coefficients are the frozen pooled fit in ``config.DEGRADATION``. The fitting
# code is not part of this repository. The cyclic coefficients live on a
# C-rate grid (``{0.5, 1.0, 2.0}``); throughput at another C-rate is split
# between the two neighbouring nodes with linear ("tent") weights, clamped
# outside the grid. A session is scored with the session-mean closed form
# (``session_closed_form``): mean SOC and mean temperature over the session,
# charge-only Ah, and the mean charging C-rate.
#
# C-rate is nominal-capacity normalized: ``|I| / q_nominal_ah`` with
# ``q_nominal_ah = 2.2``. That is the denominator these coefficients were
# fitted with. A 1.0 A charge is 1/2.2 = 0.4545 C, which is the value stored
# on the saved CCCV baselines. SOC integration and task energy use
# ``Q_available`` from the reference discharge. Those two capacities are not
# interchangeable, and ``q_nominal_ah`` is not replaced by ``Q_available``.

R_UNIVERSAL = 8.314          # J mol^-1 K^-1
KELVIN_OFFSET = 273.15
MIN_KELVIN = 200.0
Z_FLOOR = 1e-6


@dataclass(frozen=True)
class DegradationParameters:
    """Calibrated physical coefficients. No reward weights live here."""

    A_cal: float
    B_cal: float
    C_cal: float
    Ea_cal: float
    z_cal: float
    c_rate_bins: Tuple[float, ...]
    B_cyc: Tuple[float, ...]
    Ea_cyc: Tuple[float, ...]
    z_cyc: Tuple[float, ...]
    R: float = R_UNIVERSAL
    q_nominal_ah: float = 2.2
    provenance: str = "unspecified"

    def __post_init__(self) -> None:
        n = len(self.c_rate_bins)
        for name in ("B_cyc", "Ea_cyc", "z_cyc"):
            if len(getattr(self, name)) != n:
                raise ValueError(
                    f"{name} has {len(getattr(self, name))} entries, expected {n}"
                )
        if list(self.c_rate_bins) != sorted(self.c_rate_bins):
            raise ValueError("c_rate_bins must be ascending")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "A_cal": float(self.A_cal),
            "B_cal": float(self.B_cal),
            "C_cal": float(self.C_cal),
            "Ea_cal": float(self.Ea_cal),
            "z_cal": float(self.z_cal),
            "c_rate_bins": [float(x) for x in self.c_rate_bins],
            "B_cyc": [float(x) for x in self.B_cyc],
            "Ea_cyc": [float(x) for x in self.Ea_cyc],
            "z_cyc": [float(x) for x in self.z_cyc],
            "R": float(self.R),
            "q_nominal_ah": float(self.q_nominal_ah),
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DegradationParameters":
        return cls(
            A_cal=float(d["A_cal"]),
            B_cal=float(d["B_cal"]),
            C_cal=float(d["C_cal"]),
            Ea_cal=float(d["Ea_cal"]),
            z_cal=float(d["z_cal"]),
            c_rate_bins=tuple(float(x) for x in d["c_rate_bins"]),
            B_cyc=tuple(float(x) for x in d["B_cyc"]),
            Ea_cyc=tuple(float(x) for x in d["Ea_cyc"]),
            z_cyc=tuple(float(x) for x in d["z_cyc"]),
            R=float(d.get("R", R_UNIVERSAL)),
            q_nominal_ah=float(d.get("q_nominal_ah", 2.2)),
            provenance=str(d.get("provenance", "unspecified")),
        )

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "DegradationParameters":
        """Deployed pooled fit stored in ``config.DEGRADATION``."""
        del path
        return cls.from_dict(DEGRADATION)



def kelvin(t_c) -> np.ndarray:
    return np.maximum(np.asarray(t_c, dtype=np.float64) + KELVIN_OFFSET, MIN_KELVIN)


def tent_weights(c_rate, bins: Sequence[float]) -> np.ndarray:
    """Linear split of throughput between neighbouring C-rate grid nodes.

    Returns shape ``(..., n_bins)`` rows summing to 1. Continuous in ``c_rate``;
    clamped to the end node outside the grid.
    """
    c = np.abs(np.asarray(c_rate, dtype=np.float64))
    g = np.asarray(bins, dtype=np.float64)
    n = g.size
    w = np.zeros(c.shape + (n,), dtype=np.float64)
    if n == 1:
        w[..., 0] = 1.0
        return w
    cc = np.clip(c, g[0], g[-1])
    hi = np.clip(np.searchsorted(g, cc, side="left"), 1, n - 1)
    lo = hi - 1
    span = g[hi] - g[lo]
    frac = np.where(span > 0, (cc - g[lo]) / span, 0.0)
    idx = np.indices(c.shape)
    w[(*idx, lo)] = 1.0 - frac
    w[(*idx, hi)] += frac
    return w


def bin_throughput(
    c_rate, ah, bins: Sequence[float],
) -> np.ndarray:
    """Sum ``ah`` into C-rate bins using tent weights. Returns ``(n_bins,)``."""
    c = np.asarray(c_rate, dtype=np.float64).ravel()
    a = np.asarray(ah, dtype=np.float64).ravel()
    if c.size == 0:
        return np.zeros(len(bins))
    return (tent_weights(c, bins) * a[:, None]).sum(axis=0)


class HybridDegradationModel:
    """Evaluate the calibrated model: closed form, cumulative, or per-session."""

    def __init__(self, params: DegradationParameters):
        self.p = params
        self._bins = np.asarray(params.c_rate_bins, dtype=np.float64)
        self._B = np.asarray(params.B_cyc, dtype=np.float64)
        self._Ea = np.asarray(params.Ea_cyc, dtype=np.float64)
        self._z = np.maximum(np.asarray(params.z_cyc, dtype=np.float64), Z_FLOOR)
        self._z_cal = max(float(params.z_cal), Z_FLOOR)

    # ── stress-dependent rate coefficients ──────────────────────────────────

    def calendar_k(self, soc, t_c) -> np.ndarray:
        """k in Q_cal = k * t_h**z_cal."""
        p = self.p
        s = np.clip(np.asarray(soc, dtype=np.float64), 0.0, 1.0)
        return (
            p.A_cal
            * np.exp(p.B_cal * s)
            * np.exp(-(p.Ea_cal + p.C_cal * s) / (p.R * kelvin(t_c)))
        )

    def cyclic_k_bins(self, t_c) -> np.ndarray:
        """k per grid node in Q_cyc,b = k_b * Ah_b**z_b. Shape ``(..., n_bins)``."""
        tk = kelvin(t_c)
        return self._B * np.exp(-self._Ea / (self.p.R * np.atleast_1d(tk)[..., None]))

    def cyclic_coeffs_at(self, c_rate) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Coefficients linearly interpolated to an arbitrary C-rate (reporting)."""
        c = np.abs(np.asarray(c_rate, dtype=np.float64))
        return (
            np.interp(c, self._bins, self._B),
            np.interp(c, self._bins, self._Ea),
            np.interp(c, self._bins, self._z),
        )

    # ── closed forms (constant stress) ──────────────────────────────────────

    def q_calendar(self, soc, t_c, t_hours) -> np.ndarray:
        t_h = np.maximum(np.asarray(t_hours, dtype=np.float64), 0.0)
        return self.calendar_k(soc, t_c) * np.power(t_h, self._z_cal)

    def q_cyclic_binned(self, ah_bins, t_c) -> np.ndarray:
        """Q_cyc from per-bin throughput. ``ah_bins`` shape ``(..., n_bins)``."""
        a = np.maximum(np.asarray(ah_bins, dtype=np.float64), 0.0)
        k = self.cyclic_k_bins(t_c)
        return np.sum(k * np.power(a, self._z), axis=-1)

    def q_cyclic(self, ah, t_c, c_rate) -> np.ndarray:
        """Q_cyc for throughput ``ah`` all delivered at a single C-rate."""
        a = np.atleast_1d(np.asarray(ah, dtype=np.float64))
        w = tent_weights(np.atleast_1d(np.asarray(c_rate, dtype=np.float64)), self._bins)
        out = self.q_cyclic_binned(w * a[..., None], t_c)
        return out if np.ndim(ah) else float(np.asarray(out).ravel()[0])

    def session_closed_form(
        self,
        *,
        current_a: np.ndarray,
        temperature_c: np.ndarray,
        soc: np.ndarray,
        dt_s: float = 1.0,
        rest_current_threshold_a: float = 0.01,
    ) -> Dict[str, float]:
        """Paper session-mean closed form (Eqs. calendar + cyclic).

        Calendar uses full-session mean SOC / T and elapsed hours.
        Cyclic uses charge-only Ah and mean charge C-rate, with the calibrated
        C-rate grid (tent interpolation of B_cyc, Ea_cyc, z_cyc).

        Inputs follow the calibration convention. ``current_a`` uses the NASA
        sign (negative on charge). ``soc`` is the caller trajectory; the
        simulator builds it with ``Q_available``. ``temperature_c`` is Celsius.
        The C-rate is ``|I| / q_nominal_ah`` (2.2 Ah), not ``|I| / Q_available``.
        Ah throughput is the measured charge ∫|I| dt and does not use either capacity.
        """
        i = np.asarray(current_a, dtype=np.float64)
        t_c = np.asarray(temperature_c, dtype=np.float64)
        s = np.asarray(soc, dtype=np.float64)
        n = int(i.size)
        duration_h = n * float(dt_s) / 3600.0
        charging = i < -abs(float(rest_current_threshold_a))
        # Nominal-capacity C-rate. Do not substitute Q_available.
        q_nominal_ah = float(self.p.q_nominal_ah)
        if charging.any():
            ah = float(np.sum(np.abs(i[charging])) * float(dt_s) / 3600.0)
            c_rate = float(np.mean(np.abs(i[charging])) / max(q_nominal_ah, 1e-12))
        else:
            ah, c_rate = 0.0, 0.0
        mean_soc = float(s.mean()) if s.size else 0.0
        mean_t = float(t_c.mean()) if t_c.size else 25.0
        q_cal = float(np.asarray(self.q_calendar(mean_soc, mean_t, duration_h)).ravel()[0])
        q_cyc = float(self.q_cyclic(ah, mean_t, c_rate))
        return {
            "duration_h": duration_h,
            "mean_soc": mean_soc,
            "mean_temperature_c": mean_t,
            "ah_throughput": ah,
            "nominal_c_rate": c_rate,
            "delta_soc": float(s[-1] - s[0]) if s.size else 0.0,
            "q_calendar": q_cal,
            "q_cyclic": q_cyc,
            "q_total": q_cal + q_cyc,
        }


# ── reward and energy ────────────────────────────────────────────────────────
#
#     R = w_soc * ΔSOC − w_loss * Q_loss − w_time * t_h^{z_time}
#
# Q_loss is the hybrid model above in its session-mean closed form.

def full_capacity_joules(q_rated_as: float, v_nom: float) -> float:
    return float(q_rated_as) * float(v_nom)


def energy_required_j(q_rated_as: float, energy_fraction: float, v_nom: float) -> float:
    return float(energy_fraction) * full_capacity_joules(q_rated_as, v_nom)


def energy_delivered_j(voltage_v, current_a, time_s) -> float:
    v = np.asarray(voltage_v, dtype=np.float64)
    i = np.asarray(current_a, dtype=np.float64)
    t = np.asarray(time_s, dtype=np.float64)
    if v.size == 0:
        return 0.0
    power_w = -v * i
    if t.size <= 1:
        return float(max(0.0, power_w[0] * 1.0))
    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(max(0.0, trapz(power_w, t)))


def effective_family(family_id: str, stages_reached: int, n_stages: int) -> str:
    """Family the simulated current actually followed.

    A step whose switch never lowered the current is dropped. A step profile
    left with one stage is the same current as a CCCV at the voltage limit
    (constant current, then the discrete step-down), so it is reported as CCCV.
    """
    if family_id in ("two_step", "three_step") and stages_reached < n_stages:
        return "cccv" if stages_reached <= 1 else "two_step"
    return family_id


def score_session(
    session: Dict[str, Any],
    *,
    model: HybridDegradationModel,
    spec: RewardSpec,
) -> Dict[str, Any]:
    i = np.asarray(session["current_a"], dtype=np.float64)
    v = np.asarray(session["voltage_v"], dtype=np.float64)
    t_c = np.asarray(session["temperature_c"], dtype=np.float64)
    soc = np.asarray(session["soc"], dtype=np.float64)
    time_s = np.asarray(session["time_s"], dtype=np.float64)
    duration_s = float(i.size)
    duration_min = duration_s / 60.0

    e_del = energy_delivered_j(v, i, time_s)
    e_req = float(session["energy_required_j"])
    e_norm = float(e_del / max(e_req, 1e-12))

    deg = model.session_closed_form(current_a=i, temperature_c=t_c, soc=soc, dt_s=1.0)
    q_total = float(deg["q_total"])
    soc0 = float((session.get("initial_state") or {}).get("soc", soc[0] if soc.size else 0.0))
    delta_soc = float(soc[-1] - soc0) if soc.size else 0.0
    t_h = float(deg["duration_h"])
    time_raw = (t_h ** spec.z_time) if t_h > 0.0 else 0.0

    soc_term = spec.w_soc * delta_soc
    q_term = spec.w_loss * q_total
    time_term = spec.w_time * time_raw
    reward = REWARD_SCALE * float(soc_term - q_term - time_term)
    if not np.isfinite(reward):
        reward = -1e6 * REWARD_SCALE

    shortfall = max(0.0, 1.0 - e_norm)
    peak_v = float(v.max()) if v.size else 0.0
    v_over = max(0.0, peak_v - float(session["v_max"]))
    # Penalties are on the same scale as the reward, so a charge that misses
    # the energy target cannot outrank one that finishes.
    penalty = REWARD_SCALE * (
        spec.energy_shortfall_penalty_scale * shortfall
        + spec.voltage_ceiling_penalty_scale * v_over
    )
    feasible = (e_del >= e_req - 1e-3) and v_over <= 1e-6
    loss = -float(reward) + spec.duration_loss_weight * duration_min + penalty
    stages = int(session.get("stages_reached", 1))
    n_stages = int(session.get("n_stages", 1))
    return {
        "reward": float(reward),
        "loss": float(loss),
        "feasible": bool(feasible),
        "soc_reward": float(soc_term),
        "qloss_penalty": float(q_term),
        "time_penalty": float(time_term),
        "time_penalty_raw": float(time_raw),
        "e_delivered_j": e_del,
        "e_required_j": e_req,
        "e_norm": float(e_norm),
        "delta_soc": delta_soc,
        "soc_end": float(soc[-1]) if soc.size else 0.0,
        "q_calendar": float(deg["q_calendar"]),
        "q_cyclic": float(deg["q_cyclic"]),
        "q_total": q_total,
        "ah_throughput": float(deg["ah_throughput"]),
        "nominal_c_rate": float(deg["nominal_c_rate"]),
        "mean_soc": float(deg["mean_soc"]),
        "duration_s": duration_s,
        "duration_h": t_h,
        "duration_min": duration_min,
        "peak_v": peak_v,
        "peak_t": float(t_c.max()) if t_c.size else 0.0,
        "mean_t": float(deg["mean_temperature_c"]),
        "end_reason": session.get("end_reason"),
        "energy_shortfall": float(shortfall),
        "penalty": float(penalty),
        "levels_used": list(session.get("levels_used", [])),
        "stages_reached": stages,
        "n_stages": n_stages,
        "effective_family": effective_family(str(session.get("family_id")), stages, n_stages),
    }


# ── closed-loop charging rollout on the frozen twin ─────────────────────────

class ChargingSimulator:
    """One sample per second (see ``check_twin_timestep.py``)."""

    def __init__(
        self,
        bdt: FrozenBDT,
        *,
        q_rated_as: float,
        session: SessionSpec,
        v_nom: float,
        thermal: Optional[LumpedThermalModel] = None,
        ocv: Optional[OcvCurve] = None,
        thermal_residual: Optional[Any] = None,
    ):
        self.bdt = bdt
        self.q_rated_as = float(q_rated_as)
        self.session = session
        self.v_nom = float(v_nom)
        if (thermal is None) != (ocv is None):
            raise ValueError("the lumped thermal model needs both `thermal` and `ocv`")
        self.thermal = thermal
        self.ocv = ocv
        # Optional residual Transformer (4b). Applied once on the finished
        # lumped temperature trajectory so physics T carries closed-loop state;
        # aging / reward then see T_hat = T_physics + residual.
        self.thermal_residual = thermal_residual
        self.energy_full_j = full_capacity_joules(self.q_rated_as, self.v_nom)
        self.energy_required_j = energy_required_j(self.q_rated_as, session.energy_fraction, self.v_nom)

    def with_session(self, session: SessionSpec) -> "ChargingSimulator":
        """Same cell and twin, different session (energy target or time limit)."""
        return ChargingSimulator(
            self.bdt, q_rated_as=self.q_rated_as, session=session, v_nom=self.v_nom,
            thermal=self.thermal, ocv=self.ocv, thermal_residual=self.thermal_residual,
        )

    def _cut_at_energy(self, i_all, v_all, t_all, n_last: int) -> Optional[int]:
        i_arr = np.asarray(i_all, dtype=np.float64)
        v_arr = np.asarray(v_all, dtype=np.float64)
        t_arr = np.arange(i_arr.size, dtype=np.float64)
        target = self.energy_required_j - 1e-3
        if energy_delivered_j(v_arr, i_arr, t_arr) < target:
            return None
        lo, hi = max(1, i_arr.size - n_last), i_arr.size
        while lo < hi:
            mid = (lo + hi) // 2
            if energy_delivered_j(v_arr[:mid], i_arr[:mid], t_arr[:mid]) >= target:
                hi = mid
            else:
                lo = mid + 1
        return hi

    def simulate(self, initial_state: Dict[str, float], params: ProfileParams,
                 *, family: Optional[ProfileFamily] = None) -> Dict:
        family = family or get_family(params.family_id)
        sess = self.session
        state = dict(initial_state)
        state.setdefault("age", 0.0)
        state["soc"] = float(state.get("soc", sess.soc_start))
        soc0 = state["soc"]
        ctx = family.init_context(params)
        max_s = int(round(sess.max_duration_min * 60.0))
        v_lim = family.v_limit(params, sess.v_max)
        floor = family.floor(params)
        i_all: List[float] = []
        v_all: List[float] = []
        t_all: List[float] = []
        n_unstable = 0
        end_reason = "time limit"

        while len(i_all) < max_s:
            cmd, stage = family.command(state, ctx, params)
            i_now = 0.0 if cmd <= 0.0 else float(min(cmd, ctx.cap))
            if int(stage) > ctx.stage:
                # A stage counts only if its switch lowered the current; when the
                # voltage limit already forced the current down, the switch is a no-op.
                if i_now < ctx.last_applied - 1e-9:
                    ctx.stages_effective += 1
                ctx.stage = int(stage)
            if i_now > 0.0:
                ctx.last_applied = i_now
            n_req = min(int(sess.decision_interval_s), max_s - len(i_all))
            rem = family.phase_remaining(ctx)
            if rem is not None:
                n_req = min(n_req, rem)
            # One decision block at constant current. The twin runs in its
            # 150 s training windows (twin.FrozenBDT.step_profile); a block that
            # reaches a window edge is finished in the next window with the same
            # command, so decisions stay on the 30 s grid.
            parts_v: List[np.ndarray] = []
            parts_t: List[np.ndarray] = []
            hit, left = False, n_req
            while left > 0 and not hit:
                n_piece = min(left, self.bdt.window_room(state))
                next_state, v_traj, t_traj, hit = self.bdt.single_step(
                    state, -i_now, n_steps=n_piece, v_ceiling=v_lim,
                )
                n_got = int(v_traj.size)
                if n_got == 0:
                    break
                piece = np.full(n_got, -i_now, dtype=np.float64)
                next_state = dict(next_state)
                if self.thermal is not None:
                    # Temperature from Eq. (1)–(3) (Xue et al. 2026), driven by the
                    # twin's terminal voltage. T_bat comes from state["t0"]; T_env
                    # is the session ambient and is not reset to the battery temperature.
                    # SOC uses this simulator's Q_available, the same capacity the
                    # thermal calibration counts with.
                    t_env = float(state.get("t_env", sess.ambient_t0_c))
                    soc_k = np.clip(state["soc"] - np.cumsum(piece) / self.q_rated_as, 0.0, 1.0)
                    t_traj = self.thermal.rollout(
                        state["t0"], t_env, piece, v_traj,
                        self.ocv.voltage_from_soc(soc_k), soc_k,
                    )
                    next_state["t0"] = float(t_traj[-1])
                    n_unstable += int(self.thermal.last_stability["n_unstable"])
                next_state["soc"] = float(np.clip(
                    state["soc"] + float(np.sum(-piece)) / self.q_rated_as, 0.0, 1.0,
                ))
                parts_v.append(np.asarray(v_traj, dtype=np.float64))
                parts_t.append(np.asarray(t_traj, dtype=np.float64))
                state = next_state
                left -= n_got
            v_traj = np.concatenate(parts_v) if parts_v else np.empty(0)
            t_traj = np.concatenate(parts_t) if parts_t else np.empty(0)
            n = int(v_traj.size)
            profile = np.full(n, -i_now, dtype=np.float64)
            family.advance(ctx, n)
            i_all.extend(profile.tolist())
            v_all.extend(v_traj.tolist())
            t_all.extend(t_traj.tolist())

            if sess.constraint_mode == "energy" and n > 0:
                cut = self._cut_at_energy(i_all, v_all, t_all, n)
                if cut is not None:
                    i_all, v_all, t_all = i_all[:cut], v_all[:cut], t_all[:cut]
                    end_reason = "energy target"
                    break
            if hit:
                lower = step_down(i_now, floor) if i_now > 0.0 else None
                if lower is None:
                    end_reason = "voltage limit at minimum current"
                    break
                ctx.cap = lower
            if state["soc"] >= 1.0 - 1e-6:
                end_reason = "SoC full"
                break

        i_arr = np.asarray(i_all, dtype=np.float64)
        v_arr = np.asarray(v_all, dtype=np.float64)
        t_arr = np.asarray(t_all, dtype=np.float64)
        soc_traj = (np.clip(soc0 + np.cumsum(-i_arr) / self.q_rated_as, 0.0, 1.0)
                    if i_arr.size else np.asarray([soc0], dtype=np.float64))
        if self.thermal_residual is not None and t_arr.size and self.ocv is not None:
            from temperature_twin.thermal_transformer import residual_on_physics
            u = np.asarray(self.ocv.voltage_from_soc(soc_traj), dtype=np.float64)
            t_env = float(initial_state.get("t_env", sess.ambient_t0_c))
            age = float(initial_state.get("age", 0.0))
            residual = residual_on_physics(
                self.thermal_residual, i_arr, v_arr, u, soc_traj, t_arr,
                t_ref=t_env, age=age, device=next(self.thermal_residual.parameters()).device,
            )
            t_arr = t_arr.astype(np.float64) + residual.astype(np.float64)
        levels: List[float] = []
        for x in np.round(-i_arr, 4):
            if x > 0.0 and (not levels or levels[-1] != float(x)):
                levels.append(float(x))
        return {
            "initial_state": dict(initial_state),
            "profile_params": params.to_dict(),
            "family_id": params.family_id,
            "time_s": np.arange(i_arr.size, dtype=np.float64),
            "current_a": i_arr,
            "voltage_v": v_arr,
            "temperature_c": t_arr,
            "soc": soc_traj,
            "end_reason": end_reason,
            "levels_used": levels,
            "stages_reached": int(ctx.stages_effective),
            "n_stages": int(family.n_stages),
            "q_rated_as": self.q_rated_as,
            "q_available_as": self.q_rated_as,
            "t_env_c": float(initial_state.get("t_env", sess.ambient_t0_c)),
            "thermal_unstable_steps": int(n_unstable),
            "constraint_mode": sess.constraint_mode,
            "energy_fraction": sess.energy_fraction,
            "max_duration_min": sess.max_duration_min,
            "energy_required_j": self.energy_required_j,
            "energy_full_j": self.energy_full_j,
            "v_nom": self.v_nom,
            "v_max": sess.v_max,
            "decision_interval_s": sess.decision_interval_s,
        }


# ── session helpers ─────────────────────────────────────────────────────────

def start_state_and_vnom(cell: str, session: SessionSpec) -> Tuple[Dict[str, float], float]:
    ocv = load_ocv(cell)
    v0 = float(ocv.voltage_from_soc(session.soc_start))
    v_nom = float(ocv.nominal_voltage())
    return {
        "soc": float(session.soc_start),
        "v0": v0,
        "t0": float(session.battery_temperature0_c()),
        "t_env": float(session.ambient_t0_c),
        "age": 0.0,
        "i_last": 0.0,  # the session starts at rest (OCV)
    }, v_nom


def load_degradation_model() -> HybridDegradationModel:
    return HybridDegradationModel(DegradationParameters.load())


def evaluate_params(
    simulator: ChargingSimulator,
    initial_state: Dict[str, float],
    params: ProfileParams,
    *,
    model: HybridDegradationModel,
    spec: RewardSpec,
) -> Tuple[float, Dict, Dict]:
    family = get_family(params.family_id)
    session = simulator.simulate(initial_state, params, family=family)
    metrics = score_session(session, model=model, spec=spec)
    return float(metrics["loss"]), metrics, session


def make_simulator(cell: str, device: str = "auto", session: Optional[SessionSpec] = None) -> Tuple[ChargingSimulator, Dict[str, float]]:
    """Simulator for ``cell``; also binds ``session`` so the SOC bounds follow its energy target."""
    spec = OptimizationSpec.load()
    sess = spec.session if session is None else session
    bind_search(spec, session=sess)
    paths = Paths.load()
    state, v_nom = start_state_and_vnom(cell, sess)
    # SOC and the energy target use the reference-discharge capacity at this
    # age. The degradation model's C-rate grid stays on its fitted nominal
    # capacity (DEGRADATION["q_nominal_ah"]).
    q_as = available_capacity_as(cell, relative_age=float(state["age"]))
    state["q_available_as"] = q_as
    bdt = load_bdt(paths.checkpoint(cell), device=device)
    thermal_residual = None
    if sess.thermal_model == "lumped":
        thermal, ocv = load_thermal_model(cell), load_ocv(cell)
    elif sess.thermal_model == "lumped_residual":
        from temperature_twin.thermal_transformer import load_model, OUT_DIR as _THERMAL_TL_DIR
        # Closed-loop state uses lumped physics; residual corrects the finished
        # temperature trajectory used for aging / reward (avoids residual drift).
        thermal, ocv = load_thermal_model(cell), load_ocv(cell)
        ck = _THERMAL_TL_DIR / f"thermal_tl_{cell.upper()}.pt"
        if not ck.is_file():
            raise FileNotFoundError(f"train residual first: missing {ck}")
        map_dev = device
        if map_dev in (None, "auto"):
            import torch as _torch
            map_dev = "cuda" if _torch.cuda.is_available() else "cpu"
        thermal_residual = load_model(ck, map_dev)
    elif sess.thermal_model == "twin":
        if not bdt.predicts_temperature:
            raise ValueError(f"{paths.checkpoint(cell).name} predicts voltage only; use thermal_model='lumped'")
        thermal, ocv = None, None
    else:
        raise ValueError(
            f"unknown thermal_model {sess.thermal_model!r} "
            "(use 'lumped', 'lumped_residual', or 'twin')"
        )
    sim = ChargingSimulator(
        bdt, q_rated_as=q_as, session=sess, v_nom=v_nom, thermal=thermal, ocv=ocv,
        thermal_residual=thermal_residual,
    )
    return sim, state


def cccv_params(i_cc: float, *, v_cv: float = 4.20) -> ProfileParams:
    return CCCVFamily.from_dict({"i_cc": float(i_cc), "v_cv": float(v_cv)})


def jsonable_session(session: Dict) -> Dict:
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in session.items()}


def jsonable_family_result(result: Dict) -> Dict:
    return {k: (jsonable_session(v) if k == "best_session" and v is not None else v)
            for k, v in result.items()}


# ── baselines and the reward reference ─────────────────────────────────────

def _baseline_row(name: str, i_cc: float, v_cv: float, simulator, state, *, model, spec) -> Dict[str, Any]:
    params = cccv_params(i_cc, v_cv=v_cv)
    loss, metrics, session = evaluate_params(simulator, state, params, model=model, spec=spec)
    return {
        "name": name,
        "i_cc": float(params.values["i_cc"]),
        "c_rate": float(params.values["i_cc"]) / float(DEGRADATION["q_nominal_ah"]),
        "max_duration_min": float(simulator.session.max_duration_min),
        "params": params.to_dict(),
        "loss": float(loss),
        "metrics": metrics,
        "end_reason": session.get("end_reason"),
        "duration_s": int(session["current_a"].size),
        "session": jsonable_session(session),  # the trace visualization.py plots against
    }


def evaluate_baselines(simulator, initial_state, *, model, spec) -> List[Dict[str, Any]]:
    """CCCV baselines, plus the reward reference when this session has a tighter time limit.

    The reference is ``REFERENCE_BASELINE`` (CCCV 1.0 A) with the same energy
    target and the default time limit (150 min), so time is never what stops it.
    It can still miss the target when the twin reaches the voltage limit at
    1.0 A (CCCV below 1.0 A is not simulated); its ``metrics["feasible"]``
    says so, and the reward shift is then relative to that partial charge.
    """
    opt = OptimizationSpec.load()
    rows = [
        _baseline_row(b["name"], b["i_cc"], b["v_cv"], simulator, initial_state, model=model, spec=spec)
        for b in opt.baselines
    ]
    ref_spec = next(b for b in opt.baselines if b["name"] == REFERENCE_BASELINE)
    if simulator.session.max_duration_min >= opt.session.max_duration_min - 1e-9:
        next(r for r in rows if r["name"] == REFERENCE_BASELINE)["reference"] = True
    else:
        ref_sim = simulator.with_session(replace(simulator.session, max_duration_min=opt.session.max_duration_min))
        row = _baseline_row(
            f"{REFERENCE_BASELINE}, no time limit", ref_spec["i_cc"], ref_spec["v_cv"],
            ref_sim, initial_state, model=model, spec=spec,
        )
        row["reference"] = True
        rows.append(row)
    return rows


def reference_of(baselines: List[Dict[str, Any]]) -> Dict[str, Any]:
    return next(r for r in baselines if r.get("reference"))


def _shift_reward_fields(blob: Any, delta: float) -> None:
    """Add ``delta`` to every reward and subtract it from every loss (ranking unchanged).

    The unshifted values are kept as ``reward_raw`` / ``loss_raw``; a blob that
    already has them is left alone.
    """
    if not isinstance(blob, dict):
        return
    for key in ("reward", "best_reward"):
        if isinstance(blob.get(key), (int, float)) and f"{key}_raw" not in blob:
            blob[f"{key}_raw"] = float(blob[key])
            blob[key] = float(blob[key]) + delta
    for key in ("loss", "best_loss"):
        if isinstance(blob.get(key), (int, float)) and f"{key}_raw" not in blob:
            blob[f"{key}_raw"] = float(blob[key])
            blob[key] = float(blob[key]) - delta
    for key in ("metrics", "best_metrics"):
        _shift_reward_fields(blob.get(key), delta)
    for h in blob.get("history") or []:
        _shift_reward_fields(h, delta)
    for fam in (blob.get("best_by_family") or {}).values():
        _shift_reward_fields(fam, delta)


# ── GP-BO and random search ─────────────────────────────────────────────────

DUPLICATE_JITTER_SCALE = 1e-4


def _vector_key(x: Sequence[float], ndigits: int = 6) -> tuple:
    return tuple(round(float(v), ndigits) for v in x)


def _history_entry(family_id: str, params: ProfileParams, loss: float, metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "family_id": family_id,
        "params": params.to_dict(),
        "loss": float(loss),
        "reward": float(metrics["reward"]),
        "feasible": bool(metrics["feasible"]),
        "metrics": dict(metrics),
    }


def _finish(cls, family, history, simulator, initial_state, *, model, spec) -> Dict[str, Any]:
    feasible = [h for h in history if h["feasible"]]
    best = min(feasible or history, key=lambda h: h["loss"])
    best_params = params_from_dict(best["params"])
    _, best_metrics, best_session = evaluate_params(
        simulator, initial_state, best_params, model=model, spec=spec,
    )
    return {
        "family_id": cls.family_id,
        "family_label": family.label,
        "best_params": best_params.to_dict(),
        "best_loss": float(best["loss"]),
        "best_reward": float(best_metrics["reward"]),
        "best_metrics": best_metrics,
        "best_session": best_session,
        "history": history,
        "n_evaluated": len(history),
        "n_feasible": len(feasible),
    }


def optimize_family_gp_bo(
    simulator: ChargingSimulator,
    initial_state: Dict[str, float],
    family_id: str,
    *,
    model,
    spec,
    n_calls: int,
    n_initial_points: int,
    seed: int,
    acq_func: str = "EI",
    acq_xi: float = 0.01,
    noise: float = 1e-6,
) -> Dict[str, Any]:
    simulator.bdt.model.eval()
    family = get_family(family_id)
    cls = type(family)
    history: List[Dict[str, Any]] = []
    seen = set()
    rng = np.random.default_rng(int(seed))
    dims = cls.search_space()
    real_bounds = [(float(d.low), float(d.high)) if hasattr(d, "low") else None for d in dims]

    def _jitter(x: List[float]) -> List[float]:
        if _vector_key(x) not in seen:
            return list(x)
        out = list(x)
        for _ in range(8):
            for i, bounds in enumerate(real_bounds):
                if bounds is None:
                    continue
                a, b = bounds
                out[i] = float(np.clip(out[i] + rng.normal(0.0, DUPLICATE_JITTER_SCALE * max(b - a, 1e-9)), a, b))
            if _vector_key(out) not in seen:
                return out
        return out

    def objective(x: List[float]) -> float:
        x = _jitter(list(x))
        seen.add(_vector_key(x))
        params = cls.from_vector(x)
        loss, metrics, _ = evaluate_params(simulator, initial_state, params, model=model, spec=spec)
        history.append(_history_entry(family_id, params, loss, metrics))
        return float(loss)

    seeds = list(cls.seed_points())
    n_random_extra = max(0, int(n_initial_points) - len(seeds))
    n_calls_eff = max(int(n_calls), len(seeds) + n_random_extra)
    kwargs: Dict[str, Any] = {
        "func": objective, "dimensions": dims, "n_calls": n_calls_eff,
        "n_initial_points": n_random_extra, "x0": seeds or None,
        "random_state": int(seed), "acq_func": acq_func, "noise": float(noise),
    }
    if acq_func == "EI":
        kwargs["xi"] = float(acq_xi)
    gp_minimize(**kwargs)
    out = _finish(cls, family, history, simulator, initial_state, model=model, spec=spec)
    out.update({
        "method": "gp_bo", "n_calls": n_calls_eff, "n_seed_points": len(seeds),
        "n_initial_points": int(n_initial_points), "acq_func": acq_func, "seed": int(seed),
    })
    return out


def optimize_family_random(
    simulator: ChargingSimulator,
    initial_state: Dict[str, float],
    family_id: str,
    *,
    model,
    spec,
    n_calls: int,
    seed: int,
) -> Dict[str, Any]:
    family = get_family(family_id)
    cls = type(family)
    rng = np.random.default_rng(int(seed))
    history: List[Dict[str, Any]] = []
    seeds = list(cls.seed_params())
    candidates = iter(seeds)
    while len(history) < n_calls:
        params = next(candidates, None) or cls.sample_random(rng)
        loss, metrics, _ = evaluate_params(simulator, initial_state, params, model=model, spec=spec)
        history.append(_history_entry(family_id, params, loss, metrics))
    out = _finish(cls, family, history, simulator, initial_state, model=model, spec=spec)
    out.update({"method": "random_search", "n_seed_points": len(seeds), "seed": int(seed)})
    return out


# ── one cell, one method ────────────────────────────────────────────────────

def run_fingerprint(cell: str, sess: SessionSpec, method: str, n_calls: int) -> str:
    """Hash of everything that changes a search result. Resume reuses a file only on a match."""
    blob = {
        "sim_version": SIM_VERSION,
        "settings": config._settings_blob(),
        "session": asdict(sess),
        "space": asdict(OptimizationSpec.load().space),
        "method": method,
        "n_calls": int(n_calls),
        "discrete_current": discrete_current(),
        "current_levels_a": list(_current_levels()),
        "checkpoint_sha256": file_hash(Paths.load().checkpoint(cell)),
        "thermal_params_sha256": file_hash(THERMAL_PARAMS_JSON),
        "ocv_sha256": file_hash(OCV_NPZ),
    }
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


def run_cell(
    cell: str,
    method: str,
    *,
    device: str = "auto",
    families=None,
    resume: bool = True,
    n_evals=None,
    session: Optional[SessionSpec] = None,
    name_prefix: str = "",
) -> dict:
    if method not in ("random_search", "gp_bo"):
        raise ValueError(method)
    opt = OptimizationSpec.load()
    reward = RewardSpec.load()
    paths = Paths.load()
    model = load_degradation_model()
    simulator, state = make_simulator(cell, device=device, session=session)
    sess = simulator.session
    fams = list(families or opt.families)
    n_calls = int(n_evals if n_evals is not None else opt.n_evals_per_family)
    fingerprint = run_fingerprint(cell, sess, method, n_calls)
    family_results: Dict[str, Dict[str, Any]] = {}
    fresh: List[str] = []
    t0 = time.perf_counter()

    def _out(kind: str) -> Path:
        if name_prefix:
            return result_path(f"requirements/{name_prefix}_{method}_{cell.upper()}_{kind}.json")
        if kind in opt.families:
            return result_path(family_result_name(method, cell, kind))
        return result_path(f"{method}_{cell.upper()}_{kind}.json")

    for fid in fams:
        fam_path = _out(fid)
        if resume and fam_path.is_file():
            old = read_json(fam_path)
            if old.get("fingerprint") == fingerprint:
                print(f"  [{cell} {method}] reuse {fam_path.name}", flush=True)
                family_results[fid] = old
                continue
            print(f"  [{cell} {method}] {fam_path.name} is from other settings; re-running", flush=True)
        seed = opt.seed_for(cell, fid, method)
        print(f"  [{cell} {method}] {fid}  n={n_calls}  seed={seed}", flush=True)
        ft = time.perf_counter()
        if method == "random_search":
            result = optimize_family_random(
                simulator, state, fid, model=model, spec=reward, n_calls=n_calls, seed=seed,
            )
        else:
            result = optimize_family_gp_bo(
                simulator, state, fid, model=model, spec=reward, n_calls=n_calls,
                n_initial_points=min(int(opt.gp_bo["n_initial_points"]), n_calls), seed=seed,
                acq_func=str(opt.gp_bo.get("acq_func", "EI")),
                acq_xi=float(opt.gp_bo.get("acq_xi", 0.01)),
                noise=float(opt.gp_bo.get("noise", 1e-6)),
            )
        result["wall_clock_s"] = float(time.perf_counter() - ft)
        result["fingerprint"] = fingerprint
        family_results[fid] = jsonable_family_result(result)
        fresh.append(fid)
        mtr = result["best_metrics"]
        print(
            f"    best R(raw)={mtr['reward']:.1f}  feas={mtr['feasible']}  t={mtr['duration_min']:.2f} min  "
            f"Q={mtr['q_total']:.3e}  levels={mtr['levels_used']}  [{mtr['end_reason']}]",
            flush=True,
        )

    baselines = evaluate_baselines(simulator, state, model=model, spec=reward)
    ref = reference_of(baselines)
    delta = -float(ref["metrics"]["reward"])
    ref_ok = bool(ref["metrics"]["feasible"])
    if not ref_ok:
        print(f"    note: reward reference {ref['name']!r} misses the energy target on {cell} "
              f"({ref['end_reason']}); reward 0 is that partial charge", flush=True)
    for row in baselines:
        _shift_reward_fields(row, delta)
    for fid in fresh:
        _shift_reward_fields(family_results[fid], delta)
        family_results[fid]["reward_reference"] = ref["name"]
        family_results[fid]["reward_reference_feasible"] = ref_ok
        write_json(_out(fid), family_results[fid])
    write_json(_out("baselines"), baselines)

    best_by_family = {}
    for fid in fams:
        blob = family_results[fid]
        m = blob["best_metrics"]
        best_by_family[fid] = {
            "best_params": blob["best_params"],
            "best_loss": blob["best_loss"],
            "best_reward": blob["best_reward"],
            "feasible": m["feasible"],
            "effective_family": m["effective_family"],
            "levels_used": m["levels_used"],
            "q_total": m["q_total"],
            "duration_min": m["duration_min"],
            "peak_t": m["peak_t"],
            "peak_v": m["peak_v"],
            "end_reason": m["end_reason"],
        }
    summary = {
        "cell": cell.upper(),
        "method": method,
        "case": name_prefix or "main",
        "families": fams,
        "n_evals_per_family": n_calls,
        "reward_scale": REWARD_SCALE,
        "reward_reference": ref["name"],
        "reward_reference_feasible": ref_ok,
        "reward_shift_added": delta,
        "gp_bo_seed": GP_BO_SEED,
        "device": str(simulator.bdt.device),
        "checkpoint": str(paths.checkpoint(cell)),
        "start_state": state,
        "v_nom": simulator.v_nom,
        "session": asdict(sess),
        "reward": reward.to_dict(),
        "baselines": baselines,
        "best_by_family": best_by_family,
        "any_feasible": any(b["feasible"] for b in best_by_family.values()),
        "wall_clock_s": float(time.perf_counter() - t0),
        "energy_fraction": float(sess.energy_fraction),
        "max_duration_min": float(sess.max_duration_min),
        "discrete_current": bool(discrete_current()),
        "current_levels_a": list(_current_levels()) if discrete_current() else None,
        "fingerprint": fingerprint,
        "provenance": provenance(method, inputs=[paths.checkpoint(cell), THERMAL_PARAMS_JSON, OCV_NPZ]),
    }
    write_json(_out("summary"), summary)
    return summary


# ── energy and time-limit cases ─────────────────────────────────────────────

REQUIREMENTS = (
    {"name": "e30_t20", "energy_fraction": 0.30, "max_duration_min": 20.0, "label": "30% in 20 min"},
    {"name": "e40_t30", "energy_fraction": 0.40, "max_duration_min": 30.0, "label": "40% in 30 min"},
    {"name": "e50_t30", "energy_fraction": 0.50, "max_duration_min": 30.0, "label": "50% in 30 min"},
    {"name": "e50_t20", "energy_fraction": 0.50, "max_duration_min": 20.0, "label": "50% in 20 min"},
    {"name": "e60_t30", "energy_fraction": 0.60, "max_duration_min": 30.0, "label": "60% in 30 min"},
    {"name": "e60_t45", "energy_fraction": 0.60, "max_duration_min": 45.0, "label": "60% in 45 min"},
)
TOP6_CASES = ("e30_t20", "e40_t30", "e50_t30", "e60_t45")
FAMILY_TEXT = {"cc": "CC", "cccv": "CCCV", "two_step": "Two-step", "three_step": "Three-step", "pulsed": "Pulsed"}


def case_spec(name: str) -> Dict[str, Any]:
    return next(c for c in REQUIREMENTS if c["name"] == name)


def case_session(name: str) -> SessionSpec:
    spec = case_spec(name)
    return replace(
        OptimizationSpec.load().session,
        energy_fraction=float(spec["energy_fraction"]),
        max_duration_min=float(spec["max_duration_min"]),
    )


def run_requirements(*, device: str = "auto", cells=None, n_evals: int = 40, resume: bool = True) -> List[Dict[str, Any]]:
    """GP-BO under every energy target and hard time limit in ``REQUIREMENTS``.

    A profile is feasible only if it delivers the energy before the time limit.
    The reported reward is the advantage over CCCV 1.0 A with the same energy
    target and no time limit.
    """
    cells = [c.upper() for c in (cells or Paths.load().cells)]
    rows: List[Dict[str, Any]] = []
    for spec in REQUIREMENTS:
        session = case_session(spec["name"])
        print(f"\n######## {spec['name']}  ({spec['label']}) ########", flush=True)
        for cell in cells:
            summary = run_cell(
                cell, "gp_bo", device=device, session=session,
                name_prefix=spec["name"], resume=resume, n_evals=n_evals,
            )
            feas = [(fid, b) for fid, b in summary["best_by_family"].items() if b["feasible"]]
            win = min(feas, key=lambda kv: kv[1]["best_loss"]) if feas else None
            rows.append({
                "case": spec["name"],
                "label": spec["label"],
                "cell": cell,
                "energy_fraction": session.energy_fraction,
                "max_duration_min": session.max_duration_min,
                "reward_reference": summary["reward_reference"],
                "winner_family": None if win is None else win[0],
                "winner_effective_family": None if win is None else win[1]["effective_family"],
                "reward": None if win is None else win[1]["best_reward"],
                "duration_min": None if win is None else win[1]["duration_min"],
                "q_total": None if win is None else win[1]["q_total"],
                "levels_used": None if win is None else win[1]["levels_used"],
                "feasible": win is not None,
                "best_params": None if win is None else win[1]["best_params"],
                "by_family": {
                    fid: {k: b[k] for k in ("feasible", "effective_family", "best_reward", "duration_min", "best_loss")}
                    for fid, b in summary["best_by_family"].items()
                },
            })
            eff = rows[-1]["winner_effective_family"] or "none"
            print(f"  WINNER {cell} {spec['name']}: {eff}  R={rows[-1]['reward']}", flush=True)
    write_json(result_path("requirements/summary.json"), rows)
    _plot_requirement_winners(rows)
    return rows


def _plot_requirement_winners(rows: List[Dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = list(dict.fromkeys(r["case"] for r in rows))
    cells = list(dict.fromkeys(r["cell"] for r in rows))
    colors = {"cc": "#64748b", "cccv": "#2563eb", "two_step": "#16a34a", "three_step": "#ea580c", "pulsed": "#7c3aed"}
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    x = np.arange(len(cases))
    width = 0.18
    for i, cell in enumerate(cells):
        hits = [next(r for r in rows if r["case"] == c and r["cell"] == cell) for c in cases]
        heights = [0.0 if h["reward"] is None else float(h["reward"]) for h in hits]
        cols = [colors.get(h["winner_effective_family"], "#94a3b8") for h in hits]
        bars = ax.bar(x + (i - (len(cells) - 1) / 2) * width, heights, width=width, color=cols, edgecolor="white")
        for bar, h in zip(bars, hits):
            txt = f"{cell} " + FAMILY_TEXT.get(h["winner_effective_family"], "infeasible")
            ax.text(bar.get_x() + bar.get_width() / 2, max(bar.get_height(), 0.0) + 5.0, txt,
                    ha="center", va="bottom", fontsize=7, rotation=90)
    ax.axhline(0.0, color="#111827", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([case_spec(c)["label"] for c in cases])
    ax.set_ylabel("Reward vs CCCV 1.0 A (no time limit)")
    ax.set_title("Winning profile for each energy target and time limit")
    fig.tight_layout()
    path = result_path("requirements/family_by_requirement.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}", flush=True)


def param_text(params: Dict[str, Any]) -> str:
    fid = str(params.get("family_id", ""))
    if fid == "cccv":
        return f"I={params['i_cc']:.1f} A, Vcv={params['v_cv']:.3f} V"
    if fid == "two_step":
        return f"I={params['i1']:.1f}/{params['i2']:.1f} A, switch SOC={params['soc_switch']:.2f}"
    if fid == "three_step":
        return (f"I={params['i1']:.1f}/{params['i2']:.1f}/{params['i3']:.1f} A, "
                f"SOC={params['soc1']:.2f}/{params['soc2']:.2f}")
    if fid == "pulsed":
        return (f"I={params['i_charge']:.1f} A, on={params['pulse_on_min']:.1f} min, "
                f"rest={params['pulse_rest_min']:.1f} min, floor={params['i_floor']:.1f} A")
    return ", ".join(f"{k}={v}" for k, v in params.items() if k != "family_id")


def profile_text(metrics: Dict[str, Any]) -> str:
    """What the current actually did: effective family and the levels in order."""
    levels = "/".join(f"{x:.1f}" for x in metrics.get("levels_used") or [])
    return f"{FAMILY_TEXT.get(metrics.get('effective_family'), metrics.get('effective_family'))}, {levels} A"


def distinct_feasible(case_name: str, cell: str, k: Optional[int] = None) -> List[Dict[str, Any]]:
    """Feasible GP-BO trials of one case, best first, one entry per simulated profile.

    Two trials whose sessions follow the same current levels for the same
    duration with the same Q_loss are the same profile; only the better is kept.
    """
    pool: List[Dict[str, Any]] = []
    for fid in OptimizationSpec.load().families:
        blob = read_json(result_path(f"requirements/{case_name}_gp_bo_{cell}_{fid}.json"))
        for idx, h in enumerate(blob.get("history") or []):
            if h.get("feasible"):
                pool.append({"family": fid, "eval_index": idx + 1, "loss": float(h["loss"]),
                             "reward": float(h["reward"]), "params": h["params"], "metrics": h["metrics"]})
    pool.sort(key=lambda r: r["loss"])
    out, seen = [], set()
    for row in pool:
        m = row["metrics"]
        key = (tuple(m["levels_used"]), int(m["duration_s"]), round(float(m["q_total"]), 10))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out if k is None else out[:k]


def write_top6(*, device: str = "auto", n_evals: int = 40, resume: bool = True) -> None:
    """Top-6 distinct feasible profiles per cell, and the families every cell shares."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = list(Paths.load().cells)
    for name in TOP6_CASES:
        for cell in cells:
            run_cell(cell, "gp_bo", device=device, session=case_session(name),
                     name_prefix=name, resume=resume, n_evals=n_evals)

    colors = ["#2563eb", "#16a34a", "#ea580c", "#7c3aed", "#0891b2", "#be123c"]
    all_rows: List[Dict[str, Any]] = []
    md = [
        "# Top 6 distinct profiles by energy target and time limit",
        "",
        "Feasible GP-BO trials ranked by loss, one row per simulated profile (trials whose",
        "current, duration and Q_loss are identical are listed once). Reward is the advantage",
        "over CCCV 1.0 A with the same energy target and no time limit. \"Profile\" is what the",
        "current actually did; \"Parameters\" are the searched values.",
        "",
    ]
    shared_md = [
        "# Families every cell shares, by energy target and time limit",
        "",
        "Currents are restricted to " + ", ".join(f"{x:.1f}" for x in _current_levels()) + " A. "
        "A family is shared when every cell has a feasible GP-BO trial whose current actually",
        "follows that family (a two-step or three-step counts only if its last step is reached).",
        "Reward is the advantage over CCCV 1.0 A with the same energy target and no time limit.",
        "",
    ]
    for name in TOP6_CASES:
        spec = case_spec(name)
        session = case_session(name)
        md += [f"## {spec['label']}", ""]
        per_cell = {cell: distinct_feasible(name, cell) for cell in cells}
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
        for ax, cell in zip(axes.ravel(), cells):
            top = per_cell[cell][:6]
            sim, state = make_simulator(cell, device=device, session=session)
            md += [f"### {cell}", "",
                   "| Rank | Profile | Reward | Time (min) | Q_loss | Peak V | Peak T (°C) | Parameters |",
                   "|---:|---|---:|---:|---:|---:|---:|---|"]
            for rank, row in enumerate(top, 1):
                m = row["metrics"]
                md.append(
                    f"| {rank} | {profile_text(m)} | {row['reward']:.1f} | {m['duration_min']:.1f} | "
                    f"{m['q_total']:.3e} | {m['peak_v']:.3f} | {m['peak_t']:.2f} | {param_text(row['params'])} |"
                )
                traced = sim.simulate(state, params_from_dict(row["params"]))
                ax.plot(np.asarray(traced["time_s"]) / 60.0, -np.asarray(traced["current_a"]),
                        color=colors[rank - 1], lw=1.8, label=f"#{rank} {profile_text(m)}")
                all_rows.append({
                    "case": name, "label": spec["label"], "cell": cell, "rank": rank,
                    "family": row["family"], "effective_family": m["effective_family"],
                    "levels_used": m["levels_used"], "reward": row["reward"], "loss": row["loss"],
                    "duration_min": m["duration_min"], "q_total": m["q_total"], "peak_v": m["peak_v"],
                    "peak_t": m["peak_t"], "delta_soc": m["delta_soc"], "params": row["params"],
                })
            ax.set_title(cell if top else f"{cell}: no feasible profile")
            if top:
                ax.legend(fontsize=7, loc="best")
            ax.set_xlabel("Time (min)")
            ax.set_ylabel("Charge current (A)")
            md.append("")
        fig.suptitle(spec["label"])
        fig.tight_layout()
        fig_path = result_path(f"requirements/top6_{name}.png")
        fig.savefig(fig_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {fig_path}", flush=True)

        best_eff = {cell: {} for cell in cells}
        for cell in cells:
            for row in per_cell[cell]:
                eff = row["metrics"]["effective_family"]
                best_eff[cell].setdefault(eff, row)
        shared = [f for f in ("cccv", "two_step", "three_step", "pulsed")
                  if all(f in best_eff[c] for c in cells)]
        shared_md += [f"## {spec['label']}", "",
                      "Shared families: " + (", ".join(FAMILY_TEXT[f] for f in shared) or "none") + ".", ""]
        if shared:
            shared_md += ["| Family | " + " | ".join(cells) + " |", "|---|" + "---|" * len(cells)]
            for f in shared:
                cells_txt = [f"{profile_text(best_eff[c][f]['metrics'])}, R={best_eff[c][f]['reward']:.0f}" for c in cells]
                shared_md.append(f"| {FAMILY_TEXT[f]} | " + " | ".join(cells_txt) + " |")
            shared_md.append("")

    result_path("requirements/top6_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    result_path("requirements/common_family_summary.md").write_text("\n".join(shared_md) + "\n", encoding="utf-8")
    write_json(result_path("requirements/top6_summary.json"), all_rows)
    print(f"wrote {result_path('requirements/top6_summary.md')}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="GP-BO and random-search charging optimization")
    ap.add_argument("--cells", nargs="+", default=None)
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--methods", nargs="+", default=["random_search", "gp_bo"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-evals", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true",
                    help="Re-run every search. Without it, a saved result is reused only if its settings match.")
    ap.add_argument("--requirements", action="store_true", help="GP-BO on every energy/time-limit case")
    ap.add_argument("--top6", action="store_true", help="Top-6 tables and current figures for four cases")
    ap.add_argument("--results-dir", default=None,
                    help="Write here instead of results_discrete_current_V2_physics_twin/. A relative path is inside gpbo_search/.")
    ap.add_argument("--thermal-model", choices=("lumped", "lumped_residual", "twin"), default=None,
                    help="Override SessionSpec.thermal_model (e.g. lumped_residual = physics + Transformer 4b).")
    ap.add_argument("--continuous-current", action="store_true",
                    help="Allow any current in the search bounds instead of the discrete levels.")
    args = ap.parse_args()
    if args.continuous_current:
        set_discrete_current(False)
    print(f"discrete current levels {list(_current_levels())}" if discrete_current()
          else "continuous current", flush=True)
    if args.results_dir:
        print(f"results dir {set_results_dir(args.results_dir)}", flush=True)
    if args.thermal_model:
        from dataclasses import replace as _replace
        config.OPT = _replace(config.OPT, session=_replace(config.OPT.session, thermal_model=args.thermal_model))
        print(f"thermal_model {args.thermal_model}", flush=True)
    opt = OptimizationSpec.load()
    cells = [c.upper() for c in (args.cells or Paths.load().cells)]
    device = args.device or opt.device
    resume = not args.no_resume
    if args.requirements:
        run_requirements(device=device, cells=cells, n_evals=args.n_evals or 40, resume=resume)
        return 0
    if args.top6:
        write_top6(device=device, n_evals=args.n_evals or 40, resume=resume)
        return 0
    ok = True
    for method in args.methods:
        for cell in cells:
            print(f"\n======== {method}  {cell} ========", flush=True)
            summary = run_cell(cell, method, device=device, families=args.families,
                               resume=resume, n_evals=args.n_evals)
            if not summary["any_feasible"]:
                ok = False
                print(f"FAIL {cell} {method}: no feasible point")
    print(f"wrote {config.RESULTS_DIR}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
