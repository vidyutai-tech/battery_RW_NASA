"""Settings for the aging-aware discrete charging optimization.

- Reward weights put SOC, degradation, and time on about the same scale for a
  CCCV 1.0 A charge: ``w_soc = 2.5``, ``w_loss = 7500``, ``w_time = 1.1``.
- The finished reward is multiplied by ``REWARD_SCALE`` (1000) and reported as
  the advantage over ``REFERENCE_BASELINE`` (CCCV 1.0 A with the same energy
  target and no extra time limit).
- Every GP-BO and random search uses seed 42.
- Charge current is one of ``CURRENT_LEVELS_A``; 4.616 A, the smallest
  training-window maximum across RW9–RW12, bounds the search.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
GPBO_DIR = PACKAGE_DIR / "gpbo_search"
RESULTS_DIR = GPBO_DIR / "results_discrete_current_V2_physics_twin"
OCV_NPZ = PACKAGE_DIR / "ocv_curves.npz"

CELLS = ["RW9", "RW10", "RW11", "RW12"]

# Minimum of the four cells' maximum charging currents in the twin training windows.
I_MAX_A = 4.616000175476074

# Charge-current levels that carry most of the NASA RW charge samples.
# The kept pipeline searches only these levels.
CURRENT_LEVELS_A = (1.0, 1.5, 2.0, 3.0, 4.5)
DISCRETE_CURRENT = True

# Bump when the simulator or scoring changes, so saved searches are not reused.
SIM_VERSION = "2026-12-10 physics-informed voltage twin (circuit model + Transformer, two-phase transfer)"


def set_discrete_current(enabled: bool) -> None:
    global DISCRETE_CURRENT
    DISCRETE_CURRENT = bool(enabled)


def discrete_current() -> bool:
    return DISCRETE_CURRENT


def snap_current(value: float) -> float:
    """Nearest dataset level. A tie goes to the lower level."""
    v = float(value)
    return float(min(CURRENT_LEVELS_A, key=lambda level: (abs(level - v), level)))

W_SOC = 2.5
W_LOSS = 7500.0
W_TIME = 1.1
Z_TIME = 0.55
REWARD_SCALE = 1000.0
GP_BO_SEED = 42
REFERENCE_BASELINE = "CCCV 1.0 A"

MATLAB_DIR = (
    REPO_ROOT
    / "NASA_RW/dataset/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post"
    / "Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab"
)

# Inherited v9 Transformer twins (voltage and temperature heads).
TRANSFORMER_CHECKPOINTS = {
    "RW9": REPO_ROOT / "outputs/twin_source/20260610_111409/twin_source_RW9.pt",
    "RW10": REPO_ROOT / "outputs/finetune_two_stage_RW10/registry/finetune_RW10_frac0.60.pt",
    "RW11": REPO_ROOT / "outputs/finetune_two_stage_RW11/registry/finetune_RW11_frac0.60.pt",
    "RW12": REPO_ROOT / "outputs/finetune_two_stage_RW12/registry/finetune_RW12_frac0.60.pt",
}
# Physics-informed voltage twins (twin_physics.py): RW9 source, RW10–RW12 transferred.
PHYSICS_TWIN_CHECKPOINTS = {
    c: PACKAGE_DIR / "voltage_twin" / "twins_physics_v1" / f"pi_twin_{c}.pt" for c in CELLS
}
# The twins the charging simulator uses.
CHECKPOINTS = dict(PHYSICS_TWIN_CHECKPOINTS)

# Frozen operating-window fit (calendar literature-anchored, cyclic on NASA RW).
# q_nominal_ah is the C-rate denominator used when these coefficients were
# fitted: C = |I| / 2.2 Ah. It is not the cell's reference-discharge capacity.
DEGRADATION = {
    "A_cal": 71011.01912693257,
    "B_cal": 1.0986122886681098,
    "C_cal": 0.0,
    "Ea_cal": 50000.0,
    "z_cal": 0.5,
    "c_rate_bins": [0.5, 1.0, 2.0],
    "B_cyc": [4293453.763085374, 18820573.106659856, 82500940.17749056],
    "Ea_cyc": [69312.6, 69312.6, 69312.6],
    "z_cyc": [1.4001, 1.4001, 1.4001],
    "R": 8.314,
    "q_nominal_ah": 2.2,
    "provenance": "frozen_operating_window_4p_pooled",
}

Q_NOMINAL_AH = float(DEGRADATION["q_nominal_ah"])


@dataclass(frozen=True)
class Paths:
    matlab_dir: Path
    cells: List[str]
    bdt_checkpoints: Dict[str, Path]

    @classmethod
    def load(cls) -> "Paths":
        return cls(matlab_dir=MATLAB_DIR, cells=list(CELLS), bdt_checkpoints=dict(CHECKPOINTS))

    def mat_path(self, cell: str) -> Path:
        p = self.matlab_dir / f"{cell.upper()}.mat"
        if not p.is_file():
            raise FileNotFoundError(f"NASA .mat not found for {cell}: {p}")
        return p

    def checkpoint(self, cell: str) -> Path:
        p = self.bdt_checkpoints[cell.upper()]
        if not p.is_file():
            raise FileNotFoundError(f"BDT checkpoint not found for {cell}: {p}")
        return p


@dataclass(frozen=True)
class SessionSpec:
    soc_start: float = 0.20
    # Estimated ambient in Eq. (3). Not a chamber measurement.
    ambient_t0_c: float = 24.0
    # Initial battery temperature. None starts equilibrated at ambient_t0_c.
    t_bat0_c: Optional[float] = None
    v_max: float = 4.20
    v_nom_fallback: float = 3.70
    max_duration_min: float = 150.0
    decision_interval_s: int = 30
    constraint_mode: str = "energy"
    energy_fraction: float = 0.40
    # "lumped": temperature from the energy balance in thermal.py (Xue et al.,
    # J. Energy Storage 180 (2026) 123989, Eqs. (1)-(3)), driven by the twin's
    # voltage. b(SOC) is an effective fit, not a measured entropic coefficient.
    # T_bat(0) is t_bat0_c; T_env is ambient_t0_c. They are separate inputs.
    # "lumped_residual": same lumped model plus the residual Transformer in
    # thermal_transformer.py (T_hat = T_physics + r̂). Used inside GP-BO when set.
    # "twin": the twin's own temperature head.
    thermal_model: str = "lumped"

    def battery_temperature0_c(self) -> float:
        """T_bat(0). Falls back to the estimated ambient when no separate start is set."""
        if self.t_bat0_c is None:
            return float(self.ambient_t0_c)
        return float(self.t_bat0_c)


@dataclass(frozen=True)
class SearchSpace:
    i_min_a: float = 0.75
    i_max_a: float = I_MAX_A
    v_cv_min_v: float = 4.05
    v_cv_max_v: float = 4.20
    soc_switch_min: float = 0.32
    soc_switch_max: float = 0.90
    pulse_on_min_min: float = 1.0
    pulse_on_max_min: float = 15.0
    rest_fraction_min: float = 0.5
    rest_fraction_max: float = 2.5
    # The upper switch SOC is also capped at optimization.reachable_soc().
    min_stage_dsoc: float = 0.12
    min_stage1_dsoc: float = 0.10
    min_stage_gap_dsoc: float = 0.12
    # Continuous-current mode only (--continuous-current).
    min_step_di_a: float = 0.25
    cv_step_a: float = 0.25
    min_charge_a: float = 0.05

    def i_bounds(self) -> Tuple[float, float]:
        return self.i_min_a, self.i_max_a

    def v_cv_bounds(self) -> Tuple[float, float]:
        return self.v_cv_min_v, self.v_cv_max_v

    def soc_bounds(self) -> Tuple[float, float]:
        return self.soc_switch_min, self.soc_switch_max


@dataclass(frozen=True)
class RewardSpec:
    w_soc: float = W_SOC
    w_loss: float = W_LOSS
    w_time: float = W_TIME
    z_time: float = Z_TIME
    duration_loss_weight: float = 1.0e-3
    energy_shortfall_penalty_scale: float = 300.0
    voltage_ceiling_penalty_scale: float = 100.0

    @classmethod
    def load(cls) -> "RewardSpec":
        return cls()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "w_soc": self.w_soc,
            "w_loss": self.w_loss,
            "w_time": self.w_time,
            "z_time": self.z_time,
            "duration_loss_weight": self.duration_loss_weight,
            "energy_shortfall_penalty_scale": self.energy_shortfall_penalty_scale,
            "voltage_ceiling_penalty_scale": self.voltage_ceiling_penalty_scale,
            "reward_scale": REWARD_SCALE,
        }


@dataclass(frozen=True)
class OptimizationSpec:
    session: SessionSpec
    space: SearchSpace
    families: List[str]
    n_evals_per_family: int
    gp_bo: Dict[str, Any]
    random_search: Dict[str, Any]
    master_seed: int
    method_index: Dict[str, int]
    baselines: List[Dict[str, Any]]
    lifetime: Dict[str, Any]
    device: str

    @classmethod
    def load(cls) -> "OptimizationSpec":
        return OPT

    def seed_for(self, cell: str, family: str, method: str) -> int:
        if method in ("gp_bo", "random_search"):
            return GP_BO_SEED
        cells = Paths.load().cells
        ci = cells.index(cell.upper()) if cell.upper() in cells else 0
        fi = self.families.index(family) if family in self.families else 0
        mi = int(self.method_index.get(method, 0))
        return int(self.master_seed + 1000 * ci + 100 * fi + mi)


OPT = OptimizationSpec(
    session=SessionSpec(),
    space=SearchSpace(),
    families=["cccv", "two_step", "three_step", "pulsed"],
    n_evals_per_family=80,
    gp_bo={
        "n_initial_points": 15,
        "acq_func": "EI",
        "acq_xi": 0.01,
        "noise": 1.0e-6,
        "warm_start_from_random_search": False,
    },
    random_search={"sampler": "uniform"},
    master_seed=20260904,
    method_index={"random_search": 0, "gp_bo": 1},
    # Named by their actual current: 1.0, 2.0 and 4.5 A are 0.45C, 0.91C and
    # 2.05C of the 2.2 Ah nominal capacity.
    baselines=[
        {"name": "CCCV 1.0 A", "i_cc": 1.0, "v_cv": 4.20},
        {"name": "CCCV 2.0 A", "i_cc": 2.0, "v_cv": 4.20},
        {"name": "CCCV 4.5 A", "i_cc": 4.5, "v_cv": 4.20},
    ],
    lifetime={
        "n_equivalent_cycles": 600,
        "report_at_cycles": [100, 200, 400, 600],
        # The lifetime figures scale fade so the reference baseline sits at
        # this value after n_equivalent_cycles (an assumed anchor, not a fit).
        "engineering_reference_retention_pct": 80.0,
    },
    device="auto",
)


def set_results_dir(path: str | Path) -> Path:
    """Point later writes at ``path``. Relative paths sit in ``gpbo_search/``."""
    global RESULTS_DIR
    dest = Path(path)
    if not dest.is_absolute():
        if dest.parts and dest.parts[0] == "gpbo_search":
            dest = PACKAGE_DIR / dest
        else:
            dest = GPBO_DIR / dest
    dest.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR = dest
    return RESULTS_DIR


def result_path(name: str) -> Path:
    """Flat file under the active results directory."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / name


def family_result_name(method: str, cell: str, family: str) -> str:
    return f"{method}_{cell.upper()}_{family}.json"


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path: Path) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _settings_blob() -> Dict[str, Any]:
    return {
        "weights": RewardSpec.load().to_dict(),
        "reward_scale": REWARD_SCALE,
        "gp_bo_seed": GP_BO_SEED,
        "i_max_a": I_MAX_A,
        "degradation": DEGRADATION,
        "families": OPT.families,
        "n_evals_per_family": OPT.n_evals_per_family,
        "gp_bo": OPT.gp_bo,
        "session": OPT.session.__dict__,
        "baselines": OPT.baselines,
        "reference_baseline": REFERENCE_BASELINE,
        "current_levels_a": list(CURRENT_LEVELS_A),
    }


def provenance(stage: str, *, configs: Optional[List[str]] = None, inputs: Optional[List[Path]] = None) -> Dict[str, Any]:
    del configs
    raw = json.dumps(_settings_blob(), sort_keys=True, default=_json_default).encode()
    try:
        git = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip() or None
    except Exception:
        git = None
    packages = {"python": sys.version.split()[0]}
    for m in ("numpy", "scipy", "matplotlib", "torch", "skopt"):
        try:
            packages[m] = __import__(m).__version__
        except Exception:
            packages[m] = "unavailable"
    return {
        "stage": stage,
        "project": "Final_Aging_aware_charging_opt",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git,
        "host": platform.node(),
        "packages": packages,
        "settings_sha256": hashlib.sha256(raw).hexdigest(),
        "inputs": [{"path": str(Path(p)), "sha256": file_hash(Path(p))} for p in (inputs or [])],
    }


def ensure_matplotlib_cache() -> None:
    if not os.environ.get("MPLCONFIGDIR"):
        cache = Path("/tmp/final_aacopt_mpl")
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache)
