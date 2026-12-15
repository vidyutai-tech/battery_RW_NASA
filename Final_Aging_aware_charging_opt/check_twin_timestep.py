"""Which time step does one twin step represent?

The twin config said ``decimation: 10`` when the current checkpoints were made
(it now says 1), but the charging simulator feeds the twin one current sample
per second. This script settles which spacing the
frozen twins actually reproduce.

For each cell it takes the last 10% of the ``rw_operational`` series (the
chronological test tail), keeps every ``k``-th 1 Hz sample (``k`` = 1, 2, 5, 10),
and cuts 150-sample windows laid out as in training (V0 = V[a], I[a:a+150] ->
V[a:a+150]). A window is kept only if at least 95% of its intervals equal ``k``
seconds and no gap exceeds 60 s. Each spacing is scored by the voltage RMSE and
by the skill over a persistence forecast (voltage stays at V0):

    skill = 1 - RMSE(twin) / RMSE(persistence)

The spacing with the lowest RMSE and highest skill is the one the twin
reproduces, and so the one the simulator should feed it.

    python check_twin_timestep.py      # writes results_discrete_current/twin_timestep_check.json
"""

from __future__ import annotations

import sys
from typing import Dict, List

import numpy as np

from config import CELLS, TRANSFORMER_CHECKPOINTS, Paths, REPO_ROOT, result_path, write_json
from twin import FrozenBDT

sys.path.insert(0, str(REPO_ROOT))
from rw_transfer.data.series import load_battery_series  # noqa: E402

SEQ_LEN = 150
SPACINGS_S = (1, 2, 5, 10)
TEST_TAIL = 0.10
MAX_WINDOWS = 400


def _windows(series, spacing: int, start: int) -> Dict[str, np.ndarray]:
    t = np.asarray(series.time_s, dtype=np.float64)[start:]
    v = np.asarray(series.voltage_v, dtype=np.float64)[start:]
    i = np.asarray(series.current_a, dtype=np.float64)[start:]
    temp = np.asarray(series.temperature_c, dtype=np.float64)[start:]
    age = np.asarray(series.age, dtype=np.float64)[start:]
    # Every 1 s sample, then every ``spacing``-th sample of it.
    sl = slice(None, None, spacing)
    t, v, i, temp, age = t[sl], v[sl], i[sl], temp[sl], age[sl]
    rows, yv = [], []
    # Same layout as training (rw_transfer.data.windows): V0 = V[a], I[a:a+T] -> V[a:a+T].
    for a in range(0, t.size - SEQ_LEN, SEQ_LEN):
        seg = slice(a, a + SEQ_LEN)
        dt = np.diff(t[seg])
        # Allow a few step boundaries (as in training), but the window must be
        # logged at this spacing: at least 95% of its intervals equal ``spacing``.
        if np.mean(np.abs(dt - spacing) < 0.25 * spacing) < 0.95 or dt.max() > 60.0:
            continue
        rows.append(np.concatenate([[age[a], v[a], temp[a]], i[seg]]))
        yv.append(v[seg])
    return {"X": np.asarray(rows, dtype=np.float32), "Y": np.asarray(yv, dtype=np.float64)}


def main() -> int:
    paths = Paths.load()
    out: Dict[str, List[Dict[str, float]]] = {}
    for cell in CELLS:
        bdt = FrozenBDT(TRANSFORMER_CHECKPOINTS[cell], device="auto")
        series = load_battery_series(paths.matlab_dir, cell, step_mode="rw_operational")
        start = int((1.0 - TEST_TAIL) * series.time_s.size)
        rows = []
        for k in SPACINGS_S:
            w = _windows(series, k, start)
            n = int(w["X"].shape[0])
            if n == 0:
                rows.append({"spacing_s": k, "n_windows": 0})
                continue
            idx = np.random.default_rng(0).choice(n, min(MAX_WINDOWS, n), replace=False)
            v_hat, _ = bdt.predict_windows(w["X"][idx])
            y = w["Y"][idx]
            rmse = float(np.sqrt(np.mean((v_hat - y) ** 2)))
            rmse_p = float(np.sqrt(np.mean((w["X"][idx, 1:2] - y) ** 2)))
            rows.append({
                "spacing_s": k, "n_windows": int(idx.size),
                "rmse_v": rmse, "rmse_persistence_v": rmse_p,
                "skill": 1.0 - rmse / max(rmse_p, 1e-12),
            })
            print(f"{cell}  {k:2d} s/step  n={idx.size:3d}  RMSE V={1000 * rmse:6.1f} mV  "
                  f"persistence={1000 * rmse_p:6.1f} mV  skill={rows[-1]['skill']:+.3f}", flush=True)
        out[cell] = rows
    best = {c: max((r for r in rows if r.get("n_windows")), key=lambda r: r["skill"])["spacing_s"]
            for c, rows in out.items()}
    path = result_path("twin_timestep_check.json")
    write_json(path, {"seq_len": SEQ_LEN, "test_tail": TEST_TAIL, "by_cell": out,
                      "best_spacing_s": best})
    print(f"best spacing per cell: {best}\nwrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
