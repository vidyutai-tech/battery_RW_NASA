"""Phase-2 setting for the target cells, chosen on validation blocks only.

    python twins_physics_v1/select_phase2.py A|B|C

A: lr_theta 3e-3, θ from the RW9 phase-2 twin   (the first run's setting, step cap 4000)
B: lr_theta 1e-2, θ from the RW9 phase-2 twin
C: lr_theta 3e-3, θ from the target's own physics-only fit on its training blocks
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch  # noqa: E402

from voltage_twin import twin_physics as tp  # noqa: E402
from voltage_twin.voltage_physics import load_params  # noqa: E402

CANDIDATES = {"A": dict(lr_theta=3e-3, theta="source"), "B": dict(lr_theta=1e-2, theta="source"),
              "C": dict(lr_theta=3e-3, theta="identified")}

if __name__ == "__main__":
    name = sys.argv[1]
    cand = CANDIDATES[name]
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    tp.PHASE2.update(lr_theta=cand["lr_theta"], max_steps=4000)
    out = Path(__file__).resolve().parent / "selection"
    out.mkdir(exist_ok=True)
    src = tp.checkpoint_path(tp.SOURCE_CELL)
    _, phys_src, _ = tp.load_twin_physics(src, dev)
    res = {}
    for cell in tp.TARGET_CELLS:
        log = lambda m: print(f"[{name}] {m}", flush=True)  # noqa: E731
        theta = phys_src.values() if cand["theta"] == "source" else load_params(cell)
        _, _, info = tp.phase2(cell, src, theta, dev, log)
        res[cell] = {"best_val_score": info["best_val_score"], "best_step": info["best_step"],
                     "final_val": info["history"][-1]}
    res["mean_best_val_score"] = sum(res[c]["best_val_score"] for c in tp.TARGET_CELLS) / len(tp.TARGET_CELLS)
    (out / f"candidate_{name}.json").write_text(json.dumps({"candidate": cand, **res}, indent=1))
    print(f"[{name}] mean best val score {res['mean_best_val_score']:.2f}", flush=True)
