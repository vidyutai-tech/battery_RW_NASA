"""Run every twin_physics_e2e.py training job within a GPU memory budget.

    python twins_physics_v2/schedule.py        # from Final_Aging_aware_charging_opt/, venv active

Each chain is one process; a chain starts once the chains it depends on have finished
and its peak memory fits the budget (measured on an L4: Phase 2 3.8 GB; Phase 3 and
no-Phase-1, whole network trained, 7.4 GB). Finished jobs are skipped by
twin_physics_e2e.py (their checkpoint exists).
"""

import subprocess
import sys
import time
from pathlib import Path

BUDGET_GB = 21.0
GB_HEAD, GB_ALL = 4.0, 7.5
ROOT = Path(__file__).resolve().parents[1]
LOGS = Path(__file__).resolve().parent / "logs"
T = ("RW10", "RW11", "RW12")
CHAINS = {
    "main_RW9": (["main:RW9"], []),
    "nohyst": (["nohyst:RW9"] + [f"nohyst:{c}" for c in T], []),
    "noaging": (["noaging:RW9"] + [f"noaging:{c}" for c in T], []),
    "nophase1_a": (["nophase1:RW9", "nophase1:RW10"], []),
    "nophase1_b": (["nophase1:RW11", "nophase1:RW12"], []),
    "notransfer": ([f"notransfer:{c}" for c in T], []),
    **{f"fracnt_{c}": ([f"frac0.1nt:{c}", f"frac0.3nt:{c}"], []) for c in T},
    **{f"main_{c}": ([f"main:{c}"], ["main_RW9"]) for c in T},
    **{f"frac_{c}": ([f"frac0.1:{c}", f"frac0.3:{c}"], ["main_RW9"]) for c in T},
}


def cost_gb(jobs) -> float:
    return GB_ALL if any(j.startswith(("main:", "nophase1:")) for j in jobs) else GB_HEAD


def main() -> int:
    LOGS.mkdir(exist_ok=True)
    only = sys.argv[1:]
    pending = {k: v for k, v in CHAINS.items() if not only or k in only}
    pending = {k: (j, [d for d in deps if d in pending]) for k, (j, deps) in pending.items()}
    running, done, failed = {}, set(), set()
    while pending or running:
        for name, proc in list(running.items()):
            if proc.poll() is not None:
                (done if proc.returncode == 0 else failed).add(name)
                print(f"{time.strftime('%H:%M:%S')} {name} exit {proc.returncode}", flush=True)
                del running[name]
        for name, (jobs, deps) in list(pending.items()):
            used = sum(cost_gb(CHAINS[r][0]) for r in running)
            if any(d in failed for d in deps):
                failed.add(name)
                del pending[name]
            elif all(d in done for d in deps) and used + cost_gb(jobs) <= BUDGET_GB:
                log = open(LOGS / f"{name}.log", "a")
                running[name] = subprocess.Popen([sys.executable, "twin_physics_e2e.py", "train", *jobs],
                                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                print(f"{time.strftime('%H:%M:%S')} start {name}: {' '.join(jobs)}", flush=True)
                del pending[name]
                time.sleep(30)
        time.sleep(20)
    print(f"done; failed: {sorted(failed) or 'none'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
