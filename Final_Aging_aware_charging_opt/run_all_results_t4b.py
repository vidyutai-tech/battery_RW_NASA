"""Full search + figures with residual Transformer temperature (4b) inside GP-BO.

Writes to ``results_discrete_current_V2_physics_twin_T4b`` so the lumped-only
``results_discrete_current_V2_physics_twin`` baseline is preserved.

    python run_all_results_t4b.py
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = "results_discrete_current_V2_physics_twin_T4b"


def main() -> int:
    dest = ROOT / DEST
    dest.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    steps = [
        [py, "optimization.py", "--results-dir", DEST, "--thermal-model", "lumped_residual", "--no-resume"],
        [py, "optimization.py", "--requirements", "--results-dir", DEST, "--thermal-model", "lumped_residual", "--no-resume"],
        [py, "optimization.py", "--top6", "--results-dir", DEST, "--thermal-model", "lumped_residual", "--no-resume"],
        [py, "visualization.py", "--results-dir", DEST, "--only", "all"],
    ]
    # Case posters for every requirement case (T already from 4b in saved sessions).
    for case in ("e30_t20", "e40_t30", "e50_t20", "e50_t30", "e60_t30", "e60_t45"):
        steps.append([py, "visualization.py", "--results-dir", DEST, "--only", "case", "--case", case])
    log = dest / "run.log"
    with log.open("a", encoding="utf-8") as fh:
        banner = (
            f"\n=== {datetime.now(timezone.utc).isoformat(timespec='seconds')} "
            f"T4b full regen → {DEST} (thermal_model=lumped_residual) ===\n"
        )
        print(banner, flush=True)
        fh.write(banner)
        fh.flush()
        for cmd in steps:
            line = f"\n=== {datetime.now(timezone.utc).isoformat(timespec='seconds')} {' '.join(cmd[1:])} ===\n"
            print(line, flush=True)
            fh.write(line)
            fh.flush()
            proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                msg = f"FAILED exit {proc.returncode}: {' '.join(cmd[1:])}\n"
                print(msg, flush=True)
                fh.write(msg)
                return proc.returncode
        done = f"=== done {datetime.now(timezone.utc).isoformat(timespec='seconds')} ===\n"
        print(done, flush=True)
        fh.write(done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
