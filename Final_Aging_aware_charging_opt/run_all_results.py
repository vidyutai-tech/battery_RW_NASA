"""Regenerate every optimization result into one results folder.

    python run_all_results.py results_discrete_current_V2_physics_twin

Runs the searches, the requirement cases, the top-6 tables and all figures,
in that order, and appends their output to ``<results folder>/run.log``.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    dest = sys.argv[1]
    (ROOT / dest).mkdir(parents=True, exist_ok=True)
    py = sys.executable
    steps = [
        [py, "optimization.py", "--results-dir", dest],
        [py, "optimization.py", "--requirements", "--results-dir", dest],
        [py, "optimization.py", "--top6", "--results-dir", dest],
        [py, "visualization.py", "--results-dir", dest, "--only", "all"],
    ]
    log = ROOT / dest / "run.log"
    with log.open("a", encoding="utf-8") as fh:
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
