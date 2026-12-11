"""Run one analysis stage: py.sh run_all.py --wp 1

Each work package folder WPnn_* has an entry script run_wp<n>.sh or run.py.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wp", type=int, required=True)
    n = ap.parse_args().wp
    folders = sorted(HERE.glob(f"WP{n:02d}_*"))
    if len(folders) != 1:
        print(f"no unique folder for WP{n}: {folders}", file=sys.stderr)
        return 2
    d = folders[0]
    sh, py = d / f"run_wp{n}.sh", d / "run.py"
    if sh.exists():
        return subprocess.call(["bash", str(sh)])
    if py.exists():
        return subprocess.call(["bash", str(HERE / "py.sh"), str(py)])
    print(f"{d.name} has no entry script yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
