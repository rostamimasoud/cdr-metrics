"""Compare two result folders file by file (reproducibility check).

  py.sh -m rpwork.repro OLD_DIR NEW_DIR
Data files (.csv .txt .json .tex) must be byte-identical, except run logs and
test reports, which contain timings. PDFs/PNGs are reported by presence only
(they embed creation dates). Exit 1 on any difference or missing file.
"""
import hashlib
import sys
from pathlib import Path

DATA = {".csv", ".txt", ".json", ".tex"}
TIMED = {"run_log.json"}
SKIP_DIRS = {"preview", "upstream_tests"}


def files(root: Path):
    out = {}
    for p in root.rglob("*"):
        if p.is_file() and not (set(p.relative_to(root).parts[:-1]) & SKIP_DIRS):
            out[p.relative_to(root).as_posix()] = p
    return out


def main(old: str, new: str) -> int:
    a, b = files(Path(old)), files(Path(new))
    same = differ = 0
    problems = []
    for rel in sorted(set(a) | set(b)):
        if rel not in a or rel not in b:
            problems.append(f"only in {'old' if rel in a else 'new'}: {rel}")
            continue
        if Path(rel).suffix not in DATA or Path(rel).name in TIMED:
            continue
        if hashlib.sha256(a[rel].read_bytes()).digest() == hashlib.sha256(b[rel].read_bytes()).digest():
            same += 1
        else:
            differ += 1
            problems.append(f"differs: {rel}")
    print(f"data files identical: {same}, different: {differ}, presence problems: "
          f"{sum(p.startswith('only') for p in problems)}")
    for p in problems:
        print("  " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
