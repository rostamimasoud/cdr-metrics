"""Put the upstream cipo package (CIPO_UPSTREAM, default WP1/upstream) on sys.path."""
import os
import sys
import sysconfig
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
WP1 = PROJECT / "WP1"
UPSTREAM = Path(os.environ.get("CIPO_UPSTREAM", WP1 / "upstream"))
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"
REF = HERE.parent / "reference_data"

for p in (sysconfig.get_paths()["purelib"], str(WP1 / "dependencies"), str(UPSTREAM), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0 if p == str(HERE) else len(sys.path), p)
sys.path.insert(1, str(UPSTREAM / "scripts"))
