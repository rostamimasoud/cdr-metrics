"""Repository paths. sys.path itself is set by analysis/py.sh."""
import os
from pathlib import Path

RPWORK = Path(__file__).resolve().parent
RP_EXEC = RPWORK.parent
PROJECT = RP_EXEC.parent
WP1 = PROJECT / "WP1"
# Root of the upstream cipo repository (cipo/ and scripts/); py.sh exports CIPO_UPSTREAM.
UPSTREAM = Path(os.environ.get("CIPO_UPSTREAM", WP1 / "upstream"))
UPSTREAM_SCRIPTS = UPSTREAM / "scripts"
CORRECTION = PROJECT / "model_correction"
REFDATA = RP_EXEC / "reference_data"


def wp_dir(n: int) -> Path:
    """Folder of analysis stage n, e.g. analysis/WP01_corrected_baseline."""
    hits = sorted(RP_EXEC.glob(f"WP{n:02d}_*"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one folder WP{n:02d}_*, found {hits}")
    return hits[0]
