"""Download the IPCC AR6 WGI Chapter 7 files used by WP2 and record their hashes.

Source: github.com/IPCC-WG1/Chapter-7 at a pinned commit. Every file is checked
against the git blob SHA-1 of the repository tree, so a truncated or altered
download is rejected. Writes reference_data/IPCC_Ch7/<file> and MANIFEST.json
(commit, path, git blob SHA-1, SHA-256, bytes). The .py and .ipynb files are
kept as reference text only; nothing downloaded is imported or executed.

  py.sh WP02_multigas_atlas/fetch_ipcc_ch7.py            (skips files already verified)
"""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = "IPCC-WG1/Chapter-7"
COMMIT = "2f948c862dbc158182ba47b863395ec1a4aa7998"
FILES = [
    "data_input/Hodnebrog_et_al_2020_revgeo/hodnebrog20.csv",
    "data_input/Hodnebrog_et_al_2020_npj/Hodnebrog_et_al_2020_adjustments.csv",
    "data_input/ghg_properties/metrics_supplement.csv",
    "data_output/7sm/metrics_supplement_cleaned.csv",
    "data_input/ghg_properties/metrics_uncertaintyCFC-11.csv",
    "data_input/ghg_properties/metrics_uncertaintyCH4.csv",
    "data_input/ghg_properties/metrics_uncertaintyHFC-134a.csv",
    "data_input/ghg_properties/metrics_uncertaintyHFC-32.csv",
    "data_input/ghg_properties/metrics_uncertaintyN2O.csv",
    "data_input/ghg_properties/metrics_uncertaintyPFC-14.csv",
    "src/ar6/metrics/halogen_generic.py",
    "src/ar6/metrics/gasser.py",
    "src/ar6/metrics/co2.py",
    "src/ar6/metrics/ch4.py",
    "src/ar6/metrics/n2o.py",
    "src/ar6/metrics/constants.py",
    "src/ar6/constants/gases.py",
    "notebooks/335_chapter7_generate_metrics.ipynb",
]
OUT = Path(__file__).resolve().parents[1] / "reference_data" / "IPCC_Ch7"
API = "https://api.github.com/repos/" + REPO


def get(url: str, accept: str, tries: int = 6) -> bytes:
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "rpwork-wp2"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception as e:  # network resets are common here; retry with backoff
            if k == tries - 1:
                raise
            print(f"    retry {k + 1}: {e}", flush=True)
            time.sleep(3 * (k + 1))


def blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tree = json.loads(get(f"{API}/git/trees/{COMMIT}?recursive=1", "application/vnd.github+json"))
    want = {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}
    manifest = []
    bad = 0
    for path in FILES:
        dest = OUT / Path(path).name
        data = dest.read_bytes() if dest.exists() else b""
        if blob_sha1(data) != want[path]:
            data = get(f"{API}/contents/{path}?ref={COMMIT}", "application/vnd.github.raw")
            dest.write_bytes(data)
        ok = blob_sha1(data) == want[path]
        bad += not ok
        manifest.append({"path": path, "file": dest.name, "git_blob_sha1": want[path],
                         "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "verified": ok})
        print(f"  {'ok ' if ok else 'BAD'} {dest.name} ({len(data)} bytes)", flush=True)
    (OUT / "MANIFEST.json").write_text(json.dumps(
        {"repository": "https://github.com/" + REPO, "commit": COMMIT, "files": manifest},
        indent=2), encoding="utf-8")
    stale = OUT / "COMMIT"
    if stale.exists():
        stale.unlink()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
