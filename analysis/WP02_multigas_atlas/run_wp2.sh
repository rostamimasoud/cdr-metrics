#!/usr/bin/env bash
# WP2 multi-gas atlas, from an empty results/ and figures/:
#   0. reference data (skipped when reference_data/IPCC_Ch7 already verifies against MANIFEST)
#   1. tier-1 validation of every gas    2. atlas + uncertainty    3. Sobol cells
#   4. acceptance checks                 5. summary numbers        6. figures
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
for s in fetch_ipcc_ch7 tier1_validation atlas sobol checks summary figures; do
  echo "== $s"
  bash "$PYSH" "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 2 "results/$s.log"
done
echo "WP2 done rc=$rc"
exit $rc
