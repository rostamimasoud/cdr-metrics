#!/usr/bin/env bash
# WP4 New Zealand crediting error, from an empty results/ and figures/.
#   1. NZ + SSP data, pathways, inventory check      2. k candidates (caps_k_confirmed.json is the adopted choice)
#   3. IRF optimum and current-rule portfolios         4. independent checks
#   5. H3 test   6. t0 timing diagnostic (README note)  7. figures   8. summary
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
for s in nz_data caps crediting_error checks h3 timing_diagnostic figures summary; do
  echo "== $s"
  bash "$PYSH" "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 2 "results/$s.log"
done
echo "WP4 done rc=$rc"
exit $rc
