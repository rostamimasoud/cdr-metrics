#!/usr/bin/env bash
# WP3 translation layer, from an empty results/ and figures/. Needs the WP2 results.
#   1. central tables, with the share of undefined dT draws (dT_share.py)   1b. source of the Remark CRF range
#   2. tiers 2-3 and H1   3. uncertainty (WP2 draws)
#   4. H2 test          5. figures            6. summary
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
for s in tables remark_check validation uncertainty h2 figures summary; do
  echo "== $s"
  bash "$PYSH" "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 2 "results/$s.log"
done
echo "WP3 done rc=$rc"
exit $rc
