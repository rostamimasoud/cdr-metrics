#!/usr/bin/env bash
# WP6 metric-specific and metric-robust portfolios, from an empty results/ and figures/.
#   1. optima C*_m and the reported outputs   2. E, S, R matrices   3. alpha_R, dC_amb, minimax frontier
#   4. framework Remark test                 5. checks             6. figures
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
for s in optima matrices robust remark checks figures; do
  echo "== $s"
  bash "$PYSH" "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 2 "results/$s.log"
done
echo "WP6 done rc=$rc"
exit $rc
