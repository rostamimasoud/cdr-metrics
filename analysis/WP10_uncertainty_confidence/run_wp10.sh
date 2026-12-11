#!/usr/bin/env bash
# WP10 steps 1-3 (without eq. 39), from an empty results/ and figures/.
#   1. montecarlo: 512 joint draws, metric-specific least cost and attainability
#   2. confidence: eq. 38 ceilings and guaranteed costs   3. sobol: n_base 128 and 320
#   4. checks   5. figures
# The capacity-investment problem (eq. 39) is not solved.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
for s in montecarlo confidence sobol checks figures; do
  echo "== $s"
  bash "$PYSH" -W ignore "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 2 "results/$s.log"
done
echo "WP10 done rc=$rc"
exit $rc
