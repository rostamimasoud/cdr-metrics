#!/usr/bin/env bash
# WP12 agricultural application, robustness and policy benchmark, from an empty results/ and figures/.
# Reads the WP1, WP2, WP3, WP5, WP6, WP7 and WP8 results, so run those first.
#   1. summary: reporting list incl. translated credits   2. robustness: horizon and one-at-a-time parameters
#   3. validation: tier 6 and the AR5-configured model   4. tiers: six-tier summary
#   5. checks   6. figures
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
for s in summary robustness validation tiers checks figures; do
  echo "== $s"
  bash "$PYSH" -W ignore "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 1 "results/$s.log"
done
echo "WP12 done rc=$rc"
exit $rc
