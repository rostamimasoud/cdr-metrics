#!/usr/bin/env bash
# WP9, from an empty results/ and figures/.
# Timing part (steps 1-2): 1. least-cost schedules, attainability, simultaneous compliance
#   2. path-constraint and residual-warming frontiers   3. checks (incl. upstream fig5 comparison)
#   4. figures
# Static part (steps 3-6, t = 0 deployment; reads WP6 and WP8 results, so run those first):
#   5. reversal 6. pareto (eq. 36)   7. blend (eq. 37)   8. gasmetric
#   9. checks_static   10. figures_static
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
for s in schedules path checks figures reversal pareto blend gasmetric checks_static figures_static; do
  echo "== $s"
  bash "$PYSH" -W ignore "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 2 "results/$s.log"
done
echo "WP9 done rc=$rc"
exit $rc
