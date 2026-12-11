#!/usr/bin/env bash
# WP7 no-regret measures and fixed-mix scaling, from an empty results/ and figures/.
# Reads the WP6 (optima.csv, robust.csv, matrices.csv) and WP9 (schedules.csv, deployment.csv)
# results, so run WP6 and WP9 first.
#   1. noregret: N and Delta_i   2. fixedmix: fixed mix vs re-optimisation   3. checks   4. figures
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
for s in noregret fixedmix checks figures; do
  echo "== $s"
  bash "$PYSH" -W ignore "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 2 "results/$s.log"
done
echo "WP7 done rc=$rc"
exit $rc
