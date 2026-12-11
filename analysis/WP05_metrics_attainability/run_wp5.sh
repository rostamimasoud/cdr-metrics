#!/usr/bin/env bash
# WP5 metrics, targets and per-unit compensation, from an empty results/ and figures/.
#   1. tables (targets, credits, compensation ratios, attainability, WP1 comparison)   2. checks   3. figure
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
for s in wp5 checks figures; do
  echo "== $s"
  bash "$PYSH" "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 2 "results/$s.log"
done
echo "WP5 done rc=$rc"
exit $rc
