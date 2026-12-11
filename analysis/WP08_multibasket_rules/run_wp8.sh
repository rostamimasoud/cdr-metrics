#!/usr/bin/env bash
# WP8 multi-basket allocation and two-basket rule, from an empty results/ and figures/.
#   1. rules: two-basket vs single-basket vs IRF, three thermal responses   2. per_gas: one basket
#   per gas, Prop. 2   3. h5: joint vs sequential   4. checks   5. figures
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
for s in rules per_gas h5 checks figures; do
  echo "== $s"
  bash "$PYSH" -W ignore "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 2 "results/$s.log"
done
echo "WP8 done rc=$rc"
exit $rc
