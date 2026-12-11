#!/usr/bin/env bash
# Stage wp01 (corrected baseline), from an empty results/ and figures/ (same layout as WP02/WP03):
#   1. rerun every upstream script under both methane conventions (run_d1b.sh)
#   2. main-text numbers of the baseline audit                (audit_d1b.py)
#   3. PNG copy of every main-case figure in figures/              (figures.py)
#   4. upstream test suite against the corrected model        (results/upstream_tests/)
# One log per step in results/<step>.log.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
cd "$HERE"
rm -rf results figures
mkdir -p results figures
rc=0
echo "== run_d1b (non_fossil, gas_only in parallel)"
bash run_d1b.sh non_fossil > results/run_d1b_non_fossil.log 2>&1 & p1=$!
bash run_d1b.sh gas_only   > results/run_d1b_gas_only.log   2>&1 & p2=$!
wait $p1 || { echo "   FAILED (see results/run_d1b_non_fossil.log)"; rc=1; }
wait $p2 || { echo "   FAILED (see results/run_d1b_gas_only.log)"; rc=1; }
tail -n 1 results/run_d1b_non_fossil.log results/run_d1b_gas_only.log
rm -rf results/gas_only/_figures_scratch       # gas-only figures are not kept, see run_d1b.py
for s in audit_d1b figures; do
  echo "== $s"
  bash "$PYSH" "$s.py" > "results/$s.log" 2>&1 || { echo "   FAILED (see results/$s.log)"; rc=1; }
  tail -n 2 "results/$s.log"
done
echo "== upstream_tests"
mkdir -p results/upstream_tests
UP="$(cygpath -w "${CIPO_UPSTREAM:-$HERE/../../WP1/upstream}/tests")"
for c in non_fossil gas_only; do
  RPWORK_CH4=$c bash "$PYSH" -m pytest "$UP" -p rpwork.pytest_ar6m -p no:cacheprovider -q -rf \
    --rootdir="$(cygpath -w "$HERE/results/upstream_tests")" \
    --junitxml="$(cygpath -w "$HERE/results/upstream_tests/tests_$c.xml")" > "results/upstream_tests/tests_$c.log" 2>&1
  echo "   $c: $(tail -n 1 "results/upstream_tests/tests_$c.log")"   # failures expected, see README
done
echo "WP1 done rc=$rc"
exit $rc
