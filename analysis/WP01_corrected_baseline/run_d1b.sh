#!/usr/bin/env bash
# Rerun all upstream scripts for one methane convention (non_fossil | gas_only).
# Three processes because the atlas and SI-table scripts need older
# Matplotlib / pandas (same split as WP1/run_wp1.py).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSH="$HERE/../py.sh"
CH4="$1"
cd "$HERE"
rc=0
bash "$PYSH" run_d1b.py --ch4 "$CH4" --fresh \
  --stages validation,fig1_framework,fig2_durability,fig3_portfolio,fig4_uncertainty,fig5_dynamic,si_figures,sobol_convergence || rc=1
RPWORK_COMPAT=plot  bash "$PYSH" run_d1b.py --ch4 "$CH4" --stages fig6_atlas || rc=1
RPWORK_COMPAT=table bash "$PYSH" run_d1b.py --ch4 "$CH4" --stages make_si_tables || rc=1
echo "BASELINE_DONE ch4=$CH4 rc=$rc"
exit $rc
