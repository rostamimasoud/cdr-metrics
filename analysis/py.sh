#!/usr/bin/env bash
# Run a Python script of this repository with the search path it expects.
#   bash analysis/py.sh script.py [args]
#   RPWORK_COMPAT=plot  bash analysis/py.sh ...   older Matplotlib for the upstream atlas script
#   RPWORK_COMPAT=table bash analysis/py.sh ...   older pandas for the upstream SI-table writer
#
# Environment variables
#   PYTHON              Python interpreter (default: python)
#   CIPO_UPSTREAM       root of the upstream cipo repository, i.e. the folder holding
#                       cipo/ and scripts/ (default: WP1/upstream next to analysis/)
#   RPWORK_PLOT_SITE    folder with Matplotlib 3.9.4 installed (pip install --target);
#                       needed only with RPWORK_COMPAT=plot (default: WP1/plot_compat)
#   RPWORK_TABLE_SITE   folder with pandas 2.2.3 installed (pip install --target);
#                       needed only with RPWORK_COMPAT=table (default: WP1/table_compat)
# The upstream code is imported read-only: byte-code writing is disabled.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(dirname "$HERE")"
PY="${PYTHON:-python}"
UPSTREAM="${CIPO_UPSTREAM:-$PROJECT/WP1/upstream}"

if command -v cygpath >/dev/null 2>&1; then   # Git Bash / MSYS on Windows
  w() { cygpath -w "$1"; }; SEP=";"
else
  w() { printf '%s' "$1"; }; SEP=":"
fi

PATHS="$(w "$UPSTREAM")$SEP$(w "$UPSTREAM/scripts")$SEP$(w "$HERE")"
case "${RPWORK_COMPAT:-}" in
  plot)  PATHS="$(w "${RPWORK_PLOT_SITE:-$PROJECT/WP1/plot_compat}")$SEP$PATHS" ;;
  table) PATHS="$(w "${RPWORK_TABLE_SITE:-$PROJECT/WP1/table_compat}")$SEP$PATHS" ;;
  "") ;;
  *) echo "unknown RPWORK_COMPAT=$RPWORK_COMPAT" >&2; exit 2 ;;
esac
mkdir -p "$HERE/runtime/mpl"
export CIPO_UPSTREAM="$UPSTREAM"
export PYTHONPATH="$PATHS"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1
export MPLCONFIGDIR="$(w "$HERE/runtime/mpl")"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS; do export "$v=${!v:-4}"; done
exec "$PY" -X utf8 "$@"
