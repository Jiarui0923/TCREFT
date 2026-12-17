#!/usr/bin/env bash
# Render the BRHR@.25 figure (CDR3a/CDR3b/peptide + chain-correlation twin axis) for every pan run
# from its brhr.csv, into <run>/brhr_abp/. Reads only brhr.csv, so quick and idempotent.
#
# Usage: ./run_brhr_abp.sh [SEEDS=0] [--brhr <csv>]
# Env: PYTHON, SEEDS (default 0,1,2), DRY_RUN.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
SEEDS="${SEEDS:-0,1,2}"
DRY_RUN="${DRY_RUN:-0}"
LOG_DIR="$ROOT/runs/_logs"
mkdir -p "$LOG_DIR"

declare -a ARGS
if [ "$#" -gt 0 ]; then
    ARGS=("$@")
else
    ARGS=(--all-pan --seeds "$SEEDS")
fi

log="$LOG_DIR/brhr_abp_$(date +%Y%m%d_%H%M%S).log"
echo "== render alpha-beta BRHR figures =="
echo "   $PYTHON -m tcreft.plot.brhr_abp ${ARGS[*]}"
echo "   log: $log"
if [ "$DRY_RUN" = "1" ]; then
    exit 0
fi

( cd "$ROOT" && PYTHONPATH="$ROOT" MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=3 \
    "$PYTHON" -m tcreft.plot.brhr_abp "${ARGS[@]}" ) > "$log" 2>&1
status=$?
if [ $status -ne 0 ]; then
    echo "   FAILED (see $log)"
else
    echo "   done (see $log)"
fi
exit $status
