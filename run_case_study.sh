#!/usr/bin/env bash
# Render per-sample case studies across every pan run (scripts/render_case_studies.py).
# Phase 1 (tcr env) recomputes change-epoch scores + writes JSON; phase 2 ray-traces each on its
# crystal PDB in the PyMOL env. Self-detaches. Output: figures/case_studies/.
#
# Usage: ./run_case_study.sh [FOREGROUND=1] [SAMPLES="TCRX0100 ..."] [DRY_RUN=1]
# Env: PYTHON, PMOL_PYTHON, DEVICE (default cuda), SAMPLES, FOREGROUND, DRY_RUN.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
PMOL_PYTHON="${PMOL_PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
DRY_RUN="${DRY_RUN:-0}"
LOG_DIR="$ROOT/figures/case_studies/_logs"

# Self-detach so the long render outlives a memory-guard that kills tracked/foreground jobs.
if [ "$DRY_RUN" != "1" ] && [ "${FOREGROUND:-0}" != "1" ] && [ "${CS_DETACHED:-0}" != "1" ]; then
    mkdir -p "$LOG_DIR"
    master="$LOG_DIR/case_study_$(date +%Y%m%d_%H%M%S).log"
    CS_DETACHED=1 setsid nohup "$0" "$@" > "$master" 2>&1 < /dev/null &
    disown
    echo "case-study render detached (pid $!)"
    echo "   log: $master"
    echo "   tail -f \"$master\" to follow"
    exit 0
fi

mkdir -p "$LOG_DIR"
# Single-threaded numeric libs (the BLAS/OpenMP layer crashes multi-threaded on this host).
export PYTHONPATH="$ROOT" MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PMOL_PYTHON DEVICE
[ -n "${SAMPLES:-}" ] && export SAMPLES

echo "== render case studies =="
echo "   $PYTHON scripts/render_case_studies.py   (PMOL_PYTHON=$PMOL_PYTHON, DEVICE=$DEVICE)"
[ "$DRY_RUN" = "1" ] && { echo "(dry run)"; exit 0; }

cd "$ROOT" && "$PYTHON" scripts/render_case_studies.py
status=$?
echo "== case-study render finished (status $status) =="
exit $status
