#!/usr/bin/env bash
# Structure-regularized TCR-SRIM on the TCR-XAI2 train/test split.
# One-time setup (idempotent): build the 1:1 split (scripts/srim/split_tcrxai.py), the diff figure,
# and the reg JSON + embeddings (build_reg_json.py). Then train one run per structure source, seeds
# 0,1,2, and render each run's test-split pcluster + BRHR. Writes only to runs_srim/ and TCRXAI_split/.
#
# Usage: ./run_srim.sh [FOREGROUND=1] [SEEDS="0"] [DRY_RUN=1]
# Env: PYTHON, SEEDS (default "0 1 2"), SOURCES, FOREGROUND, DRY_RUN.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
SEEDS="${SEEDS:-0 1 2}"
# one structure-regularized run per predicted-structure training set (run tcrsrim_<source>).
SOURCES="${SOURCES:-alphafold3 boltz2 openfold3 tcrmodel2 tfold_tcr}"
DRY_RUN="${DRY_RUN:-0}"
LOG_DIR="$ROOT/runs_srim/_logs"
SPLIT="$ROOT/TCRXAI_split"
SR="$ROOT/scripts/srim"

# Self-detach so the long run outlives a memory-guard that kills tracked/foreground jobs.
if [ "$DRY_RUN" != "1" ] && [ "${FOREGROUND:-0}" != "1" ] && [ "${SRIM_DETACHED:-0}" != "1" ]; then
    mkdir -p "$LOG_DIR"
    master="$LOG_DIR/srim_$(date +%Y%m%d_%H%M%S).log"
    SRIM_DETACHED=1 setsid nohup "$0" "$@" > "$master" 2>&1 < /dev/null &
    disown
    echo "srim experiment detached (pid $!)"
    echo "   log: $master"
    echo "   tail -f \"$master\" to follow"
    exit 0
fi

mkdir -p "$LOG_DIR"
# Single-threaded numeric libs (the clustering/BLAS layer crashes multi-threaded on this host).
export PYTHONPATH="$ROOT" MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run() { echo "== $* =="; [ "$DRY_RUN" = "1" ] && return 0; "$@"; }

# ---- one-time setup (idempotent) -------------------------------------------------------------
if [ ! -f "$SPLIT/split.json" ]; then
    run "$PYTHON" "$SR/split_tcrxai.py"
else
    echo "== split exists, skip =="
fi
[ -f "$SPLIT/diff_nearest.pdf" ] || run "$PYTHON" "$SR/diff_figure.py"
# per-source reg sets (crystal + each predictor separately); build if any is missing.
missing=0
for src in $SOURCES; do [ -f "$SPLIT/reg/$src/train.json" ] || missing=1; done
[ "$missing" = "0" ] || run "$PYTHON" "$SR/build_reg_json.py"

# ---- train one run per predicted structure source, seeds in order (0 for all, then 1, then 2),
# ---- evaluating each on the test split. Run directory / method is tcrsrim_<source>.
status=0
for seed in $SEEDS; do
    echo; echo "########## seed $seed ##########"
    for src in $SOURCES; do
        cfg="$ROOT/configs/train_srim/tcrsrim_${src}_pan_${seed}.yaml"
        echo "---- tcrsrim_${src} seed $seed ----"
        run "$PYTHON" -m tcreft.main train --config "$cfg" \
            || { echo "  train tcrsrim_${src} seed $seed FAILED"; status=1; continue; }
        run_dir="$(ls -td "$ROOT"/runs_srim/tcr-srim/pan/tcrsrim_${src}/"$seed"/*/ 2>/dev/null | head -1)"
        if [ -n "$run_dir" ]; then
            run "$PYTHON" "$SR/eval_srim.py" "$cfg" "$run_dir" \
                || echo "  eval tcrsrim_${src} seed $seed FAILED"
        else
            echo "  no run dir for tcrsrim_${src} seed $seed"; status=1
        fi
    done
done

echo; echo "== srim experiment finished (status $status) =="
exit $status
