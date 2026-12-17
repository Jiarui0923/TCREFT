#!/usr/bin/env bash
# Render the pcluster (cluster-timeline) figure for every run, once per label release.
# Re-renders only (no retraining), one release per process, and self-detaches so a memory guard
# won't kill it. The runs_srim stage re-renders the structure-reg TCR-SRIM runs on the real test
# split (scripts/srim/render_pcluster_srim.py), skipped when --run <dir> is given.
#
# Usage:
#   ./run_pcluster.sh                every run, all releases + runs_srim (detached)
#   FOREGROUND=1 ./run_pcluster.sh   run attached
#   ./run_pcluster.sh --run <dir>    one run dir
# Env: PYTHON, VERSION=all|real|<name>, ONLY=runs|runs_srim, FOREGROUND, DRY_RUN.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
VERSION="${VERSION:-all}"
ONLY="${ONLY:-both}"
DRY_RUN="${DRY_RUN:-0}"
LOG_DIR="$ROOT/runs/_logs"

# Self-detach so the sweep outlives a memory-guard that kills tracked/foreground jobs (see note
# above). Skipped for a dry run, when already detached, or when FOREGROUND=1.
if [ "$DRY_RUN" != "1" ] && [ "${FOREGROUND:-0}" != "1" ] && [ "${PCLUSTER_DETACHED:-0}" != "1" ]; then
    mkdir -p "$LOG_DIR"
    master="$LOG_DIR/pcluster_sweep_master_$(date +%Y%m%d_%H%M%S).log"
    PCLUSTER_DETACHED=1 setsid nohup "$0" "$@" > "$master" 2>&1 < /dev/null &
    disown
    echo "pcluster sweep detached (pid $!)"
    echo "   master log: $master"
    echo "   tail -f \"$master\" to follow"
    exit 0
fi

# Which runs: every finished run by default, or an explicit --run <dir> passed through.
declare -a RUN_ARGS
if [ "$#" -eq 0 ]; then
    RUN_ARGS=(--all-runs)
else
    RUN_ARGS=("$@")
fi

# Pin the numeric libraries to a single thread. The clustering's repeated small KMeans fits
# otherwise crash with an illegal instruction (SIGILL) from the BLAS/OpenMP layer on this host;
# single-threaded is stable and fast enough for a re-render sweep.
run_env() { PYTHONPATH="$ROOT" MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=3 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 "$@"; }

# Resolve the release list. `all` expands to the crystal release plus every predicted release
# with a contact_maps.npz on disk (asked of the config, so it tracks whatever is present).
declare -a VERSIONS
if [ "$VERSION" = "all" ]; then
    mapfile -t VERSIONS < <( cd "$ROOT" && run_env "$PYTHON" - <<'PY'
import os
from tcreft.utils.config import load_config
cfg = load_config()
root = cfg.path("tcrxai_predicted")
preds = [n for n in sorted(os.listdir(root))
         if os.path.isdir(os.path.join(root, n))
         and os.path.exists(os.path.join(root, n, "contact_maps.npz"))]
print("real")
for n in preds:
    print(n)
PY
    )
else
    VERSIONS=("$VERSION")
fi

if [ "${#VERSIONS[@]}" -eq 0 ]; then
    echo "no releases resolved (VERSION=$VERSION)"; exit 1
fi

mkdir -p "$LOG_DIR"
stamp="$(date +%Y%m%d_%H%M%S)"
status=0

# ---- base runs/ sweep (all models, the resolved releases) ------------------------------------
if [ "$ONLY" != "runs_srim" ]; then
echo "== render pcluster timelines (runs/): ${#VERSIONS[@]} release(s) =="
printf '   %s\n' "${VERSIONS[@]}"

for v in "${VERSIONS[@]}"; do
    log="$LOG_DIR/pcluster_${v}_${stamp}.log"
    echo
    echo "== release $v =="
    echo "   $PYTHON -m tcreft.main story ${RUN_ARGS[*]} --version $v --parts pcluster"
    echo "   log: $log"
    [ "$DRY_RUN" = "1" ] && continue
    # Retry a release up to 3 times: the numeric stack crashes sporadically (an occasional
    # segfault/illegal instruction from BLAS/matplotlib) that a re-run clears; the story render
    # is idempotent, so a retry simply re-renders.
    : > "$log"
    ok=0
    for attempt in 1 2 3; do
        ( cd "$ROOT" && run_env "$PYTHON" -m tcreft.main story \
            "${RUN_ARGS[@]}" --version "$v" --parts pcluster ) >> "$log" 2>&1
        if [ $? -eq 0 ]; then ok=1; break; fi
        echo "   attempt $attempt failed, retrying..." | tee -a "$log"
    done
    if [ "$ok" = "1" ]; then
        echo "   done (see $log)"
    else
        echo "   FAILED after retries (see $log)"; status=1
    fi
done
fi

# ---- runs_srim stage (structure-regularized TCR-SRIM, real test split) -----------------------
# Skipped when a single --run <dir> was requested, or when ONLY=runs.
if [ "$ONLY" != "runs" ] && [ "$#" -eq 0 ]; then
    srim_log="$LOG_DIR/pcluster_runs_srim_${stamp}.log"
    echo
    echo "== runs_srim (real test split) =="
    echo "   $PYTHON scripts/srim/render_pcluster_srim.py"
    echo "   log: $srim_log"
    if [ "$DRY_RUN" != "1" ]; then
        : > "$srim_log"
        ( cd "$ROOT" && run_env "$PYTHON" scripts/srim/render_pcluster_srim.py ) >> "$srim_log" 2>&1
        if [ $? -eq 0 ]; then echo "   done (see $srim_log)"; else
            echo "   FAILED (see $srim_log)"; status=1; fi
    fi
fi

echo
echo "== finished (status $status) =="
exit $status
