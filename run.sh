#!/usr/bin/env bash
# Train configs/train/ via `tcreft.main train` (trains once, tracks every interpretation across
# checkpoints). Outputs under runs/{model}/{scope}/{method}/{seed}/{dt}/.
#
# Usage:
#   ./run.sh                 all MixTCRpred + NetTCR-2.2 configs
#   ./run.sh mixtcrpred | nettcr2.2 | <name.yaml> ...
# Env: PYTHON, CONFIG_DIR (default configs/train), DRY_RUN.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
CONFIG_DIR="${CONFIG_DIR:-$ROOT/configs/train}"
DRY_RUN="${DRY_RUN:-0}"
LOG_DIR="$ROOT/runs/_logs"

# The config filename prefixes for the two models (see configs/train/).
MIX_GLOB="mixtcrpred*.yaml"
NET_GLOB="nettcr22*.yaml"

declare -a CFGS
add_glob() {
    local g="$1" f
    for f in "$CONFIG_DIR"/$g; do
        [ -e "$f" ] && CFGS+=("$f")
    done
}

if [ "$#" -eq 0 ]; then
    add_glob "$MIX_GLOB"
    add_glob "$NET_GLOB"
else
    for arg in "$@"; do
        case "$arg" in
            mixtcrpred)        add_glob "$MIX_GLOB" ;;
            nettcr2.2|nettcr)  add_glob "$NET_GLOB" ;;
            *.yaml)
                if [ -e "$arg" ]; then
                    CFGS+=("$arg")
                elif [ -e "$CONFIG_DIR/$arg" ]; then
                    CFGS+=("$CONFIG_DIR/$arg")
                else
                    echo "config not found: $arg"
                fi ;;
            *) echo "unknown selector '$arg' (use mixtcrpred, nettcr2.2, or a config file)" ;;
        esac
    done
fi

if [ "${#CFGS[@]}" -eq 0 ]; then
    echo "no configs selected under $CONFIG_DIR"
    exit 1
fi

mkdir -p "$LOG_DIR"
echo "== ${#CFGS[@]} config(s) selected =="
for c in "${CFGS[@]}"; do echo "   $(basename "$c")"; done

status=0
for cfg in "${CFGS[@]}"; do
    name="$(basename "${cfg%.yaml}")"
    log="$LOG_DIR/${name}_$(date +%Y%m%d_%H%M%S).log"
    echo
    echo "== train $name =="
    echo "   $PYTHON -m tcreft.main train --config $cfg"
    echo "   log: $log"
    if [ "$DRY_RUN" = "1" ]; then
        continue
    fi
    ( cd "$ROOT" && PYTHONPATH="$ROOT" MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=3 \
        "$PYTHON" -m tcreft.main train --config "$cfg" ) > "$log" 2>&1
    if [ $? -ne 0 ]; then
        echo "   FAILED (see $log)"
        status=1
    else
        echo "   done"
    fi
done

echo
echo "== finished (status $status) =="
exit $status
