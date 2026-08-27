#!/usr/bin/env bash
# Record state-machine chess demos into an HDF5 dataset.
#
# Overrides (env vars):
#   ISAACLAB   path to isaaclab.sh (default: /home/ultra7-ubuntu/IsaacLab/isaaclab.sh)
#   DATASET    output HDF5 path    (default: ./datasets/chess.hdf5)
#   NUM_DEMOS  demos to record     (default: 1)
#   STEP_HZ    control tick        (default: 30)
#   HEADLESS   1 to hide viewer    (default: 0, viewer shown)
#   DEVICE     cuda|cpu            (default: cuda)
#
# Any extra args are passed through to generate.py, e.g.:
#   ./generate_chess.sh --resume
#   NUM_DEMOS=5 HEADLESS=1 ./generate_chess.sh
set -euo pipefail

ISAACLAB=${ISAACLAB:-/home/ultra7-ubuntu/IsaacLab/isaaclab.sh}
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCRIPT="$REPO_ROOT/scripts/datagen/state_machine/generate.py"

DATASET=${DATASET:-./datasets/chess.hdf5}
NUM_DEMOS=${NUM_DEMOS:-1}
STEP_HZ=${STEP_HZ:-30}
HEADLESS=${HEADLESS:-0}
DEVICE=${DEVICE:-cuda}

EXTRA=()
if [[ "$HEADLESS" == "1" ]]; then
    EXTRA+=(--headless)
fi

cd "$REPO_ROOT"
exec "$ISAACLAB" -p "$SCRIPT" \
    --task LeIsaac-SO101-Chess-v0 \
    --num_envs 1 --device "$DEVICE" --enable_cameras \
    --record --dataset_file "$DATASET" \
    --num_demos "$NUM_DEMOS" --step_hz "$STEP_HZ" \
    "${EXTRA[@]}" "$@"
