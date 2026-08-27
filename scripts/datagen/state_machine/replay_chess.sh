#!/usr/bin/env bash
# Replay recorded chess demos through the sim (viewer shown by default).
#
# Overrides (env vars):
#   ISAACLAB      path to isaaclab.sh (default: /home/ultra7-ubuntu/IsaacLab/isaaclab.sh)
#   DATASET       input HDF5 path     (default: ./datasets/chess.hdf5)
#   REPLAY_MODE   action|state        (default: action)
#   STEP_HZ       control tick        (default: 30)
#   HEADLESS      1 to hide viewer    (default: 0)
#   DEVICE        cuda|cpu            (default: cuda)
#
# Any extra args are passed through, e.g.:
#   ./replay_chess.sh --select_episodes 0
#   REPLAY_MODE=state ./replay_chess.sh
set -euo pipefail

ISAACLAB=${ISAACLAB:-/home/ultra7-ubuntu/IsaacLab/isaaclab.sh}
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCRIPT="$REPO_ROOT/scripts/datagen/state_machine/replay.py"

DATASET=${DATASET:-./datasets/chess.hdf5}
REPLAY_MODE=${REPLAY_MODE:-action}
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
    --dataset_file "$DATASET" \
    --task_type so101_state_machine \
    --device "$DEVICE" --enable_cameras \
    --replay_mode "$REPLAY_MODE" \
    --step_hz "$STEP_HZ" \
    "${EXTRA[@]}" "$@" \
    --viz kit 
