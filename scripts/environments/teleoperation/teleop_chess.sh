#!/usr/bin/env bash
# Teleoperate the SO-101 in the chess piece placement task.
#
# Overrides (env vars):
#   ISAACLAB       path to isaaclab.sh (default: /home/ultra7-ubuntu/IsaacLab/isaaclab.sh)
#   TELEOP_DEVICE  keyboard|gamepad|so101leader (default: so101leader)
#   PORT           serial port for so101leader (default: /dev/ttyACM0)
#   DATASET        output HDF5 path if recording (default: ./datasets/chess.hdf5)
#   RECORD         1 to record demos to DATASET (default: 0)
#   STEP_HZ        control tick (default: 60)
#   SENSITIVITY    keyboard/gamepad sensitivity factor (default: 1.0)
#   HEADLESS       1 to hide viewer (default: 0)
#   DEVICE         cuda|cpu (default: cuda)
#
# Any extra args are passed through to teleop_se3_agent.py, e.g.:
#   TELEOP_DEVICE=keyboard ./teleop_chess.sh
#   RECORD=1 NUM_DEMOS=... ./teleop_chess.sh --resume
set -euo pipefail

ISAACLAB=${ISAACLAB:-/home/ultra7-ubuntu/IsaacLab/isaaclab.sh}
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCRIPT="$REPO_ROOT/scripts/environments/teleoperation/teleop_se3_agent.py"

TELEOP_DEVICE=${TELEOP_DEVICE:-so101leader}
PORT=${PORT:-/dev/ttyACM0}
DATASET=${DATASET:-./datasets/chess.hdf5}
RECORD=${RECORD:-0}
STEP_HZ=${STEP_HZ:-60}
SENSITIVITY=${SENSITIVITY:-1.0}
HEADLESS=${HEADLESS:-0}
DEVICE=${DEVICE:-cuda}

EXTRA=()
if [[ "$HEADLESS" == "1" ]]; then
    EXTRA+=(--headless)
fi
if [[ "$RECORD" == "1" ]]; then
    EXTRA+=(--record --dataset_file "$DATASET")
fi

cd "$REPO_ROOT"
exec "$ISAACLAB" -p "$SCRIPT" \
    --task LeIsaac-SO101-Chess-v0 \
    --num_envs 1 --device "$DEVICE" --enable_cameras \
    --teleop_device "$TELEOP_DEVICE" \
    --port "$PORT" \
    --step_hz "$STEP_HZ" \
    --sensitivity "$SENSITIVITY" \
    "${EXTRA[@]}" "$@" \
    --viz kit
