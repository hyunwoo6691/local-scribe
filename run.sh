#!/usr/bin/env bash
# Run LocalScribe CLI from project root.
# Usage:
#   ./run.sh           # start recording (system audio + mic, always together)
#   ./run.sh --test    # test audio capture (3s system-audio RMS)
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# First-run setup: Xcode tools, Swift helper build, Screen Recording permission.
bash "$SCRIPT_DIR/setup.sh"

source "$SCRIPT_DIR/localscribe-env/bin/activate"
PYTHONPATH="$SCRIPT_DIR/localscribe" python "$SCRIPT_DIR/localscribe/cli/main.py" "$@"
