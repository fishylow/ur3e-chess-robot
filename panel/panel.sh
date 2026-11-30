#!/usr/bin/env bash
# Start the panel (Ubuntu or WSL2). Use panel/lab.sh panel: it also sets MOTION_TOKEN for the MoveIt bridge.
set -euo pipefail
root="$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/.." && pwd)"
if [[ -z "${STOCKFISH_EXECUTABLE:-}" && -x /usr/games/stockfish ]]; then
    export STOCKFISH_EXECUTABLE=/usr/games/stockfish
fi
exec "$root/.venv/bin/python" -X utf8 "$root/panel/app.py" "$@"
