#!/usr/bin/env bash
# Robot PC launcher (Ubuntu or WSL2): panel/lab.sh help lists the commands (panel/lab.py).
set -euo pipefail
root="$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/.." && pwd)"
exec "$root/.venv/bin/python" -X utf8 "$root/panel/lab.py" "$@"
