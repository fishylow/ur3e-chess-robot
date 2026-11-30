#!/usr/bin/env bash
# Hardware-free tests of the built image: no USB devices and no network.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
image=ur3e-chess-camera:2.59.1
docker image inspect "$image" --format '{{.Id}} {{.Os}}/{{.Architecture}}'
docker run --rm --network none --read-only --tmpfs /tmp \
  --mount "type=bind,src=$PWD/test_camera_server.py,dst=/app/test_camera_server.py,readonly" \
  --entrypoint python3 "$image" -m unittest -v test_camera_server
docker run --rm --network none --read-only --tmpfs /tmp \
  --mount "type=bind,src=$PWD/container_smoke.py,dst=/app/container_smoke.py,readonly" \
  --entrypoint python3 "$image" /app/container_smoke.py
