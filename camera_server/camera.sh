#!/usr/bin/env bash
# Helper for building, installing and running the D405 snapshot server on the camera PC.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
image=ur3e-chess-camera:2.59.1
action=${1:-help}
case "$action" in
  help)
    echo 'Usage: sudo bash camera.sh {doctor|build|devices|install-udev|start|status|logs|stop|export FILE|load FILE}'
    exit 0 ;;
  doctor)
    cat /etc/os-release
    uname -m
    ip -br address
    if command -v lsusb >/dev/null; then lsusb; fi
    docker version
    docker compose version
    docker compose config --quiet
    exit 0 ;;
esac
command -v docker >/dev/null || { echo 'Docker Engine and Compose plugin required' >&2; exit 1; }
case "$action" in
  build)
    docker compose build
    docker image inspect "$image" ;;
  devices)
    docker compose run --rm --no-deps camera python3 diagnose.py ;;
  install-udev)
    test "$(id -u)" = 0 || { echo 'Run install-udev with sudo' >&2; exit 1; }
    rule=/etc/udev/rules.d/99-realsense-libusb.rules
    temp_rule=$(mktemp)
    trap 'rm -f -- "$temp_rule"' EXIT
    docker run --rm --entrypoint cat "$image" /opt/realsense/share/99-realsense-libusb.rules > "$temp_rule"
    test -s "$temp_rule"
    if test -f "$rule" && ! cmp -s "$rule" "$temp_rule"; then
      cp -p -- "$rule" "${rule}.backup-$(date -u +%Y%m%dT%H%M%S%N)"
    fi
    install -m 0644 "$temp_rule" "$rule"
    udevadm control --reload-rules
    echo 'Reconnect the USB camera before starting the service.' ;;
  start)
    docker image inspect "$image" >/dev/null
    docker compose up -d --no-build --pull never --wait --wait-timeout 60 ;;
  status) docker compose ps ;;
  logs) docker compose logs --tail=100 camera ;;
  stop) docker compose down ;;
  export)
    target=${2:?Provide destination .tar filename}
    test ! -e "$target" || { echo 'Destination exists' >&2; exit 1; }
    docker save --output "$target" "$image"
    sha256sum "$target" > "${target}.sha256"
    docker image inspect "$image" > "${target}.image.json" ;;
  load)
    target=${2:?Provide source .tar filename}
    docker load --input "$target"
    docker image inspect "$image" >/dev/null ;;
  *) echo "Unknown command: $action" >&2; exit 2 ;;
esac
