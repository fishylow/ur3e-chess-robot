# D405 camera server

A small HTTP service that serves colour snapshots from an Intel RealSense D405,
together with the camera's factory intrinsics. It runs in Docker on the PC the
camera is plugged into (USB) and is queried over the LAN by the operator panel
(`panel/`) and the vision tools (`vision/`).

```text
D405 --USB--> camera PC (Docker: librealsense 2.59.1 + camera_server.py)
                 └── HTTP :8080  <── panel / vision on another machine
```

The camera streams continuously inside the container, so auto-exposure stays
settled, but an image crosses the network only when a client asks for one.
The service exposes no robot control and has no authentication.

## Files

| File | Purpose |
|---|---|
| `camera_server.py` | HTTP server and camera worker |
| `diagnose.py` | Lists connected RealSense devices, firmware and colour profiles (does not stream) |
| `Dockerfile` | Builds librealsense from source and the runtime image |
| `compose.yaml` | Service definition (port, USB access, hardening, logging) |
| `.env.example` | Configuration template; copy to `.env` |
| `camera.sh` | Helper for build, udev rules, start/stop, logs and offline image transfer |
| `test_camera_server.py` | Offline protocol tests (no SDK or camera needed) |
| `container_smoke.py`, `verify-container.sh` | Hardware-free checks of the built image |

## HTTP API

All endpoints are `GET` on port 8080. Every response carries
`Cache-Control: no-store`. Errors are JSON objects with an `error` string.
Query strings are ignored.

| Endpoint | Success | Failure |
|---|---|---|
| `/healthz` | `200` status JSON | `503` status JSON |
| `/camera-info` | `200` status JSON (same as `/healthz`) | `503` status JSON |
| `/snapshot.png` | `200` PNG image | `503 {"error": ...}` |
| `/snapshot.json` | `200` PNG and metadata from one frame | `503 {"error": ...}` |
| anything else | – | `404 {"error": "Unknown endpoint"}` |

### Status JSON (`/healthz`, `/camera-info`)

| Field | Meaning |
|---|---|
| `ready` | `true` if the latest frame is at most 1.0 s old and no error is pending |
| `error` | `null` when ready, otherwise the reason (e.g. `"Camera starting"`, an SDK error, `"No recent frame"`) |
| `frame_age_seconds` | Age of the held frame, or `null` |
| `camera` | Camera object (below), or `null` while no frame is held |

### Camera object

| Field | Meaning |
|---|---|
| `name`, `serial`, `firmware` | Device information reported by the SDK |
| `sdk_version` | `pyrealsense2` version |
| `width`, `height`, `fps`, `format` | Active colour profile; `format` is always `"rgb8"` |
| `intrinsics` | `fx`, `fy`, `ppx`, `ppy` (pixels), `model` (SDK distortion model name), `coeffs` (5 distortion coefficients) |

The intrinsics are the factory values for the active profile as reported by
the SDK. They are not a camera-to-robot calibration.

### `/snapshot.png`

Waits up to 2 s for a frame that arrives after the request, encodes it as an
RGB PNG and returns it with these headers:

| Header | Meaning |
|---|---|
| `X-Frame-Number` | SDK frame counter |
| `X-Received-UTC` | ISO 8601 time the frame reached the server (host clock) |
| `X-Camera-Timestamp-Ms` | SDK frame timestamp |
| `X-Camera-Timestamp-Domain` | Clock domain of that timestamp |
| `X-Camera-Serial` | Serial number of the camera |

It returns `503` if no new frame arrives within 2 s, if the frame is older than
1 s, or if the camera is in an error state.

### `/snapshot.json`

Same capture rules as `/snapshot.png`, but image and metadata come from the
same frame in one response, so they cannot be mismatched by two separate
requests. The panel uses this endpoint for metric captures.

```json
{
  "schema": 1,
  "camera": { "...": "camera object as above" },
  "frame_number": 1234,
  "received_utc": "2026-01-01T12:00:00.000000+00:00",
  "camera_timestamp_ms": 1234567.8,
  "timestamp_domain": "...",
  "image_png_base64": "iVBORw0KGgo..."
}
```

The `/camera-info` response can be saved to a file and passed to the vision
tools with `--camera-info`.

## Camera behaviour

- Exactly one D405 is used. Devices whose name does not end in `D405` are
  ignored; with several D405s connected, `CAMERA_SERIAL` must select one.
- The requested profile is enabled as-is. If the camera does not support it,
  the worker reports the error; there is no fallback to another profile.
- After each (re)start the first 30 frames are discarded to let auto-exposure
  settle.
- On any camera error the held frame is dropped (no stale image is served), the
  error is reported through the endpoints and the worker retries after 2 s.
- Only the colour stream is used; depth is not exposed.

## Configuration

Copy `.env.example` to `.env` next to `compose.yaml` and adjust:

| Variable | Default | Meaning |
|---|---|---|
| `CAMERA_BIND_IP` | `127.0.0.1` | Host address port 8080 is published on. Set it to the camera PC's LAN address (example: `192.0.2.20`) to reach the server from other machines |
| `CAMERA_SERIAL` | empty | D405 serial number; empty selects the only connected D405 |
| `CAMERA_WIDTH`, `CAMERA_HEIGHT`, `CAMERA_FPS` | `1280`, `720`, `30` | Colour profile; must be positive integers and a combination listed by `camera.sh devices` |

After changing `.env`, run `sudo bash camera.sh start` again to recreate the
container.

## Build and run

Requirements on the camera PC: Linux with Docker Engine and the Compose plugin,
and the D405 on a USB port. The compose file targets rootful Docker. The helper
script does not install Docker, change the network or update camera firmware.

```bash
cp -n .env.example .env          # then edit .env
sudo bash camera.sh doctor       # OS, architecture, addresses, USB devices, Docker versions, compose check
sudo bash camera.sh build        # builds librealsense from source; takes several minutes
sudo bash camera.sh install-udev # installs the SDK's udev rule on the host; reconnect the camera afterwards
sudo bash camera.sh devices      # lists devices, firmware and supported colour profiles
sudo bash camera.sh start        # starts the service and waits up to 60 s for a healthy state
curl --fail --max-time 4 http://192.0.2.20:8080/healthz
```

Other commands: `status`, `logs` (last 100 lines), `stop`.

Notes:

- The image builds librealsense v2.59.1 from the release source archive, checked
  against a fixed SHA-256, with the RSUSB (libusb) backend and Python bindings.
  `BUILD_JOBS` (set to 2 in `compose.yaml`) controls build parallelism.
- `install-udev` copies `99-realsense-libusb.rules` from the image to
  `/etc/udev/rules.d/`. An existing, different rule file is backed up with a
  timestamp suffix first.
- `start` uses `--no-build --pull never`, so it only needs the local image.
- Stop other programs that use the camera while the service runs.
- An `unhealthy` container is not restarted by Docker; the worker reconnects
  on its own. Docker restarts the container only if the process exits.
- The container runs with a read-only root filesystem, `no-new-privileges`
  and size-limited JSON logs.

### Offline image transfer

To run on a camera PC without internet access, build on another machine with
the same CPU architecture and transfer the image:

```bash
# On the build machine:
sudo bash camera.sh export /path/to/ur3e-chess-camera.tar
# Copy the .tar, .tar.sha256 and .tar.image.json files to the camera PC.

# On the camera PC (instead of `build`):
sha256sum /path/to/ur3e-chess-camera.tar   # compare with the .sha256 file
sudo bash camera.sh load /path/to/ur3e-chess-camera.tar
sudo bash camera.sh start
```

`export` refuses to overwrite an existing file. The `.sha256` file records the
path given at export time, so compare the hash value by hand if the path
differs. `.image.json` holds the `docker image inspect` output for reference.

## Diagnostics

- `sudo bash camera.sh devices` runs `diagnose.py` in a one-off container. It
  prints JSON with `sdk_version` and, per device, `name`, `serial_number`,
  `firmware_version`, `usb_type_descriptor` and the supported
  `color_profiles` (`width`, `height`, `fps`, `format`). It does not start a
  stream. Exit code 2 means no device was found.
- `sudo bash camera.sh logs` shows the worker's log, including the selected
  serial number and the active profile.
- `GET /healthz` or `docker compose ps` (healthcheck every 15 s) shows readiness.

## Tests

Protocol tests use synthetic frames and need only Python 3 and Pillow:

```bash
cd camera_server
python3 -m unittest -v test_camera_server.py
```

They cover the 503 responses without a camera, waiting for a new frame, PNG
row stride handling, disconnect and stale-frame handling, recovery,
`/snapshot.json` frame consistency, the stream settings and device selection
(10 tests).

`sudo bash verify-container.sh` checks the built image without hardware: it
runs the protocol tests inside the image, then `container_smoke.py`, which
imports the real SDK, starts the server with no camera attached and expects
`503` from `/healthz`, `/camera-info` and `/snapshot.png` and a clean exit on
SIGTERM. Both runs use `--network none` and get no USB devices.

## Known limitations

- No authentication or TLS; use only on a trusted network.
- A snapshot is the first frame received after the request. It is not a
  hardware trigger and is not synchronised with robot motion.
- `X-Received-UTC` uses the host clock, while the camera timestamp uses the
  SDK clock domain; the two are not directly comparable.
- Frame numbers may restart after the camera reconnects.
- The USB bus mount gives the container access to all USB devices on the host;
  the application itself only opens a D405.
- The librealsense source is pinned by version and checksum, but the Ubuntu base
  image and apt packages are not pinned. Keep an exported image to reproduce a
  specific build.
- The service does not check or update camera firmware. See the
  [librealsense v2.59.1 release notes](https://github.com/realsenseai/librealsense/releases/tag/v2.59.1)
  for supported firmware versions.
- Not tested with rootless Docker.
