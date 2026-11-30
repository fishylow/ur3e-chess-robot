# Setup

This page sets up a real installation. To run the tests or the mock bridge, the [quick start](../README.md#quick-start)
is enough. Addresses below are examples (RFC 5737); use your own.

## Network

| Device | Example address | Needs |
|---|---|---|
| UR3e controller | 192.0.2.10 | Remote Control mode for the headless driver |
| RG2-FT compute box | 192.0.2.30 | reachable from the robot (and from the laptop for direct state reads) |
| Camera PC (D405 on USB) | 192.0.2.20 | port 8080 reachable from the laptop |
| Operator laptop | 192.0.2.40 | **cable**, not Wi-Fi; the robot must be able to connect back to it |

**Why a cable:** the UR driver streams joint commands to the robot in real time, and the robot stops the External
Control program if a command arrives too late (`ROBOT_RECEIVE_TIMEOUT`). Over Wi-Fi this happened repeatedly; over a
cable it did not.

**Connections the robot opens back to the laptop:** the reverse interface, script sender and trajectory ports of the
driver, and the gripper reply port (`GRIPPER_CALLBACK_PORT`, default 50010). Firewalls on the laptop must let them
in from the robot network.

## Operator laptop

### Ubuntu 24.04 (native)

```bash
sudo apt install docker.io docker-compose-v2 python3-tk python3-venv stockfish libgl1 libglib2.0-0
sudo usermod -aG docker "$USER"            # log out and in again
git clone <this repository> && cd ur3e-chess-robot
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

### Windows 11 with WSL2

The same Ubuntu packages inside WSL2, plus:

- **Mirrored networking:** set `networkingMode=mirrored` in `%UserProfile%\.wslconfig`. WSL then uses the laptop's
  addresses and the robot can reach the driver's ports.
- **Hyper-V firewall:** allow inbound traffic from the robot network to WSL. As administrator, in PowerShell:
  ```powershell
  New-NetFirewallHyperVRule -Name 'chess-robot-inbound' -DisplayName 'Robot network -> WSL' -Direction Inbound `
    -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -RemoteAddresses 192.0.2.0/24 -Action Allow
  ```
- **systemd:** enable it in `/etc/wsl.conf` (`[boot] systemd=true`) so Docker runs as a service.
- **Clock:** the Windows clock must be synchronised (`w32tm /query /status`), and the WSL clock must not jump while
  the bridge runs. `ros2_control` schedules on system time; `motion_bridge/clock_check.py` checks this.
- **Power:** do not let the laptop sleep while the bridge is running.

**Real-time behaviour:** the bridge container requests real-time scheduling for the 500 Hz controller loop
(`rtprio` in `motion_bridge/compose.yaml`). If the bridge log (`panel/lab.sh bridge logs`) contains "Could not
enable FIFO RT scheduling policy", the loop runs without it and its timing becomes irregular. To measure the timing
yourself, run
`cyclictest -m -t1 -p 80 -i 2000 -D 300 -q` (package `rt-tests`) while the mock bridge runs. Spikes of a few
milliseconds are fine. Spikes approaching the receive timeout are not.

### Configuration files

```bash
cp panel/config.example.toml panel/config.toml          # robot, camera, board, graveyard, vision settings
cp motion_bridge/.env.example motion_bridge/.env        # ROBOT_IP, gripper, scales (lab.sh sets MOTION_TOKEN, HARDWARE)
```

Both copies are git-ignored. The panel falls back to `config.example.toml` when `config.toml` is missing. The bridge
environment variables are documented in [motion_bridge/README.md](../motion_bridge/README.md#configuration).

## Robot

- **Network:** PolyScope 5.x, with a static IP on the robot network.
- **Headless driver:** the bridge sends the External Control script itself (`HEADLESS=1`). The robot only has to be
  powered on, with brakes released, in **Remote Control**.
- **Gripper:**
  - The RG2-FT compute box must be connected and detected by the robot.
  - By default the bridge commands it with short URScript `sec` programs through the robot (`GRIPPER_PATH=robot`).
  - It can read the gripper state directly from the compute box (`GRIPPER_STATE_PATH=direct`).
- **TCP:** the closed-fingertip TCP length used for board touching is a panel setting
  (`[calibration] fingertip_tcp_mm`). Measure it on your gripper; see [calibration.md](calibration.md).

## Camera PC

Build and start the camera container as described in [camera_server/README.md](../camera_server/README.md). Set
`CAMERA_BIND_IP` in `camera_server/.env` to the camera PC's address on the robot network; by default the server
only listens on loopback. Check it from the laptop:

```bash
curl http://192.0.2.20:8080/healthz
```

## Bridge

```bash
panel/lab.sh check            # pre-flight: network, robot mode, ports, clock, configuration; moves nothing
panel/lab.sh bridge mock      # UR mock hardware: try everything without the robot
panel/lab.sh bridge real      # the real robot (needs the measured site scene, see calibration.md)
panel/lab.sh bridge status    # state of the running bridge
panel/lab.sh bridge down      # stop it (refused while it is moving); logs are kept in runs/bridge-logs
```

The image is built with `docker compose build` in `motion_bridge/` the first time. The bridge code is mounted into
the container, so code changes need no rebuild.

## Panel

```bash
panel/lab.sh panel            # or panel/panel.sh; on Windows without WSL: panel.cmd
```

The panel and its automatic game mode are described in [panel/README.md](../panel/README.md). Before the first real
game, do the calibration steps in [calibration.md](calibration.md), and read [safety.md](safety.md).
