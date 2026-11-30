# Architecture

The system has four software components and one physical setup. Each component has its own README with the full
details; this page shows how they fit together.

| Component | Runs on | Talks to |
|---|---|---|
| `camera_server` | Ubuntu PC next to the robot, D405 on USB | serves frames over HTTP to the panel |
| `panel` + `vision` | operator laptop (Ubuntu or WSL2), one Python process | camera server (HTTP), bridge (HTTP + token), robot Dashboard server (STOP), robot RTDE (state, read-only), Stockfish (UCI) |
| `motion_bridge` | operator laptop, Docker container with ROS 2 Jazzy | UR controller (official ROS 2 driver: External Control, RTDE), gripper (URScript `sec` programs through the robot or XML-RPC to the compute box) |
| UR3e controller | robot | runs the External Control script sent by the driver |

## Responsibilities

- **The vision module never commands the robot.** It turns images into a chess position and assesses moves; all of
  its results carry `robot_ready: false`.
- **The panel owns the match.**
  - It holds the accepted move history, decides when a move is accepted, and asks Stockfish.
  - It turns a chess move into a bridge request: squares, occupied squares, board pose, graveyard slots.
  - It confirms execution only while the operator has armed it.
  - It keeps a session record of every step in `runs/`.
- **The bridge owns the motion.**
  - It plans in a MoveIt planning scene that models the table, the board, the pieces, the tool and the measured
    surroundings.
  - It refuses anything that does not pass its checks.
  - It executes a confirmed plan exactly once.
  - It knows nothing about chess rules.
- **The robot controller owns safety stops.** These are protective stops, emergency stops and joint limits. The
  panel shows the robot's safety mode permanently and stops the automation when it is not normal.

## One automatic turn

```mermaid
sequenceDiagram
    participant P as Person
    participant Pa as Panel
    participant V as Vision
    participant B as Bridge
    participant R as Robot
    P->>P: moves a piece
    loop about every second
        Pa->>Pa: camera frame (camera server)
        Pa->>V: identify pieces, assess move
    end
    Note over Pa: two different frames, same legal move, every piece visible
    Pa->>Pa: commit the person's move
    Pa->>V: Stockfish reply
    Pa->>B: /plan-move (capture: chained plan, captured piece to a graveyard slot first)
    B-->>Pa: planned (segments, scene fingerprint)
    Pa->>B: /execute (plan_id, confirmed)
    B->>R: trajectories, gripper commands, readbacks
    B-->>Pa: completed
    Pa->>Pa: commit the robot's move
    Pa->>V: new frame: confirm the robot's move (warning only)
```

**Failure handling:**
- **Refused plan:** nothing moves. The panel reports the cause and the operator decides.
- **Failed or interrupted execution** (bridge error, lost status poll, STOP, protective stop): the panel sets a
  *blocker*. No robot move is allowed until the position on the board has been restored and checked with a fresh
  frame (recovery check). See [safety.md](safety.md).
- **Person's move:** a frame that does not show exactly one legal move is not committed. An uncertain or ambiguous
  frame (hand over the board, a missed piece) simply waits for the next frame; an illegal position blocks until it is
  restored.

## Interfaces

- **Camera server:** `GET /snapshot.json` (PNG frame, intrinsics, frame number), `/snapshot.png`, `/camera-info`,
  `/healthz`. See [camera_server/README.md](../camera_server/README.md).
- **Bridge:** `GET /status`, `/plan`, `/joint-state`, `/robot-state`, `/gripper`; `POST /mode`, `/plan-camera`,
  `/plan-move`, `/plan-point`, `/execute`, `/stop`, `/clear-attached`. Loopback only, bearer token. See
  [motion_bridge/README.md](../motion_bridge/README.md#http-api).
- **Robot:**
  - Dashboard server (port 29999): STOP and status queries from the panel.
  - RTDE (30004): read-only state for the panel, including the safety mode.
  - Everything that moves the arm goes through the bridge and the UR driver.
- **Stockfish:** a local UCI engine. The advisor replays the whole accepted history and checks it for consistency
  before every query.

## Coordinate frames

| Frame | Meaning |
|---|---|
| Image | camera pixels |
| Reference top plane | plane of the piece tops in the match's first frame, in squares (used for tracking) |
| `board_a1` | outer a1 corner of the playing area on the board surface; +x towards h1, +y towards a8, +z up (m) |
| `base` | UR robot base frame (m) |
| `tool0` / camera | robot flange, camera optical frame (m) |

**How the board pose is obtained:** the bridge needs the board pose `T_base_board`. It comes from touching the four
outer corners of the playing area with the closed gripper (see [calibration.md](calibration.md)). The camera is used
for identifying pieces and moves, not for positioning the gripper.

Full table: [vision/README.md](../vision/README.md#coordinate-frames).

## What is stored

**Panel session** (`runs/<timestamp>-<id>/`, git-ignored): one numbered folder per step, for example camera frame,
recognition, accepted move, robot move, Stockfish query or board touch. Each folder holds the inputs and results as
JSON and images. An `events.jsonl` and a `summary.csv` record the timeline.

**Bridge logs:** `docker logs` and `/root/.ros/log` are copied to `runs/bridge-logs/` when the bridge is stopped
with `panel/lab.sh bridge down`.
