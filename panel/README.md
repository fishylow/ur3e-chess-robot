# Operator panel (`panel`)

A Tk desktop application for the chess robot. It takes images from the camera server (`camera_server/`), recognises
the board and the pieces with `vision/`, keeps the match, asks Stockfish for the robot's reply, and drives the UR3e
through the MoveIt bridge (`motion_bridge/`). It can play a whole game against an operator: the operator moves by
hand, the robot answers, captured pieces go to side slots beside the board ("graveyard").

The panel never sends motion commands to the robot itself. Every motion is a bridge plan, executed once after the
operator has enabled real execution. Directly to the robot it sends only the Dashboard `stop`, a gripper stop
program and (from `lab.py`) a motionless callback check; RTDE is read only. Every operation is recorded in a session
folder under `runs/`.

## Starting

```bash
panel/lab.sh panel          # Ubuntu or WSL2: the panel with the bridge token (see "Command line")
```

`panel/panel.sh` starts the panel without setting the token; on Windows `panel.cmd` starts it with `<repo>\.venv`
(set `MOTION_TOKEN` yourself for bridge operations). Options: `--config FILE` (default `panel/config.toml`, else
`panel/config.example.toml`) and `--runs DIR` (default `<repo>/runs`). The status line names the configuration file
when the example is in use.

## Window

The header shows the robot's safety mode from RTDE (green: NORMAL or REDUCED, red: any stop, grey: no RTDE stream;
the panel retries the connection every 5 s) and opens the session folder. The status line under it reports the
running operation and its result; the operation log is at the bottom. One operation runs at a time in a worker
thread; the buttons are disabled meanwhile.

| Tab | Purpose |
|---|---|
| 1 · Camera | Live preview (about 2 Hz, not saved); **Save image + recognise** (camera, with the RTDE flange pose when a hand–eye calibration is loaded); **Open photo**; **Recognise again**, optionally with the full board grid search; the outer a1 corner for the metric readout; **Load hand–eye calibration**; **Piece-foot coordinates**. The saved image can be shown as original, with IDs/grid, or as top view. |
| 2 · Match | **New match from this image** (all 32 pieces visible, white side, "Checked: standard starting position…"); **Saved image: check move**; **Check restored position**; **Suggest next move** (Stockfish); the last accepted position with the per-match piece IDs. |
| 3 · Automatic game | The game against the robot (next section). |
| 4 · Robot | Robot IP and Dashboard status; bridge mode (`direct`/`moveit`); manual **Plan camera view** / **Execute viewed plan** and **Plan move** / **Execute viewed move** (from, to, occupied squares or the match position, grasp mode); **Read gripper (via bridge)**; **Clear attached piece (bridge)…**; **⟳ Restart bridge**; STOP. |
| 5 · Calibration | Hand–eye samples (ChArUco target; fit min. 5, check min. 3), **Compute calibration**, **New hand–eye series**, **Robot state (RTDE, read only)**; board pose by touching the corners a1, h1, a8, h8 with the closed fingertip, **Fit board**, **Compare with camera**, **Clear touches**; **Load board touch**; **Shift board** (robot-side corners pushed away by a measured amount, no new touches); a session note. |
| 6 · Board test | The closed fingertip is lowered over an empty square (a8, h8, a1, h1, d4, e5) to a given height, waits and lifts: a visual check of the board pose. |

Manual executions (Robot and Board test tabs) need the tick "Real execution for the next operation/point"; it is
cleared after one use and by STOP. Each execute button runs only a plan of its own kind (camera view or piece move).
Without the tick the board test only plans (view it in RViz).

## Automatic game

### Before the game

1. Bridge running (`panel/lab.sh bridge real`), camera server running, robot in Remote Control.
2. **Load board touch** (or touch and fit the board on the Calibration tab): piece moves and the graveyard need the
   board pose in the robot base. A loaded or shifted pose is valid only while the board has not moved since.
3. Tick **Real execution enabled – I am at the robot**. Every automatic step moves the arm, at least to the camera
   view, so every step needs this tick.
4. **Camera view + photo**, check that all 32 pieces are found, choose the side of white in the image, tick
   "starting position checked", choose the robot's colour, **New match**. The robot's colour is fixed until
   **End match**.

### Turns

- **Robot's turn – ▶ Robot move.** Refused while a blocker is set or when it is not the robot's turn. Stockfish
  (`[engine]`) analyses the accepted history; the move becomes physical steps:
  - an ordinary move: one plan that also returns to the camera view;
  - castling: king, then rook (two plans);
  - a capture with "captured piece: the robot puts it in the graveyard": one chained plan (captured piece → the
    nearest free graveyard slot, the capturing move, back to the camera view). If that cannot be planned, two plans:
    the captured piece to a slot (a second slot is tried when the first failed on the place side), then the move;
  - a capture without the graveyard: the panel names the piece to remove; after removing it by hand press
    **Captured piece removed → photo + robot move**: up to three fresh photos must show the capture square empty and
    every other piece on its accepted square, then the robot moves;
  - promotion is not supported (refused).

  A plan is tried again (up to twice) when every grasp orientation failed only at the approach; other planning
  failures are reported. After the execution the move is committed (from the execution, not from a photo), then up
  to three fresh photos cross-check it; a photo that does not confirm it is only a warning.
- **Operator's turn – ✔ My move done → check.** Camera view, photo, move check. `legal_move` and
  `legal_move_partial_observation` commit the move. `uncertain_observation`, `ambiguous_move` and an unchanged board
  commit nothing and block nothing (take another photo). An illegal move, a recovery failure or an unusable frame sets
  a blocker.

### AUTOMATIC

The checkbox **⟳ AUTOMATIC** (only with real execution enabled) runs the turns by itself. Once a second: when the
robot is to move, ▶ Robot move starts; otherwise the panel takes an unsaved camera frame and estimates the operator's
move. The operator's move counts as made when the same legal move with every piece seen appears on two consecutive,
different camera frames (frame numbers from the camera server); then the normal move check runs and, if it accepts,
the robot move starts at once. Nothing starts while an operation runs, a blocker is set, a capture waits for removal,
or the game is over.

Automatic play switches off – and real execution is disarmed – on STOP, on any error, on a robot safety mode other
than NORMAL/REDUCED, at the end of the game and on **End match**.

### STOP, blockers and recovery

- **STOP** (red button on the Automatic game, Robot and Board test tabs): sets the cancel token that every planning,
  execution and camera step checks, stops a running bridge operation, switches automatic play off, disarms every
  execution switch, and always sends the bridge `/stop`, the Dashboard `stop` and the gripper stop. It is a network
  command, not an emergency stop. A new operation clears the token. Closing the window during a robot operation asks
  first and sends STOP.
- **Execution failure.** Anything that goes wrong once an execution may have started (bridge error, status poll
  timeout, STOP, protective stop) stops the arm and the gripper, reads the safety mode (waiting up to 1 s for the
  controller to report a stop) and sets the blocker `robot_execution_failed`; the error text starts with the stop
  reason (e.g. "PROTECTIVE STOP – …") when the safety mode is not normal. A refused `/execute` (nothing started) sets
  no blocker. An interrupted multi-step turn (castling, capture) also sets the blocker.
- **While a blocker is set** neither moves are checked nor robot moves started. Restore the last accepted position
  (the board on the right of the Automatic game tab; a piece in the graveyard that was not captured goes back too) and
  press **↺ Check restored position**: the photo must show every piece exactly on its accepted square. After an
  interrupted capture the photo check of "Captured piece removed" also clears `robot_execution_failed`.
- **Held piece.** If the bridge still holds a piece after a failed move, it refuses planning ("attached"); the panel
  adds a hint. Check the gripper and the piece, then **Clear attached piece (bridge)…** on the Robot tab.
- **⟳ Restart bridge** restarts only an answering, idle bridge that `lab.sh` started (`real` or `mock`), in the mode
  it runs (`panel/lab.sh bridge restart`), and switches it back to MoveIt mode if the panel had set that.

## Command line (`panel/lab.sh`)

`panel/lab.sh` runs `panel/lab.py` with `<repo>/.venv` (if the executable bit is lost, use `bash panel/lab.sh …`).

| Command | Effect |
|---|---|
| `check [--mock]` | Read-only preflight: route to the robot network (WSL2 NAT detected), clock, robot ports, Dashboard (mode, safety status, Remote Control, program), gripper width (read only), camera `/healthz` and `/snapshot.json`, bridge image, factory calibration, site scene (checked with the bridge's own `config.load_config` and `motion_bridge/.env`), wrist 3 against the cable-safe range, RTDE kinematics check, running bridge, CPU load. `--mock`: missing Remote Control is only a warning. |
| `callback` | Sends a motionless `sec` program that makes the robot connect back to this PC; reports whether it arrived. |
| `bridge real [--direct-gripper]` | Checks the robot (RUNNING, Remote Control, NORMAL/REDUCED safety), the site scene and the route, starts the bridge with `HARDWARE=real` (robot IP, calibration and scene under `/site`, gripper URL, callback address, headless External Control), waits for `/status`, then requires External Control to stay up for 10 s. `--direct-gripper`: `GRIPPER_PATH=direct`. |
| `bridge mock` | The bridge with UR mock hardware and a simulated gripper. |
| `bridge status`, `bridge logs` | `/status`; the last 200 log lines. |
| `bridge resend [--force]` | Sends the External Control program again (after it ended); on real or URSim hardware it then watches it for 10 s. |
| `bridge down [--force]` | Saves the bridge log and the ROS log to `runs/bridge-logs/`, then stops the bridge. |
| `bridge restart` | `down`, then `real` or `mock` with the same gripper path. |
| `panel [options]` | The panel with `MOTION_TOKEN` set. |
| `rviz [down]` | RViz in a second container from the bridge image (`ur3e-chess-bridge:jazzy`, `/opt/bridge/rviz.sh`), on WSLg or the desktop's X server; `down` removes it. Close it before a real motion (software rendering is CPU-heavy). |
| `scene --measurements SHEET --board-touch FILE [--config FILE] [--out FILE]` | `motion_bridge/site_scene.py` with these arguments (relative paths from the current directory). |
| `test` | Unit tests of `panel`, `vision`, `motion_bridge` and `camera_server`. |

`down`, `resend` and `restart` are refused while the bridge works (planning, executing, cancelling, direct
operation). If the bridge does not answer but its container exists, the state is unknown: `down` and `resend` then
need `--force`; `restart` is refused. A protective or emergency stop blocks `bridge real` and `resend`, also with
`--force`.

The bearer token shared by the panel and the bridge is created on first use in `~/.config/ur3e-chess/motion-token`
(mode 0600) and passed to `docker compose` as `MOTION_TOKEN` (overriding `motion_bridge/.env`). For manual requests:
`export MOTION_TOKEN=$(cat ~/.config/ur3e-chess/motion-token)`.

## Configuration

`panel/config.example.toml` documents every key; copy it to `panel/config.toml` (git-ignored) for your site. The
panel, `lab.py` and `motion_bridge/site_scene.py` read `config.toml` if it exists, else the example.

| Key | Meaning |
|---|---|
| `[camera] base_url` | Camera server address. |
| `[robot] host`, `port`, `script_port`, `rtde_port`, `model` | Robot controller: Dashboard (29999), secondary interface for the gripper stop and the callback check (30002), RTDE (30004), nominal kinematics for the RTDE plausibility check (`ur3e`). |
| `[gripper] url`, `tool_index` | Compute box XML-RPC address and tool index (gripper stop, `lab.sh check`, bridge start). |
| `[engine] path`, `seconds` | Stockfish executable (empty: `STOCKFISH_EXECUTABLE`, `stockfish` on `PATH`, `<repo>/.cache/stockfish*/`); analysis time per move. |
| `[geometry] square_mm`, `marker_height_mm`, `a1_corner` | Playing-square edge; height of the piece-top inserts above the board; outer a1 corner in the image for the metric readout (empty: none; also set on the Camera tab). |
| `[calibration] touch_fit_limit_mm`, `board_compare_limit_mm` | Acceptance limits of the touch fit (corner residual) and of the camera ↔ touch comparison. |
| `[calibration] fingertip_tcp_mm` | Closed fingertip in the flange frame (`tool0`), used for board touches (instead of the controller's active TCP) and by `site_scene.py`. |
| `[calibration] handeye_file` | Hand–eye calibration loaded at start-up (relative to the repository root); empty: none. |
| `[motion] base_url` | Bridge address (loopback only). The token comes from `MOTION_TOKEN`; `[motion] token` is read only as a fallback. |
| `[graveyard] side`, `columns`, `first_column_mm`, `column_pitch_mm`, `ranks` | Graveyard slots: beside the a- or h-file, 1–4 columns, first column centre from the playing-area edge (45–200 mm), column spacing (40–100 mm), ranks 1–10 (9–10 beyond rank 8). Unknown keys are refused. Slots outside the reach model are skipped. |
| `[vision] pieces`, `classifier`, `insert_px` | Piece identity `symbols` or `aruco`; symbol classifier `fast` or `full`; insert edge in image pixels. |

**Hand–eye calibration.** A result of the Calibration tab (`runs/…/NNNN-hand-eye-result/calibration.json`) is
accepted when `valid` is true, `frame` is `tool0` and it has a `calibration_id`; robot coordinates are computed only
for images of the same camera profile (`camera_geometry_id`). `panel/calibration/handeye.example.json` shows the
format; it is a rejected result (`valid: false`), so the panel runs without a hand–eye calibration until
`handeye_file` points to your own (keep it in `panel/calibration/`, git-ignored). The hand–eye calibration is not
needed for playing: piece moves use the touch board pose.

## Session output (`runs/`)

Each panel start creates `runs/<YYYYMMDD-HHMMSS>-<id>/` with `session.json` (configuration and its file, versions,
SHA-256 of the panel and vision sources), `summary.csv` (time, operation, status, detail), `events.jsonl` (every
log event) and one numbered folder per operation, `NNNN-<operation>/`. Files are never overwritten; every snapshot
of the match state (`match.json`, `sequence.json`, `panel-state.json`) is a new file.

| Folder | Content |
|---|---|
| `camera`, `image` | `source.png` (exact camera bytes) or the opened file, `capture.json`, `robot-pair.json` (flange pose around the frame) |
| `recognition` | `result.json`, `annotated.png`, `board.png` (top view, full grid search only) |
| `new-match`, `match-end` | match and state snapshot |
| `move`, `recovery`, `rejected-frame` | `observation.json` and `annotated.png` of a move or recovery check; state snapshot |
| `robot-move` | the committed robot move (`observation.json`, source `robot_execution`); state snapshot |
| `robot-failure` | state snapshot with the `robot_execution_failed` blocker |
| `capture-check` | `check.json` of the photo check before a capture continues |
| `stockfish` | `suggestion.json`; state snapshot |
| `graveyard` | `graveyard.json`: the slots taken (from the start of the execution) |
| `piece-move-request`, `piece-move-plan`, `piece-move-result` | bridge request, plan, execution result |
| `board-test-request`, `camera-view-plan`, `camera-view-check`, `camera-info` | board test request, camera-view plan and check, camera status |
| `touch-<corner>`, `board-touch`, `board-touch-loaded`, `board-shift`, `board-comparison` | single touches, touch fits (`board-touch.json`, loadable), loaded and shifted poses, camera ↔ touch comparison |
| `hand-eye-result` | `calibration.json`, `samples.json` (sample images stay in their `camera` folders) |
| `note` | `note.md` |

Operation names in `summary.csv` include `camera`, `recognition`, `match`, `move`, `recovery`, `stockfish`,
`piece-move`, `auto-move`, `replan`, `chained-capture`, `graveyard`, `capture-check`, `robot-execution`,
`robot-move-check`, `board-test`, `touch`, `board-touch`, `board-shift`, `hand-eye`, `safety`, `bridge-restart` and
`clear-attached`. **Load board touch** searches the newest valid `*-board-touch/` or `*-board-shift/`
`board-touch.json` in the runs folder. `lab.sh bridge down` writes `runs/bridge-logs/`.

## Setup (Ubuntu or WSL2)

From the repository root:

```bash
sudo apt install python3-tk python3-venv stockfish
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp panel/config.example.toml panel/config.toml    # then enter your site values
```

Python 3.11 or newer. `panel.sh` uses `/usr/games/stockfish` (the Ubuntu package) when `STOCKFISH_EXECUTABLE` is not
set. Bridge and camera server have their own setup (`motion_bridge/README.md`, `camera_server/README.md`).

**WSL2.** The robot connects back to this PC (External Control reverse interface 50001–50004, gripper replies 50010,
`lab.sh callback`), which WSL2's default NAT networking does not allow: set `networkingMode=mirrored` under `[wsl2]`
in `%UserProfile%\.wslconfig`, run `wsl --shutdown`, and allow inbound connections from the robot's subnet in the
Hyper-V firewall. `panel/lab.sh check` reports a NAT address, `panel/lab.sh callback` tests the inbound path. RViz
needs WSLg (Windows 11, `wsl --update`). WSL follows the Windows clock; the bridge needs a clock that does not step.

## Tests

From the repository root:

```bash
python -X utf8 -m unittest discover -s panel -p "test_*.py"
```

They need no robot, bridge, camera or network (the Tk tests need a display and are skipped without one). They use
`config.example.toml` and the recorded fixtures in `tests/fixtures/`.

| File | Covers |
|---|---|
| `test_autoplay.py` | The game controller with an in-memory bridge: operator move → robot move planned, executed, committed; chained capture and its two-plan fallback; capture without the graveyard; STOP during an execution; execution failure → blocker with the safety stop; refused `/execute`; interrupted castling; held-piece hint; approach replans; arming; game over; the photo-stability watcher. |
| `test_panel.py` | The Tk window: checkbox ↔ switch mirrors, STOP, event pump robustness, disarm on any error and on a safety stop, robot-colour lock, image labels, automatic tick, bridge restart and clear-attached gates, plan kinds. |
| `test_session.py` | Session: match start, move/recovery checks on recorded frames, blockers, capture photo check, board touch fit/load/shift, camera protocol, configuration files, the hand–eye example. |
| `test_moves.py`, `test_graveyard.py` | Move → robot steps, stored capture check, indicators, image labels; graveyard layout and its use in bridge requests. |
| `test_lab.py`, `test_hardware.py`, `test_rtde.py` | Bridge gates, External Control watch, callback check, token file, CLI; Dashboard status and STOP; RTDE client against a fake controller. |
| `test_symbols.py` | Symbol pieces on a recorded starting-position frame. |

## Files

| File | Responsibility |
|---|---|
| `app.py` | Entry point and window shell: header, safety line, tabs, worker and event pump, STOP, RTDE monitor. |
| `tabs/` | One module per tab (`camera`, `match`, `game`, `robot`, `calibration`, `board_test`). |
| `autoplay.py` | `GameController` (no Tk): turns, captures, recovery, bridge plan/execute with the cancel token and the blocker on failure. |
| `watcher.py` | `MoveWatcher` (no Tk): the operator's move from two consecutive camera frames. |
| `backend.py` | `Session`: captures, recognition, match state, calibration, bridge requests, the session folder. |
| `moves.py`, `graveyard.py` | Move → physical steps, stored capture check, indicators; graveyard slot layout. |
| `board_view.py` | Board canvas and piece labels on camera images. |
| `motion_client.py` | Bridge HTTP client (token, status polling, STOP). |
| `hardware.py` | Dashboard status and the network STOP with the gripper stop. |
| `rtde_state.py` | Read-only RTDE client (joints, flange pose, safety mode). |
| `configuration.py` | Which configuration file is loaded. |
| `lab.py`, `lab.sh`, `panel.sh` | Command line on the robot PC; panel launcher. |
| `config.example.toml`, `calibration/handeye.example.json` | Configuration and hand–eye calibration examples. |
