# UR3e chess robot

A Universal Robots UR3e arm with an OnRobot RG2-FT gripper plays chess against a person on a physical board.

- A wrist-mounted Intel RealSense D405 camera recognises the position from printed chess-symbol inserts on the
  piece tops.
- The person's moves are read from the camera image and checked against the rules.
- Stockfish chooses the robot's reply.
- A MoveIt 2 bridge plans and executes the pick-and-place motions, including captures: the captured piece is put
  beside the board.

The system has played a complete game on the real robot, from the starting position to checkmate, with captures. It
is a laboratory prototype built for a [BSc thesis](#thesis), not a product. Read [docs/safety.md](docs/safety.md)
before moving a real robot with it.

## How it works

```mermaid
flowchart LR
    CAM["camera_server<br/>(D405, HTTP)"] -->|frames + intrinsics| PANEL
    subgraph Laptop["Operator laptop (Ubuntu / WSL2)"]
        PANEL["panel<br/>(Tk GUI, match state)"] --- VISION["vision<br/>(recognition, tracking,<br/>Stockfish)"]
        PANEL -->|HTTP + token| BRIDGE["motion_bridge<br/>(Docker: ROS 2 Jazzy,<br/>UR driver, MoveIt 2)"]
    end
    BRIDGE -->|External Control, RTDE| UR["UR3e controller"]
    BRIDGE -->|URScript sec programs / XML-RPC| GRIP["RG2-FT gripper"]
    PANEL -->|Dashboard STOP, RTDE safety state| UR
```

One robot turn:
1. The panel watches the board until two consecutive camera frames show the same legal move by the person.
2. It commits the move and asks Stockfish for a reply.
3. It requests a plan from the bridge (piece move; for a capture, a chained plan that first takes the captured
   piece to a free graveyard slot).
4. It executes the plan once and checks the result with a new frame.

Every plan is computed completely before anything moves. Execution needs an explicit, armed confirmation in the
panel, and STOP or any error disarms the automation. Details: [docs/architecture.md](docs/architecture.md).

## Repository layout

| Path | Contents |
|---|---|
| [`panel/`](panel/README.md) | Operator GUI and automatic game controller, lab CLI (`panel/lab.sh`), robot status/STOP, board calibration by touch |
| [`vision/`](vision/README.md) | Board and piece recognition (chess symbols; ArUco as an alternative), per-match tracking, move assessment, Stockfish advisor, camera/board geometry, hand–eye calibration |
| [`motion_bridge/`](motion_bridge/README.md) | HTTP service in Docker around the UR ROS 2 driver and MoveIt 2: camera view, piece moves, chained captures, safety guards |
| [`camera_server/`](camera_server/README.md) | D405 frame server for a small Ubuntu PC next to the robot (Docker) |
| [`hardware/`](hardware/) | 3D-printable [chess pieces and insert sheet](hardware/chess_pieces/README.md), [gripper finger extension](hardware/gripper_finger/README.md) |
| [`docs/`](docs/) | [Architecture](docs/architecture.md), [setup](docs/setup.md), [calibration](docs/calibration.md), [safety](docs/safety.md) |
| `tests/fixtures/` | Recorded detections and one masked lab frame used by the unit tests |

## Requirements

**Hardware**
- UR3e with PolyScope 5.x.
- OnRobot RG2-FT with its compute box.
- Intel RealSense D405 on the tool flange, connected by USB to a small Ubuntu PC.
- A chess board with 46 mm squares.
- 32 printed prism pieces (25 × 25 × 55 mm) with symbol inserts (`hardware/chess_pieces`).
- A laptop on the robot network, by cable.

**Software**
- Ubuntu 24.04 (native or WSL2 with mirrored networking).
- Docker with Compose v2.
- Python ≥ 3.11 with Tk.
- Stockfish.

Python packages: [`requirements.txt`](requirements.txt).

## Quick start

Unit tests need no hardware and no ROS. Run them from the repository root:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
for m in panel vision motion_bridge camera_server; do python -X utf8 -m unittest discover -s $m -p "test_*.py"; done
```

Try the bridge with the UR mock hardware, no robot needed:

```bash
panel/lab.sh bridge mock      # builds and starts the bridge container (token: ~/.config/ur3e-chess/, created on first use)
panel/lab.sh panel            # the GUI; without panel/config.toml it uses panel/config.example.toml
```

For a real installation, follow [docs/setup.md](docs/setup.md), then [docs/calibration.md](docs/calibration.md).

## Limitations

- **Testing on hardware:** only one complete game was played on real hardware. Placement accuracy was checked by eye
  (board test, fingertip over the corner squares), not measured with instruments.
- **Promotion:** it is not tracked; castling and en passant are.
- **Collision model:** the collision scene is a set of measured boxes. Anything not in it is invisible to the planner,
  see [docs/safety.md](docs/safety.md).
- **Recognition thresholds:** they were calibrated for one camera pose and one lighting setup.

## Thesis

This repository holds the software and hardware files of a BSc thesis:

> Néder Brúnó: *Sakkozó robot látásalapú érzékelési és döntési rendszerének megvalósítása ROS 2 környezetben*
> (Implementation of a vision-based perception and decision system for a chess-playing robot in ROS 2).
> BSc thesis, Budapest University of Technology and Economics, Faculty of Electrical Engineering and Informatics,
> Department of Telecommunications and Artificial Intelligence, 2026.

The thesis is written in Hungarian. It covers the design decisions, the calibration and the laboratory tests in more
detail than the documentation here.

## License

[MIT](LICENSE)
