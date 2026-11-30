# Calibration

The robot never positions the gripper from the camera image. The board pose comes from touching the board with the
robot. Everything the arm could hit has to be in the measured collision scene. Do the steps below in this order,
and repeat the affected ones whenever the board, the camera or the surroundings move.

| Step | Result | Used by |
|---|---|---|
| 1. Camera view | a joint pose in `motion_bridge/poses.json` | bridge (camera moves), recognition |
| 2. Cable-safe wrist 3 | `[wrist3]` in the measurement sheet | bridge joint limits |
| 3. Board pose by touch | `board-touch.json` in the panel session | panel requests, site scene |
| 4. Board test | visual check of 3 | – |
| 5. Measurement sheet and site scene | `motion_bridge/site/scene.json` | bridge (real hardware) |
| 6. Gripper width bias | `GRIPPER_WIDTH_BIAS_MM` | bridge gripper policy |
| 7. Recognition settings | `[vision]` in `panel/config.toml` | vision |
| Factory kinematics (real robot) | `motion_bridge/site/ur3e-calibration.yaml` | UR driver |
| Optional: hand–eye | hand–eye result JSON | camera-based board pose and comparison |

## 1. Camera view

1. Jog the arm to a pose where the wrist camera sees all 64 squares and every piece of the starting position. The
   pieces are 55 mm tall prisms, so in an oblique view the back ranks hide behind the front ones; a steeper view
   avoids this.
2. Read the six joint angles while the arm stands still (pendant or RTDE `actual_q`).
3. Store them in `motion_bridge/poses.json` under a name of your choice, and set `CAMERA_POSE` to that name.

The bridge refuses a camera view outside the cable-safe wrist-3 range or the shoulder-pan working window
(`motion_bridge/README.md`, *Safety mechanisms*).

## 2. Cable-safe wrist 3

The camera and gripper cables run over wrist 3. Find the wrist-3 angle at which the cables hang relaxed, and the
half range they tolerate in each direction. Enter both in the measurement sheet's `[wrist3]` section
(`neutral_rad`, `half_range_deg`). The bridge writes this range as the wrist-3 joint limit.

## 3. Board pose by touch

The panel fits the board pose from TCP touches of the **four outer corners of the playing area** (a1, h1, a8, h8),
taken with the closed gripper:

- **TCP:** the closed-fingertip TCP is `[calibration] fingertip_tcp_mm` in `panel/config.toml`. Measure it on your
  gripper; an error in the TCP length becomes an error in every touch.
- **Tool pose:** keep the tool as vertical as possible when touching. With a tilted tool, a TCP error shifts the
  touched point sideways.
- **Fit and acceptance:** the fit is rigid, with the configured square size (`[geometry] square_mm`, 46 mm by
  default). The fit is accepted if the largest corner residual is below `[calibration] touch_fit_limit_mm`.
- **Reading the residual:** a residual that is the same at all four corners, with the touched square uniformly too
  small, points to a TCP length error. It does not move the fitted centre or rotation, but it does use up the
  tolerance.
- **Series:** loading an earlier measurement and then touching again starts a **new** series. Old and new touches
  are never mixed; mixing them once put the fitted board between two board positions.
- **Moved board:** if the board was moved by a known amount, the panel can shift the last fit instead of touching
  again. Re-touch whenever in doubt.

Then rebuild the site scene (step 5).

## 4. Board test

The panel's board test lowers the closed gripper to 3 mm above the centre of an empty square, waits, and lifts
again. Use it on the corner squares and a centre square. The fingertip should stand visibly at the centre of each
square. The tested square and its 8 neighbours must be empty, because the gripper housing is wider than a square.

## 5. Measurement sheet and site scene

`motion_bridge/measurements.example.toml` lists everything the collision model needs:

| Section | What it describes |
|---|---|
| `[board]` | square size, thickness, rim width and height |
| `[piece]` | size, grip height, position tolerance, opening clearance |
| `[finger]` | closing axis, finger dimensions, force, width offset |
| `[tool.gripper]`, `[tool.camera]`, `[tool.red_mount]` | tool bounding boxes in `tool0` |
| `[pedestal]`, `[walls]`, `[back_zone]` | robot pedestal, walls, and a keep-out zone behind the base |
| `[wrist3]` | step 2 |

Copy it, measure every `nan` field, and build the scene:

```bash
panel/lab.sh scene --measurements motion_bridge/site/measurements.toml --board-touch runs/<session>/<nnnn>-board-touch/board-touch.json
```

The result, `motion_bridge/site/scene.json`, is checked exactly as the bridge checks it at start-up. **Model
everything inside the robot's reach:** monitors, cameras on stands, cable trays, the edge of the table. The planner
cannot avoid anything that is not in the scene (see [safety.md](safety.md)).

## 6. Gripper width bias

The RG2-FT can stop slightly short of a commanded width, by a different amount when closing than when opening. The
bridge accepts an opening that ends between 1 mm below and 3 mm above the target. If opens or releases keep falling
short:

1. Command a few widths from both directions without a piece.
2. Read back the result.
3. Set `GRIPPER_WIDTH_BIAS_MM=closing,opening` (each 0–3 mm).

## 7. Recognition settings

`[vision]` in `panel/config.toml`:

- `pieces`: `symbols` (default) or `aruco`. The inserts are on `hardware/chess_pieces/chess_inserts_A4.pdf`.
- `insert_px`: the insert edge length in pixels as seen from the camera view.
- `classifier`: `fast` or `full`.

Check a starting-position frame in the panel. All 32 pieces must be found with the right types before a match can
start. The recognition thresholds and what they protect against are listed in
[vision/README.md](../vision/README.md#thresholds).

## Optional: hand–eye calibration

With the ChArUco target (`vision/printables/charuco/`) and several robot poses, `vision/handeye.py` computes the
camera pose on the flange (`T_flange_camera`). It is not needed for playing. It lets the panel compute the board pose
from the camera and compare it with the touched one, which helps to find a wrong TCP or a moved camera.

## Factory kinematics (required on real hardware)

The bridge refuses to start in `real` mode without the robot's factory calibration (`KINEMATICS_FILE`, e.g.
`/site/ur3e-calibration.yaml`); with it, the driver verifies the calibration checksum at connection. URSim may run
with or without it.

Read the calibration out of the robot with `calibration_correction` from the upstream `ur_calibration` package (see
its documentation). **Version note:** the 3.9.0 release of `ur_calibration` waits forever with "Stream is invalid"
against `ur_client_library` 2.15. The call `pipeline.init()` before `pipeline.run()` is missing in
`src/calibration_correction.cpp`. The upstream `main` branch contains the fix; use a release that includes it, or
build the package from `main`.
