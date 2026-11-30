# Safety

This is a laboratory prototype. The primary safety layer is the robot controller itself: its safety configuration
(joint, speed, force and power limits), its protective stop, and an emergency stop within reach of the operator. The
software checks described here reduce the risk of the robot doing something unintended. They are not safety-rated
and do not replace a risk assessment of your installation.

## Operator rules

- **Stay at the robot.** Whenever real execution is armed in the panel, someone stands at the robot with the
  emergency stop in reach. The panel's checkbox for this says exactly that.
- **Use a cable.** Connect the laptop to the robot network by cable. Over Wi-Fi the robot repeatedly stopped the
  External Control program because commands arrived late.
- **Model everything in reach.** Every object the arm can reach must be in the measured collision scene: monitors,
  stands, walls, cable trays. A plan that is collision-free in the model can still hit an object that the model does
  not contain.
- **Keep hands off the moving robot.** The person's move is accepted only from frames where every piece is visible,
  so a hand over the board delays acceptance. Nothing, however, stops the robot from moving into a hand once it has
  started.
- **After any stop**, follow these steps in order:
  1. Look at the arm and the pieces.
  2. Release the stop on the pendant.
  3. Put the pieces back to the last accepted position, and run the panel's recovery check.
  4. If the bridge still reports a held piece, clear it (`/clear-attached`, Robot tab) only after making sure the
     gripper is empty.

## Layers

**Robot controller**
- Protective stop on collision or path deviation, emergency stop, joint limits from the robot description.

**Motion bridge** (details in [motion_bridge/README.md](../motion_bridge/README.md#safety-mechanisms))
- **Plan, then confirm once.** Planning never moves the robot; a confirmed plan runs once.
- **Stale plans refused.** Plans are refused when old, when the robot has moved, when the scene has changed, or when
  the robot program is not running.
- **Lease and STOP.** The robot stops when the panel stops polling for 3 s; STOP cancels everything.
- **Joint-travel guard.** No joint may travel more than half a turn in one trajectory, and the shoulder pan no more
  than `MAX_PAN_TRAVEL_RAD`.
- **2π unwrapping and pan window.** IK goals and camera views are unwrapped to the 2π-equivalent nearest the start;
  the shoulder pan is limited to a working window in front of the robot.
- **Cable-safe wrist-3 range.**
- **Re-validation and readback.** Every trajectory point is re-checked against the current scene before execution;
  six-joint readback follows every trajectory.
- **Gripper checks.** The grasp is checked on the width readback; open and release widths are checked against a
  window.
- **Held piece.** After an interrupted move, planning is refused while a piece may still be in the gripper.
- **Chained moves.** A capture is planned as two chained moves; the second move's start scene is checked at planning
  time.

**Panel** (details in [panel/README.md](../panel/README.md))
- **Arming.** Real execution needs the operator's armed confirmation. STOP, any error, a non-normal robot safety mode,
  and game over all disarm it and switch the automation off.
- **Cancellation.** A cancel token is checked before every plan, execution and camera step of the automatic game.
- **Safety line.** The robot's safety mode (from RTDE) is always on screen. A failed execution is reported as e.g.
  "PROTECTIVE STOP" when that is the cause.
- **Blocker.** A failed or interrupted execution sets a blocker: no robot move until the position is restored and
  checked with a fresh frame.
- **Capture check.** Before a stored capture plan is executed, a frame must show the capture square empty and every
  other piece in place.
- **Bridge stop and restart.** Stopping or restarting the bridge is refused while it is moving or while its state is
  unknown. Resending the robot program is refused after a protective or emergency stop that has not been cleared.

**Vision** (details in [vision/README.md](../vision/README.md))
- It prefers refusing to guessing. A frame that does not show exactly one legal move is never committed.
- A missed piece of the same type, a shifted board, or a weak phantom detection leads to a warning or a refusal, not
  to a wrong position.

## Failure modes seen during testing

These happened on the real robot during development. Each one is now covered by the mechanisms above.

| What happened | Cause | What changed |
|---|---|---|
| The arm hit an unmodelled monitor behind the base while carrying a piece; the operator pressed the emergency stop | The IK solution for the place pose had its shoulder pan shifted by 2π, so the joint-space transfer swept almost a full turn around the base, through space that the scene did not model | 2π unwrapping of every goal, joint-travel guard, shoulder-pan window, keep-out zone behind the base in the measurement sheet; "model everything in reach" |
| Several protective stops during piece pickup, shown to the operator only as timeouts | A narrow finger opening touched a neighbouring or off-centre piece. The safety mode was not read | Finger-clearance check for pieces turned 45°, separate pick and release openings, safety mode shown and reported by the panel |
| The robot picked up the piece one rank away from the intended square | A board fit mixed corner touches from two board positions | A new touch after loading starts a new series |
| The panel process was killed while the robot was executing | An external restart did not look at the bridge state | The bridge stops on the lost lease; restarts are refused unless the bridge is idle |
| The robot program dropped repeatedly | Wi-Fi latency | Cable only |

An automatic watchdog that re-sent the robot program after it stopped was removed: after any stop, a person
decides.

## Residual risks

- **Collision scene:** it is made of boxes from manual measurements; its completeness is the operator's
  responsibility.
- **Placement and board accuracy:** placement accuracy was checked by eye, not measured. A wrong fingertip TCP length
  degrades the board fit.
- **Recognition thresholds:** they come from one camera pose and one lighting setup.
- **No force sensing:** the gripper's force/torque sensor is not used for contact detection; contacts are left to the
  robot's protective stop.
- **ROS adapter testing:** the ROS adapter is exercised only by integration checks against mock hardware and URSim.
  Unit tests use fakes.
