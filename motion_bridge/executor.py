"""Execution of a confirmed plan, segment by segment, and the gripper policy.

Every trajectory (camera view or a segment of a piece move) goes through `Executor.run_trajectory`: wait (up to
SETTLE_S) for a stationary robot at the planned start, re-apply the joint-travel guard, re-check every trajectory
point against the current planning scene (piece moves), execute while monitoring STOP, the panel lease, the
robot program and the joint-state freshness, then demand a LATER joint-state sample that is stationary at the
planned end (all six joints, 0.002 rad). A successful action result alone is not taken as completion.

A grasp is accepted only on the gripper width readback.
"""
import copy
import threading
import time

import numpy as np

from planner import apply_scene_action
from trajectory import check_joint_travel, differences, near

SETTLE_S = 1.5              # longest wait for a stationary start at the planned start of a trajectory
START_TOLERANCE_RAD = .001  # planned start vs. the actual joint state
CAMERA_PLAN_TTL_S = 60.     # a confirmed plan older than this is refused (replan)
MOVE_PLAN_TTL_S = 120.

# Open/release width window around the target: [target − 1, target + 3] mm. Safety: too narrow is the dangerous
# side (a slightly off-centre piece is hit from above and pressed into the board); a little too wide only nudges a
# neighbour (the round fingertips roll off it).
GRIPPER_BELOW_MM, GRIPPER_ABOVE_MM = 1., 3.
# The RG2 often stops short of an opening command. An open/release outside the window is re-commanded at most this
# often, with the command kept within target ± GRIPPER_RETRY_MAX_EXTRA_MM.
GRIPPER_OPEN_RETRIES = 2
GRIPPER_RETRY_MAX_EXTRA_MM = 3.


def gripper_width_ok(target_mm, width_mm):
    return -GRIPPER_BELOW_MM <= width_mm-target_mm <= GRIPPER_ABOVE_MM


def gripper_command_width(target_mm, current_mm, bias, limit_mm=100.):
    """Commanded width for an open/release segment. The RG2 stops short of the commanded width by an amount that
    depends on the direction of motion; GRIPPER_WIDTH_BIAS_MM = (closing, opening) shifts the command upwards so
    that the reached width lands inside the window. The reached width is still checked against the target."""
    closing = current_mm > target_mm
    return min(target_mm+(bias[0] if closing else bias[1]), limit_mm)


def next_gripper_command(target_mm, command_mm, width_mm, free, limit_mm=100.):
    """Next command for an open/release retry, or None if the width is accepted or a retry is not allowed.
    Too narrow: open by the full shortfall + 0.5 mm. Too wide: only for `open` (nothing between the fingers), close
    back to 1 mm above the target; a release never closes towards the piece it has just placed.
    The command stays within target ± GRIPPER_RETRY_MAX_EXTRA_MM."""
    error = width_mm-target_mm
    if gripper_width_ok(target_mm, width_mm) or (error > 0 and not free):
        return None
    step = -error+.5 if error < 0 else -(error-1.)
    return min(max(command_mm+step, target_mm-GRIPPER_RETRY_MAX_EXTRA_MM),
               target_mm+GRIPPER_RETRY_MAX_EXTRA_MM, limit_mm)


class _Background:
    """Run a function in a thread; join() re-raises its exception."""

    def __init__(self, function):
        self.error = None

        def run():
            try:
                function()
            except BaseException as error:  # noqa: BLE001 – re-raised in join()
                self.error = error
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def join(self, ignore=False):
        self.thread.join()
        if self.error is not None and not ignore:
            raise self.error


class Executor:
    """Runs plans built by planner.Planner.

    `guard()` raises on STOP or an expired panel lease; `fresh_state()` returns a fresh joint state or raises;
    `require_program()` raises if the robot program is not running (real/URSim hardware); `record(**fields)` stores
    progress, partial results and the held piece in the service status."""

    def __init__(self, adapter, gripper, guard, fresh_state, require_program, record, log, max_pan_travel_rad,
                 width_bias=(0., 0.)):
        self.adapter, self.gripper = adapter, gripper
        self.guard, self.fresh_state, self.require_program = guard, fresh_state, require_program
        self.record, self.log = record, log
        self.max_pan_travel_rad, self.width_bias = max_pan_travel_rad, width_bias

    def check_start(self, plan, max_age_s):
        """Refuse a stale plan: too old, robot program stopped, robot moved, or planning scene changed."""
        if time.monotonic()-plan['created'] > max_age_s:
            raise RuntimeError('Plan expired; replan')
        self.require_program()
        state = self.fresh_state()
        if not state['stationary'] or not near(state['joints_rad'], plan['start'], START_TOLERANCE_RAD):
            raise RuntimeError('Start state changed; replan')
        if self.adapter.scene_id() != plan['scene_id']:
            raise RuntimeError('Planning scene changed; replan')

    # ---- trajectories ---------------------------------------------------------------------------------------------
    def run_trajectory(self, seg, revalidate=True):
        """Execute one trajectory segment and verify its end by a fresh six-joint readback.

        `revalidate`: re-check every point against the current planning scene first. Piece moves need it because
        their scene changes between segments (grasp, release); the camera view is executed only in the unchanged
        scene it was planned in (check_start)."""
        deadline = time.monotonic()+max(10., seg['duration']*2+5)
        # Right after a gripper action the arm may not yet be reported stationary: wait up to SETTLE_S for a
        # stationary state at the planned start; the start tolerance itself is not relaxed.
        settle_end = time.monotonic()+SETTLE_S
        while True:
            self.guard()
            state = self.fresh_state()
            deviation = float(np.abs(np.subtract(state['joints_rad'], seg['start_joints'])).max())
            if state['stationary'] and deviation <= START_TOLERANCE_RAD:
                break
            if time.monotonic() > settle_end:
                raise RuntimeError(f"Start of {seg['name']} differs from the plan (max {deviation:.4f} rad, "
                                   f"stationary={state['stationary']}); replan")
            time.sleep(.02)
        check_joint_travel(seg, self.max_pan_travel_rad)
        if revalidate:
            self.adapter.validate(seg, self.guard)

        def monitor(stage='waiting for MoveIt result'):
            self.guard()
            self.require_program()
            self.fresh_state()
            if time.monotonic() > deadline:
                raise RuntimeError(f"Execution timeout ({seg['name']}: {stage})")
        if seg['duration'] > 0:
            self.adapter.execute(seg, monitor)
        sample = self.fresh_state()['sample_id']
        while time.monotonic() < deadline:
            monitor('six-joint readback')
            final = self.fresh_state()
            if final['sample_id'] != sample and final['stationary'] and near(final['joints_rad'], seg['end_joints']):
                return
            time.sleep(.02)
        raise RuntimeError(f"Six-joint target readback failed after {seg['name']} (0.002 rad)")

    def run_camera(self, plan):
        self.check_start(plan, CAMERA_PLAN_TTL_S)
        self.run_trajectory(dict(plan, name='camera_view', start_joints=plan['start']), revalidate=False)

    # ---- piece moves ----------------------------------------------------------------------------------------------
    def run_move(self, plan):
        """Run every segment of a piece move (or board-point check); returns the final move result."""
        self.check_start(plan, MOVE_PLAN_TTL_S)
        results = []
        pending = None
        segments = plan['segments']
        try:
            for index, seg in enumerate(segments):
                self.record(progress={'index': index, 'count': len(segments), 'segment': seg['name']})
                if seg['type'] != 'scene':
                    # Scene actions only record what already happened physically (e.g. the verified grasp); they
                    # run even after a STOP, so that the planning scene never misses a piece held by the gripper.
                    self.guard()
                following = segments[index+1] if index+1 < len(segments) else None
                if (seg['type'] == 'gripper' and seg['name'] == 'open' and following is not None
                        and following['type'] == 'trajectory' and following['name'].startswith('approach')):
                    # Open while travelling to above the piece (the plan already models open fingers); the result is
                    # checked right after the approach, before the descent.
                    pending = _Background(lambda s=seg: self.run_gripper(s, results))
                    continue
                if seg['type'] == 'trajectory':
                    self.run_trajectory(seg)
                    results.append({'segment': seg['name'], 'ok': True})
                    if pending is not None:
                        opening, pending = pending, None
                        opening.join()
                elif seg['type'] == 'wait':
                    end = time.monotonic()+seg['seconds']
                    while time.monotonic() < end:
                        self.guard()
                        self.require_program()
                        time.sleep(.1)
                    results.append({'segment': seg['name'], 'ok': True})
                elif seg['type'] == 'gripper':
                    self.run_gripper(seg, results)
                else:
                    self.run_scene_action(seg)
                    results.append({'segment': seg['name'], 'ok': True})
                self.record(move_result={'move': plan['move'], 'completed_segments': results})
            if pending is not None:
                opening, pending = pending, None
                opening.join()
        finally:
            # A failure right after the parallel opening started (guard, trajectory) must not leave the gripper
            # thread running while the service already reports idle: settle it inside the worker.
            if pending is not None:
                pending.join(ignore=True)
        return {'move': plan['move'], 'completed_segments': results, 'occupied_after': plan['occupied_after']}

    def run_scene_action(self, seg):
        """Apply a planned scene action and verify the scene fingerprint. A grasp marks the piece as held BEFORE the
        scene changes; a release clears it."""
        if seg['action'] == 'grasp':
            self.record(held={'piece_id': seg['source_id'], 'move': copy.deepcopy(seg['move'])})
        apply_scene_action(self.adapter, seg)
        if self.adapter.scene_id() != seg['expected_scene']:
            if seg.get('expected_dump') is not None:
                diff = list(differences(seg['expected_dump'], self.adapter.scene_id(dump=True)))
                self.log('scene_mismatch', {'segment': seg['name'], 'count': len(diff), 'first': diff[:12]})
            raise RuntimeError(f"Planning scene after {seg['name']} differs from the plan")
        if seg['action'] == 'release':
            self.record(held=None)

    # ---- gripper --------------------------------------------------------------------------------------------------
    def run_gripper(self, seg, results):
        """One gripper segment (open/close/release) with bias, retries and width checks."""
        command = seg['width_mm']
        free = seg['name'] == 'open'   # nothing between the fingers
        # The bias is a property of the physical RG2-FT; the simulated gripper reaches the command exactly.
        if ('expect_width_mm' not in seg and any(self.width_bias)
                and getattr(self.gripper, 'hardware', None) != 'simulated'):
            current = self.gripper.state()['width_mm']
            command = gripper_command_width(seg['width_mm'], current, self.width_bias)
        result = self.gripper.move(command, seg['force_n'], self.guard)
        results.append(dict(result, segment=seg['name'], target_width_mm=seg['width_mm']))
        width = result['after']['width_mm']
        if 'expect_width_mm' not in seg:
            for retry in range(1, GRIPPER_OPEN_RETRIES+1):
                command = next_gripper_command(seg['width_mm'], command, width, free)
                if command is None:
                    break
                self.log('gripper_retry', {'segment': seg['name'], 'retry': retry, 'target_mm': seg['width_mm'],
                                           'width_mm': width, 'command_mm': command})
                result = self.gripper.move(command, seg['force_n'], self.guard)
                results.append(dict(result, segment=f"{seg['name']}/retry{retry}", target_width_mm=seg['width_mm']))
                width = result['after']['width_mm']
        if 'expect_width_mm' in seg:
            low, high = seg['expect_width_mm']
            turned = seg.get('turned_width_mm')
            if not low <= width <= high and turned is not None and abs(width-turned) <= (high-low)/2:
                raise RuntimeError(f'Edge grip failed: the piece turned between the fingers (width {width:.1f} mm '
                                   f'= face width {turned:.1f} mm); robot stopped at the pick pose')
            if not low <= width <= high:
                raise RuntimeError(f'Grasp check failed: width {width:.1f} mm, expected {low:.1f}…{high:.1f} mm '
                                   '(piece missing, displaced or blocked); robot stopped at the pick pose')
        elif not gripper_width_ok(seg['width_mm'], width):
            raise RuntimeError(f"Gripper did not reach {seg['width_mm']:.1f} mm (width {width:.1f} mm; "
                               f"accepted −{GRIPPER_BELOW_MM:g}…+{GRIPPER_ABOVE_MM:g} mm)")
