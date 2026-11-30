"""Transport-independent single-operation MoveIt gate behind the HTTP API (server.py). No direct movej fallback.

Operations: the saved camera view, one piece move (open → approach → descend → close and grasp check → lift →
transfer → descend → release → retreat, optionally two chained moves and the return to the camera view) and the
board-point check. One operation at a time, in a worker thread:

  idle ──plan──▶ planning ──▶ planned ──execute(plan_id, confirmed)──▶ executing ──▶ completed
                     └──────────────▶ failed / cancelled ◀────────────────┘

Planning never moves the robot; execution needs the current plan id and an explicit confirmation, and is refused
if the plan is stale (planner.Planner, executor.Executor). Every worker step checks the guard: a STOP, or no
/status poll within the lease (the panel is gone), stops the robot and ends the operation.
"""
import copy
import threading
import time
from uuid import uuid4

import pick_place
from config import PRECISE_SCALE, Settings
from executor import Executor
from planner import Planner
from scene import check_start_pan, check_start_wrist, joint_limits
from trajectory import near

# Safety: after an interrupted move with a piece in the gripper, a new plan would detach it from the planning scene
# and open the gripper during the approach, dropping it. Piece moves are refused until the operator confirms.
HELD_PIECE = ('Piece still held: {piece} ({move}) is attached to the gripper after an interrupted move. A new move '
              'would open the gripper above the board. Remove or place the piece by hand, then confirm with '
              'POST /clear-attached.')

# Without External Control running, MoveIt only reports a bare execution failure; refuse with the cause instead.
PROGRAM_STOPPED = ('Robot program (External Control) is not running: the robot stopped it (pendant log, e.g. '
                   '"Socket timed out waiting for command on reverse_socket"). Resend: panel/lab.sh bridge resend, '
                   'then plan again.')

NOT_CONFIGURED = 'Piece moves are not configured (gripper_model/piece in the scene file)'
STATE_MAX_AGE_S = .5


class MotionService:
    def __init__(self, adapter, target, log=lambda *_: None, lease_seconds=3., move_config=None, gripper=None,
                 wrist_range=None, settings=None):
        if not near(target, target):
            raise ValueError('Six finite target joints required')
        self.settings = settings or Settings()
        self.wrist_range = wrist_range
        self.limits = joint_limits(wrist_range)   # IK goals and the camera view are unwrapped inside these
        self.held = None   # piece attached to the gripper by an executed grasp, until its release (or clear_attached)
        self.adapter, self.target, self.log = adapter, list(target), log
        self.move_config, self.gripper = move_config, gripper
        self.progress = None
        self.move_result = None
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.mode = 'direct'
        self.state = 'idle'
        self.plan_data = None
        self.plan_id = None
        self.error = None
        self.worker = None
        self.direct_operation = None
        self.last_poll = time.monotonic()
        self.lease_seconds = lease_seconds
        # The callbacks look the methods up at call time, so that a replaced guard (tests) applies everywhere.
        self.planner = Planner(adapter, move_config, self.target, self.limits, guard=lambda: self.guard(),
                               cancelled=self.cancel.is_set, log=log,
                               max_pan_travel_rad=self.settings.max_pan_travel_rad,
                               scene_debug=self.settings.scene_debug)
        self.executor = Executor(adapter, gripper, guard=lambda: self.guard(), fresh_state=lambda: self.fresh_state(),
                                 require_program=lambda: self.require_program(), record=self._record, log=log,
                                 max_pan_travel_rad=self.settings.max_pan_travel_rad,
                                 width_bias=self.settings.gripper_width_bias_mm)

    # ---- status ---------------------------------------------------------------------------------------------------
    def status(self):
        """GET /status; every call renews the panel lease."""
        scale = self.settings.free_motion_scale
        with self.lock:
            self.last_poll = time.monotonic()
            return {'mode': self.mode, 'state': self.state, 'plan_id': self.plan_id,
                    'error': self.error, 'target_joints_rad': self.target,
                    'operation': self.plan_data['kind'] if self.plan_data else None,
                    'gripper_model': self.gripper_summary(),
                    'progress': self.progress, 'move_result': self.move_result,
                    'duration_seconds': self.plan_data['duration'] if self.plan_data else None,
                    # joint-space moves (camera view, approach, transfer); Cartesian descents/lifts: precise scale
                    'velocity_scale': scale, 'acceleration_scale': scale,
                    'free_motion_scale': scale, 'precise_motion_scale': PRECISE_SCALE,
                    'held_piece': copy.deepcopy(self.held),
                    'post_motion_image_required': self.state == 'completed',
                    'hardware': self.adapter.hardware,
                    'robot_program_running': self.program_running(),
                    'gripper': None if self.gripper is None else getattr(self.gripper, 'hardware', 'robot_secondary_program')}

    def status_snapshot(self):
        return {'state': self.state, 'plan_id': self.plan_id, 'error': self.error}

    def plan_snapshot(self):
        """GET /plan: the current plan without ROS messages."""
        with self.lock:
            if self.plan_data is None:
                raise ValueError('No current plan')
            data = {k: v for k, v in self.plan_data.items() if k not in ('trajectory', 'segments')}
            if 'segments' in self.plan_data:
                data['segments'] = [{k: v for k, v in seg.items() if k not in ('trajectory', 'expected_dump')}
                                    for seg in self.plan_data['segments']]
            return dict(self.status_snapshot(), **copy.deepcopy(data))

    def gripper_summary(self):
        cfg = self.move_config
        if cfg is None:
            return None
        return {'finger_thickness_mm': cfg['finger_thickness_m']*1000, 'finger_width_mm': cfg['finger_width_m']*1000,
                'finger_body': cfg['finger_body'] is not None, 'width_offset_mm': cfg['width_offset_m']*1000,
                'source': list(cfg['source']), 'grasp_modes': list(pick_place.MODES)}

    def _record(self, **fields):
        """Executor callback: progress, move_result and held under the lock."""
        with self.lock:
            for name, value in fields.items():
                setattr(self, name, value)

    # ---- robot checks ---------------------------------------------------------------------------------------------
    def program_running(self):
        """External Control state from the driver: True/False, None if unknown (mock hardware or no message yet)."""
        reader = getattr(self.adapter, 'program_running', None)
        return None if reader is None else reader()

    def require_program(self):
        if self.adapter.hardware in ('real', 'ursim') and self.program_running() is not True:
            raise RuntimeError(PROGRAM_STOPPED)

    def fresh_state(self):
        """GET /joint-state: the latest joint state; refused if older than STATE_MAX_AGE_S or not finite."""
        state = self.adapter.robot_state()
        if state['age_seconds'] > STATE_MAX_AGE_S or not near(state['joints_rad'], state['joints_rad']):
            raise RuntimeError('Robot state is stale or invalid')
        return state

    def planning_start(self):
        """Joint state to plan from: robot program running, fresh, stationary, wrist 3 and pan inside their ranges."""
        self.require_program()
        start = self.fresh_state()
        if not start['stationary']:
            raise RuntimeError('Robot must be stationary before planning')
        if self.wrist_range is not None:
            check_start_wrist(start['joints_rad'], *self.wrist_range)
        check_start_pan(start['joints_rad'], *self.limits[0])
        return start

    def guard(self):
        if self.cancel.is_set():
            raise RuntimeError('STOP requested')
        if time.monotonic()-self.last_poll > self.lease_seconds:
            raise RuntimeError('Panel connection lost (poll lease expired)')

    # ---- modes ----------------------------------------------------------------------------------------------------
    def set_mode(self, mode):
        with self.lock:
            if mode not in ('direct', 'moveit') or self.busy():
                raise ValueError('Mode cannot change during an operation')
            self.mode, self.plan_data, self.plan_id, self.state = mode, None, None, 'idle'
        return self.status()

    def busy(self):
        return self.direct_operation is not None or (self.worker is not None and self.worker.is_alive())

    def begin_direct(self):
        with self.lock:
            if self.mode != 'direct' or self.busy():
                raise RuntimeError('Direct mode must be idle')
            self.direct_operation = uuid4().hex
            self.state = 'direct_active'
            return {'operation_id': self.direct_operation}

    def end_direct(self, operation_id):
        with self.lock:
            if operation_id != self.direct_operation:
                raise ValueError('Wrong direct operation ID')
            self.direct_operation = None
            self.state = 'idle'
            return self.status()

    # ---- worker ---------------------------------------------------------------------------------------------------
    def _start(self, state, function):
        with self.lock:
            if self.mode != 'moveit' or self.busy():
                raise RuntimeError('MoveIt mode required, with no other active operation')
            self.cancel.clear()
            self.state, self.error, self.progress = state, None, None
            self.last_poll = time.monotonic()

            def run():
                try:
                    function()
                except Exception as error:
                    self.cancel.set()
                    try:
                        self.adapter.stop()
                    except Exception as stop_error:
                        self.log('stop_error', str(stop_error))
                    with self.lock:
                        self.state = 'cancelled' if self.state == 'cancelling' else 'failed'
                        self.error = str(error)
                finally:
                    self.log('operation', self.status_snapshot())
            self.worker = threading.Thread(target=run, daemon=True)
            self.worker.start()
        return self.status()

    def _plan(self, build, event):
        """Start planning in the worker: `build(start_joints)` returns the plan, stored as the current plan."""
        def work():
            self.plan_data = None
            start = self.planning_start()
            plan = build(start['joints_rad'])
            with self.lock:
                self.guard()
                plan['created'] = time.monotonic()
                self.plan_data, self.plan_id, self.state = plan, uuid4().hex, 'planned'
                self.log(event, self.plan_snapshot())
        return self._start('planning', work)

    # ---- operations -----------------------------------------------------------------------------------------------
    def plan(self):
        """POST /plan-camera."""
        return self._plan(self.planner.camera, 'planned_trajectory')

    def _require_moves(self):
        if self.move_config is None or self.gripper is None:
            raise RuntimeError(NOT_CONFIGURED)
        self.refuse_if_held()

    def plan_move(self, request):
        """POST /plan-move: one piece move, or two chained moves (request['then'])."""
        self._require_moves()
        parts = self.planner.move_parts(request)
        return self._plan(lambda start: self.planner.move(request, parts, start), 'planned_move')

    def plan_point(self, request):
        """POST /plan-point: board-point check over an empty square."""
        self._require_moves()
        point = self.planner.point_request(request)
        return self._plan(lambda start: self.planner.point(point, start), 'planned_point')

    def execute(self, plan_id, confirmed=False):
        """POST /execute: run the current plan once."""
        with self.lock:
            if not confirmed or self.state != 'planned' or plan_id != self.plan_id or self.plan_data is None:
                raise ValueError('Current plan ID and one-operation confirmation required')
            plan = self.plan_data
            if plan['kind'] == 'move':
                self.move_result = None

            def work():
                result = (self.executor.run_move if plan['kind'] == 'move' else self.executor.run_camera)(plan)
                with self.lock:
                    self.guard()
                    if result is not None:
                        self.move_result = result
                    self.state = 'completed'
            return self._start('executing', work)

    def stop(self):
        """POST /stop: cancel the running operation and stop the robot."""
        with self.lock:
            self.cancel.set()
            self.plan_data = None
            self.state = 'cancelling' if self.busy() else 'cancelled'
        self.adapter.stop()
        return self.status()

    # ---- held piece and gripper -----------------------------------------------------------------------------------
    def refuse_if_held(self):
        with self.lock:
            if self.held is not None:
                move = self.held.get('move') or {}
                raise RuntimeError(HELD_PIECE.format(piece=self.held.get('piece_id'),
                                                     move=f"{move.get('from')}→{move.get('to')}"))

    def clear_attached(self):
        """POST /clear-attached: operator confirmation after an interrupted move that the held piece was removed or
        placed by hand. Detaches `carried_piece` from the planning scene (if attached) and clears the held state."""
        with self.lock:
            if self.busy():
                raise RuntimeError('Operation in progress')
            self.adapter.clear_carried()
            previous, self.held = self.held, None
            self.plan_data, self.plan_id = None, None
            if self.state == 'planned':
                self.state = 'idle'
            self.log('clear_attached', {'held_piece': previous})
        return self.status()

    def gripper_state(self):
        """GET /gripper: read-only width/busy/safety query; refused while an operation runs."""
        if self.gripper is None:
            raise RuntimeError(NOT_CONFIGURED)
        with self.lock:
            if self.busy():
                raise RuntimeError('Operation in progress')
        return dict(self.gripper.state(), path=getattr(self.gripper, 'hardware', 'robot_secondary_program'))
