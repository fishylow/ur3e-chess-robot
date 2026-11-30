"""Automatic game controller (no GUI): the operator's move, the robot's move, captures, recovery.

The controller drives the MoveIt bridge through an injected client (motion_client.MotionClient or a test double) and
keeps the match in the panel session (backend.Session). Its bridge helpers (plan, execute) are shared with the manual
Robot and Board test tabs.

Safety rules kept here:
- `cancel` is the STOP token: every planning, execution and camera step checks it first, and a running bridge
  operation is stopped when it is set.
- `armed` is the operator's "real execution enabled" switch: the automatic robot steps refuse to run without it.
  STOP, any error, a safety stop and the end of the game clear it (`switch_off`).
- A failure after an execution may have started stops the arm and the gripper, reads the robot's safety mode and
  sets a blocker in the session: no robot move runs until the board is checked (recovery or capture photo check).
- The robot's own move is committed from its completed execution; a photo afterwards only cross-checks it.
"""
import math
import re
import threading
import time

import moves
from backend import ACCEPTED
from watcher import MoveWatcher, warning_text

ROBOT_BUTTON = '▶ Robot move'
REMOVED_BUTTON = 'Captured piece removed → photo + robot move'
HUMAN_BUTTON = '✔ My move done → check'
RECOVER_BUTTON = '↺ Check restored position'
ARM_TEXT = 'Real execution enabled – I am at the robot'

# Bridge error texts (motion_bridge/README.md, "Error texts the panel relies on").
PLACE_SIDE_FAILURE = re.compile(r'transfer|pre_place|descend_place|retreat')
APPROACH_FAILURE = re.compile(r'approach: ')
ORIENTATION_SEPARATOR = re.compile(r';\s*orientation')
ATTACHED_REFUSAL = re.compile(r'attached', re.IGNORECASE)
ATTACHED_HINT = ('→ Robot tab: "Clear attached piece (bridge)" – only after checking that the gripper is empty '
                 'and the piece stands on the board or in the graveyard.')

GRAVEYARD_TRIES = 2              # slots tried for a captured piece; the next one only after a place-side failure
PLAN_RETRIES = 2                 # OMPL is randomised: replan when every orientation failed only at the approach
CAMERA_VIEW_TOLERANCE_RAD = .003  # arm already at the camera view: no new plan
PHOTO_ATTEMPTS = 3               # fresh photos for the capture check and for the robot-move cross-check
PHOTO_RETRY_S = 1.
SAFETY_SETTLE_S = 1.             # the controller may report a protective stop a moment after the failure

STATUS_LABELS = {
    'legal_move': 'Legal move',
    'legal_move_partial_observation': 'Legal move, partial observation',
    'illegal_move': 'Illegal move – restore the board',
    'ambiguous_move': 'Ambiguous move – a new image is needed',
    'no_observed_move': 'No move observed',
    'uncertain_observation': 'Uncertain observation – a new image is needed',
    'unsupported_promotion': 'Promotion is not supported',
    'recovery_verified': 'The full accepted position is restored',
    'recovery_failed': 'The recovery is not verified yet',
}


def status_label(status):
    return STATUS_LABELS.get(status, status)


def with_attached_hint(error):
    text = str(error)
    return f'{text} {ATTACHED_HINT}' if ATTACHED_REFUSAL.search(text) else text


class GameController:
    def __init__(self, session, motion, hardware_stop=None, safety=None, robot_reader=None, on_mode=None,
                 on_off=None, sleep=time.sleep):
        """session: backend.Session; motion: bridge client (request, wait, stop); hardware_stop: Dashboard STOP;
        safety(wait) → RTDE safety state or None; robot_reader() → RTDE reader for calibrated captures;
        on_mode(mode) and on_off(text, disarmed) tell the GUI about a mode change and an automatic switch-off."""
        self.session, self.motion = session, motion
        self.hardware_stop = hardware_stop or (lambda: None)
        self.safety = safety or (lambda wait=0.: None)
        self.robot_reader = robot_reader
        self.on_mode = on_mode or (lambda mode: None)
        self.on_off = on_off or (lambda text, disarmed: None)
        self.sleep = sleep
        self.cancel = threading.Event()   # STOP token
        self.armed = threading.Event()    # real execution enabled by the operator
        self.auto = threading.Event()     # automatic play on
        self.watcher = MoveWatcher()
        self.camera_url = ''
        self.mode = None                  # bridge mode last set by the panel ('direct' | 'moveit')
        self.pending = None               # robot capture plan waiting for the captured piece's removal

    # ---- guards ----
    def check_cancel(self):
        if self.cancel.is_set():
            raise RuntimeError('STOP: the operation was cancelled.')

    def require_armed(self):
        self.check_cancel()
        if not self.armed.is_set():
            raise ValueError(f'Tick "{ARM_TEXT}".')

    def ready(self, busy):
        """Automatic play may start its next step."""
        s = self.session
        return (self.auto.is_set() and self.armed.is_set() and s.match is not None and not busy and not s.blocker
                and not self.pending and not s.board.is_game_over())

    def switch_off(self, text=None, disarm=True):
        """Automatic play off and (by default) real execution disarmed: STOP, any error, a safety stop, game over."""
        self.auto.clear()
        if disarm:
            self.armed.clear()
        self.watcher.reset()
        self.on_off(text, disarm)

    def next_step(self, busy):
        """Periodic decision of automatic play: 'robot' (robot to move), 'watch' (peek for the operator's move) or
        None. Switches automatic play off at the end of the game."""
        if not self.auto.is_set():
            self.watcher.reset()
            return None
        s = self.session
        if s.match is not None and s.board.is_game_over():
            self.switch_off(f'Game over ({s.board.result()}): automatic play off.')
            return None
        if not self.ready(busy):
            return None
        return 'robot' if s.robot_to_move() else 'watch'

    def watch(self, result, busy):
        """A peek result → (operator's move confirmed, text or None)."""
        if not self.ready(busy):
            self.watcher.reset()
            return False, None
        return self.watcher.feed(result)

    # ---- bridge ----
    def set_mode(self, mode):
        self.mode = mode
        self.on_mode(mode)

    def ensure_moveit(self):
        self.check_cancel()
        self.set_mode(self.motion.request('/mode', {'mode': 'moveit'})['mode'])

    def plan(self, endpoint, request):
        """/plan-camera, /plan-move or /plan-point and wait; STOP cancels; an attached-piece refusal gets a hint."""
        self.check_cancel()
        try:
            return self.motion.wait(self.motion.request(endpoint, request), self.session.log, self.cancel)
        except Exception as error:
            if ATTACHED_REFUSAL.search(str(error)):
                raise RuntimeError(with_attached_hint(error)) from error
            raise

    def plan_move(self, request):
        """/plan-move; replanned when every orientation failed only at the approach (randomised OMPL)."""
        for attempt in range(PLAN_RETRIES+1):
            try:
                return self.plan('/plan-move', request)
            except Exception as error:
                text = str(error)
                parts = [p for p in ORIENTATION_SEPARATOR.split(text) if p.strip()]
                approach_only = parts and all(APPROACH_FAILURE.search(p) for p in parts)
                if attempt == PLAN_RETRIES or not approach_only or self.cancel.is_set():
                    raise
                self.session.record('replan', f'retry {attempt+1}', text[:300])

    def execute(self, plan_id, uci=None):
        """Execute a viewed plan once. A refused /execute moved nothing; any later failure (bridge error, poll
        timeout, STOP, protective stop) leaves the board unknown: stop, read the safety mode, set the blocker."""
        self.check_cancel()
        try:
            started = self.motion.request('/execute', {'plan_id': plan_id, 'confirmed': True})
        except RuntimeError:
            raise  # HTTP refusal or bridge not running: nothing was started
        except Exception as error:  # e.g. a timeout: the execution may have started
            raise self._execution_failure(error, uci) from error
        try:
            return self.motion.wait(started, self.session.log, self.cancel)
        except Exception as error:
            raise self._execution_failure(error, uci) from error

    def _execution_failure(self, error, uci=None):
        for stop in (self.motion.stop, self.hardware_stop):
            try:
                stop()
            except Exception as stop_error:  # keep the original error; the stop attempt is logged
                self.session.log('stop_after_failure_error', str(stop_error))
        safety = self.safety(SAFETY_SETTLE_S)
        self.session.execution_failed(error, uci, safety)
        head = safety['text'] if safety is not None and not safety['ok'] else 'Robot execution failed'
        return RuntimeError(f'{head} ({with_attached_hint(error)}). BLOCKER: no robot move until the board is checked '
                            f'– restore the last accepted position and run {RECOVER_BUTTON} (for a pending capture: '
                            f'"{REMOVED_BUTTON}" with its photo check).')

    # ---- camera ----
    def at_camera_view(self):
        target = self.motion.request('/status').get('target_joints_rad')
        state = self.motion.request('/joint-state')
        return (target is not None and bool(state.get('stationary')) and len(target) == 6
                and all(abs(math.remainder(a-b, 2*math.pi)) < CAMERA_VIEW_TOLERANCE_RAD
                        for a, b in zip(state['joints_rad'], target)))

    def camera_capture(self, grid=False):
        """Camera view (plan + execute unless the arm already stands there), a fresh saved image, recognition."""
        self.require_armed()
        self.ensure_moveit()
        if not self.at_camera_view():
            planned = self.plan('/plan-camera', {})
            self.execute(planned['plan_id'])
        self.check_cancel()
        result = self.photo(grid)
        self.check_cancel()
        return result

    def photo(self, grid=False):
        """Saved camera image + recognition; with a hand–eye calibration also the RTDE flange pose around it."""
        s = self.session
        s.current = None
        reader = self.robot_reader() if s.handeye and self.robot_reader is not None else None
        s.capture(self.camera_url, reader)
        return s.detect(grid)

    # ---- turns ----
    def human_turn(self):
        """The operator's move: camera view, photo, move check (commits an accepted move)."""
        s = self.session
        if not s.match:
            raise ValueError('Start a match first.')
        if s.robot_to_move():
            raise ValueError(f"It is the robot's turn ({ROBOT_BUTTON}).")
        self.camera_capture()
        result = s.observe()
        self.pending = None
        return result

    def recover(self):
        """Recovery check against the last accepted position."""
        self.camera_capture()
        result = self.session.observe(recovery=True)
        self.pending = None
        return result

    def robot_turn(self, grasp='axis', use_graveyard=True, engine='', seconds=1.):
        """Stockfish move → physical steps → plan + execute each → commit → photo cross-check.

        Returns {'moved', 'steps_done', 'check'}, {'need_remove': plan} (capture, graveyard off) or
        {'game_over', 'termination'}."""
        self.require_armed()
        s = self.session
        if not s.match:
            raise ValueError('Start a match first.')
        color = s.robot_color()
        if not s.robot_to_move():
            raise ValueError(f'It is your move: make it, then press {HUMAN_BUTTON}.')
        if s.blocker:
            raise ValueError(f"Blocked ({s.blocker['reason']}): restore the last accepted position and check it "
                             f'({RECOVER_BUTTON}).')
        if self.pending:
            try:
                moves.check_pending(self.pending, s.board, s.match['match_id'], color)
                current = True
            except ValueError:
                current = False
            if current and self.pending.get('removed_to'):
                raise ValueError(f'The captured piece is already in the graveyard: continue with "{REMOVED_BUTTON}".')
            self.pending = None  # not started or stale: plan again
        board = s.board
        if board.is_game_over():
            return {'game_over': board.result(), 'termination': board.outcome().termination.name}
        suggestion = s.suggestion(engine, seconds)
        rec = suggestion['recommendation']
        if rec is None:
            return {'game_over': suggestion.get('outcome'), 'termination': suggestion.get('termination')}
        self.check_cancel()
        plan = moves.robot_steps(board, rec['uci'])
        plan.update(recommendation=rec, match_id=s.match['match_id'], robot_color=color)
        if plan['promotion']:
            raise ValueError(f"{plan['san']}: promotion is not supported; handle it by hand.")
        if plan['remove']:
            # Kept for a manual removal and to continue an interrupted graveyard transfer.
            self.pending = plan
            if not use_graveyard:
                return {'need_remove': plan}
            return self._robot_move(plan, grasp, to_graveyard=True)
        return self._robot_move(plan, grasp)

    def continue_capture(self, grasp='axis'):
        """After the captured piece left the board (by hand or in the graveyard): photo check, then the move."""
        self.require_armed()
        s = self.session
        if not s.match:
            raise ValueError('Start a match first.')
        plan = moves.check_pending(self.pending, s.board, s.match['match_id'], s.robot_color())
        if not plan.get('remove'):
            raise ValueError('The stored plan has no capture.')
        self._check_capture_removed(plan['remove']['square'])
        return self._robot_move(plan, grasp)

    def _check_capture_removed(self, square):
        """Fresh photos until one shows the capture square empty and the other pieces in place."""
        problems = []
        for attempt in range(PHOTO_ATTEMPTS):
            self.camera_capture()
            report = self.session.check_capture_removed(square)
            if report['ok']:
                return report
            problems = report['problems']
            if attempt < PHOTO_ATTEMPTS-1:
                self.sleep(PHOTO_RETRY_S)
        raise ValueError(f"Photo check: {'; '.join(problems)}. Remove the captured piece from {square}; every other "
                         'piece must stand on its last accepted square (the capturing piece on its start square). '
                         'Then press the button again.')

    def _robot_move(self, plan, grasp, to_graveyard=False):
        self.require_armed()
        self.ensure_moveit()
        done = []
        if to_graveyard and not plan.get('removed_to') and len(plan['steps']) == 1:
            # A capture as ONE chained plan (captured piece → graveyard, the capturing move, the camera view); if
            # that cannot be planned, two separate plans below.
            chained = self._capture_chained(plan, grasp)
            if chained is not None:
                return chained
        if to_graveyard and not plan.get('removed_to'):
            done.append(self._to_graveyard(plan, grasp))
        for k, step in enumerate(plan['steps']):
            try:
                self.require_armed()
                request = self.session.move_request(step['from'], step['to'], ' '.join(step['occupied']), grasp)
                # The last move of the turn returns to the camera view in the same execution.
                request['return_to_camera'] = k == len(plan['steps'])-1
                planned = self.plan_move(request)
                self.execute(planned['plan_id'], plan['uci'])
            except Exception as error:
                if done and (self.session.blocker or {}).get('reason') != 'robot_execution_failed':
                    # An earlier step of this turn already moved a piece (castling king, captured piece → graveyard).
                    self.session.execution_failed(f"interrupted after {', '.join(done)}: {error}", plan['uci'])
                if plan.get('remove'):
                    raise RuntimeError(f"{error} – {plan['san']}: the captured piece is already off the board. The "
                                       'capturing piece must stand on its start square (if it moved or stayed in the '
                                       f'gripper, put it back), then "{REMOVED_BUTTON}".') from error
                if done:
                    raise RuntimeError(f"{error} – {plan['san']} interrupted ({', '.join(done)} done): restore the "
                                       f'last accepted position (board on the right), then {RECOVER_BUTTON}.') from error
                raise
            done.append(f"{step['from']}→{step['to']}")
            self.session.record('auto-move', 'executed', f"{plan['uci']}: {step['from']}-{step['to']}")
        self.pending = None
        self.session.commit_robot_move(plan['uci'])
        return {'moved': plan, 'steps_done': done, 'check': self._verify_robot_move(plan)}

    def _to_graveyard(self, plan, grasp):
        """The captured piece to the nearest free graveyard slot; if the plan fails on the graveyard side (transfer,
        place), the next slot is tried. The slot then counts as occupied for the move itself."""
        remove = plan['remove']
        occupied = sorted(set(plan['steps'][0]['occupied']) | {remove['square']})
        hint = f'Remove the captured piece by hand (if it is still on the board), then press "{REMOVED_BUTTON}".'
        errors, planned = [], None
        for slot, xy in self.session.free_slots(remove['square'])[:GRAVEYARD_TRIES]:
            request = self.session.move_request(remove['square'], slot, ' '.join(occupied), grasp, target_xy=xy)
            try:
                planned = self.plan_move(request)
                break
            except Exception as error:
                errors.append(f'{slot}: {error}')
                if self.cancel.is_set() or not PLACE_SIDE_FAILURE.search(str(error)):
                    break  # the pick side failed (or STOP): another slot does not help
        if planned is None:
            self.check_cancel()
            raise ValueError(f"{remove['piece']} ({remove['square']}) → graveyard: no plan ({'; '.join(errors)}). {hint}")
        self.session.to_graveyard(slot, xy, remove, plan['uci'])
        plan['removed_to'] = slot
        try:
            self.execute(planned['plan_id'], plan['uci'])
        except Exception as error:
            raise ValueError(f'Moving the captured piece to the graveyard was interrupted ({error}). If the piece '
                             f'stands on slot {slot}, leave it there; if it is still on the board, remove it by hand. '
                             f'Then: "{REMOVED_BUTTON}".') from error
        return f"{remove['square']}→{slot} (graveyard)"

    def _capture_chained(self, plan, grasp):
        """Captured piece → graveyard slot, then the capturing move and the camera view, in one plan and one run."""
        remove, step = plan['remove'], plan['steps'][0]
        occupied = sorted(set(step['occupied']) | {remove['square']})
        planned = slot = xy = None
        errors = []
        for slot, xy in self.session.free_slots(remove['square'])[:GRAVEYARD_TRIES]:
            first = self.session.move_request(remove['square'], slot, ' '.join(occupied), grasp, target_xy=xy)
            second = self.session.move_request(step['from'], step['to'], ' '.join(step['occupied']), grasp)
            second['occupied'] = sorted(set(second['occupied']) | {slot})
            second['slots'] = dict(second.get('slots', {}), **{slot: [float(v) for v in xy]})
            second['return_to_camera'] = True
            second.pop('T_base_board', None)
            try:
                planned = self.plan_move(dict(first, then=second))
                break
            except Exception as error:
                errors.append(f'{slot}: {error}')
                self.check_cancel()
                if ATTACHED_REFUSAL.search(str(error)):
                    raise  # the two-plan fallback would be refused the same way
                if 'then:' in str(error) or not PLACE_SIDE_FAILURE.search(str(error)):
                    break
        if planned is None:
            self.session.record('chained-capture', 'no plan → two plans', '; '.join(errors)[:600])
            return None
        self.session.to_graveyard(slot, xy, remove, plan['uci'])
        plan['removed_to'] = slot
        try:
            self.execute(planned['plan_id'], plan['uci'])
        except Exception as error:
            raise ValueError(f'The capture was interrupted ({error}). Check the board: if the captured piece stands on '
                             f'slot {slot}, leave it there; if it is still on the board, remove it by hand. The '
                             'capturing piece must stand on its start square (if it stayed in the gripper, put it '
                             f'back). Then: "{REMOVED_BUTTON}".') from error
        done = [f"{remove['square']}→{slot} (graveyard)", f"{step['from']}→{step['to']}"]
        self.session.record('auto-move', 'executed', f"{plan['uci']}: chained capture, {', '.join(done)}")
        self.pending = None
        self.session.commit_robot_move(plan['uci'])
        return {'moved': plan, 'steps_done': done, 'check': self._verify_robot_move(plan)}

    def _verify_robot_move(self, plan):
        """Cross-check of the committed robot move on fresh frames; a non-confirmation is a warning (no blocker).
        An illegal or ambiguous reading is retried like the other statuses."""
        last, warnings = None, []
        for attempt in range(PHOTO_ATTEMPTS):
            self.check_cancel()
            peek = self.session.peek_result(self.camera_capture())
            last, warnings = peek['status'], peek.get('warnings') or warnings
            if last == 'no_observed_move':
                return 'the photo confirms it' + warning_text(warnings)
            if last in ACCEPTED:
                return f"the photo confirms it and already shows your move ({peek.get('san', '')})" + warning_text(warnings)
            if attempt < PHOTO_ATTEMPTS-1:
                self.sleep(PHOTO_RETRY_S)
        self.session.record('robot-move-check', last or '-', plan['uci'])
        return f'the photo does NOT confirm it ({status_label(last)}): check the board' + warning_text(warnings)
