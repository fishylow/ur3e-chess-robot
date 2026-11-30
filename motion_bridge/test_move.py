import json
import math
import re
import threading
import time
import unittest
from unittest import mock

import numpy as np

from config import parse_width_bias
from executor import gripper_command_width, next_gripper_command
from gripper_robot import FakeGripper
import pick_place
from service import MotionService
from test_pick_place import scene as test_scene, board_pose, table_scene, SIDE
import trajectory


class FakeMoveAdapter:
    """Kinematics-free stand-in: joints encode the tool0 position; scene is a set of ids."""
    hardware = 'mock'

    def __init__(self):
        self.q = [0., -1.5, 1.5, -1.5, -1.5, 0.]
        self.world, self.attached = {'board': 1, 'pieces': 1}, set()
        self.sample = 0
        self.executed = []
        self.fail_cartesian = None    # (sign, call index) to fail during planning
        self.collide = None           # segment name failing validation at execution
        self.slow = False
        self.cartesian_calls = 0
        self.stopped = False
        self.sign = None
        self.fingers = None
        self.wrap = [0.]*6            # added to every IK solution (a 2pi-wound joint)

    def robot_state(self, pose=False):
        self.sample += 1
        return {'sample_id': self.sample, 'joints_rad': list(self.q), 'stationary': True, 'age_seconds': 0.}

    def scene_id(self):
        # Like the MoveIt fingerprint: world objects, attached objects AND the attached finger geometry.
        return json.dumps([sorted(self.world.items()), sorted(self.attached), self.fingers])

    def set_board(self, board, pieces):
        self.attached.discard('carried_piece')
        self.world = {board['id']: json.dumps(board['xyz_m'])}
        self.world.update({p['id']: json.dumps(p['xyz_m']) for p in pieces})

    def set_fingers(self, fingers):
        self.fingers = [(f['id'], [round(v, 9) for v in f['xyz_m']]) for f in fingers]
        self.finger_y = abs(fingers[0]['xyz_m'][1])

    def clear_carried(self):
        self.attached.discard('carried_piece')

    def grasp_scene(self, piece_id, carried):
        del self.world[piece_id]
        self.attached.add('carried_piece')

    def release_scene(self, placed):
        self.attached.discard('carried_piece')
        self.world[placed['id']] = json.dumps(placed['xyz_m'])

    @staticmethod
    def joints(t):
        t = np.asarray(t)
        return [float(t[0, 3]), float(t[1, 3]), float(t[2, 3]), float(t[0, 0]), float(t[1, 0]), 0.]

    def ik(self, t, seed, guard):
        guard()
        self.sign = 1 if np.asarray(t)[0, 0] > 0 else -1
        return list(np.add(self.joints(t), self.wrap))

    def plan(self, target, start, guard):
        guard()
        return self.result(start['joints_rad'], target)

    def cartesian(self, start, poses, guard):
        guard()
        self.cartesian_calls += 1
        if self.fail_cartesian and self.fail_cartesian == (self.sign, self.cartesian_calls):
            raise RuntimeError('Straight-line path blocked: 40.0%')
        return self.result(start, self.joints(poses[-1]))

    @staticmethod
    def result(start, end):
        return {'trajectory': 'ros-message', 'duration': 1., 'joint_names': ['shoulder_pan_joint', 'shoulder_lift_joint',
                'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'], 'start_joints': list(start),
                'end_joints': list(end), 'max_joint_step_rad': 0.,
                'trajectory_points': [{'positions': list(start)}, {'positions': list(end)}]}

    def concatenate(self, plans):
        out = self.result(plans[0]['start_joints'], plans[-1]['end_joints'])
        out['duration'] = float(sum(p['duration'] for p in plans))
        out['trajectory_points'] = [pt for p in plans for pt in p['trajectory_points']]
        return out

    def validate(self, plan, guard):
        guard()
        if self.collide in plan.get('parts', [plan['name']]):
            raise RuntimeError('Planned segment now in collision: carried_piece/obstacle')

    def display_all(self, plans):
        self.displayed = len(plans)

    def execute(self, plan, monitor):
        monitor()
        if self.slow:
            end = time.monotonic()+5
            while time.monotonic() < end:
                monitor()
                time.sleep(.01)
        self.executed.append(plan['name'])
        self.q = list(plan['end_joints'])

    def stop(self):
        self.stopped = True


def service(adapter, gripper=None, thickness=.019, table=False, clearance=None):
    cfg = pick_place.validate_config((table_scene if table else test_scene)(thickness=thickness), 'mock')
    if clearance is not None:
        cfg['opening_clearance_m'] = clearance
    s = MotionService(adapter, [0.]*6, move_config=cfg, gripper=gripper or FakeGripper(40., 25.))
    s.set_mode('moveit')
    return s


def run(s, call):
    call()
    end = time.monotonic()+5
    while s.busy():
        s.status()
        if time.monotonic() > end:
            raise AssertionError('worker did not finish')
        time.sleep(.01)
    return s.status()


REQUEST = {'move': {'from': 'e2', 'to': 'e4'}, 'occupied': ['d2', 'e2', 'f2'], 'T_base_board': board_pose().tolist()}


class MoveTests(unittest.TestCase):
    def test_full_move(self):
        a = FakeMoveAdapter()
        g = FakeGripper(40., 25.)
        s = service(a, g)
        status = run(s, lambda: s.plan_move(REQUEST))
        self.assertEqual(status['state'], 'planned', status['error'])
        self.assertEqual(status['operation'], 'move')
        plan = s.plan_snapshot()
        names = [seg['name'] for seg in plan['segments']]
        # lift, transfer and descend_place run as one merged trajectory (no gripper/scene step between them)
        self.assertEqual(names, ['open', 'approach', 'descend_pick', 'close', 'attach', 'lift+transfer+descend_place',
                                 'release', 'detach', 'retreat'])
        self.assertNotIn('ros-message', json.dumps(plan))  # ROS messages are not exported
        self.assertEqual(plan['grasp']['direction'], '1→8')
        self.assertIn('piece_e2', a.world)  # planning rolled back
        self.assertNotIn('carried_piece', a.attached)
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'completed', status['error'])
        self.assertEqual(a.executed, ['approach', 'descend_pick', 'lift+transfer+descend_place', 'retreat'])
        self.assertNotIn('piece_e2', a.world)
        self.assertIn('piece_e4', a.world)
        self.assertEqual(status['move_result']['occupied_after'], ['d2', 'e4', 'f2'])
        widths = [r['after']['width_mm'] for r in status['move_result']['completed_segments'] if 'after' in r]
        self.assertEqual(widths, [31., 25., 31.])

    def test_short_release_is_retried_then_checked(self):
        # The RG2 releases a held piece 1.5 mm short of the target; one retry reaches it.
        class ShortRelease(FakeGripper):
            hardware = 'rg2_test'  # not simulated: the real-gripper branches run
            def __init__(self, shortfalls):
                super().__init__(40., 25.)
                self.shortfalls, self.commands = list(shortfalls), []
            def move(self, width_mm, force_n, guard=lambda: None):
                self.commands.append(width_mm)
                before = self.state()
                result = FakeGripper.move(self, width_mm, force_n, guard)
                if width_mm > before['width_mm'] and self.shortfalls:
                    self.width -= self.shortfalls.pop(0)
                    result['after'] = self.state()
                return result
        # Only the release opens (25 → 31 mm); each opening falls short by the next value.
        for shortfalls, state in (([1.5, 1.5], 'completed'), ([3., 4.5, 4.5], 'failed')):  # 2nd: 28, 28, 29.5
            with self.subTest(shortfalls=shortfalls):
                a, g = FakeMoveAdapter(), ShortRelease(shortfalls)
                s = service(a, g)
                run(s, lambda: s.plan_move(REQUEST))
                status = run(s, lambda: s.execute(s.plan_id, True))
                self.assertEqual(status['state'], state, status['error'])
                if state == 'completed':
                    self.assertEqual(g.commands, [31., 18., 31., 33.])  # full 1.5 mm shortfall + 0.5
                    self.assertIn('piece_e4', a.world)
                else:
                    self.assertIn('Gripper did not reach 31.0 mm', status['error'])
                    self.assertEqual(g.commands, [31., 18., 31., 34., 34.])  # 2 retries, ≤ target + 3 mm

    def test_narrow_release_keeps_wide_pick(self):
        # A place-side conflict narrows only the release; the pick stays wide (a narrow pick hits an off-centre piece).
        original, seen = pick_place.plan_move, []

        def fake(move, occupied, board, cfg, *args, cfg_place=None, **kwargs):
            place = cfg_place or cfg
            seen.append((cfg['opening_clearance_m'], place['opening_clearance_m']))
            if place['opening_clearance_m'] > .004:
                raise RuntimeError('orientation +1: descend_place: Straight-line path blocked: 62.2%')
            return original(move, occupied, board, cfg, *args, cfg_place=cfg_place, **kwargs)
        a, g = FakeMoveAdapter(), FakeGripper(40., 25.)
        s = service(a, g, clearance=.006)
        with mock.patch.object(pick_place, 'plan_move', fake):
            status = run(s, lambda: s.plan_move(REQUEST))
        self.assertEqual(status['state'], 'planned', status['error'])
        self.assertEqual(seen, [(.006, .006), (.006, .003)])
        segs = {seg['name']: seg for seg in s.plan_snapshot()['segments']}
        self.assertIn('place_fingers', segs)
        self.assertLess(segs['release']['width_mm'], segs['open']['width_mm'])
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'completed', status['error'])

    def test_wide_opening_falls_back_to_narrow(self):
        # A wide opening (6 mm/side) that does not fit between dense neighbours falls back to 3 mm/side.
        original, seen = pick_place.plan_move, []

        def fake(move, occupied, board, cfg, *args, **kwargs):
            seen.append(cfg['opening_clearance_m'])
            if cfg['opening_clearance_m'] > .004:
                raise RuntimeError('orientation +1: descend_pick: Straight-line path blocked: 18.4%')
            return original(move, occupied, board, cfg, *args, **kwargs)
        s = service(FakeMoveAdapter(), clearance=.006)
        with mock.patch.object(pick_place, 'plan_move', fake):
            status = run(s, lambda: s.plan_move(REQUEST))
        self.assertEqual(status['state'], 'planned', status['error'])
        self.assertEqual(seen, [.006, .006, .003])   # wide/wide, wide pick + narrow place, narrow/narrow
        # Other failures (e.g. the approach) are not retried with the narrow opening.
        seen.clear()
        with mock.patch.object(pick_place, 'plan_move', side_effect=RuntimeError('approach: MoveIt failed: 99999')):
            status = run(s, lambda: s.plan_move(REQUEST))
        self.assertEqual(status['state'], 'failed')

    def test_board_point_check(self):
        # Board-point check: closed gripper, approach, descend, dwell, retreat over an empty corner square.
        a, g = FakeMoveAdapter(), FakeGripper(40., None)
        s = service(a, g)
        others = [f+r for f in 'abcdefgh' for r in '12345678' if f+r != 'a1']
        status = run(s, lambda: s.plan_point({'square': 'a1', 'occupied': others, 'height_m': .003, 'dwell_s': .2,
                                             'T_base_board': board_pose().tolist()}))
        self.assertEqual(status['state'], 'planned', status['error'])
        names = [seg['name'] for seg in s.plan_snapshot()['segments']]
        self.assertEqual(names, ['close', 'approach', 'descend', 'dwell', 'retreat'])
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'completed', status['error'])
        self.assertEqual(a.executed, ['approach', 'descend', 'retreat'])
        with self.assertRaises(ValueError):
            s.plan_point({'square': 'a1', 'occupied': ['a1'], 'T_base_board': board_pose().tolist()})

    def test_return_to_camera_and_parallel_open(self):
        # The camera return is planned with the move and merged with the retreat; the opening runs during the
        # approach and is confirmed before the descent.
        a, g = FakeMoveAdapter(), FakeGripper(40., 25.)
        s = service(a, g)
        status = run(s, lambda: s.plan_move(dict(REQUEST, return_to_camera=True)))
        self.assertEqual(status['state'], 'planned', status['error'])
        names = [seg['name'] for seg in s.plan_snapshot()['segments']]
        self.assertEqual(names[-1], 'retreat+to_camera')
        self.assertIn('descend_pick', names)          # never merged with the approach
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'completed', status['error'])
        self.assertEqual(a.q, list(s.target))
        done = [r['segment'] for r in status['move_result']['completed_segments']]
        self.assertLess(done.index('open'), done.index('descend_pick'))

    def test_parallel_open_failure_stops_before_descent(self):
        a = FakeMoveAdapter()
        g = FakeGripper(40., 25.)
        s = service(a, g)
        run(s, lambda: s.plan_move(REQUEST))
        original = g.move
        def stuck(width_mm, force_n, guard=lambda: None):
            r = original(width_mm, force_n, guard)
            if width_mm > 30:          # the opening ends 5 mm short
                g.width = width_mm-5
                r['after'] = g.state()
            return r
        g.move = stuck
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'failed')
        self.assertIn('Gripper did not reach', status['error'])
        self.assertEqual(a.executed, ['approach'])    # no descent

    def test_start_position_rejected_with_standard_fingers(self):
        s = service(FakeMoveAdapter())
        start = [f+r for r in '1278' for f in 'abcdefgh']
        status = run(s, lambda: s.plan_move(dict(REQUEST, occupied=start)))
        self.assertEqual(status['state'], 'failed')
        self.assertIn('No collision-free grasp direction', status['error'])

    def test_missed_grasp_stops_before_lift(self):
        a = FakeMoveAdapter()
        s = service(a, FakeGripper(40., None))
        run(s, lambda: s.plan_move(REQUEST))
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'failed')
        self.assertIn('Grasp check failed: width 18.0 mm', status['error'])
        self.assertEqual(a.executed, ['approach', 'descend_pick'])
        self.assertIn('piece_e2', a.world)
        self.assertTrue(a.stopped)

    def test_scene_change_before_execution(self):
        a = FakeMoveAdapter()
        s = service(a)
        run(s, lambda: s.plan_move(REQUEST))
        a.world['obstacle'] = 1
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'failed')
        self.assertIn('Planning scene changed', status['error'])
        self.assertEqual(a.executed, [])

    def test_new_collision_stops_sequence(self):
        a = FakeMoveAdapter()
        s = service(a)
        run(s, lambda: s.plan_move(REQUEST))
        a.collide = 'transfer'
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'failed')
        self.assertIn('now in collision', status['error'])
        # the merged lift+transfer+descend_place is re-checked as a whole before it starts
        self.assertEqual(a.executed, ['approach', 'descend_pick'])
        self.assertEqual(status['progress']['segment'], 'lift+transfer+descend_place')

    def test_stop_during_move(self):
        a = FakeMoveAdapter()
        s = service(a)
        run(s, lambda: s.plan_move(REQUEST))
        a.slow = True
        s.execute(s.plan_id, True)
        time.sleep(.2)
        s.stop()
        end = time.monotonic()+3
        while s.busy() and time.monotonic() < end:
            time.sleep(.01)
        self.assertEqual(s.status()['state'], 'cancelled')
        self.assertTrue(a.stopped)

    def test_second_orientation_after_blocked_path_and_rollback(self):
        a = FakeMoveAdapter()
        s = service(a)
        # First tried orientation: its 2nd straight-line segment (lift) fails after the grasp scene was applied.
        first = {'n': 0}
        original = a.cartesian
        def cartesian(start, poses, guard):
            first['n'] += 1
            if first['n'] == 2:
                raise RuntimeError('Straight-line path blocked: 40.0%')
            return original(start, poses, guard)
        a.cartesian = cartesian
        status = run(s, lambda: s.plan_move(REQUEST))
        self.assertEqual(status['state'], 'planned', status['error'])
        self.assertIn('piece_e2', a.world)
        self.assertNotIn('carried_piece', a.attached)
        self.assertEqual(first['n'], 6)  # 2 for the failed orientation + 4 for the successful one

    def test_gripper_state_read_only(self):
        s = service(FakeMoveAdapter())
        self.assertEqual(s.gripper_state(), {'width_mm': 40., 'busy': False, 'safety_failed': False, 'path': 'simulated'})

    def test_edge_grip_move_and_turned_piece(self):
        a = FakeMoveAdapter()
        diagonal = 25*2**.5
        s = service(a, FakeGripper(45., [25., diagonal]))
        request = dict(REQUEST, occupied=['c2', 'e2', 'g2'], grasp='diagonal')
        status = run(s, lambda: s.plan_move(request))
        self.assertEqual(status['state'], 'planned', status['error'])
        plan = s.plan_snapshot()
        self.assertEqual(plan['grasp']['direction'], 'a1→h8')
        self.assertEqual(plan['grasp_mode'], 'diagonal')
        self.assertAlmostEqual(a.finger_y, (diagonal/2+3+9.5)/1000)  # fingers modelled at the wider opening
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'completed', status['error'])
        widths = [round(r['after']['width_mm'], 3) for r in status['move_result']['completed_segments'] if 'after' in r]
        self.assertEqual(widths, [round(diagonal+6, 3), round(diagonal, 3), round(diagonal+6, 3)])
        # The same grasp when the piece turns flat between the fingers.
        a2 = FakeMoveAdapter()
        s2 = service(a2, FakeGripper(45., 25.))
        run(s2, lambda: s2.plan_move(request))
        status = run(s2, lambda: s2.execute(s2.plan_id, True))
        self.assertEqual(status['state'], 'failed')
        self.assertIn('piece turned', status['error'])
        self.assertEqual(a2.executed, ['approach', 'descend_pick'])

    def test_bad_grasp_mode(self):
        s = service(FakeMoveAdapter())
        with self.assertRaisesRegex(ValueError, 'grasp must be'):
            s.plan_move(dict(REQUEST, grasp='sideways'))
        with self.assertRaisesRegex(ValueError, 'T_base_board are required'):
            s.plan_move({k: v for k, v in REQUEST.items() if k != 'T_base_board'})

    def test_approach_failure_text_matches_the_panel_contract(self):
        # The panel replans approach-only failures: it splits the error on ';\s*orientation' and requires
        # 'approach: ' in every part.
        a = FakeMoveAdapter()
        original = a.plan

        def approach_fails(target, start, guard):
            if list(start['joints_rad']) == list(a.q):
                raise RuntimeError('MoveIt failed: 99999')
            return original(target, start, guard)
        a.plan = approach_fails
        s = service(a)
        status = run(s, lambda: s.plan_move(REQUEST))
        self.assertEqual(status['state'], 'failed')
        parts = [p for p in re.split(r';\s*orientation', status['error']) if p.strip()]
        self.assertEqual(len(parts), 2, status['error'])
        self.assertTrue(all('approach: ' in p for p in parts), status['error'])

    def test_chained_capture_and_move(self):
        """Captured h8 → side slot th2, then g7 takes h8 – planned and executed as ONE plan; the second part starts
        from the end of the first, in the scene the first leaves (piece_h8 gone, piece_th2 placed)."""
        a = FakeMoveAdapter()
        s = service(a, thickness=.005, table=True)
        first = {'move': {'from': 'h8', 'to': 'th2'}, 'occupied': ['g7', 'h8', 'th1'],
                 'T_base_board': board_pose().tolist(), 'slots': SIDE}
        second = {'move': {'from': 'g7', 'to': 'h8'}, 'occupied': ['g7', 'th1', 'th2'], 'slots': SIDE,
                  'return_to_camera': True}
        status = run(s, lambda: s.plan_move(dict(first, then=second)))
        self.assertEqual(status['state'], 'planned', status['error'])
        names = [seg['name'] for seg in s.plan_snapshot()['segments']]
        self.assertEqual(names.count('approach'), 2)
        self.assertIn('next_move', names)
        self.assertEqual(names[-1], 'retreat+to_camera')
        self.assertIn('piece_h8', a.world)            # execution starts in the first part's scene
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'completed', status['error'])
        self.assertEqual(status['move_result']['occupied_after'], ['h8', 'th1', 'th2'])
        self.assertIn('piece_th2', a.world)
        self.assertIn('piece_h8', a.world)            # now the capturing piece
        self.assertNotIn('piece_g7', a.world)
        self.assertEqual(a.q, list(s.target))

    def test_chained_second_part_failure_is_reported(self):
        a = FakeMoveAdapter()
        s = service(a, thickness=.005, table=True)
        first = {'move': {'from': 'h8', 'to': 'th2'}, 'occupied': ['g7', 'h8', 'th1'],
                 'T_base_board': board_pose().tolist(), 'slots': SIDE}
        bad = {'move': {'from': 'g7', 'to': 'th1'}, 'occupied': ['g7', 'th1', 'th2'], 'slots': SIDE}   # th1 occupied
        status = run(s, lambda: s.plan_move(dict(first, then=bad)))
        self.assertEqual(status['state'], 'failed')
        self.assertIn('then:', status['error'])

    def test_capture_to_side_slot(self):
        """Captured piece to a side slot; the slot pieces are scene obstacles before and after."""
        a = FakeMoveAdapter()
        s = service(a, thickness=.005, table=True)
        request = {'move': {'from': 'h8', 'to': 'th2'}, 'occupied': ['g7', 'h8', 'th1'],
                   'T_base_board': board_pose().tolist(), 'slots': SIDE}
        status = run(s, lambda: s.plan_move(request))
        self.assertEqual(status['state'], 'planned', status['error'])
        self.assertIn('piece_th1', a.world)
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'completed', status['error'])
        self.assertEqual(status['move_result']['occupied_after'], ['g7', 'th1', 'th2'])
        self.assertIn('piece_th2', a.world)
        self.assertNotIn('piece_h8', a.world)
        with self.assertRaisesRegex(ValueError, 'slots must map'):
            s.plan_move(dict(request, slots=[['th1', 0., 0.]]))

    def test_not_configured(self):
        s = MotionService(FakeMoveAdapter(), [0.]*6)
        s.set_mode('moveit')
        with self.assertRaisesRegex(RuntimeError, 'not configured'):
            s.plan_move(REQUEST)


class JointWrapTests(unittest.TestCase):
    """An IK goal one pan turn away (e.g. 4.847 = -1.436 + 2pi) must never make the arm sweep around the base."""

    def test_wound_ik_goals_are_unwrapped_to_the_start(self):
        a = FakeMoveAdapter()
        a.wrap = [2*math.pi, 0., 0., -2*math.pi, 0., 0.]
        s = service(a)
        status = run(s, lambda: s.plan_move(dict(REQUEST, return_to_camera=True)))
        self.assertEqual(status['state'], 'planned', status['error'])
        for seg in s.plan_snapshot()['segments']:
            if seg['type'] == 'trajectory':
                q = np.asarray([p['positions'] for p in seg['trajectory_points']])
                self.assertLess(float(np.ptp(q, axis=0).max()), math.pi, seg['name'])
                self.assertLess(abs(seg['end_joints'][0]), 1.)   # pan = tool x, not x + 2pi
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'completed', status['error'])

    def test_ik_without_equivalent_in_the_pan_window_is_refused(self):
        a = FakeMoveAdapter()
        a.wrap = [2., 0., 0., 0., 0., 0.]   # pan beyond the window (and no 2pi-equivalent inside it)
        s = service(a)
        status = run(s, lambda: s.plan_move(REQUEST))
        self.assertEqual(status['state'], 'failed')
        self.assertIn('shoulder_pan_joint', status['error'])
        self.assertIn('no 2π-equivalent', status['error'])

    def test_long_transfer_is_refused_with_joint_and_travel(self):
        a = FakeMoveAdapter()
        original = a.plan

        def plan(target, start, guard):
            out = original(target, start, guard)
            if list(start['joints_rad']) != list(a.q):     # not the approach: the transfer detours around the base
                mid = list(start['joints_rad'])
                mid[0] += 4.
                out['trajectory_points'].insert(1, {'positions': mid})
            return out
        a.plan = plan
        s = service(a)
        status = run(s, lambda: s.plan_move(REQUEST))
        self.assertEqual(status['state'], 'failed')
        # max - min over the points: the 4 rad detour plus the pan change between the squares
        self.assertRegex(status['error'], r'orientation \+1: transfer: Joint sweep refused: shoulder_pan_joint would '
                                          r'travel 4\.03 rad \(231°, .*limit 2\.60 rad')
        self.assertEqual(a.executed, [])

    def test_guard_covers_concatenated_segments_and_execution(self):
        a = FakeMoveAdapter()
        parts = [a.result([0.]*6, [1.4]+[0.]*5), a.result([1.4]+[0.]*5, [2.8]+[0.]*5)]
        for part in parts:
            trajectory.check_joint_travel(part, 2.6)        # each part alone: 1.4 rad
        with self.assertRaisesRegex(RuntimeError, 'shoulder_pan_joint would travel 2.80 rad'):
            trajectory.check_joint_travel(a.concatenate(parts), 2.6)
        with self.assertRaisesRegex(RuntimeError, 'wrist_2_joint would travel 3.20 rad'):
            trajectory.check_joint_travel(a.result([0.]*6, [0., 0., 0., 0., 3.2, 0.]), 2.6)
        # Re-checked right before execution as well.
        s = service(a)
        run(s, lambda: s.plan_move(REQUEST))
        seg = [x for x in s.plan_data['segments'] if x['type'] == 'trajectory'][0]
        seg['trajectory_points'].insert(1, {'positions': [-3.]+seg['start_joints'][1:]})
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'failed')
        self.assertIn('Joint sweep refused', status['error'])
        self.assertEqual(a.executed, [])


class HeldPieceTests(unittest.TestCase):
    """A failure after the grasp leaves the piece in the gripper: no new piece move until the operator confirms."""

    def interrupted(self, after='transfer'):
        a = FakeMoveAdapter()
        s = service(a)
        run(s, lambda: s.plan_move(REQUEST))
        a.collide = after
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'failed')
        return a, s, status

    def test_failure_after_attach_blocks_moves_until_cleared(self):
        a, s, status = self.interrupted()
        self.assertEqual(status['held_piece'], {'piece_id': 'piece_e2', 'move': {'from': 'e2', 'to': 'e4'}})
        self.assertIn('carried_piece', a.attached)
        with self.assertRaisesRegex(RuntimeError, 'Piece still held: piece_e2 \\(e2→e4\\).*/clear-attached'):
            s.plan_move(REQUEST)
        with self.assertRaisesRegex(RuntimeError, 'Piece still held'):
            s.plan_point({'square': 'a1', 'occupied': [], 'T_base_board': board_pose().tolist()})
        self.assertIn('carried_piece', a.attached)       # refused before any scene change
        status = s.clear_attached()
        self.assertIsNone(status['held_piece'])
        self.assertNotIn('carried_piece', a.attached)
        a.collide = None
        a.q = [0., -1.5, 1.5, -1.5, -1.5, 0.]
        status = run(s, lambda: s.plan_move(REQUEST))
        self.assertEqual(status['state'], 'planned', status['error'])

    def test_completed_move_and_failure_before_the_grasp_hold_nothing(self):
        a = FakeMoveAdapter()
        s = service(a)
        run(s, lambda: s.plan_move(REQUEST))
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'completed', status['error'])
        self.assertIsNone(status['held_piece'])
        a2, s2, status = self.interrupted(after='descend_pick')
        self.assertIsNone(status['held_piece'])
        self.assertNotIn('carried_piece', a2.attached)

    def test_stop_right_after_the_grasp_still_records_it(self):
        # STOP arrives while the gripper closes on the piece: the verified grasp is still attached and recorded.
        a = FakeMoveAdapter()
        g = FakeGripper(40., 25.)
        s = service(a, g)
        run(s, lambda: s.plan_move(REQUEST))
        original = g.move

        def move(width_mm, force_n, guard=lambda: None):
            r = original(width_mm, force_n, guard)
            if width_mm < 25:
                s.stop()
            return r
        g.move = move
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'cancelled')
        self.assertEqual(a.executed, ['approach', 'descend_pick'])
        self.assertIn('carried_piece', a.attached)
        self.assertEqual(status['held_piece']['piece_id'], 'piece_e2')

    def test_chained_failure_in_second_part_names_its_piece(self):
        a = FakeMoveAdapter()
        s = service(a, thickness=.005, table=True)
        first = {'move': {'from': 'h8', 'to': 'th2'}, 'occupied': ['g7', 'h8', 'th1'],
                 'T_base_board': board_pose().tolist(), 'slots': SIDE}
        second = {'move': {'from': 'g7', 'to': 'h8'}, 'occupied': ['g7', 'th1', 'th2'], 'slots': SIDE}
        run(s, lambda: s.plan_move(dict(first, then=second)))
        seen = []
        validate = a.validate

        def second_transfer_collides(plan, guard):
            if 'transfer' in plan.get('parts', []):
                seen.append(plan['name'])
                if len(seen) == 2:
                    raise RuntimeError('Planned segment now in collision: carried_piece/obstacle')
            validate(plan, guard)
        a.validate = second_transfer_collides
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'failed')
        self.assertEqual(status['held_piece'], {'piece_id': 'piece_g7', 'move': {'from': 'g7', 'to': 'h8'}})
        self.assertIn('piece_th2', a.world)       # the first part completed

    def test_clear_refused_while_busy(self):
        a = FakeMoveAdapter()
        s = service(a)
        run(s, lambda: s.plan_move(REQUEST))
        a.slow = True
        s.execute(s.plan_id, True)
        with self.assertRaisesRegex(RuntimeError, 'in progress'):
            s.clear_attached()
        s.stop()
        run(s, lambda: None)


class ParallelOpenTest(unittest.TestCase):
    def test_failure_right_after_open_starts_waits_for_the_gripper(self):
        a = FakeMoveAdapter()
        g = FakeGripper(25., 25.)
        s = service(a, g)
        run(s, lambda: s.plan_move(REQUEST))
        done = threading.Event()
        original = g.move

        def slow_open(width_mm, force_n, guard=lambda: None):
            r = original(width_mm, force_n, guard)
            time.sleep(.3)
            done.set()
            return r
        g.move = slow_open
        guard = s.guard

        def failing_guard():
            if threading.current_thread() is s.worker and (s.progress or {}).get('segment') == 'approach':
                raise RuntimeError('Panel connection lost (poll lease expired)')
            guard()
        s.guard = failing_guard
        status = run(s, lambda: s.execute(s.plan_id, True))
        self.assertEqual(status['state'], 'failed')
        self.assertTrue(done.is_set(), 'worker ended while the gripper thread was still running')
        self.assertEqual(a.executed, [])


class ChainedConsistencyTest(unittest.TestCase):
    FIRST = {'move': {'from': 'h8', 'to': 'th2'}, 'occupied': ['g7', 'h8', 'th1'],
             'T_base_board': board_pose().tolist(), 'slots': SIDE}

    def plan(self, second, adapter=None):
        a = adapter or FakeMoveAdapter()
        s = service(a, thickness=.005, table=True)
        return a, run(s, lambda: s.plan_move(dict(self.FIRST, then=second)))

    def test_inconsistent_second_part_refused_at_planning(self):
        base = {'move': {'from': 'g7', 'to': 'h8'}, 'occupied': ['g7', 'th1', 'th2'], 'slots': SIDE}
        moved = dict(SIDE, th2=[SIDE['th2'][0]+.01, SIDE['th2'][1]])
        for second, message in ((dict(base, occupied=['g7', 'th1']), 'then: occupied places'),
                                (dict(base, slots=moved), 'then: side slot(s) th2 differ')):
            with self.subTest(message=message):
                a, status = self.plan(second)
                self.assertEqual(status['state'], 'failed')
                self.assertIn(message, status['error'])
                self.assertEqual(a.executed, [])

    def test_scene_replay_mismatch_refused_at_planning(self):
        # The first part's release leaves the piece elsewhere than the second part's start scene expects.
        a = FakeMoveAdapter()
        release = a.release_scene
        a.release_scene = lambda placed: release(dict(placed, xyz_m=[v+.001 for v in placed['xyz_m']]))
        second = {'move': {'from': 'g7', 'to': 'h8'}, 'occupied': ['g7', 'th1', 'th2'], 'slots': SIDE}
        a, status = self.plan(second, a)
        self.assertEqual(status['state'], 'failed')
        self.assertIn('then: the scene after the first move differs from the planned start of the second move',
                      status['error'])
        self.assertIn('piece_h8', a.world)        # first part's scene restored


class PlanPointSlotsTest(unittest.TestCase):
    def test_graveyard_pieces_stay_obstacles_and_board_must_be_up(self):
        a, g = FakeMoveAdapter(), FakeGripper(40., None)
        s = service(a, g, thickness=.005, table=True)
        request = {'square': 'e4', 'occupied': ['d2', 'th1'], 'slots': SIDE, 'height_m': .003, 'dwell_s': 0.,
                   'T_base_board': board_pose().tolist()}
        status = run(s, lambda: s.plan_point(request))
        self.assertEqual(status['state'], 'planned', status['error'])
        self.assertIn('piece_th1', a.world)
        self.assertIn('piece_d2', a.world)
        upside = board_pose()
        upside[:3, :3] = np.diag([1, -1, -1])
        for bad, message in ((dict(request, T_base_board=upside.tolist()), 'not up'),
                             (dict(request, occupied=['d2', 'tx9']), 'Invalid square'),
                             (dict(request, slots=[['th1', 0., 0.]]), 'slots must map'),
                             (dict(request, slots={'th1': [.1, .1]}), 'too close to the board')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                s.plan_point(bad)


class GripperRetryTest(unittest.TestCase):
    """Open/release retries inside the asymmetric window [target − 1, target + 3] mm."""

    def test_asymmetric_window(self):
        # 34.5 mm target, 33.24 reached (-1.26) → open further; 36.14 (+1.64) is accepted.
        self.assertAlmostEqual(next_gripper_command(34.5, 35.9, 33.24, free=True), 37.5)  # 35.9+1.76, capped at target+3
        self.assertIsNone(next_gripper_command(34.5, 36.5, 36.14, free=True))
        self.assertIsNone(next_gripper_command(34.5, 36.5, 37.5, free=False))   # +3.0: accepted
        self.assertIsNone(next_gripper_command(34.5, 35.0, 33.5, free=False))   # -1.0: accepted

    def test_release_never_closes_and_limits_hold(self):
        self.assertIsNone(next_gripper_command(28.5, 30., 32.0, free=False))    # too wide, but never close on a release
        self.assertEqual(next_gripper_command(28.5, 31.4, 20., free=False), 31.5)  # capped at target + 3
        self.assertEqual(next_gripper_command(28.5, 32., 40., free=True), 25.5)    # open: close back, floor target - 3
        self.assertAlmostEqual(next_gripper_command(28.5, 32., 33., free=True), 28.5)


class GripperWidthBiasTest(unittest.TestCase):
    """Direction-dependent rg_grip shortfall: the command is shifted, the check stays at the target."""

    def test_direction_and_limits(self):
        bias = parse_width_bias('1.4,0.4')
        self.assertEqual(bias, (1.4, 0.4))
        self.assertAlmostEqual(gripper_command_width(28.5, 72.4, bias), 29.9)
        self.assertAlmostEqual(gripper_command_width(28.5, 13.9, bias), 28.9)
        self.assertEqual(gripper_command_width(99.5, 100., bias), 100.)
        self.assertEqual(parse_width_bias(''), (0., 0.))
        for bad in ('1.4', '5,0', 'x,1', '-1,0', 'nan,0'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_width_bias(bad)

    def test_example_shortfalls_pass_the_1_mm_check(self):
        # Example RG2 shortfalls (mm, reached − commanded) when closing onto and opening to a target, 10 N.
        bias = parse_width_bias('1.4,0.4')
        closing = [-1.83, -1.60, -1.36, -1.22, -1.09, -0.86]
        opening = [-0.86, -0.68, -0.46, -0.35, -0.23, 0.23]
        for err in closing:
            self.assertLessEqual(abs(gripper_command_width(31., 60., bias)+err-31.), 1.)
        for err in opening:
            self.assertLessEqual(abs(gripper_command_width(31., 14., bias)+err-31.), 1.)


if __name__ == '__main__':
    unittest.main()
