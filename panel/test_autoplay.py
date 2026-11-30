"""Automatic game controller (autoplay.py) with an in-memory bridge and recorded recognition results: no Tk, no
robot, no camera, no Stockfish."""
import copy
import json
import tempfile
import unittest
from unittest.mock import patch

import chess
import numpy as np

import backend  # first: puts vision/ on sys.path
from autoplay import GameController
from configuration import EXAMPLE_CONFIG, read_config
import moves
from motion_client import MotionClient
from test_board_touch import LAB_POSE  # vision/: an accepted touch fit, the robot base facing rank 8
from watcher import MoveWatcher

CONFIG = read_config(EXAMPLE_CONFIG)
PHOTOS = backend.ROOT/'tests/fixtures/start_position_photos'
FOOLS_MATE = 'rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3'
PROTECTIVE = {'ok': False, 'safety_mode': 3, 'safety_name': 'PROTECTIVE_STOP', 'robot_mode': 7,
              'text': 'PROTECTIVE STOP – check the arm and the pieces, then unlock on the pendant · RUNNING'}
READBACK = 'Six-joint target readback failed after transfer (0.002 rad)'


class FakeBridge(MotionClient):
    """In-memory MoveIt bridge with the HTTP answers of motion_bridge/README.md. A plan is 'planned' at once (or
    'failed' with the next queued error); an execution is 'executing' and ends on the next /status poll."""
    def __init__(self):
        super().__init__({})
        self.calls = []
        self.plan_errors = []        # errors for the next plans (None: success)
        self.execute_error = None    # error of the next execution
        self.on_execute = None       # hook while the arm "moves" (e.g. the operator presses STOP)
        self.state = {'state': 'idle', 'mode': 'direct', 'target_joints_rad': [0.]*6, 'error': None}
        self.finish = None
        self.counter = 0

    def request(self, endpoint, body=None):
        self.calls.append((endpoint, copy.deepcopy(body)))
        if endpoint == '/mode':
            self.state['mode'] = body['mode']
        elif endpoint == '/joint-state':
            return {'joints_rad': [0.]*6, 'stationary': True}
        elif endpoint == '/status':
            if self.state['state'] == 'executing':
                self.state.update(self.finish)
        elif endpoint in ('/plan-camera', '/plan-move', '/plan-point'):
            self.counter += 1
            error = self.plan_errors.pop(0) if self.plan_errors else None
            self.state.update(state='failed' if error else 'planned', plan_id=f'p{self.counter}', error=error)
        elif endpoint == '/execute':
            if body.get('plan_id') != self.state.get('plan_id') or body.get('confirmed') is not True:
                raise RuntimeError('Current plan ID and one-operation confirmation required')
            if self.on_execute:
                self.on_execute()
            error, self.execute_error = self.execute_error, None
            self.finish = {'state': 'failed', 'error': error} if error else {'state': 'completed', 'error': None}
            self.state['state'] = 'executing'
        elif endpoint == '/stop':
            self.state.update(state='cancelled', error='STOP')
        else:
            raise AssertionError(f'unexpected endpoint {endpoint}')
        return dict(self.state)

    def endpoints(self):
        return [endpoint for endpoint, _ in self.calls]

    def bodies(self, endpoint):
        return [body for e, body in self.calls if e == endpoint]


def show(session, number):
    """A recorded recognition result as the current saved image (instead of a camera capture)."""
    path = PHOTOS/f'IMG_{number}/result.json'
    result = json.loads(path.read_text(encoding='utf-8'))
    folder = session.folder('test-frame')
    session.current = {'source': folder/'input.jpg', 'folder': folder, 'result': result, 'result_path': path,
                       'image': np.zeros((20, 20, 3), np.uint8)}
    return result


class ControllerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        patcher = patch('motion_client.POLL_S', 0.)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.session = backend.Session(copy.deepcopy(CONFIG), runs=temp.name)
        self.session.board_touch = {'T_base_board': np.asarray(LAB_POSE).tolist(), 'source': 'test',
                                    'residuals_m': {}}
        self.bridge = FakeBridge()
        self.stops, self.offs, self.modes, self.safety = [], [], [], None
        self.game = GameController(self.session, self.bridge, hardware_stop=lambda: self.stops.append('dashboard'),
                                   safety=lambda wait=0.: self.safety, on_mode=self.modes.append,
                                   on_off=lambda text, disarmed: self.offs.append((text, disarmed)),
                                   sleep=lambda seconds: None)
        self.photos = []   # frame numbers the camera "shows" next
        self.game.photo = lambda grid=False: show(self.session, self.photos.pop(0))
        self.game.armed.set()

    def suggest(self, uci):
        return patch.object(self.session, 'suggestion', return_value={'recommendation': {'uci': uci}})

    def start(self, robot_color):
        show(self.session, 1339)
        return self.session.start_match('bottom', True, robot_color)

    def test_human_move_then_robot_move_is_planned_executed_and_committed(self):
        self.start('black')
        s = self.session
        self.photos = [1342]
        self.assertIn(self.game.human_turn()['status'], backend.ACCEPTED)  # 1. e4
        self.assertTrue(s.robot_to_move())
        self.photos = [1343]  # the cross-check photo after the robot's move
        with self.suggest('d7d6'):
            done = self.game.robot_turn('axis', True)
        self.assertEqual([m.uci() for m in s.board.move_stack], ['e2e4', 'd7d6'])
        self.assertEqual(done['steps_done'], ['d7→d6'])
        self.assertIn('the photo confirms it', done['check'])
        [plan] = self.bridge.bodies('/plan-move')
        self.assertEqual(plan['move'], {'from': 'd7', 'to': 'd6'})
        self.assertEqual(len(plan['occupied']), 32)
        self.assertTrue(plan['return_to_camera'])
        self.assertEqual(self.bridge.bodies('/execute'), [{'plan_id': self.bridge.state['plan_id'], 'confirmed': True}])
        self.assertEqual(self.modes[-1], 'moveit')
        self.assertEqual(s.reports[-1]['source'], 'robot_execution')
        self.assertIsNone(s.blocker)
        self.assertEqual(self.stops, [])
        # The camera view was already reached: no camera plan.
        self.assertNotIn('/plan-camera', self.bridge.endpoints())

    def test_camera_view_is_planned_and_executed_when_the_arm_is_elsewhere(self):
        self.bridge.state['target_joints_rad'] = [1.]*6
        self.photos = [1339]
        self.game.camera_capture()
        self.assertEqual([e for e in self.bridge.endpoints() if e.startswith(('/plan', '/execute'))],
                         ['/plan-camera', '/execute'])

    def test_capture_goes_to_the_graveyard_in_one_chained_plan(self):
        s = self.session
        self.start('white')
        for uci in ('e2e4', 'd7d5'):
            s.commit_robot_move(uci)  # position without photos
        self.game.photo = lambda grid=False: {}
        with self.suggest('e4d5'), patch.object(s, 'peek_result', return_value={'status': 'no_observed_move'}):
            done = self.game.robot_turn('axis', True)
        [plan] = self.bridge.bodies('/plan-move')
        [slot] = s.graveyard
        self.assertEqual(plan['move'], {'from': 'd5', 'to': slot})
        self.assertIn(slot, plan['slots'])
        self.assertEqual(plan['then']['move'], {'from': 'e4', 'to': 'd5'})
        self.assertIn(slot, plan['then']['occupied'])
        self.assertTrue(plan['then']['return_to_camera'])
        self.assertNotIn('T_base_board', plan['then'])
        self.assertEqual(len(self.bridge.bodies('/execute')), 1)
        self.assertEqual(done['steps_done'], [f'd5→{slot} (graveyard)', 'e4→d5'])
        self.assertEqual(s.board.peek().uci(), 'e4d5')
        self.assertEqual(s.graveyard[slot]['square'], 'd5')
        self.assertIsNone(self.game.pending)
        self.assertIsNone(s.blocker)

    def test_capture_falls_back_to_two_plans(self):
        s = self.session
        self.start('white')
        for uci in ('e2e4', 'd7d5'):
            s.commit_robot_move(uci)
        self.bridge.plan_errors = ['then: orientation +1: transfer: MoveIt failed: 99999']
        self.game.photo = lambda grid=False: {}
        with self.suggest('e4d5'), patch.object(s, 'peek_result', return_value={'status': 'no_observed_move'}):
            done = self.game.robot_turn('axis', True)
        plans = self.bridge.bodies('/plan-move')
        self.assertEqual(len(plans), 3)
        self.assertIn('then', plans[0])
        [slot] = s.graveyard
        self.assertEqual([p['move'] for p in plans[1:]], [{'from': 'd5', 'to': slot}, {'from': 'e4', 'to': 'd5'}])
        self.assertEqual(done['steps_done'], [f'd5→{slot} (graveyard)', 'e4→d5'])
        self.assertEqual(s.board.peek().uci(), 'e4d5')

    def test_capture_without_graveyard_waits_for_the_operator(self):
        s = self.session
        self.start('white')
        for uci in ('e2e4', 'd7d5'):
            s.commit_robot_move(uci)
        with self.suggest('e4d5'):
            result = self.game.robot_turn('axis', use_graveyard=False)
        self.assertEqual(result['need_remove']['remove']['square'], 'd5')
        self.assertIs(self.game.pending, result['need_remove'])
        self.assertNotIn('/plan-move', self.bridge.endpoints())
        # While the capture waits, automatic play does not start another step.
        self.game.auto.set()
        self.assertFalse(self.game.ready(busy=False))

    def test_stop_during_the_execution_stops_the_robot_and_blocks(self):
        s = self.session
        self.start('white')
        self.bridge.on_execute = self.game.cancel.set  # the operator presses STOP while the arm moves
        with self.suggest('e2e4'), self.assertRaisesRegex(RuntimeError, 'STOP.*BLOCKER'):
            self.game.robot_turn('axis', True)
        self.assertEqual(s.blocker['reason'], 'robot_execution_failed')
        self.assertEqual(s.board.fen(), chess.STARTING_FEN)  # nothing committed
        self.assertIn('/stop', self.bridge.endpoints())
        self.assertEqual(self.stops, ['dashboard'])
        # Until a new operator action clears the token, nothing more is sent.
        sent = len(self.bridge.calls)
        with self.assertRaisesRegex(RuntimeError, 'STOP'):
            self.game.robot_turn('axis', True)
        with self.assertRaisesRegex(RuntimeError, 'STOP'):
            self.game.plan('/plan-camera', {})
        self.assertEqual(len(self.bridge.calls), sent)

    def test_execution_failure_sets_a_blocker_and_names_the_safety_stop(self):
        s = self.session
        self.start('white')
        self.safety = PROTECTIVE
        self.bridge.execute_error = READBACK
        with self.suggest('e2e4'), self.assertRaisesRegex(RuntimeError, 'PROTECTIVE STOP.*Six-joint.*BLOCKER'):
            self.game.robot_turn('axis', True)
        blocker = s.blocker
        self.assertEqual((blocker['reason'], blocker['uci']), ('robot_execution_failed', 'e2e4'))
        self.assertEqual(blocker['safety']['safety_mode'], 3)
        self.assertEqual(self.stops, ['dashboard'])
        self.assertIn('/stop', self.bridge.endpoints())
        self.assertEqual(s.board.fen(), chess.STARTING_FEN)
        with self.suggest('e2e4'), self.assertRaisesRegex(ValueError, 'Blocked'):
            self.game.robot_turn('axis', True)

    def test_refused_execute_moves_nothing_and_sets_no_blocker(self):
        with self.assertRaisesRegex(RuntimeError, 'Current plan ID'):
            self.game.execute('p-unknown')
        self.assertIsNone(self.session.blocker)
        self.assertEqual(self.stops, [])

    def test_interrupted_castling_sets_a_blocker_even_when_planning_fails(self):
        s = self.session
        board = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        s.board, s.match = board, {'match_id': 'm1', 'robot_color': 'white'}
        plan = moves.robot_steps(board, 'e1g1')
        with patch.object(s, 'move_request', return_value={}), \
             patch.object(self.game, 'plan_move', side_effect=[{'plan_id': 'king'}, ValueError('rook: MoveIt failed')]), \
             patch.object(self.game, 'execute') as execute:
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                self.game._robot_move(plan, 'axis')
        execute.assert_called_once_with('king', 'e1g1')
        self.assertEqual(s.blocker['reason'], 'robot_execution_failed')
        self.assertEqual(s.board.fen(), board.fen())  # nothing committed

    def test_attached_piece_refusal_gets_a_hint(self):
        self.bridge.plan_errors = ['Piece d5 is still attached to the gripper; planning refused']
        with self.assertRaisesRegex(RuntimeError, 'Clear attached piece'):
            self.game.plan('/plan-move', {})

    def test_only_approach_failures_are_planned_again(self):
        approach = 'orientation +1: approach: MoveIt failed: 99999; orientation -1: approach: MoveIt failed: 99999'
        self.bridge.plan_errors = [approach, None]
        self.assertEqual(self.game.plan_move({})['state'], 'planned')
        self.assertEqual(len(self.bridge.bodies('/plan-move')), 2)
        self.bridge.plan_errors = [approach + '; orientation +1: transfer: no path']
        with self.assertRaisesRegex(RuntimeError, 'transfer'):
            self.game.plan_move({})
        self.assertEqual(len(self.bridge.bodies('/plan-move')), 3)
        self.bridge.plan_errors = [approach]*3
        with self.assertRaisesRegex(RuntimeError, 'approach'):
            self.game.plan_move({})
        self.assertEqual(len(self.bridge.bodies('/plan-move')), 6)

    def test_robot_moves_need_arming(self):
        self.start('white')
        self.game.armed.clear()
        with self.suggest('e2e4'), self.assertRaisesRegex(ValueError, 'Real execution enabled'):
            self.game.robot_turn()
        self.assertEqual(self.bridge.calls, [])

    def test_game_over_switches_automatic_play_off(self):
        s = self.session
        s.match, s.board = {'match_id': 'm1', 'robot_color': 'white'}, chess.Board(FOOLS_MATE)
        self.game.auto.set()
        self.assertIsNone(self.game.next_step(busy=False))
        self.assertFalse(self.game.auto.is_set())
        self.assertFalse(self.game.armed.is_set())
        self.assertIn('Game over', self.offs[-1][0])
        self.assertTrue(self.offs[-1][1])
        self.game.armed.set()
        self.assertEqual(self.game.robot_turn()['game_over'], '0-1')
        self.assertEqual(self.bridge.calls, [])

    def test_next_step_robot_or_watch(self):
        s = self.session
        s.match = {'match_id': 'm1', 'robot_color': 'white'}
        self.assertIsNone(self.game.next_step(busy=False))  # automatic play off
        self.game.auto.set()
        self.assertEqual(self.game.next_step(busy=False), 'robot')
        self.assertIsNone(self.game.next_step(busy=True))
        s.board.push_uci('e2e4')
        self.assertEqual(self.game.next_step(busy=False), 'watch')
        s.blocker = {'reason': 'illegal_move'}
        self.assertIsNone(self.game.next_step(busy=False))


class WatcherTests(unittest.TestCase):
    def test_two_different_frames_confirm_the_move(self):
        watcher = MoveWatcher()
        seen = {'status': 'legal_move', 'uci': 'e2e4', 'san': 'e4', 'frame': 7, 'warnings': ['reference shift']}
        self.assertFalse(watcher.feed(dict(seen))[0])
        confirmed, text = watcher.feed(dict(seen))  # the same camera frame again
        self.assertFalse(confirmed)
        self.assertIn('reference shift', text)
        confirmed, text = watcher.feed(dict(seen, frame=None))  # no frame number: cannot confirm
        self.assertFalse(confirmed)
        self.assertIn('My move done', text)
        self.assertFalse(watcher.feed(dict(seen, frame=8))[0])
        self.assertTrue(watcher.feed(dict(seen, frame=9))[0])
        self.assertIsNone(watcher.seen)

    def test_partial_observation_or_another_move_starts_again(self):
        watcher = MoveWatcher()
        seen = {'status': 'legal_move', 'uci': 'e2e4', 'san': 'e4', 'frame': 1}
        watcher.feed(seen)
        confirmed, text = watcher.feed({'status': 'legal_move_partial_observation', 'frame': 2})
        self.assertFalse(confirmed)
        self.assertIn('not every piece', text)
        self.assertFalse(watcher.feed(dict(seen, frame=3))[0])
        self.assertFalse(watcher.feed(dict(seen, uci='d2d4', san='d4', frame=4))[0])
        self.assertTrue(watcher.feed(dict(seen, uci='d2d4', san='d4', frame=5))[0])


if __name__ == '__main__':
    unittest.main()
