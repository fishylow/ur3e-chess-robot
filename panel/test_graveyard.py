"""Graveyard slots for captured pieces (graveyard.py) and their use in the session's bridge requests."""
import copy
import json
import tempfile
import unittest

import numpy as np

import backend  # first: puts vision/ on sys.path
from configuration import EXAMPLE_CONFIG, read_config
import graveyard
import moves
from test_board_touch import LAB_POSE  # vision/: an accepted touch fit, the robot base facing rank 8

CONFIG = read_config(EXAMPLE_CONFIG)


class LayoutTests(unittest.TestCase):
    """Board frame: a1 outer corner, +x a→h, +y 1→8."""
    def test_default_layout_h_side(self):
        # 70 mm to the first column, 60 mm column pitch, ranks 10/8/6 (room for open fingers).
        slots = graveyard.layout(square_mm=46.)
        self.assertEqual(len(slots), 9)
        names = [n for n, _ in slots]
        self.assertEqual(names[:4], ['th1_10', 'th1_8', 'th1_6', 'th2_10'])
        xy = dict(slots)
        np.testing.assert_allclose(xy['th1_8'], [.368+.070, .345])
        np.testing.assert_allclose(xy['th1_10'], [.368+.070, .437])
        np.testing.assert_allclose(xy['th3_6'], [.368+.070+.120, .253])

    def test_default_matches_example_config(self):
        self.assertEqual(graveyard.layout(square_mm=46.), graveyard.layout(CONFIG['graveyard'], 46.))

    def test_a_side_and_settings(self):
        slots = graveyard.layout({'side': 'a', 'columns': 2, 'ranks': [8, 7]}, 46.)
        self.assertEqual([n for n, _ in slots], ['ta1_8', 'ta1_7', 'ta2_8', 'ta2_7'])
        np.testing.assert_allclose(dict(slots)['ta2_7'], [-.070-.060, .299])
        for bad in ({'side': 'b'}, {'columns': 0}, {'columns': 2.}, {'first_column_mm': 40.},
                    {'first_column_mm': float('nan')}, {'ranks': []}, {'ranks': [8, 8]}, {'ranks': [11]}, {'ranks': [0]},
                    {'column_pitch_mm': 30.}):
            with self.assertRaises(ValueError):
                graveyard.layout(bad, 46.)

    def test_unknown_key_rejected(self):
        # A misspelt key must not silently fall back to the default (e.g. first_colum_mm → 70 mm).
        for bad in ({'first_colum_mm': 90.}, {'pitch_mm': 60.}, {'rank': [10]}):
            with self.assertRaisesRegex(ValueError, 'Unknown \\[graveyard\\] key'):
                graveyard.layout(bad, 46.)

    def test_reach_filter(self):
        # Board 1 m away from the base: every slot is beyond the far limit; a centred board keeps them.
        far = np.eye(4)
        far[:3, 3] = [-.184, -1., 0.]
        self.assertEqual(graveyard.layout(None, 46., far, (190., 540.)), [])
        near = np.eye(4)
        near[:3, 3] = [-.184, -.53, 0.]
        self.assertEqual(len(graveyard.layout(None, 46., near, (190., 540.))), 9)

    def test_nearest_slot_first(self):
        slots = graveyard.layout(None, 46.)
        first = lambda source: [n for n, _ in graveyard.order_slots(slots, source, 46.)[:2]]
        self.assertEqual(first('e8'), ['th1_8', 'th1_10'])  # tie with th1_6: layout order
        self.assertEqual(first('d1'), ['th1_6', 'th2_6'])
        self.assertEqual(first('g5'), ['th1_6', 'th1_8'])
        rest = [s for s in slots if s[0] != 'th1_8']
        self.assertEqual(graveyard.order_slots(rest, 'b8', 46.)[0][0], 'th1_10')
        far = graveyard.layout({'ranks': [8, 7, 6, 5, 4, 3]}, 46.)
        self.assertEqual([n for n, _ in graveyard.order_slots(far, 'd1', 46.)[:2]], ['th1_3', 'th1_4'])


class GraveyardSessionTests(unittest.TestCase):
    """The robot puts a captured piece on a side slot; later moves keep it as an obstacle."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.session = backend.Session(copy.deepcopy(CONFIG), runs=self.temp.name)
        self.session.config['geometry'] = dict(self.session.config.get('geometry', {}), square_mm=46.)
        self.session.config.pop('graveyard', None)
        self.session.board_touch = {'T_base_board': np.asarray(LAB_POSE).tolist(), 'source': 'test',
                                    'residuals_m': {}}
        self.session.match = {'match_id': 'test'}
        for m in ('e2e4', 'd7d5'):
            self.session.board.push_uci(m)
        self.session.positions = {'12': 'e4', '27': 'd5'}

    def test_capture_goes_to_slot_then_counts_as_obstacle(self):
        s = self.session
        plan = moves.robot_steps(s.board, 'e4d5')
        slot, xy = s.free_slots('d5')[0]
        self.assertEqual(slot, 'th1_6')
        occupied = sorted(set(plan['steps'][0]['occupied']) | {'d5'})
        first = s.move_request('d5', slot, ' '.join(occupied), 'any', target_xy=xy)
        self.assertEqual(first['move'], {'from': 'd5', 'to': 'th1_6'})
        self.assertEqual(first['slots'], {'th1_6': xy})
        self.assertNotIn('th1_6', first['occupied'])
        self.assertEqual(len(first['occupied']), 32)
        s.to_graveyard(slot, xy, plan['remove'], 'e4d5')
        self.assertEqual(s.graveyard['th1_6']['id'], '27')
        self.assertEqual(s.graveyard['th1_6']['symbol'], '♟')
        self.assertTrue(list(s.path.glob('*-graveyard/graveyard.json')))
        second = s.move_request('e4', 'd5', ' '.join(plan['steps'][0]['occupied']), 'any')
        self.assertIn('th1_6', second['occupied'])
        self.assertEqual(len(second['occupied']), 32)
        self.assertEqual(second['slots'], {'th1_6': xy})
        self.assertEqual(s.free_slots()[0][0], 'th1_10')  # without a source: layout order
        self.assertEqual([n for n, _ in s.free_slots('e8')[:2]], ['th1_8', 'th1_10'])
        self.assertEqual(s.free_slots('a1')[0][0], 'th1_8')  # th1_6 taken
        with self.assertRaisesRegex(ValueError, 'not a free graveyard slot'):
            s.move_request('e4', 'th1_6', 'e4', target_xy=xy)
        with self.assertRaisesRegex(ValueError, 'not a free graveyard slot'):
            s.move_request('e4', 'tx9_9', 'e4', target_xy=[-.1, .1])
        with self.assertRaisesRegex(ValueError, 'is taken'):
            s.to_graveyard(slot, xy, plan['remove'], 'e4d5')
        s.save_state(s.folder('move'))
        state = json.loads(next(s.path.glob('*-move/panel-state.json')).read_text(encoding='utf-8'))
        self.assertEqual(list(state['graveyard']), ['th1_6'])

    def test_board_test_request_keeps_graveyard_pieces_as_obstacles(self):
        # /plan-point accepts the same `slots` as /plan-move.
        s = self.session
        request = s.point_request('h1', .003, 8.)
        self.assertEqual(request['occupied'], ['d5', 'e4'])
        self.assertNotIn('slots', request)
        slot, xy = s.free_slots('d5')[0]
        s.to_graveyard(slot, xy, {'square': 'd5', 'piece': 'black pawn', 'symbol': '♟'}, 'e4d5')
        request = s.point_request('h1', .003, 8.)
        self.assertEqual(request['slots'], {slot: xy})
        self.assertIn(slot, request['occupied'])
        with self.assertRaisesRegex(ValueError, 'e4'):
            s.point_request('e5', .003, 8.)  # neighbours occupied in the match
        s.match = None
        with self.assertRaisesRegex(ValueError, 'Confirm'):
            s.point_request('h1', .003, 8.)
        self.assertEqual(len(s.point_request('d4', .003, 8., clear_confirmed=True)['occupied']), 55+1)

    def test_no_slot_left_and_no_touch(self):
        s = self.session
        remove = {'square': 'd5', 'piece': 'black pawn', 'symbol': '♟'}
        for name, xy in s.graveyard_layout():
            s.to_graveyard(name, xy, remove, 'e4d5')
        with self.assertRaisesRegex(ValueError, 'No free graveyard slot'):
            s.free_slots()
        s.board_touch = None
        with self.assertRaisesRegex(ValueError, 'board touch'):
            s.graveyard_layout()


if __name__ == '__main__':
    unittest.main()
