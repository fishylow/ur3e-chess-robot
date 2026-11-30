"""Chess-symbol inserts instead of ArUco IDs, on a recorded starting-position frame of the robot camera."""
import copy
import tempfile
import unittest

import numpy as np

import backend  # first: puts vision/ on sys.path
from configuration import EXAMPLE_CONFIG, read_config
from homography import project
from match_tracker import assign_symbol_ids, square_xy

FRAME = backend.ROOT/'tests/fixtures/symbol_start_frame.png'
CONFIG = read_config(EXAMPLE_CONFIG)


@unittest.skipUnless(FRAME.exists(), 'symbol frame missing')
class SymbolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.session = backend.Session(config=dict(CONFIG, vision={'pieces': 'symbols', 'insert_px': 34.4}),
                                       runs=self.temp.name)
        self.session.import_image(FRAME)
        self.result = self.session.detect(False)

    def tearDown(self):
        self.temp.cleanup()

    def test_starting_position_all_types(self):
        match = self.session.start_match('bottom', True)
        self.assertEqual(match['symbol_type_mismatches'], [])
        self.assertLess(match['bootstrap_max_error_squares'], .2)

    def test_unchanged_frame_and_simulated_e2e4(self):
        match = self.session.start_match('bottom', True)
        h = np.asarray(match['H_reference_top_to_image'], float)
        e2 = project([square_xy('e2')], h)[0]
        e4 = project([square_xy('e4')], h)[0]
        # the same frame again: no move
        self.session.import_image(FRAME)
        self.session.detect(False)
        self.assertEqual(self.session.observe()['status'], 'no_observed_move')
        # move the e2 pawn's glyph to e4 in the detection result
        self.session.import_image(FRAME)
        result = self.session.detect(False)
        k = min(range(len(result['pieces'])), key=lambda i: np.linalg.norm(np.subtract(result['pieces'][i]['marker_centre_px'], e2)))
        p = result['pieces'][k]
        self.assertEqual((p['color'], p['type']), ('white', 'pawn'))
        d = e4-np.asarray(p['marker_centre_px'])
        p['marker_centre_px'] = (np.asarray(p['marker_centre_px'])+d).tolist()
        p['corners_px'] = (np.asarray(p['corners_px'])+d).tolist()
        observed = self.session.observe()
        self.assertIn(observed['status'], backend.ACCEPTED)
        self.assertEqual(observed['report']['move']['uci'], 'e2e4')

    def test_assignment_keeps_ids_and_drops_off_board(self):
        match = self.session.start_match('bottom', True)
        result = copy.deepcopy(self.result)
        expected = {i: m['start_square'] for i, m in match['id_mapping'].items()}
        assigned = assign_symbol_ids(result, match, expected)
        self.assertEqual(len(assigned['pieces']), 32)
        self.assertEqual(len({p['id'] for p in assigned['pieces']}), 32)
        self.assertGreaterEqual(assigned['symbol_unassigned'], 0)

    def _moved_result(self, match, src, dst):
        h = np.asarray(match['H_reference_top_to_image'], float)
        a, b = project([square_xy(src)], h)[0], project([square_xy(dst)], h)[0]
        self.session.import_image(FRAME)
        result = self.session.detect(False)
        k = min(range(len(result['pieces'])), key=lambda i: np.linalg.norm(np.subtract(result['pieces'][i]['marker_centre_px'], a)))
        d = b-np.asarray(result['pieces'][k]['marker_centre_px'])
        result['pieces'][k]['marker_centre_px'] = (np.asarray(result['pieces'][k]['marker_centre_px'])+d).tolist()
        result['pieces'][k]['corners_px'] = (np.asarray(result['pieces'][k]['corners_px'])+d).tolist()
        return result

    def test_robot_move_committed_from_execution_then_photo_agrees(self):
        # The robot's move is committed from its execution; the later photo shows no new move.
        match = self.session.start_match('bottom', True)
        self.session.commit_robot_move('e2e4')
        self.assertEqual(self.session.board.peek().uci(), 'e2e4')
        self._moved_result(match, 'e2', 'e4')
        self.assertEqual(self.session.peek_result(self.session.detected())['status'], 'no_observed_move')
        self.assertEqual(self.session.observe()['status'], 'no_observed_move')
        # the advisor replays the history including the executed robot move
        from stockfish_advisor import replay
        board, _, blockers = replay(self.session.match, self.session.sequence())
        self.assertEqual([m.uci() for m in board.move_stack], ['e2e4'])
        self.assertEqual(blockers, [])

    def test_one_missing_piece_without_move_does_not_lock(self):
        self.session.start_match('bottom', True)
        self.session.import_image(FRAME)
        result = self.session.detect(False)
        del result['pieces'][5]
        self.assertEqual(self.session.observe()['status'], 'no_observed_move')
        self.assertIsNone(self.session.blocker)

    def test_hidden_pieces_do_not_lock_the_match(self):
        self.session.start_match('bottom', True)
        self.session.import_image(FRAME)
        result = self.session.detect(False)
        del result['pieces'][:6]
        observed = self.session.observe()
        self.assertEqual(observed['status'], 'uncertain_observation')
        self.assertIsNone(self.session.blocker)


class PhantomTests(unittest.TestCase):
    """After 3. Qxd4 a persistent shadow "black pawn" between the rank-7/8 prisms (0.29 square off a centre) must not
    take the captured pawn's ID: off-centre unexpected glyphs are noise."""
    D = backend.ROOT/'tests/fixtures/phantom_capture'

    @unittest.skipUnless((backend.ROOT/'tests/fixtures/phantom_capture/result.json').exists(), 'fixture')
    def test_qxd4_recognised_despite_shadow_glyph(self):
        import json
        from match_tracker import locate, assess_move
        from stockfish_advisor import replay
        match = json.loads((self.D/'match.json').read_text())
        positions = json.loads((self.D/'panel-state.json').read_text())['positions']
        board, _, _ = replay(match, json.loads((self.D/'sequence.json').read_text()))
        result = assign_symbol_ids(json.loads((self.D/'result.json').read_text()), match, positions)
        move, _ = assess_move(board.copy(), positions, locate(result, match, positions, match['match_id']))
        self.assertEqual((move['status'], move['uci']), ('legal_move', 'd1d4'))
