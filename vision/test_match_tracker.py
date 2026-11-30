import copy
import unittest
from pathlib import Path

import chess
import numpy as np

from homography import project
from io_utils import read_json
from match_tracker import create_match, locate, assess_move, square_xy, commit_reference

FIXTURES = Path(__file__).resolve().parents[1]/'tests/fixtures'
PHOTOS = FIXTURES/'start_position_photos'
LAB = FIXTURES/'lab_session_2026-10-26'


def starting_result():
    pieces = []
    for i, (row, col) in enumerate((r, c) for r in (0, 1, 6, 7) for c in range(8)):
        x, y = 100+80*(col+.5), 100+80*(row+.5)
        pieces.append({'id': i+1, 'marker_centre_px': [x, y],
                       'corners_px': [[x-8, y-8], [x+8, y-8], [x+8, y+8], [x-8, y+8]],
                       'duplicate_id': False})
    return {'pieces': pieces, 'board': {'status': 'board_not_found'}}


class MatchTests(unittest.TestCase):
    def test_recorded_photo_observations_preserve_previous_sequence(self):
        match = create_match(read_json(PHOTOS/'IMG_1339/result.json'), 'photo-regression', 'bottom')
        positions = {i: p['start_square'] for i, p in match['id_mapping'].items()}
        for n in range(1336, 1342):
            obs = locate(read_json(PHOTOS/f'IMG_{n}/result.json'), match, positions, match['match_id'])
            self.assertEqual(obs['status'], 'positions_observed', n)
            self.assertTrue(all(positions[i] == sq for i, sq in obs['positions'].items()))
        board = chess.Board()
        for n, status in [(1342, 'legal_move_partial_observation'), (1343, 'legal_move'), (1344, 'illegal_move')]:
            obs = locate(read_json(PHOTOS/f'IMG_{n}/result.json'), match, positions, match['match_id'])
            result, positions = assess_move(board, positions, obs)
            commit_reference(match, obs, result)
            self.assertEqual(result['status'], status, n)
        self.assertEqual([m.uci() for m in board.move_stack], ['e2e4', 'd7d6'])

    def setUp(self):
        self.result = starting_result()
        self.match = create_match(self.result, 'test-one', 'bottom')
        self.expected = {i: p['start_square'] for i, p in self.match['id_mapping'].items()}

    def test_bootstrap_and_match_isolation(self):
        self.assertEqual(len(self.expected), 32)
        self.assertEqual(self.match['id_mapping']['29'], {'start_square': 'e1', 'type': 'king', 'color': 'white'})
        with self.assertRaises(ValueError):
            locate(self.result, self.match, self.expected, 'another-match')
        with self.assertRaises(ValueError):
            create_match({'pieces': self.result['pieces'][:-1]}, 'test', 'bottom')

    def test_camera_transform_and_one_moved_piece(self):
        # All points undergo a camera transformation, one pawn additionally moves.
        h = np.array([[90., 10., 200.], [4., 70., 90.], [.01, .02, 1.]])
        positions = self.expected.copy()
        pawn = next(i for i, square in positions.items() if square == 'e2')
        positions[pawn] = 'e4'
        pieces = []
        for i, sq in positions.items():
            x, y = project([square_xy(sq)], h)[0]
            pieces.append({'id': int(i), 'marker_centre_px': [x, y],
                           'corners_px': [[x-8, y-8], [x+8, y-8], [x+8, y+8], [x-8, y+8]]})
        obs = locate({'pieces': pieces, 'board': {'status': 'board_not_found'}}, self.match, self.expected, 'test-one')
        self.assertEqual(obs['status'], 'positions_observed')
        self.assertEqual(obs['positions'], positions)

    def test_legal_partial_then_legal_then_illegal_freezes(self):
        board = chess.Board()
        expected = self.expected.copy()
        for source, target, missing, status in [('e2', 'e4', ['1'], 'legal_move_partial_observation'),
                                               ('d7', 'd6', [], 'legal_move'),
                                               ('c2', 'a4', [], 'illegal_move')]:
            positions = expected.copy()
            i = next(i for i, square in expected.items() if square == source)
            positions[i] = target
            for absent in missing:
                positions.pop(absent)
            before = board.fen()
            old = expected.copy()
            obs = {'status': 'positions_observed', 'positions': positions, 'missing_ids': missing}
            result, expected = assess_move(board, expected, obs)
            self.assertEqual(result['status'], status)
            if status == 'illegal_move':
                self.assertEqual(board.fen(), before)
                self.assertEqual(expected, old)
            else:
                self.assertEqual(expected[i], target)
                for absent in missing:
                    self.assertEqual(expected[absent], old[absent])

    def test_ambiguous_missing_and_duplicates(self):
        too_few = {'pieces': self.result['pieces'][:20], 'board': {'status': 'board_not_found'}}
        obs = locate(too_few, self.match, self.expected, 'test-one')
        self.assertEqual(obs['status'], 'insufficient_observation')
        board = chess.Board()
        result, expected = assess_move(board, self.expected, obs)
        self.assertFalse(result['state_updated'])
        self.assertEqual(expected, self.expected)
        duplicate = {'pieces': self.result['pieces']+[self.result['pieces'][0]]}
        with self.assertRaises(ValueError):
            create_match(duplicate, 'test', 'bottom')


class LabReferenceTests(unittest.TestCase):
    """Recorded ArUco-ID lab session (tests/fixtures/lab_session_2026-10-26) and reference bookkeeping."""

    def test_all_three_lab_references_self_check(self):
        detections = [read_json(p) for p in LAB.glob('*-felismeres/result.json')]
        refs = list(LAB.glob('*-uj-meccs/match.json'))
        self.assertEqual(len(refs), 3)
        for path in refs:
            old = read_json(path)
            result = next(d for d in detections if d['input_sha256'] == old['reference_image_sha256'])
            match = create_match(result, path.parent.name, old['white_side_reference'])
            self.assertTrue(match['self_check_passed'])
            self.assertEqual(match['id_mapping'], old['id_mapping'])

    def test_seven_lab_attempts_independent_with_original_prior_states(self):
        # Re-evaluate each attempt against its recorded prior chess state, not a fabricated history.
        reference = read_json(LAB/'0039-felismeres/result.json')
        expected_status = {'0043': 'e2e4', '0047': 'e7e5', '0063': 'e2e4', '0070': 'a2a4'}
        for path in sorted(LAB.glob('*/observation.json')):
            old = read_json(path)
            match = create_match(reference, 'lab', 'bottom')
            result = read_json(LAB/Path(old['frame']).parent.name/'result.json')
            expected = read_json(path.with_name('panel-state.json'))['positions']
            for change in old.get('move', {}).get('changes', []):
                expected[change['id']] = change['from']
            observation = locate(result, match, expected, 'lab')
            number = path.parent.name[:4]
            if 'move' in old:
                move, _ = assess_move(chess.Board(old['move']['fen_before']), expected, observation)
                self.assertEqual(move.get('uci'), expected_status[number], (number, observation))
            else:
                verified = observation['status'] == 'positions_observed' and observation['positions'] == expected
                self.assertEqual(verified, number == '0053', number)

    def test_only_moved_reference_changes_and_rejection_is_pure(self):
        ref = starting_result()
        match = create_match(ref, 'x', 'bottom')
        old = copy.deepcopy(match)
        expected = {i: p['start_square'] for i, p in match['id_mapping'].items()}
        pawn = next(i for i, s in expected.items() if s == 'e2')
        changed = copy.deepcopy(ref)
        p = next(p for p in changed['pieces'] if str(p['id']) == pawn)
        p['marker_centre_px'][1] -= 160
        observation = locate(changed, match, expected, 'x')
        self.assertEqual(match, old)
        move, _ = assess_move(chess.Board(), expected, observation)
        commit_reference(match, observation, move)
        self.assertNotEqual(match['reference_points_px'][pawn], old['reference_points_px'][pawn])
        for i in set(expected)-{pawn}:
            self.assertEqual(match['reference_points_px'][i], old['reference_points_px'][i])
        saved = copy.deepcopy(match)
        commit_reference(match, {}, {'state_updated': False})
        self.assertEqual(saved, match)

    def test_profile_change_and_bad_start_rejected(self):
        ref = starting_result()
        ref['camera_geometry_id'] = 'one'
        match = create_match(ref, 'x', 'bottom')
        ref['camera_geometry_id'] = 'two'
        with self.assertRaises(ValueError):
            locate(ref, match, {i: p['start_square'] for i, p in match['id_mapping'].items()}, 'x')
        ref['pieces'][0]['marker_centre_px'][0] += 35
        with self.assertRaises(ValueError):
            create_match(ref, 'bad', 'bottom')


if __name__ == '__main__':
    unittest.main()
