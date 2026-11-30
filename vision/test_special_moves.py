"""Independent before/after observations, including incomplete physical actions."""
import copy
import unittest

import chess
import cv2
import numpy as np

from homography import project
from match_tracker import assess_move, commit_reference, create_match, locate, square_xy
from piece_detector import detect_pieces
from stockfish_advisor import replay


def setup(fen):
    board = chess.Board(fen)
    mapping = {str(i+1): {'start_square': chess.square_name(s),
                         'type': chess.piece_name(p.piece_type),
                         'color': 'white' if p.color else 'black'}
               for i, (s, p) in enumerate(sorted(board.piece_map().items()))}
    match = {'match_id': 'special', 'starting_fen': fen, 'id_mapping': mapping}
    return board, match, {i: p['start_square'] for i, p in mapping.items()}


def observed(positions, movements, removed=()):
    after = {i: movements.get(s, s) for i, s in positions.items() if s not in removed}
    return {'status': 'positions_observed', 'positions': after,
            'missing_ids': sorted(set(positions)-set(after), key=int)}


class SpecialMoveTests(unittest.TestCase):
    def test_rendered_markers_to_capture_castling_and_en_passant_history(self):
        # These are synthetic images, not laboratory camera measurements.
        sequences = [
            [('e2','e4'), ('d7','d5'), ('e4','d5'), ('g8','f6'), ('g1','f3'),
             ('e7','e6'), ('f1','e2'), ('f8','e7'), ('e1','g1'), ('e8','g8')],
            [('e2','e4'), ('a7','a6'), ('e4','e5'), ('d7','d5'), ('e5','d6')]]
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        def image_result(positions):
            im = np.full((900, 900, 3), 180, np.uint8)
            for i, sq in positions.items():
                x,y = np.rint(np.array(square_xy(sq))*100+50).astype(int)
                im[y-24:y+24,x-24:x+24] = 255
                im[y-18:y+18,x-18:x+18] = cv2.aruco.generateImageMarker(dictionary, int(i), 36)[...,None]
            return {'pieces': detect_pieces(im), 'board': {'status':'board_not_found'}}
        initial = {str(i+1): chess.square_name(s) for i,s in enumerate(sorted(chess.Board().piece_map()))}
        reference = image_result(initial)
        for sequence in sequences:
            match = create_match(reference, 'rendered', 'bottom')
            board = chess.Board()
            physical = initial.copy()
            expected = initial.copy()
            reports = []
            for source, target in sequence:
                moving_id = next(i for i,s in physical.items() if s == source)
                # Physical changes specified independently of the production transition helper.
                removed_square = 'd5' if source == 'e5' and target == 'd6' else target
                physical = {i:s for i,s in physical.items() if s != removed_square}
                physical[moving_id] = target
                if source in ('e1','e8') and target in ('g1','g8'):
                    rook_id = next(i for i,s in physical.items() if s == 'h'+source[1])
                    physical[rook_id] = 'f'+source[1]
                detected = image_result(physical)
                obs = locate(detected, match, expected, 'rendered')
                result, expected = assess_move(board, expected, obs)
                commit_reference(match, obs, result)
                self.assertEqual(result['status'], 'legal_move', (source, target, result))
                self.assertEqual(result['uci'], source+target)
                self.assertEqual(expected, physical)
                reports.append({'frame': source+target, 'kind':'move', 'move':result})
            restored, ids, _ = replay(match, {'match_id':'rendered','reports':reports,
                                            'last_accepted_fen':board.fen()})
            self.assertEqual(ids, physical)
            self.assertEqual(len(restored.move_stack), len(sequence))

    def test_accepted_moves_and_replay(self):
        cases = [
            ('4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1', {'e4': 'd5'}, ['d5'], 'e4d5', 'capture'),
            ('4k3/8/8/3p4/4P3/8/8/4K3 b - - 0 1', {'d5': 'e4'}, ['e4'], 'd5e4', 'capture'),
            ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', {'e5': 'd6'}, ['d5'], 'e5d6', 'en_passant'),
            ('4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1', {'d4': 'e3'}, ['e4'], 'd4e3', 'en_passant')]
        for color, rank in [('w', '1'), ('b', '8')]:
            for side, king, rook in [('K', 'g', 'f'), ('Q', 'c', 'd')]:
                rook_from = 'h' if side == 'K' else 'a'
                fen = 'r3k2r/8/8/8/8/8/8/R3K2R '+color+' KQkq - 0 1'
                cases.append((fen, {'e'+rank: king+rank, rook_from+rank: rook+rank}, [],
                              'e'+rank+king+rank, 'castling'))
        for fen, changes, removed, uci, kind in cases:
            with self.subTest(uci=uci):
                board, match, before = setup(fen)
                obs = observed(before, changes, removed)
                result, after = assess_move(board, before, obs)
                self.assertEqual(result['status'], 'legal_move')
                self.assertEqual(result['move_kind'], kind)
                self.assertEqual(result['uci'], uci)
                self.assertEqual(after, obs['positions'])
                self.assertEqual(set(after.values()), {chess.square_name(s) for s in board.piece_map()})
                seq = {'match_id': 'special', 'last_accepted_fen': board.fen(), 'reports':
                       [{'frame': 'synthetic', 'kind': 'move', 'move': result}]}
                restored, ids, blockers = replay(match, seq)
                self.assertEqual(restored.fen(), board.fen())
                self.assertEqual(ids, after)
                self.assertEqual(blockers, [])
                tampered = copy.deepcopy(seq)
                if removed:
                    tampered['reports'][0]['move']['removals'] = []
                else:
                    tampered['reports'][0]['move']['changes'].pop()
                with self.assertRaises(ValueError):
                    replay(match, tampered)

    def test_incomplete_castling_does_not_advance(self):
        fen = '4k3/8/8/8/8/8/8/4K2R w K - 0 1'
        for changes, removed in [({'e1': 'g1'}, []), ({'e1': 'g1'}, ['h1'])]:
            board, _, before = setup(fen)
            result, after = assess_move(board, before, observed(before, changes, removed))
            self.assertFalse(result['state_updated'])
            self.assertEqual(board.fen(), fen)
            self.assertEqual(after, before)

    def test_illegal_castling_rights_check_and_attacked_transit(self):
        for fen in ['4k3/8/8/8/8/8/8/4K2R w - - 0 1',
                    'k3r3/8/8/8/8/8/8/4K2R w K - 0 1',
                    'k4r2/8/8/8/8/8/8/4K2R w K - 0 1']:
            board, _, before = setup(fen)
            result, after = assess_move(board, before, observed(before, {'e1': 'g1', 'h1': 'f1'}))
            self.assertEqual(result['status'], 'illegal_move')
            self.assertEqual(after, before)
            self.assertEqual(board.fen(), fen)

    def test_en_passant_requires_right_and_removal_and_king_safety(self):
        cases = [('4k3/8/8/3pP3/8/8/8/4K3 w - - 0 1', ['d5']),
                 ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', []),
                 ('k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', ['d5'])]
        for fen, removed in cases:
            board, _, before = setup(fen)
            old = board.fen()
            result, after = assess_move(board, before, observed(before, {'e5': 'd6'}, removed))
            self.assertFalse(result['state_updated'])
            self.assertEqual(board.fen(), old)
            self.assertEqual(after, before)

    def test_disappearing_piece_is_not_capture(self):
        board, _, before = setup('4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1')
        result, after = assess_move(board, before, observed(before, {}, ['d5']))
        self.assertEqual(result['status'], 'no_observed_move')
        self.assertEqual(after, before)

    def test_capture_retains_unrelated_hidden_piece(self):
        board, _, before = setup('4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1')
        result, after = assess_move(board, before, observed(before, {'e4': 'd5'}, ['d5', 'e8']))
        self.assertEqual(result['status'], 'legal_move_partial_observation')
        self.assertIn('e8', after.values())
        self.assertEqual(result['capture_evidence'][0]['evidence'], 'not_observed')

    def test_promotion_deferred(self):
        board, _, before = setup('4k3/P7/8/8/8/8/8/4K3 w - - 0 1')
        result, after = assess_move(board, before, observed(before, {'a7': 'a8'}))
        self.assertEqual(result['status'], 'unsupported_promotion')
        self.assertEqual(after, before)

    def test_two_unrelated_moves_and_collision_rejected(self):
        for changes in [{'e2': 'e4', 'd2': 'd4'}, {'e2': 'd2'}]:
            board, _, before = setup(chess.STARTING_FEN)
            result, after = assess_move(board, before, observed(before, changes))
            self.assertFalse(result['state_updated'])
            self.assertEqual(after, before)

    def test_camera_registration_after_many_captures_and_retired_id(self):
        fen = 'r3k2r/pp3ppp/8/8/8/8/PP3PPP/R3K2R w KQkq - 0 1'
        board, match, before = setup(fen)
        match['id_mapping']['32'] = {'start_square': 'e2', 'type': 'pawn', 'color': 'white'}
        h = np.array([[90., 10., 200.], [4., 70., 90.], [.01, .02, 1.]])
        match.update(geometry_version=2, H_reference_top_to_image=h.tolist(),
                     reference_points_px={i: project([square_xy(s)], h)[0].tolist() for i,s in before.items()})
        after = observed(before, {'e1': 'g1', 'h1': 'f1'})['positions']
        pieces = []
        for i, square in after.items():
            x, y = project([square_xy(square)], h)[0]
            pieces.append({'id': int(i), 'marker_centre_px': [x, y],
                           'corners_px': [[x-8,y-8],[x+8,y-8],[x+8,y+8],[x-8,y+8]]})
        for location, status in [([-2, 3], 'positions_observed'), ([3.5, 3.5], 'ambiguous_positions')]:
            x, y = project([location], h)[0]
            retired = {'id': 32, 'marker_centre_px': [x,y]}
            obs = locate({'pieces': pieces+[retired], 'board': {'status': 'board_not_found'}},
                         match, before, 'special')
            self.assertEqual(obs['status'], status)
            if status == 'positions_observed':
                result, updated = assess_move(board.copy(), before, obs)
                self.assertEqual(result['uci'], 'e1g1')
                self.assertEqual(updated, after)


if __name__ == '__main__':
    unittest.main()
