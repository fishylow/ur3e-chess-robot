"""Symbol-piece tracking (assign_symbol_ids → locate → assess_move) on synthetic detections."""
import unittest

import chess
import numpy as np

from grid_detector import project
from match_tracker import (assign_symbol_ids, locate, assess_move, commit_reference, square_xy,
                           UNEXPECTED_MIN_SCORE, UNEXPECTED_MIN_TYPE_MARGIN)

H = np.array([[80., 0., 100.], [0., 80., 100.], [0., 0., 1.]])   # reference top plane → image, white at the bottom


def setup(fen, order=1):
    """Match state for a position; `order` = -1 numbers the IDs the other way round."""
    board = chess.Board(fen)
    squares = sorted(board.piece_map(), reverse=order < 0)
    mapping = {}
    for n, s in enumerate(squares, 1):
        p = board.piece_at(s)
        mapping[str(n)] = {'start_square': chess.square_name(s), 'type': chess.piece_name(p.piece_type),
                           'color': 'white' if p.color else 'black'}
    expected = {i: m['start_square'] for i, m in mapping.items()}
    match = {'match_id': 'm', 'geometry_version': 2, 'camera_geometry_id': None, 'id_mapping': mapping,
             'H_reference_top_to_image': H.tolist(),
             'reference_points_px': {i: project([square_xy(s)], H)[0].tolist() for i, s in expected.items()}}
    return board, match, expected


def detection(xy, color, kind, score=.8, margin=.2, h=H):
    x, y = project([xy], h)[0]
    return {'id': 0, 'marker_centre_px': [x, y],
            'corners_px': [[x-17, y-17], [x+17, y-17], [x+17, y+17], [x-17, y+17]],
            'type': kind, 'color': color, 'score': score, 'type_margin': margin,
            'identity_source': 'symbol', 'duplicate_id': False}


def detections(board, missed=(), shift=(0., 0.), extra=()):
    pieces = [detection(np.add(square_xy(chess.square_name(s)), shift), 'white' if p.color else 'black',
                        chess.piece_name(p.piece_type))
              for s, p in sorted(board.piece_map().items()) if chess.square_name(s) not in missed]
    pieces += list(extra)
    pieces.sort(key=lambda p: (p['marker_centre_px'][1], p['marker_centre_px'][0]))
    for n, p in enumerate(pieces, 1):
        p['id'] = n
    return {'pieces': pieces, 'board': {'status': 'not_requested'}}


def run(fen, uci=None, order=1, **kwargs):
    board, match, expected = setup(fen, order)
    after = board.copy()
    if uci:
        after.push_uci(uci)
    result = assign_symbol_ids(detections(after, **kwargs), match, expected)
    observation = locate(result, match, expected, 'm')
    move, updated = assess_move(board, expected, observation)
    return move, observation, result, match, expected, updated


ROOKS = 'r4rk1/pp3ppp/8/8/8/8/PP3PPP/R4RK1 w - - 0 1'
PAWNS = 'rnbqkbnr/ppp1pppp/8/3p4/2P1P3/8/PP1P1PPP/RNBQKBNR w KQkq - 0 1'
BISHOPS = 'rnbqkbnr/pppp1ppp/8/4p3/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 1'
E4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'


class MissedSameTypeTests(unittest.TestCase):
    """An undetected same-type piece must not let the tracker accept another legal move."""

    def test_missed_rook_makes_rook_move_ambiguous(self):
        for uci in ('a1d1', 'a1e1'):
            for order in (1, -1):
                move, *_ = run(ROOKS, uci, order, missed=['f1'])
                self.assertEqual(move['status'], 'ambiguous_move', (uci, order))
                self.assertFalse(move['state_updated'])
                self.assertEqual(move['candidate_count'], 2)

    def test_missed_pawn_makes_pawn_capture_ambiguous_for_any_id_order(self):
        for uci, missed in (('e4d5', 'c4'), ('c4d5', 'e4')):
            for order in (1, -1):
                move, *_ = run(PAWNS, uci, order, missed=[missed])
                self.assertEqual(move['status'], 'ambiguous_move', (uci, order))

    def test_legality_resolves_assignment_and_commits_the_chosen_points(self):
        for order in (1, -1):
            move, observation, result, match, expected, updated = run(BISHOPS, 'c1e3', order, missed=['f1'])
            self.assertEqual((move['status'], move['uci']), ('legal_move_partial_observation', 'c1e3'))
            self.assertEqual(move['id_alternatives'], 2)
            bishop = next(i for i, s in expected.items() if s == 'c1')
            self.assertEqual(updated[bishop], 'e3')
            commit_reference(match, observation, move)
            np.testing.assert_allclose(match['reference_points_px'][bishop], project([square_xy('e3')], H)[0],
                                       atol=1e-6)

    def test_unambiguous_moves_unchanged(self):
        move, *_ = run(BISHOPS, 'c1e3')
        self.assertEqual((move['status'], move['uci']), ('legal_move', 'c1e3'))
        self.assertNotIn('id_alternatives', move)
        move, *_ = run(chess.STARTING_FEN, 'b1c3', missed=['g1'])
        self.assertEqual((move['status'], move['uci']), ('legal_move_partial_observation', 'b1c3'))


class EndgameTests(unittest.TestCase):
    """Fewer than 8 visible pieces or support without spread: fall back to the bootstrap reference."""

    def test_sparse_positions_are_tracked(self):
        for fen, uci in (('6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1', 'd1d8'),    # 9 pieces: no spread
                         ('6k1/5pp1/8/8/8/8/5PP1/3R2K1 w - - 0 1', 'd1d8'),    # 7 pieces
                         ('8/8/4k3/8/8/8/2R5/4K3 w - - 0 1', 'c2c6')):         # 3 pieces
            move, observation, *_ = run(fen, uci)
            self.assertEqual((move['status'], move['uci']), ('legal_move', uci), fen)
            self.assertTrue(observation['registration'].startswith('reference_'), fen)

    def test_sparse_shift_is_corrected_and_reported(self):
        move, observation, *_ = run('6k1/5pp1/8/8/8/8/5PP1/3R2K1 w - - 0 1', 'd1d8', shift=(.2, 0.))
        self.assertEqual((move['status'], move['uci']), ('legal_move', 'd1d8'))
        self.assertIn('reference shift 0.20 squares', move['warnings'])

    def test_sparse_fallback_keeps_the_dense_safety(self):
        fen = '6k1/5pp1/8/8/8/8/5PP1/3R2K1 w - - 0 1'
        # Three pieces missing: incomplete observation.
        move, observation, *_ = run(fen, 'd1d8', missed=['f2', 'g2', 'f7'])
        self.assertEqual(observation['status'], 'insufficient_observation')
        self.assertEqual(move['status'], 'uncertain_observation')
        # Three pieces on new squares (more than one half-move can explain): no registration.
        board, match, expected = setup(fen)
        moved = board.copy()
        for source, target in (('f2', 'f3'), ('g2', 'g3'), ('g1', 'h1')):
            moved.set_piece_at(chess.parse_square(target), moved.remove_piece_at(chess.parse_square(source)))
        observation = locate(assign_symbol_ids(detections(moved), match, expected), match, expected, 'm')
        self.assertNotEqual(observation['status'], 'positions_observed')
        self.assertEqual(assess_move(board, expected, observation)[0]['status'], 'uncertain_observation')

    def test_marker_ids_keep_the_dense_requirement(self):
        board, match, expected = setup('8/8/4k3/8/8/8/2R5/4K3 w - - 0 1')
        result = detections(board)
        for p in result['pieces']:
            p['identity_source'] = 'marker_id_only'
        self.assertEqual(locate(result, match, expected, 'm')['status'], 'insufficient_observation')


class ShiftTests(unittest.TestCase):
    """Camera or board moved since the reference: register first, then assign."""

    def test_moved_piece_found_after_shift(self):
        for shift in ((.3, 0.), (0., -.3), (.2, .2)):
            move, observation, result, *_ = run(chess.STARTING_FEN, 'g1f3', shift=shift)
            self.assertEqual((move['status'], move['uci']), ('legal_move', 'g1f3'), shift)
            self.assertAlmostEqual(result['symbol_reference_shift_squares'], np.hypot(*shift), places=6)
            self.assertIn(f'reference shift {np.hypot(*shift):.2f} squares', move['warnings'])

    def test_unchanged_board_after_shift(self):
        move, *_ = run(chess.STARTING_FEN, shift=(.3, 0.))
        self.assertEqual(move['status'], 'no_observed_move')
        self.assertIn('reference shift 0.30 squares', move['warnings'])

    def test_small_offsets_give_no_warning(self):
        move, *_ = run(chess.STARTING_FEN, 'g1f3', shift=(.1, 0.))
        self.assertEqual(move['status'], 'legal_move')
        self.assertNotIn('warnings', move)

    def test_too_large_shift_is_refused(self):
        for shift in ((.45, 0.), (.6, 0.), (1., 0.)):
            move, observation, *_ = run(chess.STARTING_FEN, 'g1f3', shift=shift)
            self.assertEqual(observation['status'], 'ambiguous_positions', shift)
            self.assertEqual(move['status'], 'uncertain_observation', shift)
            self.assertTrue(move['warnings'], shift)


class PhantomTests(unittest.TestCase):
    def test_nearest_detection_keeps_the_square(self):
        # A phantom above d7 comes first in image order; the real d7 pawn keeps its ID, 1...e5 is accepted.
        board, match, expected = setup(E4)
        after = board.copy()
        after.push_uci('e7e5')
        phantom = detection(np.add(square_xy('d7'), (0., -.35)), 'black', 'knight', .62, 0.)
        result = assign_symbol_ids(detections(after, extra=[phantom]), match, expected)
        d7 = next(i for i, s in expected.items() if s == 'd7')
        kept = next(p for p in result['pieces'] if str(p['id']) == d7)
        np.testing.assert_allclose(kept['marker_centre_px'], project([square_xy('d7')], H)[0])
        move, _ = assess_move(board, expected, locate(result, match, expected, 'm'))
        self.assertEqual((move['status'], move['uci']), ('legal_move', 'e7e5'))

    def test_weak_candidate_cannot_take_a_missed_id(self):
        # Recorded failure mode: after ...e6 the g7 pawn is missed and a phantom (score 0.60, type margin 0.00) 0.16
        # square from the empty e7 centre would take its ID -> illegal_move. It is ignored (with a warning); black
        # cannot have moved again, so the position is unchanged.
        fen = 'rnbqkbnr/pppp1ppp/4p3/8/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 1'
        phantom = detection(np.add(square_xy('e7'), (.04, -.16)), 'black', 'pawn', .60, .00)
        move, observation, result, *_ = run(fen, missed=['g7'], extra=[phantom])
        self.assertEqual(move['status'], 'no_observed_move')
        self.assertEqual(len(result['pieces']), 31)
        self.assertTrue(any(w.startswith('weak candidate e7 black pawn') for w in move['warnings']))

    def test_weak_candidate_where_a_missing_piece_could_be_is_not_an_unchanged_board(self):
        # Black to move, g7 unseen, a weak black glyph on g6 (g7-g6 is legal): neither a move nor "no move".
        fen = 'rnbqkbnr/pppp1ppp/4p3/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 1'
        weak = detection(square_xy('g6'), 'black', 'pawn', .62, .02)
        move, observation, result, *_ = run(fen, missed=['g7'], extra=[weak])
        self.assertEqual(move['status'], 'uncertain_observation')
        self.assertFalse(move['state_updated'])
        self.assertEqual(observation['unexplained_candidates'],
                         [{'square': 'g6', 'color': 'black', 'type': 'pawn', 'reason': 'weak'}])

    def test_thresholds_for_unexpected_candidates(self):
        for score, margin, accepted in ((UNEXPECTED_MIN_SCORE, UNEXPECTED_MIN_TYPE_MARGIN, True),
                                        (.686, .064, True),        # weakest moved piece in the recorded sessions
                                        (.64, .2, False), (.9, .04, False), (.656, .016, False)):
            board, match, expected = setup(chess.STARTING_FEN)
            after = board.copy()
            after.push_uci('g1f3')
            result = detections(after)
            moved = next(p for p in result['pieces'] if np.allclose(p['marker_centre_px'],
                                                                     project([square_xy('f3')], H)[0]))
            moved.update(score=score, type_margin=margin)
            move, _ = assess_move(board, expected, locate(assign_symbol_ids(result, match, expected),
                                                          match, expected, 'm'))
            self.assertEqual(move['status'], 'legal_move' if accepted else 'uncertain_observation', (score, margin))

    def test_off_centre_and_margin_candidates_are_ignored(self):
        # The g1 knight is unseen; a clear knight glyph 0.3 square off the f3 centre or beyond the board edge.
        for xy, status in ((np.add(square_xy('f3'), (0., -.3)), 'uncertain_observation'),   # g1-f3 is legal
                           ((-.1, 5.5), 'no_observed_move'), ((8.15, 5.5), 'no_observed_move')):
            stray = detection(xy, 'white', 'knight', .95, .2)
            move, observation, result, *_ = run(chess.STARTING_FEN, missed=['g1'], extra=[stray])
            self.assertEqual(len(result['pieces']), 31, xy)
            self.assertEqual(move['status'], status, xy)
            self.assertTrue(move['warnings'], xy)

    def test_more_clear_candidates_than_free_ids_is_refused(self):
        board, match, expected = setup(chess.STARTING_FEN)
        after = board.copy()
        after.push_uci('e2e4')
        extra = [detection(square_xy('a3'), 'white', 'pawn')]
        result = assign_symbol_ids(detections(after, extra=extra), match, expected)
        self.assertTrue(result['symbol_unreliable'])
        observation = locate(result, match, expected, 'm')
        self.assertEqual(observation['status'], 'ambiguous_positions')
        self.assertEqual(assess_move(board, expected, observation)[0]['status'], 'uncertain_observation')

    def test_duplicate_detection_on_a_square_is_dropped(self):
        board, match, expected = setup(chess.STARTING_FEN)
        after = board.copy()
        after.push_uci('g1f3')
        twin = detection(np.add(square_xy('f3'), (.1, .05)), 'white', 'knight', .7, .1)
        result = assign_symbol_ids(detections(after, extra=[twin]), match, expected)
        self.assertNotIn('symbol_unreliable', result)
        move, _ = assess_move(board, expected, locate(result, match, expected, 'm'))
        self.assertEqual((move['status'], move['uci']), ('legal_move', 'g1f3'))


if __name__ == '__main__':
    unittest.main()
