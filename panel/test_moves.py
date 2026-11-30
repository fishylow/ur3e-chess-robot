"""Chess move → robot steps, the stored capture plan check, board indicators and image labels."""
import unittest

import chess
import numpy as np

from board_view import label_image
import moves


class RobotStepsTests(unittest.TestCase):
    def test_quiet_move_keeps_all_occupied(self):
        board = chess.Board()
        plan = moves.robot_steps(board, 'e2e4')
        self.assertEqual(len(plan['steps']), 1)
        step = plan['steps'][0]
        self.assertEqual((step['from'], step['to']), ('e2', 'e4'))
        self.assertEqual(len(step['occupied']), 32)
        self.assertIn('e2', step['occupied'])
        self.assertIsNone(plan['remove'])

    def test_capture_removes_target_from_occupied(self):
        board = chess.Board()
        for m in ('e2e4', 'd7d5'):
            board.push_uci(m)
        plan = moves.robot_steps(board, 'e4d5')
        self.assertEqual(plan['remove']['square'], 'd5')
        self.assertEqual(plan['remove']['piece'], 'black pawn')
        self.assertEqual(plan['remove']['symbol'], '♟')
        self.assertNotIn('d5', plan['steps'][0]['occupied'])
        self.assertEqual(len(plan['steps'][0]['occupied']), 31)

    def test_en_passant_removes_passed_pawn(self):
        board = chess.Board()
        for m in ('e2e4', 'a7a6', 'e4e5', 'd7d5'):
            board.push_uci(m)
        plan = moves.robot_steps(board, 'e5d6')
        self.assertEqual(plan['remove']['square'], 'd5')
        self.assertNotIn('d5', plan['steps'][0]['occupied'])
        self.assertEqual(plan['steps'][0]['to'], 'd6')

    def test_castling_is_king_then_rook(self):
        board = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        plan = moves.robot_steps(board, 'e1g1')
        self.assertTrue(plan['castling'])
        self.assertEqual([(s['from'], s['to']) for s in plan['steps']], [('e1', 'g1'), ('h1', 'f1')])
        rook = plan['steps'][1]['occupied']
        self.assertIn('g1', rook)
        self.assertNotIn('e1', rook)
        long = moves.robot_steps(board, 'e1c1')
        self.assertEqual(long['steps'][1]['from'], 'a1')
        self.assertEqual(long['steps'][1]['to'], 'd1')

    def test_black_castling_uses_rank_8(self):
        board = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1')
        plan = moves.robot_steps(board, 'e8g8')
        self.assertEqual(plan['steps'][1]['from'], 'h8')

    def test_promotion_has_no_steps(self):
        board = chess.Board('8/P7/8/8/8/8/8/k6K w - - 0 1')
        plan = moves.robot_steps(board, 'a7a8q')
        self.assertEqual(plan['promotion'], 'queen')
        self.assertEqual(plan['steps'], [])

    def test_illegal_move_rejected(self):
        with self.assertRaises(ValueError):
            moves.robot_steps(chess.Board(), 'e2e5')

    def test_pending_plan_only_in_its_own_state(self):
        # The stored capture plan is continued only in the match, position and turn it was planned in.
        board = chess.Board()
        for m in ('e2e4', 'd7d5'):
            board.push_uci(m)
        plan = dict(moves.robot_steps(board, 'e4d5'), match_id='m1', robot_color='white')
        self.assertIs(moves.check_pending(plan, board, 'm1', 'white'), plan)
        with self.assertRaisesRegex(ValueError, 'No capture'):
            moves.check_pending(None, board, 'm1', 'white')
        with self.assertRaisesRegex(ValueError, 'another match'):
            moves.check_pending(plan, board, 'm2', 'white')
        with self.assertRaisesRegex(ValueError, 'other robot colour'):
            moves.check_pending(plan, board, 'm1', 'black')
        moved = board.copy()
        moved.push_uci('g1f3')  # the robot (white) did something else in the meantime
        with self.assertRaisesRegex(ValueError, 'position changed'):
            moves.check_pending(plan, moved, 'm1', 'white')
        black = dict(plan, robot_color='black')
        with self.assertRaisesRegex(ValueError, "not the robot's turn"):
            moves.check_pending(black, board, 'm1', 'black')


class IndicatorTests(unittest.TestCase):
    def test_attacked_and_captured(self):
        board = chess.Board()
        for m in ('e2e4', 'd7d5', 'e4d5'):
            board.push_uci(m)
        attacked = moves.attacked_pieces(board)
        self.assertIn('d5', attacked[chess.WHITE])  # queen d8 attacks the pawn on d5
        lost = moves.captured_pieces(board)
        self.assertEqual(lost[chess.BLACK], ['♟'])
        self.assertEqual(lost[chess.WHITE], [])

    def test_label_image_shape(self):
        image = np.zeros((480, 640, 3), np.uint8)
        pieces = [{'id': 1, 'marker_centre_px': [320, 240]}]
        out = label_image(image, pieces, chess.Board(), {'1': 'e2'}, highlight='e2')
        self.assertEqual(out.shape, image.shape)
        self.assertGreater(int(out.sum()), 0)


if __name__ == '__main__':
    unittest.main()
