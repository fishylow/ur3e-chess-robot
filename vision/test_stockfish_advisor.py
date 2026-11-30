import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import stockfish_advisor
from stockfish_advisor import advise, describe_move, engine_sha256, replay, resolve_engine


def fixture(moves=(), fen=chess.STARTING_FEN):
    board = chess.Board(fen)
    mapping = {str(s): {'start_square': chess.square_name(s),
                       'type': chess.piece_name(p.piece_type), 'color': 'white' if p.color else 'black'}
               for s, p in board.piece_map().items()}
    positions = {i: p['start_square'] for i, p in mapping.items()}
    match = {'match_id': 'test', 'starting_fen': fen, 'id_mapping': mapping}
    seq = {'match_id': 'test', 'reports': []}
    for uci in moves:
        move = chess.Move.from_uci(uci)
        src, dst = uci[:2], uci[2:4]
        ident = next(i for i, sq in positions.items() if sq == src)
        report = {'status': 'legal_move', 'state_updated': True, 'fen_before': board.fen(),
                  'uci': uci, 'changes': [{'id': ident, 'from': src, 'to': dst}]}
        board.push(move)
        positions[ident] = dst
        report['fen_after'] = board.fen()
        seq['reports'].append({'kind': 'move', 'frame': uci, 'move': report})
    seq['last_accepted_fen'] = board.fen()
    return match, seq


class AdvisorTests(unittest.TestCase):
    def test_history_preserves_repetition(self):
        moves = ['g1f3', 'g8f6', 'f3g1', 'f6g8']*2
        match, seq = fixture(moves)
        board, _, _ = replay(match, seq)
        self.assertEqual([m.uci() for m in board.move_stack], moves)
        self.assertTrue(board.can_claim_threefold_repetition())
        self.assertFalse(chess.Board(board.fen()).can_claim_threefold_repetition())

    def test_corrupt_history_rejected(self):
        match, seq = fixture(['e2e4', 'd7d6'])
        for key, value in [('fen_before', chess.STARTING_FEN), ('fen_after', chess.STARTING_FEN),
                           ('uci', 'd7d4'), ('changes', []), ('state_updated', False)]:
            changed = copy.deepcopy(seq)
            changed['reports'][1]['move'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(match, changed)
        for key, value in [('match_id', 'other'), ('last_accepted_fen', chess.STARTING_FEN)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(match, dict(seq, **{key: value}))

    def test_illegal_frame_retains_position_and_blocks(self):
        match, seq = fixture(['e2e4', 'd7d6'])
        seq['reports'].append({'kind': 'move', 'frame': 'bad', 'move':
                              {'status': 'illegal_move', 'state_updated': False, 'uci': 'c2a4'}})
        board, positions, blockers = replay(match, seq)
        self.assertEqual(len(board.move_stack), 2)
        self.assertIn('c2', positions.values())
        self.assertEqual(blockers[0]['reason'], 'illegal_move')
        seq['reports'].append(copy.deepcopy(seq['reports'][0]))
        with self.assertRaises(ValueError):
            replay(match, seq)

    def test_partial_and_inconsistent_startup_flagged(self):
        match, seq = fixture(['e2e4'])
        seq['reports'][0]['move']['status'] = 'legal_move_partial_observation'
        seq['reports'].insert(0, {'kind': 'startup', 'frame': 'start', 'startup_consistent': False})
        self.assertEqual(len(replay(match, seq)[2]), 2)

    def test_special_suggestions_explicit(self):
        cases = [('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', 'e5d6', 'en_passant'),
                 ('4k3/8/8/8/8/8/8/4K2R w K - 0 1', 'e1g1', 'castling'),
                 ('4k3/P7/8/8/8/8/8/4K3 w - - 0 1', 'a7a8q', 'promotion')]
        for fen, uci, flag in cases:
            board = chess.Board(fen)
            move = chess.Move.from_uci(uci)
            self.assertTrue(board.is_legal(move))
            positions = {str(s): chess.square_name(s) for s in board.piece_map()}
            result = describe_move(board, move, positions)
            self.assertTrue(result[flag])
            self.assertEqual(result['tracker_can_observe_move'], flag != 'promotion')
            if flag == 'en_passant':
                self.assertEqual(positions[result['captured_piece_id']], 'd5')

    def test_terminal_without_engine(self):
        match, seq = fixture(fen='7k/6Q1/6K1/8/8/8/8/8 b - - 0 1')
        result = advise(match, seq, 'not-an-engine')
        self.assertEqual(result['status'], 'game_over')
        self.assertEqual(result['outcome'], '1-0')
        self.assertIsNone(result['recommendation'])

    def test_invalid_limits_and_engine_path(self):
        match, seq = fixture()
        for seconds in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                advise(match, seq, 'unused', seconds=seconds)
        with self.assertRaises(ValueError):
            resolve_engine('missing-engine-executable')

    def test_repo_local_engine_fallback_on_any_platform(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            folder = cache/'stockfish-17'/'stockfish'
            folder.mkdir(parents=True)
            name = 'stockfish-windows-x86-64.exe' if os.name == 'nt' else 'stockfish-ubuntu-x86-64'
            engine = folder/name
            engine.write_bytes(b'not a real engine')
            engine.chmod(0o755)
            (folder/'stockfish.txt').write_text('readme', encoding='utf-8')     # not an executable
            self.assertEqual(stockfish_advisor._local_engines(cache), [engine])
            with (patch.dict(os.environ, {'STOCKFISH_EXECUTABLE': ''}),
                  patch.object(stockfish_advisor.shutil, 'which', return_value=None),
                  patch.object(stockfish_advisor, 'LOCAL_ENGINE_DIR', cache)):
                self.assertEqual(resolve_engine(), str(engine.resolve()))
            self.assertEqual(stockfish_advisor._local_engines(cache/'missing'), [])

    def test_engine_hash_is_cached_until_the_file_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            engine = Path(temp)/'engine.bin'
            engine.write_bytes(b'one')
            first = engine_sha256(engine)
            hits = stockfish_advisor._file_sha256.cache_info().hits
            self.assertEqual(engine_sha256(engine), first)
            self.assertEqual(stockfish_advisor._file_sha256.cache_info().hits, hits+1)
            engine.write_bytes(b'two, longer')
            self.assertNotEqual(engine_sha256(engine), first)

    @unittest.skipUnless(os.environ.get('STOCKFISH_TEST_ENGINE'), 'Set STOCKFISH_TEST_ENGINE for real UCI integration')
    def test_real_engine_on_photo_history(self):
        import json
        folder = Path(__file__).resolve().parents[1]/'tests/fixtures/start_position_photos/match'
        match = json.loads((folder/'match.json').read_text(encoding='utf-8'))
        seq = json.loads((folder/'sequence.json').read_text(encoding='utf-8'))
        before = copy.deepcopy(seq)
        result = advise(match, seq, os.environ['STOCKFISH_TEST_ENGINE'], seconds=1, depth=10)
        self.assertEqual(result['accepted_moves_uci'], ['e2e4', 'd7d6'])
        self.assertEqual(seq, before)
        self.assertTrue(result['physical_board_requires_verification'])
        self.assertFalse(result['robot_ready'])
        move = chess.Move.from_uci(result['recommendation']['uci'])
        self.assertTrue(chess.Board(result['fen']).is_legal(move))
        self.assertIsNotNone(result['recommendation']['piece_id'])


if __name__ == '__main__':
    unittest.main()
