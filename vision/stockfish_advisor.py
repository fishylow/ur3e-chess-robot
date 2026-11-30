"""Stockfish suggestion from the match tracker's verified, complete move history."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import chess
import chess.engine
from chess_state import move_effects


ACCEPTED = {'legal_move', 'legal_move_partial_observation'}
# Engine settings: one thread and a small hash keep the analysis repeatable and light next to the panel.
ENGINE_THREADS, ENGINE_HASH_MB = 1, 64
ENGINE_START_TIMEOUT_S = 15
# Repository-local fallback: an engine unpacked under <repo>/.cache/stockfish*/ (not tracked by git).
LOCAL_ENGINE_DIR = Path(__file__).resolve().parents[1]/'.cache'


def replay(match, sequence):
    """Rebuild the move stack; never trust a final FEN without its history."""
    if not match.get('match_id') or match['match_id'] != sequence['match_id']:
        raise ValueError('Match ID mismatch')
    board = chess.Board(match['starting_fen'])
    if not board.is_valid():
        raise ValueError('Invalid starting position')
    positions = {str(i): p['start_square'] for i, p in match['id_mapping'].items()}
    if len(set(positions.values())) != len(positions):
        raise ValueError('Duplicate starting squares')
    if set(positions.values()) != {chess.square_name(s) for s in board.piece_map()}:
        raise ValueError('ID mapping does not cover starting board')
    for i, sq in positions.items():
        piece = board.piece_at(chess.parse_square(sq))
        spec = match['id_mapping'][i]
        if spec['type'] != chess.piece_name(piece.piece_type) or spec['color'] != ('white' if piece.color else 'black'):
            raise ValueError('ID type/color mismatch')
    blockers = []
    halted = False
    for report in sequence['reports']:
        if report['kind'] == 'startup':
            if not report.get('startup_consistent'):
                blockers.append({'frame': report['frame'], 'reason': 'inconsistent_startup'})
            continue
        if report['kind'] != 'move':
            raise ValueError('Unknown report kind')
        result = report['move']
        accepted = result['status'] in ACCEPTED
        if bool(result.get('state_updated')) != accepted:
            raise ValueError('Contradictory acceptance status')
        if accepted and halted:
            raise ValueError('Accepted move after halted sequence')
        if result.get('fen_before', board.fen()) != board.fen():
            raise ValueError('History fen_before mismatch')
        if accepted:
            if 'fen_before' not in result or 'fen_after' not in result:
                raise ValueError('Accepted move missing FEN evidence')
            move = chess.Move.from_uci(result['uci'])
            if not board.is_legal(move):
                raise ValueError('Illegal move marked accepted')
            updated, changes, removals, kind = move_effects(board, positions, move)
            if result['changes'] != changes or result.get('removals', []) != removals:
                raise ValueError('Move/ID change mismatch')
            if result.get('move_kind', kind) != kind:
                raise ValueError('Move kind mismatch')
            if result.get('san', board.san(move)) != board.san(move):
                raise ValueError('SAN mismatch')
            board.push(move)
            positions = updated
        else:
            halted = True
            blockers.append({'frame': report['frame'], 'reason': result['status'],
                             'observed_changes': result.get('changes', [])})
        if result.get('fen_after', board.fen()) != board.fen():
            raise ValueError('History fen_after mismatch')
    if board.fen() != sequence['last_accepted_fen']:
        raise ValueError('Final FEN/history mismatch')
    moves = [r for r in sequence['reports'] if r['kind'] == 'move']
    if moves and moves[-1]['move']['status'] == 'legal_move_partial_observation':
        blockers.append({'frame': moves[-1]['frame'], 'reason': 'partial_observation'})
    return board, positions, blockers


def describe_move(board, move, positions):
    source, target = chess.square_name(move.from_square), chess.square_name(move.to_square)
    capture = board.is_capture(move)
    ep = board.is_en_passant(move)
    captured_square = move.to_square + (-8 if board.turn else 8) if ep else move.to_square
    captured = chess.square_name(captured_square) if capture else None
    return {'uci': move.uci(), 'san': board.san(move), 'from': source, 'to': target,
            'piece_id': next((i for i, sq in positions.items() if sq == source), None),
            'piece_type': chess.piece_name(board.piece_type_at(move.from_square)),
            'capture': capture, 'en_passant': ep, 'castling': board.is_castling(move),
            'captured_piece_id': next((i for i, sq in positions.items() if sq == captured), None),
            'promotion': chess.piece_name(move.promotion) if move.promotion else None,
            'tracker_can_observe_move': not bool(move.promotion)}


def advise(match, sequence, engine_path, *, seconds=2.0, depth=None):
    """Engine recommendation for the last accepted position, replayed from the full history."""
    if seconds <= 0 or not math.isfinite(seconds) or (depth is not None and depth < 1):
        raise ValueError('Positive finite search limit required')
    board, positions, blockers = replay(match, sequence)
    result = {'match_id': match['match_id'], 'position_basis': 'last_accepted_position',
              'starting_fen': board.root().fen(), 'fen': board.fen(),
              'accepted_moves_uci': [m.uci() for m in board.move_stack],
              'side_to_move': 'white' if board.turn else 'black',
              'observation_blockers': blockers, 'physical_board_requires_verification': bool(blockers),
              'robot_ready': False, 'chess_version': chess.__version__,
              'claimable_draw': board.can_claim_draw(), 'recommendation': None}
    outcome = board.outcome()
    if outcome:
        return dict(result, status='game_over', outcome=outcome.result(), termination=outcome.termination.name)
    with chess.engine.SimpleEngine.popen_uci(str(engine_path), timeout=ENGINE_START_TIMEOUT_S) as engine:
        engine.configure({'Threads': ENGINE_THREADS, 'Hash': ENGINE_HASH_MB})
        info = engine.analyse(board, chess.engine.Limit(time=seconds, depth=depth))
        result['engine'] = dict(engine.id, path=str(Path(engine_path).resolve()), sha256=engine_sha256(engine_path))
    pv = info.get('pv', [])
    if not pv or not board.is_legal(pv[0]):
        raise ValueError('Engine did not return a legal principal variation')
    score = info['score'].white()
    result.update(status='suggestion', recommendation=describe_move(board, pv[0], positions),
                  score_white={'centipawns': score.score(), 'mate_in': score.mate()},
                  principal_variation_uci=[m.uci() for m in pv],
                  principal_variation_san=board.variation_san(pv),
                  search={'seconds_limit': seconds, 'depth_limit': depth, 'threads': ENGINE_THREADS,
                          'hash_mb': ENGINE_HASH_MB,
                          **{k: info[k] for k in ('depth', 'seldepth', 'nodes', 'time', 'nps') if k in info}})
    return result


def engine_sha256(engine_path):
    """SHA-256 of the engine binary, cached per (path, size, mtime) so repeated suggestions do not re-read it."""
    path = Path(engine_path).resolve()
    stat = path.stat()
    return _file_sha256(str(path), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=8)
def _file_sha256(path, size, mtime_ns):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _local_engines(folder=None):
    """Stockfish executables below folder/stockfish*/ (default LOCAL_ENGINE_DIR): `*.exe` on Windows, executable
    files without a suffix elsewhere."""
    folder = LOCAL_ENGINE_DIR if folder is None else Path(folder)
    if not folder.is_dir():
        return []
    found = []
    for root in sorted(folder.glob('stockfish*')):
        for path in ([root] if root.is_file() else sorted(root.rglob('stockfish*'))):
            if not path.is_file():
                continue
            if os.name == 'nt' and path.suffix.lower() == '.exe':
                found.append(path)
            elif os.name != 'nt' and not path.suffix and os.access(path, os.X_OK):
                found.append(path)
    return found


def resolve_engine(explicit=None):
    """Engine path: explicit argument, STOCKFISH_EXECUTABLE, `stockfish` on PATH, or a single repo-local engine."""
    candidate = explicit or os.environ.get('STOCKFISH_EXECUTABLE') or shutil.which('stockfish')
    if not candidate:
        candidates = _local_engines()
        if len(candidates) == 1:
            candidate = str(candidates[0])
    if not candidate or not Path(candidate).is_file():
        raise ValueError('Stockfish not found: use --engine or STOCKFISH_EXECUTABLE')
    return str(Path(candidate).resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', type=Path, required=True)
    parser.add_argument('--match', type=Path, help='Default: match.json next to the sequence')
    parser.add_argument('--engine', help='Stockfish executable (default: STOCKFISH_EXECUTABLE, PATH, .cache/)')
    parser.add_argument('--seconds', type=float, default=2.0)
    parser.add_argument('--depth', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new file')
    try:
        match_path = args.match or args.sequence.with_name('match.json')
        match = json.loads(match_path.read_text(encoding='utf-8'))
        sequence = json.loads(args.sequence.read_text(encoding='utf-8'))
        result = advise(match, sequence, resolve_engine(args.engine), seconds=args.seconds, depth=args.depth)
        result['inputs'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (match_path, args.sequence)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, KeyError, OSError, chess.engine.EngineError, TimeoutError) as exc:
        parser.exit(2, f'Stockfish analysis failed: {exc}\n')


if __name__ == '__main__':
    main()
