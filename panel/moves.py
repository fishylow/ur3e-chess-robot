"""A chess move as physical robot steps, the stored capture plan check and board indicators (no GUI, no motion).

The bridge never places a piece on an occupied square, so a captured piece leaves the board first: the robot puts it
on a graveyard slot (graveyard.py), or the operator removes it by hand. The captured piece's square is left out of the
occupied squares of the move. Castling is two moves (king, then rook). Promotion is not supported.
"""
import chess

PIECE_NAMES = {chess.PAWN: 'pawn', chess.KNIGHT: 'knight', chess.BISHOP: 'bishop', chess.ROOK: 'rook',
               chess.QUEEN: 'queen', chess.KING: 'king'}


def piece_text(piece):
    return ('white ' if piece.color else 'black ') + PIECE_NAMES[piece.piece_type]


def robot_steps(board, uci):
    """Physical steps of a legal move, from the position BEFORE the move.

    Returns {'steps': [{'from', 'to', 'occupied'}], 'remove': {'square', 'piece', 'symbol'} | None, 'castling',
    'promotion', 'uci', 'san', 'fen_before'}."""
    move = chess.Move.from_uci(uci)
    if move not in board.legal_moves:
        raise ValueError(f'Not a legal move in this position: {uci}')
    if move.promotion:
        return {'steps': [], 'remove': None, 'castling': False,
                'promotion': chess.piece_name(move.promotion), 'uci': uci, 'san': board.san(move)}
    occupied = {chess.square_name(sq) for sq in board.piece_map()}
    remove = None
    if board.is_capture(move):
        captured_sq = (move.to_square + (-8 if board.turn else 8)) if board.is_en_passant(move) else move.to_square
        captured = board.piece_at(captured_sq)
        remove = {'square': chess.square_name(captured_sq), 'piece': piece_text(captured),
                  'symbol': captured.unicode_symbol()}
        occupied.discard(remove['square'])
    src, dst = chess.square_name(move.from_square), chess.square_name(move.to_square)
    steps = [{'from': src, 'to': dst, 'occupied': sorted(occupied)}]
    if board.is_castling(move):
        rank = '1' if board.turn else '8'
        rook_from, rook_to = (('h'+rank, 'f'+rank) if board.is_kingside_castling(move) else ('a'+rank, 'd'+rank))
        after_king = (occupied - {src}) | {dst}
        steps.append({'from': rook_from, 'to': rook_to, 'occupied': sorted(after_king)})
    return {'steps': steps, 'remove': remove, 'castling': board.is_castling(move), 'promotion': None,
            'uci': uci, 'san': board.san(move), 'fen_before': board.fen()}


def check_pending(plan, board, match_id, robot_color):
    """A stored (capture) plan may only be continued in exactly the state it was planned from.

    Raises ValueError with the reason; the caller plans again with ▶ Robot move."""
    if not plan:
        raise ValueError('No capture is waiting for removal.')
    if plan.get('match_id') != match_id:
        raise ValueError('The stored capture belongs to another match; press ▶ Robot move for a new plan.')
    if plan.get('robot_color') != robot_color:
        raise ValueError('The stored capture was planned for the other robot colour; press ▶ Robot move for a new '
                         'plan.')
    if plan.get('fen_before') != board.fen():
        raise ValueError(f"The position changed since {plan.get('san', plan.get('uci'))} was planned; "
                         'press ▶ Robot move for a new plan.')
    if board.turn != (robot_color == 'white'):
        raise ValueError("It is not the robot's turn.")
    if chess.Move.from_uci(plan['uci']) not in board.legal_moves:
        raise ValueError(f"{plan['uci']} is not legal in the current position.")
    return plan


def attacked_pieces(board):
    """Squares of the pieces the opponent attacks, per colour."""
    out = {chess.WHITE: [], chess.BLACK: []}
    for square, piece in board.piece_map().items():
        if board.is_attacked_by(not piece.color, square):
            out[piece.color].append(chess.square_name(square))
    return out


def captured_pieces(board):
    """Captured pieces compared with the starting position (white, black) as Unicode symbols."""
    start = board.root()
    out = {}
    for color in (chess.WHITE, chess.BLACK):
        lost = []
        for kind in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
            n = len(start.pieces(kind, color)) - len(board.pieces(kind, color))
            lost += [chess.Piece(kind, color).unicode_symbol()] * max(0, n)
        out[color] = lost
    return out
