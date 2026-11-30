"""ID transitions for legal standard-chess moves (promotion deliberately excluded)."""
import chess


def move_effects(board, positions, move):
    if board.chess960 or not board.is_legal(move) or move.promotion:
        raise ValueError('Unsupported or illegal move')
    by_square = {sq: i for i, sq in positions.items()}
    if len(by_square) != len(positions) or set(by_square) != {
            chess.square_name(s) for s in board.piece_map()}:
        raise ValueError('ID positions do not match board occupancy')
    source, target = chess.square_name(move.from_square), chess.square_name(move.to_square)
    changes = [{'id': by_square[source], 'from': source, 'to': target}]
    removals = []
    ep, castle = board.is_en_passant(move), board.is_castling(move)
    if board.is_capture(move):
        square = move.to_square + (-8 if board.turn else 8) if ep else move.to_square
        square = chess.square_name(square)
        removals.append({'id': by_square[square], 'from': square})
    if castle:
        rank = '1' if board.turn else '8'
        kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
        rook_from, rook_to = ('h', 'f') if kingside else ('a', 'd')
        changes.append({'id': by_square[rook_from+rank], 'from': rook_from+rank, 'to': rook_to+rank})
    updated = positions.copy()
    for item in removals:
        del updated[item['id']]
    for item in changes:
        updated[item['id']] = item['to']
    return updated, changes, removals, ('castling' if castle else 'en_passant' if ep else
                                      'capture' if removals else 'ordinary')
