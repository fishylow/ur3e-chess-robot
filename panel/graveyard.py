"""Graveyard: side slots beside the board for the pieces the robot captures (no GUI, no motion).

Board frame: origin at the outer a1 corner of the playing area, +x towards h1, +y towards a8 (vision/board_touch.py).
The slots form columns beside the a- or h-file at the height of the configured ranks; ranks 9–10 lie beyond rank 8.
"""
import math

import chess
import numpy as np

# The defaults leave room for opened fingers: the first column 70 mm from the playing-area edge clears the board rim
# with the fingers open at 45°, and a 60 mm column pitch with every second rank keeps a placed piece clear of its
# neighbours. 3 columns × 3 ranks = 9 slots.
DEFAULT = {'side': 'h', 'columns': 3, 'first_column_mm': 70., 'column_pitch_mm': 60., 'ranks': [10, 8, 6]}


def check_settings(settings=None):
    """[graveyard] validated, missing keys from DEFAULT. An unknown key is an error (a misspelt key must not fall
    back to the default silently)."""
    unknown = sorted(set(settings or {}) - set(DEFAULT))
    if unknown:
        raise ValueError(f"Unknown [graveyard] key(s): {', '.join(unknown)}; allowed: {', '.join(sorted(DEFAULT))}")
    out = dict(DEFAULT, **(settings or {}))
    if out['side'] not in ('a', 'h'):
        raise ValueError('graveyard.side: "a" or "h" (the side of the board the graveyard is on)')
    if not isinstance(out['columns'], int) or not 1 <= out['columns'] <= 4:
        raise ValueError('graveyard.columns: 1…4')
    first = out['first_column_mm']
    if not isinstance(first, (int, float)) or not math.isfinite(first) or not 45. <= first <= 200.:
        raise ValueError('graveyard.first_column_mm: 45…200 mm (playing-area edge to the centre of the first column)')
    pitch = out['column_pitch_mm']
    if not isinstance(pitch, (int, float)) or not math.isfinite(pitch) or not 40. <= pitch <= 100.:
        raise ValueError('graveyard.column_pitch_mm: 40…100 mm (column spacing)')
    ranks = out['ranks']
    if (not isinstance(ranks, list) or not ranks or len(set(ranks)) != len(ranks)
            or not all(isinstance(r, int) and 1 <= r <= 10 for r in ranks)):
        raise ValueError('graveyard.ranks: different ranks 1…10 (9–10: beyond rank 8)')
    return out


def layout(settings=None, square_mm=46., T_base_board=None, reach_mm=None):
    """Slots in layout order: [(name, [x, y] in the board frame, m)]; the choice for a capture: order_slots.

    The first column's centre is first_column_mm from the playing-area edge, the others column_pitch_mm further out.
    Layout order: the inner column with the configured ranks, then the next column. Name: t + side + column + _ +
    rank (e.g. th1_8). With T_base_board and reach_mm = (near, far) in mm, slots whose distance from the base z axis
    lies outside are skipped (advisory model limit; MoveIt planning decides the actual reach)."""
    cfg = check_settings(settings)
    s = square_mm/1000
    pitch = cfg['column_pitch_mm']/1000
    out = []
    for column in range(1, cfg['columns']+1):
        offset = cfg['first_column_mm']/1000+(column-1)*pitch
        x = 8*s+offset if cfg['side'] == 'h' else -offset
        for rank in cfg['ranks']:
            xy = [x, (rank-.5)*s]
            if T_base_board is not None and reach_mm is not None:
                base = np.asarray(T_base_board, float) @ [xy[0], xy[1], 0., 1.]
                distance = 1000*math.hypot(base[0], base[1])
                if not reach_mm[0] <= distance <= reach_mm[1]:
                    continue
            out.append((f"t{cfg['side']}{column}_{rank}", xy))
    return out


def order_slots(slots, source, square_mm=46.):
    """Free slots with the one nearest to the captured piece's square first (ties keep the layout order).

    A near slot keeps the transfer short and usually in the same IK branch as the pick, so the wrist need not turn
    over between pick and place."""
    s = square_mm/1000
    f, r = chess.square_file(chess.parse_square(source)), chess.square_rank(chess.parse_square(source))
    centre = ((f+.5)*s, (r+.5)*s)
    return sorted(slots, key=lambda item: round(math.hypot(item[1][0]-centre[0], item[1][1]-centre[1]), 9))
