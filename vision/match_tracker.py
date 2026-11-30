"""Per-match piece IDs and observation of standard chess moves except promotion.

Positions come from the piece tops (all at equal height), not from the ground-board homography. The operator confirms
the standard starting position and the side white plays from. Piece identity is either a marker ID (ArUco) or, for
chess symbols, a per-match ID assigned here from the expected position (assign_symbol_ids).

Lattice coordinates (`xy`, in squares) are those of the reference top plane: origin at the outer a8 corner of the
board as seen in the reference image, x towards h8, y towards a1; H_reference_top_to_image maps them to image px.
"""
import argparse
import hashlib
from pathlib import Path

import chess
import cv2
import numpy as np
from chess_state import move_effects

from drawing import annotate_pieces, label_scale
from homography import board_in_front, project
from io_utils import read_image, read_json, save_image, write_json

# A piece must stand near a square centre to take an ID. Recorded symbol sessions (8 sessions, 1702 real piece tops
# via H_reference): real <= 0.18 square from the centre; persistent shadow glyphs at 0.29-0.39 square.
FREE_SNAP_SQUARES = .25
# A candidate that is not on the square of an expected same-colour piece must be a clear glyph. Same data: real piece
# tops score >= 0.644 / type margin >= 0.036 (moved pieces >= 0.686 / >= 0.064, n = 28); phantoms score <= 0.656 /
# type margin <= 0.037 (n = 15).
UNEXPECTED_MIN_SCORE = .65
UNEXPECTED_MIN_TYPE_MARGIN = .05
# Systematic offset of the unmoved pieces from their square centres (camera or board moved since the reference).
# Same data: median offset per frame <= 0.053 square (57 tracked frames). Above SHIFT_MAX the within-square pairing
# used for the correction is no longer trustworthy (a 0.5-square shift pairs pieces with the neighbouring squares).
SHIFT_WARN_SQUARES = .15
SHIFT_MAX_SQUARES = .35
# Upper bound on enumerated symbol ID assignments; more means the observation is too ambiguous to use.
MAX_ID_ALTERNATIVES = 16
# Type conflicts on expected squares tolerated before a symbol observation is unreliable: max(2, 20 % of them).
MAX_TYPE_MISMATCHES, MAX_TYPE_MISMATCH_FRACTION = 2, .2
# A located piece must be within SNAP_SQUARES of a square centre; beyond BOARD_MARGIN_SQUARES outside the board it is
# off the board (graveyard, table), in between it is uncertain.
SNAP_SQUARES = .25
BOARD_MARGIN_SQUARES = .25
# Starting reference: every piece within this distance of its square after the bootstrap fit.
BOOTSTRAP_MAX_ERROR_SQUARES = .25
# Dense registration (piece tops -> reference) with RANSAC: threshold max(3 px, 0.4 x median marker size).
RANSAC_MIN_PX, RANSAC_MARKER_FRACTION = 3., .4
# Real pieces are not perfectly centred: the dense fit keeps the validated 14-inlier requirement for full positions
# and scales it down after captures (half the visible pieces, at least 6).
MAX_REQUIRED_INLIERS, MIN_REQUIRED_INLIERS = 14, 6
# Inliers must span at least 3 squares in both directions and 8 square units of area, or the fit is underdetermined.
MIN_SUPPORT_SPAN, MIN_SUPPORT_AREA = 3, 8
# Dense registration needs this many visible active pieces and at most MAX_MISSING_PIECES unseen ones.
MIN_DENSE_PIECES, MAX_MISSING_PIECES = 8, 2
# One half-move moves at most two pieces (castling).
MAX_MOVED_PIECES = 2


def observations(result):
    pieces = result['pieces']
    ids = [int(p['id']) for p in pieces]
    if len(ids) != len(set(ids)) or any(p.get('duplicate_id') for p in pieces):
        raise ValueError('Duplicate ID: ambiguous observation')
    if any(i not in range(1, 33) for i in ids):
        raise ValueError('Unexpected piece ID')
    return {str(p['id']): p for p in pieces}


def select_start_symbols(result):
    """Symbol pieces for a new match: the 16 highest-scoring detections of each army; the rest (shadows, off-board
    glyphs) are dropped and counted in `symbol_dropped`. IDs 1..32 in image order (create_match maps them to squares).
    """
    pieces = result['pieces']
    keep = []
    for color in ('white', 'black'):
        group = [p for p in pieces if p.get('color') == color]
        if len(group) < 16:
            raise ValueError(f'The starting position needs 16 {color} pieces; {len(group)} are visible.')
        # By glyph score: distance to the army's median keeps weak shadows and can drop the corner rooks.
        group.sort(key=lambda p: -p.get('score', 0.))
        keep += group[:16]
    keep.sort(key=lambda p: (p['marker_centre_px'][1], p['marker_centre_px'][0]))
    pieces = [dict(p, id=i) for i, p in enumerate(keep, 1)]
    return dict(result, pieces=pieces, symbol_dropped=len(result['pieces'])-32)


def symbol_type_check(match, result):
    """Compare the classified glyph types with the standard starting position (IDs from create_match)."""
    by_id = {str(p['id']): p for p in result['pieces']}
    wrong = []
    for i, m in match['id_mapping'].items():
        p = by_id[i]
        if p['color'] != m['color']:
            raise ValueError(f"{m['start_square']}: the piece is {p['color']}, the starting position expects "
                             f"{m['color']}.")
        if p['type'] != m['type']:
            wrong.append({'square': m['start_square'], 'expected': m['type'], 'seen': p['type'], 'score': p['score']})
    return wrong


def _square_at(x, y):
    """Square name of board-plane coordinates (x right, y down, a8 at the origin), or None off the board."""
    if not (0 <= x < 8 and 0 <= y < 8):
        return None
    return chess.square_name(chess.square(int(x), 7-int(y)))


def _where(x, y):
    sq = _square_at(x, y)
    if sq is not None:
        return sq
    return 'edge near ' + _square_at(float(np.clip(x, 0, 7.99)), float(np.clip(y, 0, 7.99)))


def _board_correction(xy, centres):
    """Board-plane correction from unmoved pieces: xy (via H_reference) of each piece → its square centre.
    Returns (3x3 matrix, magnitude of the median offset in squares). Similarity with ≥ 6 points (RANSAC, sane scale
    and rotation only), otherwise translation by the median offset; identity with fewer than 2 points."""
    xy, centres = np.asarray(xy, float).reshape(-1, 2), np.asarray(centres, float).reshape(-1, 2)
    if len(xy) < 2:
        return np.eye(3), 0.
    offset = np.median(xy-centres, axis=0)
    correction = np.eye(3)
    correction[:2, 2] = -offset
    if len(xy) >= 6:
        m, inliers = cv2.estimateAffinePartial2D(xy, centres, method=cv2.RANSAC, ransacReprojThreshold=.2)
        if m is not None and np.count_nonzero(inliers) >= max(4, len(xy)//2):
            scale, angle = np.hypot(m[0, 0], m[1, 0]), np.degrees(np.arctan2(m[1, 0], m[0, 0]))
            if abs(scale-1) < .1 and abs(angle) < 10:
                correction = np.r_[m, [[0., 0., 1.]]]
    return correction, float(np.hypot(*offset))


def _clear_glyph(piece):
    return (piece.get('score', 0.) >= UNEXPECTED_MIN_SCORE
            and piece.get('type_margin', 0.) >= UNEXPECTED_MIN_TYPE_MARGIN)


def _matchings(dets, edges):
    """Every assignment that gives each detection a distinct candidate ID (at most MAX_ID_ALTERNATIVES + 1)."""
    out = []

    def extend(n, current):
        if len(out) > MAX_ID_ALTERNATIVES:
            return
        if n == len(dets):
            out.append(dict(current))
            return
        for i in edges[dets[n]]:
            if i not in current.values():
                current[dets[n]] = i
                extend(n+1, current)
                del current[dets[n]]
    extend(0, {})
    return out


def assign_symbol_ids(result, match, expected):
    """Per-match IDs for symbol pieces (no marker IDs).

    1. Registration: detections inside the square of an expected same-colour piece give the systematic offset of the
       reference (camera or board moved); the board coordinates are corrected before the assignment.
    2. Per square and colour only the detection nearest the centre counts. On the square of an expected same-colour
       piece it keeps that ID if it is within FREE_SNAP_SQUARES of the centre.
    3. Other candidates must be near a centre and clear glyphs (score / type margin); each of them takes an unseen
       ID of its colour (same glyph type if any). If several assignments are possible, all of them are returned
       (`symbol_alternatives`) and the move assessment decides by chess legality; tie-breaking never uses ID order.
    Inconsistent observations (too large shift, many type conflicts, more clear candidates than free IDs) are flagged
    `symbol_unreliable`; locate() then refuses them. Rejected candidates that could have taken an unseen ID are listed
    in `symbol_unexplained` (assess_move does not claim an unchanged board if a missing piece could legally have moved
    there). Off-board and duplicate candidates are dropped."""
    h = np.asarray(match['H_reference_top_to_image'], float)
    pieces = result['pieces']
    if not pieces:
        return dict(result, pieces=[])
    mapping = match['id_mapping']
    at = {sq: i for i, sq in expected.items()}
    xy = project([p['marker_centre_px'] for p in pieces], np.linalg.inv(h))
    warnings, unreliable = [], False

    # 1. Register first: unmoved pieces stand inside their expected squares (unless the shift exceeds half a square).
    nearest = {}
    for k, (p, (x, y)) in enumerate(zip(pieces, xy)):
        i = at.get(_square_at(x, y)) if np.isfinite([x, y]).all() else None
        if i is not None and mapping[i]['color'] == p['color']:
            d = np.hypot(*(xy[k]-square_xy(expected[i])))
            if i not in nearest or d < nearest[i][0]:
                nearest[i] = (d, k)
    pairs = sorted((k, i) for i, (_, k) in nearest.items())
    correction, shift = _board_correction([xy[k] for k, _ in pairs], [square_xy(expected[i]) for _, i in pairs])
    xy = project(xy, correction)
    if shift > SHIFT_MAX_SQUARES:
        warnings.append(f'reference shift {shift:.2f} squares: too large for symbol identification')
        unreliable = True

    # 2. Group by square and colour; the detection nearest the centre (clear glyphs first off the expected squares).
    groups, rejected = {}, []
    for k, (p, (x, y)) in enumerate(zip(pieces, xy)):
        if (not np.isfinite([x, y]).all() or x < -BOARD_MARGIN_SQUARES or x > 8+BOARD_MARGIN_SQUARES
                or y < -BOARD_MARGIN_SQUARES or y > 8+BOARD_MARGIN_SQUARES):
            continue      # off the board (graveyard, table): no ID
        d = float(np.hypot(x-np.clip(np.floor(x), 0, 7)-.5, y-np.clip(np.floor(y), 0, 7)-.5))
        sq = _square_at(x, y)
        if sq is None:
            rejected.append((k, d, 'off-centre'))     # board margin: never within the snap distance
            continue
        i = at.get(sq)
        own = i is not None and mapping[i]['color'] == p['color']
        groups.setdefault((sq, p['color']), []).append((k, d, i if own else None))
    assigned, used, free, mismatches = {}, set(), [], 0
    for (sq, color), members in sorted(groups.items()):
        i = members[0][2]
        if i is not None:
            k, d, _ = min(members, key=lambda m: (m[1] > FREE_SNAP_SQUARES, m[1], -pieces[m[0]].get('score', 0.)))
            if d <= FREE_SNAP_SQUARES:
                assigned[k] = i
                used.add(i)
                mismatches += pieces[k]['type'] != mapping[i]['type']
            else:
                rejected.append((k, d, 'off-centre'))
        else:
            k, d, _ = min(members, key=lambda m: (not _clear_glyph(pieces[m[0]]) or m[1] > FREE_SNAP_SQUARES, m[1],
                                                  -pieces[m[0]].get('score', 0.)))
            if d > FREE_SNAP_SQUARES:
                rejected.append((k, d, 'off-centre'))
            elif not _clear_glyph(pieces[k]):
                rejected.append((k, d, 'weak'))
            else:
                free.append(k)
        # The other detections of the group are duplicates of the same square: dropped.
    if mismatches > max(MAX_TYPE_MISMATCHES, MAX_TYPE_MISMATCH_FRACTION*len(assigned)):
        warnings.append(f'{mismatches} of {len(assigned)} pieces on expected squares show another type')
        unreliable = True

    # 3. Candidates off the expected squares take the unseen IDs of their colour; enumerate every assignment.
    per_color = []
    for color in ('white', 'black'):
        dets = sorted(k for k in free if pieces[k]['color'] == color)
        ids = sorted((i for i in expected if i not in used and mapping[i]['color'] == color),
                     key=lambda i: expected[i])
        edges = {}
        for k in dets:
            same = [i for i in ids if mapping[i]['type'] == pieces[k]['type']]
            edges[k] = same or ids     # a misread glyph type may take any unseen ID of its colour
        options = _matchings(dets, edges)
        if not options:
            names = ', '.join(f"{_where(*xy[k])} {pieces[k]['type']}" for k in dets)
            warnings.append(f'{color} candidates {names}: not enough unseen {color} IDs')
            unreliable = True
            options = [{}]
        per_color.append(options)
    alternatives = [{**w, **b} for w in per_color[0] for b in per_color[1]]
    if len(alternatives) > MAX_ID_ALTERNATIVES:
        warnings.append(f'more than {MAX_ID_ALTERNATIVES} possible ID assignments')
        unreliable = True
        alternatives = alternatives[:1]

    def cost(option):
        return (sum((mapping[i]['type'] != pieces[k]['type']) + np.hypot(*(xy[k]-square_xy(expected[i])))/16
                    for k, i in option.items()),
                sorted((k, expected[i]) for k, i in option.items()))
    alternatives.sort(key=cost)
    # A rejected candidate matters only if an ID of its colour is still unseen (every alternative leaves the same
    # number of unseen IDs per colour): it may be the missing piece, so the board must not be claimed unchanged.
    taken = used | set(alternatives[0].values())
    unseen_colors = {mapping[i]['color'] for i in expected if i not in taken}
    unexplained = [(k, d, reason) for k, d, reason in rejected if pieces[k]['color'] in unseen_colors]
    for k, d, reason in unexplained:
        p = pieces[k]
        detail = (f"score {p.get('score', 0.):.2f}, margin {p.get('type_margin', 0.):.2f}" if reason == 'weak'
                  else f'{d:.2f} squares from the centre')
        warnings.append(f"{reason} candidate {_where(*xy[k])} {p['color']} {p['type']} ignored ({detail})")

    def labelled(option):
        chosen = {**assigned, **option}
        return [dict(pieces[k], id=int(chosen[k])) for k in sorted(chosen)]
    out = labelled(alternatives[0])
    extra = dict(symbol_unassigned=len(pieces)-len(out), symbol_warnings=warnings,
                 symbol_unexplained=[{'square': _square_at(*xy[k]), 'color': pieces[k]['color'],
                                      'type': pieces[k]['type'], 'reason': reason} for k, _, reason in unexplained],
                 symbol_reference_shift_squares=shift, symbol_type_mismatches=mismatches)
    if unreliable:
        extra['symbol_unreliable'] = True
    if len(alternatives) > 1:
        extra['symbol_alternatives'] = [labelled(option) for option in alternatives[1:]]
    return dict(result, pieces=out, **extra)


def square_xy(square):
    """Lattice centre of a square name (x towards h, y towards rank 1; a8 centre = (0.5, 0.5))."""
    s = chess.parse_square(square)
    return [chess.square_file(s)+.5, 7.5-chess.square_rank(s)]


def create_match(result, match_id, white_side):
    """Match reference from a complete standard starting position (32 IDs) seen with white at `white_side`."""
    if not match_id.strip() or white_side not in ('bottom', 'top'):
        raise ValueError('Explicit match ID and white side (top/bottom) required')
    obs = observations(result)
    if set(obs) != {str(i) for i in range(1, 33)}:
        raise ValueError('Starting assignment needs all 32 unique IDs')
    # Bootstrap requires a reference where the four rows do not overlap in image y.
    ordered = sorted(obs.values(), key=lambda p: p['marker_centre_px'][1])
    mapping = {}
    img, obj = [], []
    board = chess.Board()
    for group, row in enumerate((0, 1, 6, 7)):
        pieces = sorted(ordered[group*8:(group+1)*8], key=lambda p: p['marker_centre_px'][0])
        for col, piece in enumerate(pieces):
            file = col if white_side == 'bottom' else 7-col
            rank = 7-row if white_side == 'bottom' else row
            square = chess.square(file, rank)
            chess_piece = board.piece_at(square)
            mapping[str(piece['id'])] = {'start_square': chess.square_name(square),
                'type': chess.piece_name(chess_piece.piece_type),
                'color': 'white' if chess_piece.color else 'black'}
            obj.append(square_xy(chess.square_name(square)))
            img.append(piece['marker_centre_px'])
    h, _ = cv2.findHomography(np.array(obj, float), np.array(img, float), 0)
    if h is None:
        raise ValueError('Starting layout cannot be fitted')
    residual = np.linalg.norm(project(img, np.linalg.inv(h))-obj, axis=1)
    if not np.isfinite(residual).all() or residual.max() > BOOTSTRAP_MAX_ERROR_SQUARES:
        raise ValueError('Uncertain starting rows: choose a less rotated complete reference')
    match = {'match_id': match_id, 'white_side_reference': white_side, 'id_mapping': mapping,
            'geometry_version': 2, 'camera_geometry_id': result.get('camera_geometry_id'),
            'H_reference_top_to_image': h.tolist(),
            'reference_points_px': {i: list(p['marker_centre_px']) for i, p in obs.items()},
            'starting_fen': board.fen(), 'reference_image_sha256': result.get('input_sha256'),
            'bootstrap_max_error_squares': float(residual.max()),
            'assumptions': ['Operator confirms standard starting position and white side.',
                            'All marker centres are at equal height, above piece centres.',
                            'Image rows of the reference do not overlap.',
                            'Assignment applies to this match only.'],
            'robot_ready': False}
    initial = {i: p['start_square'] for i, p in mapping.items()}
    check = locate(result, match, initial, match_id)
    if check['status'] != 'positions_observed' or check['positions'] != initial:
        raise ValueError('Self-check of the starting reference failed.')
    match['self_check_passed'] = True
    return match


def commit_reference(match, observation, move):
    """Commit only positively observed moved IDs after an accepted chess transition."""
    if not move.get('state_updated'):
        return
    points = dict(match['reference_points_px'])
    k = move.get('observation_alternative', 0)
    measured = (observation['alternatives'][k-1] if k else observation)['observed_reference_points_px']
    for change in move['changes']:
        points[change['id']] = measured[change['id']]
    for removal in move.get('removals', []):
        points.pop(removal['id'], None)
    match['reference_points_px'] = points


def locate(result, match, expected, match_id):
    """Squares of the visible active IDs in `result`, given the expected position before this frame.

    Registers the frame to the match reference (dense homography of the piece tops, or for symbol pieces the
    reference corrected by the unmoved pieces), then snaps every piece to a square. Never raises for a poor frame:
    the status says whether the positions can be used."""
    if match_id != match['match_id']:
        raise ValueError('Wrong match ID; do not reuse another match assignment')
    if match.get('geometry_version') != 2:
        raise ValueError('Old reference geometry: a new starting reference is required.')
    if match.get('camera_geometry_id') != result.get('camera_geometry_id'):
        raise ValueError('The camera or its profile changed: a new starting reference is required.')
    obs = observations(result)
    unknown = set(obs)-set(match['id_mapping'])
    if unknown:
        raise ValueError('Unknown ID for this match')
    retired = sorted(set(obs)-set(expected), key=int)
    active = {i: p for i, p in obs.items() if i in expected}
    missing = sorted(set(expected)-set(active), key=int)
    warnings = list(result.get('symbol_warnings', []))
    symbols = any(p.get('identity_source') == 'symbol' for p in obs.values())

    def failed(status):
        out = {'status': status, 'missing_ids': missing, 'positions': {}}
        if warnings:
            out['warnings'] = warnings
        return out
    if result.get('symbol_unreliable'):
        return failed('ambiguous_positions')
    dense = len(active) >= max(MIN_DENSE_PIECES, len(expected)-MAX_MISSING_PIECES)
    if not dense and not (symbols and active and len(active) >= len(expected)-MAX_MISSING_PIECES):
        return failed('insufficient_observation')
    ids = sorted(active, key=int)
    b = np.array([obs[i]['marker_centre_px'] for i in ids], float)
    reference_h = np.asarray(match['H_reference_top_to_image'], float)
    centres = np.array([square_xy(expected[i]) for i in ids], float)
    h, threshold_px, method = None, None, 'homography'
    if dense:
        a = np.array([match['reference_points_px'][i] for i in ids], float)
        sizes = [np.mean(np.linalg.norm(np.diff(np.r_[np.array(obs[i]['corners_px']),
                            [obs[i]['corners_px'][0]]], axis=0), axis=1)) for i in ids]
        threshold_px = max(RANSAC_MIN_PX, RANSAC_MARKER_FRACTION*float(np.median(sizes)))
        registration, inliers = cv2.findHomography(a, b, cv2.RANSAC, threshold_px)
        # Too few inliers means inconsistent pieces, not a sparse board: no fallback.
        required = max(MIN_REQUIRED_INLIERS, min(MAX_REQUIRED_INLIERS, (len(ids)+1)//2))
        if registration is not None and np.count_nonzero(inliers) < required:
            return failed('registration_failed')
        if registration is not None:
            support = project(a[inliers.ravel() > 0], np.linalg.inv(reference_h))
            if (np.ptp(support, axis=0).min() >= MIN_SUPPORT_SPAN and
                    cv2.contourArea(cv2.convexHull(np.float32(support))) >= MIN_SUPPORT_AREA):
                h, inlier_count = registration @ reference_h, int(np.count_nonzero(inliers))
    if h is None:
        # Underdetermined registration (few pieces or support without spread): symbol pieces fall back to the
        # bootstrap reference (32 pieces at match start), corrected by the unmoved pieces. At most two active IDs
        # (castling) may be off their expected squares, as in one legal half-move.
        if not symbols:
            return failed('registration_failed')
        xy0 = project(b, np.linalg.inv(reference_h))
        inside = np.all(np.abs(xy0-centres) < .5, axis=1)
        if inside.sum() < max(2, len(ids)-MAX_MOVED_PIECES):
            return failed('registration_failed')
        correction, shift = _board_correction(xy0[inside], centres[inside])
        if shift > SHIFT_MAX_SQUARES:
            warnings.append(f'reference shift {shift:.2f} squares: too large without registration support')
            return failed('registration_failed')
        h, inlier_count = reference_h @ np.linalg.inv(correction), int(inside.sum())
        method = 'reference_' + ('translation' if np.allclose(correction[:2, :2], np.eye(2)) else 'similarity')
    registration = h @ np.linalg.inv(reference_h)
    if not board_in_front(h):
        return failed('registration_failed')
    xy = project(b, np.linalg.inv(h))
    nearest = np.floor(xy)+.5
    errors = np.linalg.norm(xy-nearest, axis=1)
    positions, uncertain, offboard = {}, [], []
    for i, point, error in zip(ids, xy, errors):
        if np.isfinite(point).all() and (np.any(point < -BOARD_MARGIN_SQUARES)
                                         or np.any(point > 8+BOARD_MARGIN_SQUARES)):
            offboard.append(i)
        elif not np.isfinite(point).all() or error > SNAP_SQUARES or np.any(point < 0) or np.any(point >= 8):
            uncertain.append(i)
        else:
            positions[i] = chess.square_name(chess.square(int(point[0]), 7-int(point[1])))
    collisions = len(set(positions.values())) != len(positions)
    retired_on_board = []
    if retired:
        retired_xy = project([obs[i]['marker_centre_px'] for i in retired], np.linalg.inv(h))
        retired_on_board = [i for i, p in zip(retired, retired_xy)
                            if not np.isfinite(p).all() or (np.all(p >= -BOARD_MARGIN_SQUARES)
                                                            and np.all(p <= 8+BOARD_MARGIN_SQUARES))]
    measured = project(b, np.linalg.inv(registration))
    diagnostics = [{'id': i, 'expected_square': expected[i],
                    'observed_square': positions.get(i), 'snap_error_squares': float(e),
                    'xy_squares': p.tolist()} for i, p, e in zip(ids, xy, errors)
                   if i in uncertain or positions.get(i) != expected[i]]
    # Systematic offset of the unmoved pieces from the bootstrap reference (camera or board moved).
    unmoved = [n for n, i in enumerate(ids) if positions.get(i) == expected[i]]
    shift = None
    if len(unmoved) >= 2:
        offsets = project(b[unmoved], np.linalg.inv(reference_h))-centres[unmoved]
        shift = float(np.hypot(*np.median(offsets, axis=0)))
        if shift > SHIFT_WARN_SQUARES:
            warnings.append(f'reference shift {shift:.2f} squares')
    out = {'status': 'ambiguous_positions' if uncertain or collisions or retired_on_board else 'positions_observed',
           'diagnostics': diagnostics,
           'observed_reference_points_px': {i: p.tolist() for i, p in zip(ids, measured)},
           'positions': positions, 'missing_ids': missing, 'uncertain_ids': uncertain,
           'offboard_ids': offboard, 'retired_visible_ids': retired,
           'retired_on_board_ids': retired_on_board,
           'collision': collisions, 'registration_inliers': inlier_count, 'registration': method,
           'ransac_threshold_px': threshold_px, 'max_snap_error_squares': float(errors.max()),
           'reference_shift_squares': shift,
           'H_piece_top_plane_to_image': h.tolist(), 'position_source': 'equal_height_top_plane',
           'ground_board_detected': result['board']['status'] == 'board_found',
           'robot_ready': False}
    if result.get('symbol_unexplained'):
        out['unexplained_candidates'] = list(result['symbol_unexplained'])
    if result.get('symbol_alternatives'):
        # Other possible ID assignments of the same detections; assess_move decides by chess legality.
        out['alternatives'] = []
        for pieces in result['symbol_alternatives']:
            other = locate(dict(result, pieces=pieces, symbol_alternatives=None, symbol_warnings=[]),
                           match, expected, match_id)
            out['alternatives'].append(dict(
                {k: other.get(k) for k in ('status', 'positions', 'missing_ids', 'offboard_ids',
                                           'observed_reference_points_px')},
                image_points_px={str(p['id']): p['marker_centre_px'] for p in pieces}))
    if warnings:
        out['warnings'] = warnings
    return out


def reachable_by_missing(board, expected, missing, candidates):
    """True if a rejected candidate stands on a square that an unseen piece of its colour reaches by a legal move."""
    targets = {(c['square'], c['color']) for c in candidates if c.get('square')}
    unseen = {expected[i] for i in missing}
    color = 'white' if board.turn else 'black'
    return any(chess.square_name(m.from_square) in unseen and (chess.square_name(m.to_square), color) in targets
               for m in board.legal_moves)


def assess_move(board, expected, observation):
    """Explain the change from `expected` to the observation by exactly one legal half-move (no promotion).

    Pushes the move on `board` and returns (report, updated positions) only for a single consistent candidate;
    otherwise the board and positions are unchanged and the status says why."""
    positions = observation.get('positions', {})
    missing = sorted(set(expected)-set(positions), key=int)
    base = {'fen_before': board.fen(), 'fen_after': board.fen(), 'state_updated': False,
            'complete_observation': not missing, 'missing_ids': missing}
    warnings = list(observation.get('warnings', []))
    if warnings:
        base['warnings'] = warnings
    # Symbol pieces: every possible ID assignment of the same detections (the first one is `positions`).
    variants = [observation]+list(observation.get('alternatives', []))
    for variant in variants:
        seen = variant.get('positions', {})
        if (variant['status'] != 'positions_observed' or set(seen)-set(expected)
                or len(set(seen.values())) != len(seen)):
            return dict(base, status='uncertain_observation'), expected.copy()
    changes = [{'id': i, 'from': expected[i], 'to': sq}
               for i, sq in positions.items() if expected[i] != sq]
    if not any(expected[i] != sq for variant in variants for i, sq in variant['positions'].items()):
        if reachable_by_missing(board, expected, missing, observation.get('unexplained_candidates') or []):
            # A rejected candidate may be an unseen piece after a legal move: do not claim an unchanged board.
            return dict(base, status='uncertain_observation', changes=[]), expected.copy()
        return dict(base, status='no_observed_move', changes=[]), expected.copy()
    candidates = []
    for k, variant in enumerate(variants):
        seen, offboard = variant['positions'], set(variant.get('offboard_ids') or [])
        for move in list(board.legal_moves):
            if move.promotion:
                continue
            updated, moves, removals, kind = move_effects(board, expected, move)
            # Every moved piece must be positively seen at its destination (both castle pieces).
            if any(seen.get(c['id']) != c['to'] for c in moves):
                continue
            if any(updated.get(i) != sq for i, sq in seen.items()):
                continue
            if offboard - {r['id'] for r in removals}:
                continue
            candidates.append((k, move, updated, moves, removals, kind))
    if len(candidates) != 1:
        status = 'ambiguous_move' if candidates else 'illegal_move'
        for change in changes:
            piece = board.piece_at(chess.parse_square(change['from']))
            if piece and piece.piece_type == chess.PAWN and change['to'][1] in '18':
                status = 'unsupported_promotion'
        out = dict(base, status=status, changes=changes, candidate_count=len(candidates))
        if len(variants) > 1:
            out['id_alternatives'] = len(variants)
        return out, expected.copy()
    k, move, updated, changes, removals, kind = candidates[0]
    seen, offboard = variants[k]['positions'], variants[k].get('offboard_ids') or []
    unresolved = sorted(set(updated)-set(seen), key=int)
    base['missing_ids'] = sorted(set(expected)-set(seen), key=int)
    base['complete_observation'] = not unresolved
    base['unobserved_remaining_ids'] = unresolved
    san = board.san(move)
    board.push(move)
    out = dict(base, status='legal_move' if base['complete_observation'] else 'legal_move_partial_observation',
               uci=move.uci(), san=san, changes=changes, state_updated=True, fen_after=board.fen(),
               removals=removals, move_kind=kind,
               capture_evidence=[dict(r, evidence='offboard_marker' if r['id'] in offboard
                                      else 'not_observed') for r in removals],
               update_assumption='Exactly one attempted half-move between frames; unseen IDs retained as hypotheses.')
    if len(variants) > 1:
        out.update(id_alternatives=len(variants), observation_alternative=k,
                   warnings=warnings+[f'ID assignment chosen by legality among {len(variants)} alternatives'])
    return out, updated


def render(image, pieces, report):
    """Annotated frame: piece outlines, the move status banner and circles on the moved pieces."""
    canvas = annotate_pieces(image, pieces)
    scale = label_scale(image)
    summary = report.get('move', {}).get('status', report['observation']['status'])
    move = report.get('move', {})
    text = summary + ' ' + move.get('uci', '')
    color = (80, 80, 255) if summary == 'illegal_move' else (255, 255, 0)
    height = int(45*scale)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], height), (10, 10, 10), -1)
    cv2.putText(canvas, text, (15, int(30*scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, max(2, int(scale*2)), cv2.LINE_AA)
    k = move.get('observation_alternative', 0)
    points = (report['observation']['alternatives'][k-1]['image_points_px'] if k
              else {str(p['id']): p['marker_centre_px'] for p in pieces})
    for change in move.get('changes', []):
        if change['id'] not in points:
            continue
        centre = tuple(np.rint(points[change['id']]).astype(int))
        cv2.circle(canvas, centre, int(25*scale), color, max(3, int(scale*3)))
    return canvas


def main():
    """Replay recorded detection results (result.json) through a new match.

    The results must already carry piece IDs: ArUco marker IDs, or symbol pieces with per-match IDs. Raw symbol
    detections (temporary IDs) are not identified here; the panel does that with select_start_symbols and
    assign_symbol_ids before calling locate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, help='result.json of the starting position')
    parser.add_argument('--match-id', required=True)
    parser.add_argument('--white-side', choices=['bottom', 'top'], required=True)
    parser.add_argument('--startup', nargs='*', default=[], help='result.json files that must show the start')
    parser.add_argument('--frames', nargs='*', default=[], help='result.json files, one half-move each, in order')
    parser.add_argument('--images-dir', type=Path, help='<frame folder name>.jpg images for annotated output')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    match = create_match(read_json(args.reference), args.match_id, args.white_side)
    args.output.mkdir(parents=True)
    write_json(args.output/'match.json', match)
    initial = {i: p['start_square'] for i, p in match['id_mapping'].items()}
    current, board = initial.copy(), chess.Board()
    reports = []
    halted = False
    for kind, paths in [('startup', args.startup), ('move', args.frames)]:
        for path in paths:
            result = read_json(path)
            observation = locate(result, match, initial if kind == 'startup' else current, args.match_id)
            report = {'frame': str(path), 'image_sha256': result.get('input_sha256'), 'kind': kind,
                      'observation': observation}
            if kind == 'startup':
                report['startup_consistent'] = observation['status'] == 'positions_observed' and all(
                    initial[i] == sq for i, sq in observation['positions'].items())
            elif halted:
                report['move'] = {'status': 'blocked_by_previous_frame', 'state_updated': False}
            else:
                report['move'], current = assess_move(board, current, observation)
                commit_reference(match, observation, report['move'])
                if report['move']['status'] not in ('legal_move', 'legal_move_partial_observation'):
                    halted = True
            reports.append(report)
            stem = Path(path).parent.name
            write_json(args.output/(stem+'.json'), report)
            if args.images_dir:
                source = args.images_dir/(stem+'.jpg')
                if hashlib.sha256(source.read_bytes()).hexdigest() != result['input_sha256']:
                    raise ValueError('Image hash does not match detection input')
                save_image(args.output/(stem+'.png'), render(read_image(source), result['pieces'], report))
            print(stem, report.get('move', {}).get('status', observation['status']),
                  report.get('move', {}).get('uci', ''), observation.get('missing_ids'), flush=True)
    write_json(args.output/'sequence.json', {'match_id': args.match_id, 'reports': reports,
               'last_accepted_fen': board.fen(), 'chess_version': chess.__version__,
               'missing_observations_are_not_empty_squares': True,
               'limitations': ('One half-move per frame; no promotion; equal-height centred upright piece tops; '
                               'marker-ID input needs at least 8 visible active IDs with spread (the sparse '
                               'reference fallback applies to symbol pieces only); capture inferred from the legal '
                               'transition and an absent/offboard captured ID; no robot coordinates.')})


if __name__ == '__main__':
    main()
