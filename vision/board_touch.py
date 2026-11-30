"""Board pose from TCP touches of playing-area corners, and comparison with the camera chain.

Board frame as in metric_geometry (`board_a1`): origin a1 outer corner, +x h1, +y a8, +z up. Metres, `base` frame.
The touch result is an independent mechanical reference; it does not use the camera or hand-eye data.
"""
import numpy as np
import cv2

from metric_geometry import SQUARE_MM, rigid, square_centres, transform

CORNERS = {'a1': (0, 0), 'h1': (8, 0), 'a8': (0, 8), 'h8': (8, 8)}
# Touch fit acceptance: corner residual after the rigid fit, and the allowed TCP offset change between touches.
FIT_LIMIT_M = .004
TCP_LIMIT_M, TCP_ROTATION_LIMIT = .0005, .001
# The board z axis must point up in the robot base (a swapped h1/a8 or a tilted board fails this).
MIN_UP_COMPONENT = .9
# Operator-entered shift without re-touching: larger moves or turns must be re-touched.
MAX_SHIFT_AWAY_MM, MAX_SHIFT_LATERAL_MM, MAX_SHIFT_VERTICAL_MM, MAX_SHIFT_TURN_DEG = 150, 100, 50, 5
# Camera chain vs touched board: largest allowed square-centre difference.
COMPARE_LIMIT_M = .003
# Advisory reach model from an offline MoveIt study of the measured tool with a vertical grasp: all 64 squares were
# reachable when the nearest square centre was 181-201 mm and the farthest 528-547 mm from the base z axis (the inner
# limit depends on direction). The MoveIt plan decides; this only warns before a board is placed.
REACH_MM = {'near_ok': 190., 'near_min': 181., 'far_ok': 540., 'far_max': 547.}


def kabsch(model, measured):
    """Proper rotation r and translation t minimising |r·model + t - measured|."""
    cm, cs = model.mean(axis=0), measured.mean(axis=0)
    u, _, vt = np.linalg.svd((model-cm).T @ (measured-cs))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    return r, cs-r @ cm


def squares(t, square_m):
    """Square centres of the board pose t (T_base_board) in the robot base frame."""
    return [{'square': name, 'centre_base_m': (t @ np.r_[centre, 1.])[:3].tolist()}
            for name, centre in square_centres(square_m)]


def fit_board(touches, square_m=SQUARE_MM/1000, limit_m=FIT_LIMIT_M, tcp_limit_m=TCP_LIMIT_M):
    """Rigid board pose from touched corners (at least a1, h1, a8; repeats are averaged)."""
    groups = {}
    for touch in touches:
        if touch['corner'] not in CORNERS:
            raise ValueError('Unknown corner: '+str(touch['corner']))
        groups.setdefault(touch['corner'], []).append(np.asarray(touch['position_m'], float))
    missing = [c for c in ('a1', 'h1', 'a8') if c not in groups]
    if missing:
        raise ValueError('Corner not touched: '+', '.join(missing))
    offsets = np.array([t['tcp_offset'] for t in touches], float)
    if np.max(np.linalg.norm(offsets[:, :3]-offsets[0, :3], axis=1)) > tcp_limit_m or \
            np.max(np.abs(offsets[:, 3:]-offsets[0, 3:])) > TCP_ROTATION_LIMIT:
        raise ValueError('The TCP setting changed between touches.')
    names = [c for c in CORNERS if c in groups]
    measured = np.array([np.mean(groups[c], axis=0) for c in names])
    model = np.array([[CORNERS[c][0]*square_m, CORNERS[c][1]*square_m, 0.] for c in names])
    r, t = kabsch(model, measured)
    pose = rigid(transform(r, t))
    residuals = {c: float(np.linalg.norm(m-(r @ p+t))) for c, m, p in zip(names, measured, model)}
    spread = {c: float(max(np.linalg.norm(p-measured[i]) for p in groups[c])) for i, c in enumerate(names)}
    reasons = []
    if r[2, 2] < MIN_UP_COMPONENT:
        reasons.append('The board z axis does not point up in the robot base: swapped h1/a8 or a tilted board?')
    if max(residuals.values()) > limit_m:
        reasons.append(f'Corner fit residual {max(residuals.values())*1000:.1f} mm > {limit_m*1000:.1f} mm.')
    return {'valid': not reasons, 'reasons': reasons, 'source': 'tcp_touch', 'frame': 'base', 'board_frame': 'board_a1',
            'unit': 'm', 'square_m': square_m, 'T_base_board': pose.tolist(), 'corners': names,
            'touch_counts': {c: len(groups[c]) for c in names}, 'residuals_m': residuals,
            'touch_spread_m': spread, 'tcp_offset': offsets[0].tolist(), 'limit_m': limit_m,
            'squares': squares(pose, square_m)}


def reach_hint(pose, square_m):
    """Nearest/farthest square-centre distance from the base z axis and the model-based verdict (advisory)."""
    d = [float(np.hypot(*s['centre_base_m'][:2]))*1000 for s in squares(pose, square_m)]
    near, far = min(d), max(d)
    if near >= REACH_MM['near_ok'] and far <= REACH_MM['far_ok']:
        verdict = 'all 64 squares expected reachable'
    elif near >= REACH_MM['near_min'] and far <= REACH_MM['far_max']:
        verdict = 'borderline: the outermost squares are at the model limit'
    else:
        verdict = 'not all squares expected reachable (' + ('robot-side rank too close' if near < REACH_MM['near_min']
                                                           else 'far rank too far') + ')'
    return {'nearest_square_mm': round(near, 1), 'farthest_square_mm': round(far, 1), 'verdict': verdict,
            'model_limits_mm': REACH_MM, 'source': 'offline MoveIt reach model (advisory)'}


def shift_board(touch, a_side_mm, h_side_mm=None, lateral_mm=0., vertical_mm=0.):
    """Board moved on the table after an accepted touch fit, without re-touching.

    a_side_mm / h_side_mm: how far the robot-side corner of the playing area moved on the a-file / h-file side, mm,
    positive away from the robot (equal values: straight push; different values: the board also turned).
    lateral_mm: sideways movement, positive towards the h-file. vertical_mm: the board raised (+) or lowered along
    its normal, e.g. by a sheet put under it. The motion is rigid in the board plane; the two corners give the turn
    about the midpoint of the robot-side edge. The result keeps the touched pose and every applied shift, so it can
    be re-derived from the touches. Residuals refer to the original touches only."""
    h_side_mm = a_side_mm if h_side_mm is None else h_side_mm
    values = [float(v) for v in (a_side_mm, h_side_mm, lateral_mm, vertical_mm)]
    if not all(np.isfinite(values)):
        raise ValueError('Shift values must be numbers (mm).')
    a, h, lateral, vertical = values
    if max(abs(a), abs(h)) > MAX_SHIFT_AWAY_MM or abs(lateral) > MAX_SHIFT_LATERAL_MM:
        raise ValueError(f'At most {MAX_SHIFT_AWAY_MM} mm away from the robot and {MAX_SHIFT_LATERAL_MM} mm sideways '
                         'can be entered; touch the board again after a larger move.')
    if abs(vertical) > MAX_SHIFT_VERTICAL_MM:
        raise ValueError(f'At most {MAX_SHIFT_VERTICAL_MM} mm raise/lower can be entered; touch the board again after '
                         'a larger change.')
    if not touch or not touch.get('valid'):
        raise ValueError('Load or compute an accepted board touch first (the board pose before the shift).')
    s = float(touch['square_m'])
    pose = rigid(np.asarray(touch['T_base_board'], float))
    base = np.linalg.inv(pose) @ [0., 0., 0., 1.]
    robot_rank = 8 if base[1] > 4*s else 1          # the edge facing the robot
    away = -1. if robot_rank == 8 else 1.            # board +y points to a8
    edge_y = 8*s if robot_rank == 8 else 0.
    pa, ph = np.array([0., edge_y]), np.array([8*s, edge_y])
    qa, qh = pa+[lateral/1000, away*a/1000], ph+[lateral/1000, away*h/1000]
    angle = np.arctan2(*(qh-qa)[::-1]) - np.arctan2(*(ph-pa)[::-1])
    if abs(np.degrees(angle)) > MAX_SHIFT_TURN_DEG:
        raise ValueError(f'The two corners give a {np.degrees(angle):.1f}° turn; touch the board again above '
                         f'{MAX_SHIFT_TURN_DEG}°.')
    c, n = np.cos(angle), np.sin(angle)
    motion = np.eye(4)
    motion[:2, :2] = [[c, -n], [n, c]]
    motion[:2, 3] = (qa+qh)/2 - motion[:2, :2] @ ((pa+ph)/2)
    motion[2, 3] = vertical/1000
    moved = rigid(pose @ motion)
    corners = [f'a{robot_rank}', f'h{robot_rank}']
    record = {'a_side_mm': a, 'h_side_mm': h, 'lateral_mm': lateral, 'vertical_mm': vertical,
              'rotation_deg': float(np.degrees(angle)), 'measured_corners': corners}
    result = dict(touch, T_base_board=moved.tolist(), squares=squares(moved, s), source='tcp_touch+shift',
                  T_base_board_touched=touch.get('T_base_board_touched', touch['T_base_board']),
                  shifts=list(touch.get('shifts', []))+[record], reach=reach_hint(moved, s))
    result['shift_note'] = ('Not re-touched: pose = touch fit moved by the operator-measured shift(s); residuals refer to '
                            'the original touches.')
    return result


def compare_boards(metric, touch, limit_m=COMPARE_LIMIT_M):
    """Camera + hand-eye square centres vs. the touched board; same square size required."""
    if not metric.get('robot_valid') or not touch.get('valid'):
        raise ValueError('Valid camera robot coordinates and an accepted board touch are required.')
    if abs(metric['configuration'].get('square_mm', SQUARE_MM)/1000-touch['square_m']) > 1e-9:
        raise ValueError('The two measurements use different square sizes.')
    camera = {s['square']: np.asarray(s['centre_robot_m']) for s in metric['squares']}
    errors = {s['square']: float(np.linalg.norm(camera[s['square']]-s['centre_base_m'])) for s in touch['squares']}
    worst = max(errors, key=errors.get)
    values = np.array(list(errors.values()))
    delta = np.linalg.inv(rigid(touch['T_base_board'])) @ rigid(metric['T_base_board'])
    return {'valid': bool(values.max() <= limit_m), 'limit_m': limit_m, 'unit': 'm', 'square_count': len(values),
            'max_error_m': float(values.max()), 'mean_error_m': float(values.mean()),
            'rms_error_m': float(np.sqrt(np.mean(values**2))), 'worst_square': worst,
            'origin_offset_board_m': delta[:3, 3].tolist(),
            'rotation_difference_rad': float(np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0])),
            'errors_m': errors, 'handeye_calibration_id': metric.get('handeye_calibration_id')}
