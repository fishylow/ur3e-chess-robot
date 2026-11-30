"""Single-piece move geometry for the MoveIt bridge. Pure NumPy, no ROS.

Board frame `board_a1` as in vision/board_touch.py: origin at the outer a1 corner of the playing area,
+x towards h1, +y towards a8, +z up, metres. `T_base_board` comes from the touch fit (or the camera chain).
TCP frame: midpoint of the two finger contact faces; +z is the approach direction (out of the flange, down at
a grasp); the fingers close along the TCP `close_axis`. All gripper and piece dimensions are configuration;
values derived from a datasheet drawing are estimates and the real-hardware gate requires measured ones.

Grasp directions (closing axis in the board frame): 0° (a→h) and 90° (1→8) grip two opposite faces; ±45°
(a1→h8, h1→a8) grip two opposite vertical edges (experimental: the piece may turn in the fingers, which the
width readback detects). The finger check is a conservative top view: each finger is a rotated rectangle
(thickness along the closing axis, width across it), every other piece its square footprint inflated by the
placement tolerance and turned by the piece yaw; separation by the separating-axis test. A direction is accepted
only if both fingers keep `min_finger_gap_m` from every other piece at the pick square and at the (empty) place
square. An optional `finger_body` (e.g. the stock finger above a thin printed extension) joins the check only if,
at grasp height, its underside is not above the piece tops. MoveIt still checks the full 3-D scene afterwards.

Piece yaw (`piece_yaw_deg`, PIECE_YAW_DEG): the pieces may stand turned 45° on the board. Then a diagonal grip is a
face grip, and the neighbours are modelled turned as well (finger check and collision boxes).

Side slots (captured pieces): a move may also start or end at a named place beside the board, given in the
request as board-frame [x, y] (metres). Such a piece stands on the scene's table plane (the board plane minus the
board thickness of the measurement sheet), so its grasp and release heights follow that plane.
"""
import math
import re

import numpy as np

FILES = 'abcdefgh'
STAGES = ('pre_pick', 'pick', 'lift', 'pre_place', 'place', 'retreat')
DIRECTIONS = {0.: 'a→h', 90.: '1→8', 45.: 'a1→h8', -45.: 'h1→a8'}
MODES = {'axis': (0., 90.), 'diagonal': (45., -45.), 'any': (0., 90., 45., -45.)}
PIECE_YAWS_DEG = (0., 45.)
BOARD_MARGIN_M = .02      # modelled board edge beyond the playing area (board_object)
# With a measured rim (scene `board_model`) the board is modelled down to the table and its rim as four strips above
# the playing surface, both widened by this allowance for the touch-fit pose error. Without `board_model` the board
# is a 10 mm slab with a BOARD_MARGIN_M edge.
BOARD_POSE_ALLOWANCE_M = .004
SLOT_GAP_M = .005         # least gap between a side-slot piece footprint and the modelled board edge
SLOT_MAX_OUT_M = .30      # sanity limit: a side slot lies at most this far outside the playing area
SLOT_NAME = re.compile(r'^[a-z][a-z0-9_]{1,15}$')


def _yaw_rotation(cfg):
    yaw = math.radians(cfg['piece_yaw_deg'])
    return np.array([[math.cos(yaw), -math.sin(yaw), 0.], [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])


def edge_grip(angle_deg, cfg):
    return abs((angle_deg-cfg['piece_yaw_deg']) % 90.-45.) < 1e-9


def square_index(square):
    if not isinstance(square, str) or len(square) != 2 or square[0] not in FILES or square[1] not in '12345678':
        raise ValueError('Invalid square: '+repr(square))
    return FILES.index(square[0]), int(square[1])-1


def square_xy(square, square_m):
    f, r = square_index(square)
    return np.array([(f+.5)*square_m, (r+.5)*square_m])


def is_square(name):
    return isinstance(name, str) and len(name) == 2 and name[0] in FILES and name[1] in '12345678'


def footprint_half(cfg):
    """Half-size of a standing piece's footprint along the board axes, placement tolerance included."""
    yaw = math.radians(cfg['piece_yaw_deg'])
    return cfg['piece_size_m'][0]/2*(abs(math.cos(yaw))+abs(math.sin(yaw)))+cfg['position_tolerance_m']


def board_margin(cfg):
    """Modelled board edge beyond the playing area: measured rim + allowance, else BOARD_MARGIN_M."""
    rim = cfg.get('board_rim_width_m')
    return BOARD_MARGIN_M if rim is None else rim+BOARD_POSE_ALLOWANCE_M


def validate_slots(slots, T_base_board, cfg):
    """Side slots {name: [x, y]} (board frame, m) -> {name: {'xy': [x, y], 'dz': table plane below the board plane}}.

    Each slot's piece footprint must clear the modelled board (playing area + BOARD_MARGIN_M) by SLOT_GAP_M and
    must not overlap another slot; the table must be a horizontal `table` box of the scene."""
    if slots is None:
        return {}
    if not isinstance(slots, dict) or len(slots) > 32:
        raise ValueError('slots must map at most 32 names to board-frame [x, y] in metres')
    if slots and cfg.get('table_top_z_m') is None:
        raise ValueError('Side slots need a horizontal "table" box (frame base) in the scene')
    board = rigid(T_base_board, 'T_base_board')
    size, half = 8*cfg['square_m'], footprint_half(cfg)
    out = {}
    for name, xy in slots.items():
        if not isinstance(name, str) or not SLOT_NAME.match(name) or is_square(name):
            raise ValueError('Invalid slot name: '+repr(name))
        try:
            v = np.asarray(xy, float)
        except (TypeError, ValueError):
            v = np.full(1, np.nan)
        if v.shape != (2,) or not np.isfinite(v).all():
            raise ValueError(f'Slot {name} needs finite board-frame [x, y] in metres')
        outside = max(-v[0], v[0]-size, -v[1], v[1]-size)
        if outside < board_margin(cfg)+SLOT_GAP_M+half:
            raise ValueError(f'Slot {name} is on or too close to the board ({outside*1000:.0f} mm outside the '
                             f'playing area, at least {(board_margin(cfg)+SLOT_GAP_M+half)*1000:.0f} mm needed)')
        if outside > SLOT_MAX_OUT_M:
            raise ValueError(f'Slot {name} is {outside*1000:.0f} mm outside the playing area (limit '
                             f'{SLOT_MAX_OUT_M*1000:.0f} mm)')
        dz = (cfg['table_top_z_m']-(board[2, 0]*v[0]+board[2, 1]*v[1]+board[2, 3]))/board[2, 2]
        if not -.06 <= dz <= .003:
            raise ValueError(f'Slot {name}: table plane {dz*1000:.1f} mm from the board plane (expected -60...+3 mm)')
        out[name] = {'xy': v.tolist(), 'dz': float(dz)}
    names = sorted(out)
    for i, p in enumerate(names):
        for q in names[i+1:]:
            if np.abs(np.subtract(out[p]['xy'], out[q]['xy'])).max() < 2*half:
                raise ValueError(f'Slots {p} and {q} overlap')
    return out


def check_place(name, slots):
    if not (slots and name in slots):
        square_index(name)


def place_xy(name, square_m, slots=None):
    """Board-frame centre of a square or of a validated side slot."""
    if slots and name in slots:
        return np.asarray(slots[name]['xy'], float)
    return square_xy(name, square_m)


def place_dz(name, slots=None):
    return slots[name]['dz'] if slots and name in slots else 0.


def rigid(matrix, name):
    t = np.asarray(matrix, float)
    if t.shape != (4, 4) or not np.isfinite(t).all() or np.abs(t[3]-[0, 0, 0, 1]).max() > 1e-9:
        raise ValueError(name+' must be a finite 4x4 homogeneous transform')
    r = t[:3, :3]
    if np.abs(r.T @ r-np.eye(3)).max() > 1e-6 or np.linalg.det(r) < .999:
        raise ValueError(name+' rotation is not proper orthonormal')
    return t


def quaternion_xyzw(r):
    """Rotation matrix → unit quaternion (x, y, z, w), w ≥ 0."""
    m = np.asarray(r, float)
    w = np.sqrt(max(0., 1+m[0, 0]+m[1, 1]+m[2, 2]))/2
    x = np.sqrt(max(0., 1+m[0, 0]-m[1, 1]-m[2, 2]))/2
    y = np.sqrt(max(0., 1-m[0, 0]+m[1, 1]-m[2, 2]))/2
    z = np.sqrt(max(0., 1-m[0, 0]-m[1, 1]+m[2, 2]))/2
    x, y, z = np.copysign(x, m[2, 1]-m[1, 2]), np.copysign(y, m[0, 2]-m[2, 0]), np.copysign(z, m[1, 0]-m[0, 1])
    q = np.array([x, y, z, w])
    return (q/np.linalg.norm(q)).tolist()


def _floats(section, keys, name):
    out = {}
    for key in keys:
        value = float(section[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{name}.{key} must be finite and non-negative')
        out[key] = value
    return out


def validate_config(config, hardware, piece_yaw_deg=0.):
    """Gripper model and piece description from the scene file, plus the piece yaw on the board (PIECE_YAW_DEG);
    returns floats in metres."""
    g, p = config.get('gripper_model'), config.get('piece')
    if not isinstance(g, dict) or not isinstance(p, dict):
        raise ValueError('Scene needs gripper_model and piece sections for piece moves')
    if hardware == 'real' and (g.get('source') != 'measured' or p.get('source') != 'measured'):
        raise ValueError('Measured gripper_model and piece required for real hardware')
    if piece_yaw_deg not in PIECE_YAWS_DEG:
        raise ValueError('PIECE_YAW_DEG must be 0 or 45')
    out = {'close_axis': g.get('close_axis'), 'piece_yaw_deg': float(piece_yaw_deg)}
    if out['close_axis'] not in ('x', 'y'):
        raise ValueError('gripper_model.close_axis must be "x" or "y" (TCP frame)')
    out.update(_floats(g, ('finger_thickness_m', 'finger_width_m', 'finger_height_m', 'pad_half_height_m',
                           'opening_clearance_m', 'max_opening_m', 'force_n', 'grasp_width_tolerance_m'),
                       'gripper_model'))
    # Reported width minus the actual gap between the contact faces (custom fingertips: 2 × added thickness).
    out['width_offset_m'] = float(g.get('width_offset_m', 0.))
    if not math.isfinite(out['width_offset_m']):
        raise ValueError('gripper_model.width_offset_m must be finite')
    body = g.get('finger_body')
    out['finger_body'] = None if body is None else _floats(
        body, ('thickness_m', 'width_m', 'height_m', 'bottom_above_tcp_m'), 'gripper_model.finger_body')
    out['piece_size_m'] = [float(v) for v in p['size_m']]
    if len(out['piece_size_m']) != 3 or not all(math.isfinite(v) and v > 0 for v in out['piece_size_m']):
        raise ValueError('piece.size_m must be three positive values')
    out.update(_floats(p, ('grip_height_m', 'position_tolerance_m', 'square_m', 'approach_clearance_m',
                           'release_gap_m', 'min_finger_gap_m'), 'piece'))
    w, _, h = out['piece_size_m']
    if out['opening_clearance_m'] <= out['position_tolerance_m']:
        raise ValueError('opening_clearance_m must exceed position_tolerance_m: a displaced piece would be hit')
    if (w+2*out['opening_clearance_m']+out['width_offset_m']) > out['max_opening_m']:
        raise ValueError('Piece plus clearance exceeds the gripper opening')
    if not out['pad_half_height_m'] < out['grip_height_m'] < h:
        raise ValueError('Grip height must keep the fingertip above the board and below the piece top')
    out['T_tool0_tcp'] = rigid(g['T_tool0_tcp'], 'gripper_model.T_tool0_tcp')
    out['source'] = (g.get('source'), p.get('source'))
    out['board_rim_width_m'] = out['board_rim_height_m'] = None
    model = config.get('board_model')
    if model is not None:
        rim = _floats(model, ('rim_width_m', 'rim_height_m'), 'board_model')
        if not (0 <= rim['rim_width_m'] <= .1 and 0 <= rim['rim_height_m'] <= .03):
            raise ValueError('board_model: rim_width_m 0…0.1, rim_height_m 0…0.03')
        out['board_rim_width_m'], out['board_rim_height_m'] = rim['rim_width_m'], rim['rim_height_m']
    # Table top in base (side slots stand on it); only a horizontal box counts.
    out['table_top_z_m'] = None
    table = next((o for o in config.get('objects', []) if o.get('id') == 'table' and o.get('frame') == 'base'), None)
    if table is not None:
        q = [float(v) for v in table.get('quaternion_xyzw', [0., 0., 0., 1.])]
        if abs(q[0]) < 1e-6 and abs(q[1]) < 1e-6:
            out['table_top_z_m'] = float(table['xyz_m'][2])+float(table['size_m'][2])/2
    return out


def body_in_gaps(cfg):
    """True if the finger body reaches down between the pieces at grasp height (then it is checked too)."""
    body = cfg['finger_body']
    return body is not None and (cfg['grip_height_m']+body['bottom_above_tcp_m']
                                 < cfg['piece_size_m'][2]+cfg['min_finger_gap_m'])


def piece_extent(angle_deg, cfg):
    """Half-size of the square piece along the closing axis: w/2 on a face, w/√2 across the edges."""
    a = math.radians(angle_deg-cfg['piece_yaw_deg'])
    return cfg['piece_size_m'][0]/2*(abs(math.cos(a))+abs(math.sin(a)))


def opening(angle_deg, cfg):
    return 2*(piece_extent(angle_deg, cfg)+cfg['opening_clearance_m'])


def _rectangle(centre, half_u, half_v, angle_rad):
    u = np.array([math.cos(angle_rad), math.sin(angle_rad)])
    v = np.array([-u[1], u[0]])
    c = np.asarray(centre, float)
    return np.array([c+a*half_u*u+b*half_v*v for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def _segment_distance(p, a, b):
    t = np.clip(np.dot(p-a, b-a)/np.dot(b-a, b-a), 0., 1.)
    return float(np.linalg.norm(p-(a+t*(b-a))))


def polygon_gap(p, q):
    """Convex polygons: distance if apart, minus the smallest separating-axis overlap if they intersect."""
    overlap = np.inf
    for poly in (p, q):
        edges = np.roll(poly, -1, axis=0)-poly
        for n in np.stack([-edges[:, 1], edges[:, 0]], axis=1):
            n = n/np.linalg.norm(n)
            a, b = p @ n, q @ n
            o = min(a.max()-b.min(), b.max()-a.min())
            if o <= 0:
                return min(min(_segment_distance(x, y[i], y[(i+1) % len(y)]) for x in s for i in range(len(y)))
                           for s, y in ((p, q), (q, p)))
            overlap = min(overlap, o)
    return -float(overlap)


def finger_polygons(centre, angle_deg, cfg):
    """Top-view finger outlines (and the body, if it reaches the gaps) for both fingers at the open width."""
    a = math.radians(angle_deg)
    u = np.array([math.cos(a), math.sin(a)])
    inner = opening(angle_deg, cfg)/2
    t, fw = cfg['finger_thickness_m'], cfg['finger_width_m']
    out = []
    for side in (-1, 1):
        out.append(_rectangle(np.asarray(centre)+side*(inner+t/2)*u, t/2, fw/2, a))
        if body_in_gaps(cfg):
            b = cfg['finger_body']
            out.append(_rectangle(np.asarray(centre)+side*(inner+t+b['thickness_m']/2)*u,
                                  b['thickness_m']/2, b['width_m']/2, a))
    return out


def piece_footprint(xy, cfg):
    """Top view of a standing piece: its square inflated by the placement tolerance, turned by the piece yaw."""
    half = cfg['piece_size_m'][0]/2+cfg['position_tolerance_m']
    return _rectangle(xy, half, half, math.radians(cfg['piece_yaw_deg']))


def finger_clearance(square, angle_deg, occupied, cfg, slots=None):
    s = cfg['square_m']
    best = (np.inf, None)
    for finger in finger_polygons(place_xy(square, s, slots), angle_deg, cfg):
        for other in occupied:
            if other == square:
                continue
            gap = polygon_gap(finger, piece_footprint(place_xy(other, s, slots), cfg))
            if gap < best[0]:
                best = (gap, other)
    return {'clearance_m': None if not np.isfinite(best[0]) else best[0], 'limiting_square': best[1]}


def tcp_rotation(angle_deg, sign, close_axis):
    """Board-frame TCP rotation: z down, closing axis along ±(cos a, sin a, 0)."""
    a = math.radians(angle_deg)
    c = sign*np.array([math.cos(a), math.sin(a), 0.])
    z = np.array([0., 0., -1.])
    if close_axis == 'y':
        y = c
        x = np.cross(y, z)
    else:
        x = c
        y = np.cross(z, x)
    return np.column_stack([x, y, z])


def gripper_widths(angle_deg, cfg):
    """Commanded and accepted widths in the gripper's reported millimetres."""
    extent = 2*piece_extent(angle_deg, cfg)
    tol, offset = cfg['grasp_width_tolerance_m'], cfg['width_offset_m']
    mm = lambda metres: (metres+offset)*1000
    out = {'open_width_mm': mm(opening(angle_deg, cfg)),
           # Below the face width: a miss (target), a turned piece (face) and an edge grip read differently.
           'grip_width_mm': max(0., mm(cfg['piece_size_m'][0]-2*tol)-3.),
           'force_n': cfg['force_n'], 'grasped_width_mm': [mm(extent-tol), mm(extent+tol)],
           'width_offset_mm': offset*1000}
    if edge_grip(angle_deg, cfg):
        # Edge grip: a piece turned flat between the fingers reads as its face width.
        out['turned_width_mm'] = mm(cfg['piece_size_m'][0])
    return out


def upright_board(T_base_board):
    """T_base_board as a checked rigid transform whose z axis points up in base (else the poses would be mirrored)."""
    board = rigid(T_base_board, 'T_base_board')
    if board[2, 2] < .9:
        raise ValueError('Board z axis is not up in base')
    return board


def plan_move(move, occupied, T_base_board, cfg, mode='axis', slots=None, cfg_place=None):
    """Grasp choice, TCP and tool0 waypoints, gripper widths and collision objects for one piece move.

    `slots`: optional side slots {name: [x, y]} (board frame, m); their names may stand for the source, the
    target or occupied places next to the square names. `cfg_place`: a different opening for the place/release
    side (e.g. narrow next to graveyard pieces) while the pick keeps the opening of `cfg`."""
    cfg_place = cfg if cfg_place is None else cfg_place
    if mode not in MODES:
        raise ValueError('Grasp mode must be one of: '+', '.join(MODES))
    slots = validate_slots(slots, T_base_board, cfg)
    source, target = move['from'], move['to']
    check_place(source, slots), check_place(target, slots)
    occupied = sorted(set(occupied))
    for sq in occupied:
        check_place(sq, slots)
    if source not in occupied:
        raise ValueError(f'No piece on {source}')
    if target in occupied:
        raise ValueError(f'{target} is occupied; captures are not supported yet')
    board = upright_board(T_base_board)
    after = [sq for sq in occupied if sq != source]
    w, _, h = cfg['piece_size_m']
    candidates = []
    for angle in MODES[mode]:
        pick = finger_clearance(source, angle, occupied, cfg, slots)
        place = finger_clearance(target, angle, after, cfg_place, slots)
        values = [v for v in (pick, place) if v['clearance_m'] is not None]
        limit = min(values, key=lambda v: v['clearance_m']) if values else None
        reported = (max(opening(angle, cfg), opening(angle, cfg_place))+cfg['width_offset_m'])
        reasons = []
        if limit is not None and limit['clearance_m'] < cfg['min_finger_gap_m']:
            reasons.append(f"finger gap {limit['clearance_m']*1000:.1f} mm to {limit['limiting_square']}")
        if reported > cfg['max_opening_m']:
            reasons.append(f'opening {reported*1000:.1f} mm exceeds the gripper')
        candidates.append({'direction': DIRECTIONS[angle], 'angle_deg': angle, 'edge_grip': edge_grip(angle, cfg),
                           'pick': pick, 'place': place,
                           'clearance_m': None if limit is None else limit['clearance_m'],
                           'ok': not reasons, 'reasons': reasons})
    feasible = [c for c in candidates if c['ok']]
    result = {'move': {'from': source, 'to': target}, 'mode': mode, 'candidates': candidates,
              'required_finger_gap_m': cfg['min_finger_gap_m'], 'feasible': bool(feasible), 'slots': slots}
    if not feasible:
        result['reason'] = ('No collision-free grasp direction (' +
                            '; '.join(f"{c['direction']}: {', '.join(c['reasons'])}" for c in candidates) +
                            f"; required {cfg['min_finger_gap_m']*1000:.1f} mm)")
        return result
    # Face grips are preferred over edge grips ('any'), then the larger finger gap.
    chosen = max(feasible, key=lambda c: (not c['edge_grip'],
                                           np.inf if c['clearance_m'] is None else c['clearance_m']))
    angle = chosen['angle_deg']
    grip_z = cfg['grip_height_m']
    travel_z = h+cfg['approach_clearance_m']+max(cfg['pad_half_height_m'], grip_z)
    place_z = grip_z+cfg['release_gap_m']
    heights = {'pre_pick': travel_z, 'pick': grip_z, 'lift': travel_z,
               'pre_place': travel_z, 'place': place_z, 'retreat': travel_z}
    squares = {'pre_pick': source, 'pick': source, 'lift': source,
               'pre_place': target, 'place': target, 'retreat': target}
    # Side slots stand on the table plane: every height follows the surface below that stage.
    surface = {stage: place_dz(squares[stage], slots) for stage in STAGES}
    tcp_inv = np.linalg.inv(cfg['T_tool0_tcp'])
    # The carried box stops 1 mm above its own base: at the pick pose the real piece still stands on the
    # board, and an exactly touching box would make the per-point re-check depend on rounding.
    contact = .001
    piece_in_board = np.eye(4)
    piece_in_board[:3, :3] = _yaw_rotation(cfg)
    piece_in_board[:2, 3] = place_xy(source, cfg['square_m'], slots)
    piece_in_board[2, 3] = (h+contact)/2+surface['pick']
    orientations = []
    for sign in (1, -1):
        r = tcp_rotation(angle, sign, cfg['close_axis'])
        poses = {}
        for stage in STAGES:
            t = np.eye(4)
            t[:3, :3] = r
            t[:2, 3] = place_xy(squares[stage], cfg['square_m'], slots)
            t[2, 3] = heights[stage]+surface[stage]
            tcp = board @ t
            poses[stage] = {'T_base_tcp': tcp.tolist(), 'T_base_tool0': (tcp @ tcp_inv).tolist()}
            if stage == 'pick':
                board_tcp = t
        # Carried piece in tool0: keeps its board orientation (45° to the fingers for an edge grip).
        carried = cfg['T_tool0_tcp'] @ np.linalg.inv(board_tcp) @ piece_in_board
        orientations.append({'sign': sign, 'poses': poses,
                             'carried': {'size_m': [w, w, h-contact], 'xyz_m': carried[:3, 3].tolist(),
                                         'quaternion_xyzw': quaternion_xyzw(carried[:3, :3])}})
    result.update({
        'grasp': {'direction': chosen['direction'], 'angle_deg': angle, 'edge_grip': chosen['edge_grip'],
                  'finger_clearance_m': chosen['clearance_m'], 'opening_m': opening(angle, cfg),
                  'release_opening_m': opening(angle, cfg_place)},
        'heights_m': heights, 'orientations': orientations,
        'gripper': dict(gripper_widths(angle, cfg), release_width_mm=gripper_widths(angle, cfg_place)['open_width_mm']),
        'finger_objects': finger_objects(cfg, opening(angle, cfg)),
        'finger_objects_place': finger_objects(cfg_place, opening(angle, cfg_place)),
        'occupied_before': occupied, 'occupied_after': sorted(after+[target]),
    })
    return result


def piece_objects(occupied, T_base_board, cfg, inflate=True, slots=None):
    """World collision boxes for pieces at square (or validated side-slot) centres, inflated by the tolerance."""
    board = rigid(T_base_board, 'T_base_board')
    w, _, h = cfg['piece_size_m']
    side = w+(2*cfg['position_tolerance_m'] if inflate else 0.)
    q = quaternion_xyzw(board[:3, :3] @ _yaw_rotation(cfg))
    out = []
    for sq in sorted(set(occupied)):
        xy = place_xy(sq, cfg['square_m'], slots)
        centre = board @ [xy[0], xy[1], h/2+place_dz(sq, slots), 1]
        out.append({'id': 'piece_'+sq, 'frame': 'base', 'size_m': [side, side, h],
                    'xyz_m': centre[:3].tolist(), 'quaternion_xyzw': q})
    return out


def finger_objects(cfg, open_m=None):
    """Fingers (and finger body) at the given open width as tool0-attached boxes; closed fingers stay inside."""
    if open_m is None:
        open_m = opening(0., cfg)
    tcp = cfg['T_tool0_tcp']
    axis = 0 if cfg['close_axis'] == 'x' else 1
    t = cfg['finger_thickness_m']
    parts = [('finger', t, cfg['finger_width_m'], cfg['finger_height_m'], open_m/2+t/2,
              cfg['pad_half_height_m']-cfg['finger_height_m']/2)]
    body = cfg['finger_body']
    if body is not None:
        parts.append(('finger_body', body['thickness_m'], body['width_m'], body['height_m'],
                      open_m/2+t+body['thickness_m']/2, -body['bottom_above_tcp_m']-body['height_m']/2))
    out = []
    for name, thickness, width, height, offset, z in parts:
        for side, suffix in ((-1, '_a'), (1, '_b')):
            local = np.zeros(3)
            local[axis], local[2] = side*offset, z
            size = [0., 0., height]
            size[axis], size[1-axis] = thickness, width
            centre = tcp @ np.r_[local, 1]
            out.append({'id': name+suffix, 'frame': 'tool0', 'size_m': size, 'xyz_m': centre[:3].tolist(),
                        'quaternion_xyzw': quaternion_xyzw(tcp[:3, :3])})
    return out


def board_object(T_base_board, cfg, thickness_m=None, margin_m=None):
    """Board box below the playing surface. With a measured `board_model` and table plane it reaches the table:
    at a side slot the fingers beside the board reach below the playing surface."""
    board = rigid(T_base_board, 'T_base_board')
    margin_m = board_margin(cfg) if margin_m is None else margin_m
    if thickness_m is None:
        thickness_m = .01
        table = cfg.get('table_top_z_m')
        if table is not None and cfg.get('board_rim_width_m') is not None:
            surface = (board @ [4*cfg['square_m'], 4*cfg['square_m'], 0, 1])[2]
            thickness_m = max(.01, (surface-table)/board[2, 2])
    side = 8*cfg['square_m']+2*margin_m
    centre = board @ [4*cfg['square_m'], 4*cfg['square_m'], -thickness_m/2, 1]
    return {'id': 'board', 'frame': 'base', 'size_m': [side, side, thickness_m], 'xyz_m': centre[:3].tolist(),
            'quaternion_xyzw': quaternion_xyzw(board[:3, :3])}


def board_rim_objects(T_base_board, cfg):
    """Four strips of the measured rim above the playing surface (from the playing-area edge outwards)."""
    rim, height = cfg.get('board_rim_width_m'), cfg.get('board_rim_height_m')
    if rim is None or not height:
        return []
    board = rigid(T_base_board, 'T_base_board')
    s8, m = 8*cfg['square_m'], board_margin(cfg)
    quat = quaternion_xyzw(board[:3, :3])
    strips = {'a': (-m/2, s8/2, m, s8+2*m), 'h': (s8+m/2, s8/2, m, s8+2*m),
              '1': (s8/2, -m/2, s8, m), '8': (s8/2, s8+m/2, s8, m)}
    out = []
    for name, (cx, cy, sx, sy) in strips.items():
        centre = board @ [cx, cy, height/2, 1]
        out.append({'id': 'board_rim_'+name, 'frame': 'base', 'size_m': [sx, sy, height],
                    'xyz_m': centre[:3].tolist(), 'quaternion_xyzw': quat})
    return out


def _corners(size, xyz, quaternion):
    x, y, z, w = quaternion
    r = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    signs = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
    return (signs*np.asarray(size, float)) @ r.T+np.asarray(xyz, float)


def tool_overlaps(objects, cfg):
    """tool0 boxes whose (conservative, axis-aligned) volume meets the carried piece, for face and edge grips."""
    hits = set()
    w, _, h = cfg['piece_size_m']
    for angle in (0., 45.):
        r = np.eye(4)
        # piece axes relative to the TCP (turned piece)
        r[:3, :3] = tcp_rotation(angle, 1, cfg['close_axis']).T @ _yaw_rotation(cfg)
        t = cfg['T_tool0_tcp'] @ r
        t[:3, 3] += cfg['T_tool0_tcp'][:3, :3] @ [0, 0, cfg['grip_height_m']-h/2]
        piece = _corners([w, w, h], t[:3, 3], quaternion_xyzw(t[:3, :3]))
        low, high = piece.min(axis=0), piece.max(axis=0)
        for obj in list(objects)+finger_objects(cfg, opening(angle, cfg)):
            if obj.get('frame') != 'tool0':
                continue
            c = _corners(obj['size_m'], obj['xyz_m'], obj.get('quaternion_xyzw', [0, 0, 0, 1]))
            if np.all(c.max(axis=0) > low+1e-9) and np.all(c.min(axis=0) < high-1e-9):
                hits.add(obj['id'])
    return sorted(hits)
