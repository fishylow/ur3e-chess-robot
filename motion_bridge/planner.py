"""Planning: the camera view, piece moves (single or two chained) and the board-point check. Never moves the robot.

A move is planned completely before the single confirmation. Piece moves and the board-point check produce an
ordered list of `segments` that executor.Executor runs:
  trajectory  a MoveIt joint trajectory ('start_joints', 'end_joints', 'duration', 'trajectory_points', ...);
              consecutive trajectories without a gripper or scene step between them are merged into one ('a+b')
  gripper     open/close/release to 'width_mm' with 'force_n'; a grasp also has 'expect_width_mm'
  scene       a planning-scene change recording what happened physically ('grasp', 'release', or 'fingers' to
              re-model the fingers at another opening), with the scene fingerprint it must produce
  wait        a dwell of 'seconds'
While planning, the MoveIt planning scene is changed step by step to what the robot will meet (piece attached
after the grasp, placed after the release) and rolled back afterwards.

Error texts are part of the panel contract: a failed orientation reads 'orientation ±1: <stage>: <cause>' (stages
approach, descend_pick, lift, pre_place IK, transfer, descend_place, retreat, to_camera), alternatives are
joined with '; ', and a failure of the second chained move starts with 'then: '.
"""
import re

import numpy as np

import pick_place
from scene import nearest_equivalent
from trajectory import check_joint_travel, merge_trajectories, near

# Fallback opening clearance per side when the configured (wider) opening does not fit between the neighbours.
NARROW_OPENING_M = .003
# Planning errors caused by the fingers (blocked straight-line descent, collision, finger-gap check); only these
# are retried with the narrow opening.
FINGER_CONFLICT = re.compile(r'blocked|collision|Finger|finger')
POINT_ANGLES_DEG = (45., -45., 0., 90.)   # board-point check: closed-gripper orientations, in order of preference


def apply_scene_action(adapter, seg):
    """Apply one planned scene action (grasp/fingers/release); used by execution and by the chained-move check."""
    if seg['action'] == 'grasp':
        adapter.grasp_scene(seg['source_id'], seg['carried'])
    elif seg['action'] == 'fingers':
        adapter.set_fingers(seg['fingers'])
    else:
        adapter.release_scene(seg['placed'])


def trajectory_segment(name, plan):
    return dict(plan, name=name, type='trajectory')


class Planner:
    """Builds plans with the adapter's MoveIt services.

    `guard()` raises on STOP or an expired panel lease; `cancelled()` is true after a STOP. Planning errors are
    RuntimeErrors (the service reports them as a failed plan); invalid requests are ValueErrors raised before any
    planning starts."""

    def __init__(self, adapter, move_config, camera_target, limits, guard, cancelled, log, max_pan_travel_rad,
                 scene_debug=False):
        self.adapter, self.cfg = adapter, move_config
        self.camera_target, self.limits = list(camera_target), limits
        self.guard, self.cancelled, self.log = guard, cancelled, log
        self.max_pan_travel_rad = max_pan_travel_rad
        # Record the full planning scene at each scene step; on a mismatch during execution the differing paths are
        # logged (MOVE_SCENE_DEBUG=1).
        self.scene_debug = scene_debug

    # ---- shared ---------------------------------------------------------------------------------------------------
    def camera_goal(self, reference):
        """The camera view with every joint unwrapped to the 2π-equivalent nearest `reference` (start state)."""
        return nearest_equivalent(self.camera_target, reference, self.limits)

    def free_plan(self, target, start_joints):
        """Joint-space (OMPL) plan from `start_joints`, refused if a joint sweeps too far (check_joint_travel)."""
        plan = self.adapter.plan(target, {'joints_rad': list(start_joints)}, self.guard)
        check_joint_travel(plan, self.max_pan_travel_rad, start_joints)
        return plan

    def ik(self, pose, seed):
        """IK seeded from `seed`, then from the camera view; the solution closest to `seed`. Every solution is
        unwrapped joint-wise to the 2π-equivalent nearest `seed` inside the joint limits, so that a goal one turn
        away never makes the arm swing around the base."""
        found, errors = [], []
        for s in (seed, self.camera_target):
            try:
                q = nearest_equivalent(self.adapter.ik(pose, s, self.guard), seed, self.limits)
                found.append((float(np.abs(np.subtract(q, seed)).sum()), q))
            except RuntimeError as error:
                if self.cancelled():
                    raise
                errors.append(str(error))
        if not found:
            raise RuntimeError(errors[0])
        return min(found, key=lambda item: item[0])[1]

    # ---- camera view ----------------------------------------------------------------------------------------------
    def camera(self, start):
        """Joint-space plan from the start state to the camera view."""
        scene = self.adapter.scene_id()
        goal = self.camera_goal(start)
        plan = self.free_plan(goal, start)
        self.guard()
        if (not np.isfinite(plan['duration']) or plan['duration'] < 0
                or (plan['duration'] == 0 and not near(start, goal))
                or not near(plan['end_joints'], goal)):
            raise RuntimeError('Invalid planned trajectory: duration='+str(plan['duration'])+
                               ', end_joints='+str(plan['end_joints']))
        if scene != self.adapter.scene_id():
            raise RuntimeError('Planning scene changed during planning')
        plan.update(kind='camera', start=list(start), goal=goal, scene_id=scene)
        return plan

    # ---- piece move -----------------------------------------------------------------------------------------------
    @staticmethod
    def move_parts(request):
        """Validate a /plan-move request; returns its parts: the move, and the chained second move ('then')."""
        if 'T_base_board' not in request:
            raise ValueError('move {from,to}, occupied squares (≤ 32) and T_base_board are required')
        parts = [request] + ([request['then']] if request.get('then') else [])
        for part in parts:
            move, occupied, slots = part.get('move'), part.get('occupied'), part.get('slots')
            if not isinstance(move, dict) or not isinstance(occupied, list) or len(occupied) > 32:
                raise ValueError('move {from,to}, occupied squares (≤ 32) and T_base_board are required')
            if slots is not None and not isinstance(slots, dict):
                raise ValueError('slots must map names to board-frame [x, y] in metres')
            if part.get('grasp', request.get('grasp', 'axis')) not in pick_place.MODES:
                raise ValueError('grasp must be one of: '+', '.join(pick_place.MODES))
        if len(parts) == 2 and isinstance(request['then'].get('then'), dict):
            raise ValueError('At most two chained moves')
        return parts

    def move(self, request, parts, start):
        """One piece move, or two chained moves: request['then'] is a second move planned from the end of the first,
        in the scene the first one leaves behind (e.g. captured piece → side slot, then the capturing move).
        Executed as one plan; the chained-scene check makes sure that replaying the first part's scene actions
        yields exactly the planned start scene of the second."""
        board = request['T_base_board']
        grasp = request.get('grasp', 'axis')
        chained = len(parts) == 2
        first = self._with_narrow_fallback(parts[0], grasp, board, start,
                                           bool(request.get('return_to_camera')) and not chained)
        segments, final = list(first['segments']), first
        if chained:
            end = [s for s in first['segments'] if s['type'] == 'trajectory'][-1]['end_joints']
            try:
                second = self._with_narrow_fallback(parts[1], grasp, board, end,
                                                    bool(parts[1].get('return_to_camera')))
            except (RuntimeError, ValueError) as error:
                raise RuntimeError(f'then: {error}') from error
            # Between the parts: the second move's fingers; the live scene must then equal its planned start.
            link = {'name': 'next_move', 'type': 'scene', 'action': 'fingers', 'fingers': second['fingers'],
                    'expected_scene': second['scene'], 'duration': 0.}
            try:
                self._check_chain(first, second, parts[1], link)
            finally:
                # Execution starts in the FIRST part's scene.
                self.adapter.set_fingers(first['fingers'])
                self.adapter.set_board(first['board_obj'], first['pieces'])
            segments.append(link)
            segments += second['segments']
            final = second
            if self.adapter.scene_id() != first['scene']:
                raise RuntimeError('Planning scene rollback mismatch (chained move)')
        trajectories = [seg for seg in segments if seg['type'] == 'trajectory']
        self.adapter.display_all(trajectories)
        g = first['geometry']
        return {'kind': 'move', 'move': g['move'], 'grasp': g['grasp'],
                'gripper': g['gripper'], 'board_object': first['board_obj'], 'pieces': first['pieces'],
                'placed': first['placed'], 'carried': first['chosen']['carried'],
                'source_id': 'piece_'+first['source'], 'grasp_mode': first['mode'],
                'then_move': final['geometry']['move'] if chained else None,
                'occupied_after': final['geometry']['occupied_after'], 'segments': segments,
                'duration': float(sum(seg['duration'] for seg in trajectories)),
                'start': list(start), 'scene_id': first['scene']}

    def _with_narrow_fallback(self, part, grasp, board, start_joints, to_camera):
        """Plan with the configured opening first. If no orientation is plannable because the fingers would hit
        something, narrow the RELEASE side first, then both sides (NARROW_OPENING_M). Safety: the pick keeps the
        wider opening as long as possible, because a narrow pick hits a piece that stands off centre."""
        cfg = self.cfg
        tries = [(cfg, None)]
        if cfg['opening_clearance_m'] > NARROW_OPENING_M+1e-9:
            narrow = dict(cfg, opening_clearance_m=NARROW_OPENING_M)
            tries += [(cfg, narrow), (narrow, None)]
        for index, (c, c_place) in enumerate(tries):
            try:
                return self._attempt(part, grasp, board, start_joints, c, to_camera, c_place)
            except RuntimeError as error:
                last = index == len(tries)-1
                if self.cancelled() or last or not FINGER_CONFLICT.search(str(error)):
                    raise
                nxt = tries[index+1]
                self.log('move_narrow_retry', {'error': str(error)[:600],
                                               'pick_clearance_m': nxt[0]['opening_clearance_m'],
                                               'place_clearance_m': (nxt[1] or nxt[0])['opening_clearance_m']})

    def _attempt(self, part, grasp, board, start_joints, cfg, to_camera, cfg_place=None):
        """Plan one move with one opening: the grasp geometry, then each tool orientation (closest IK first)."""
        move, occupied, slots = part['move'], part['occupied'], part.get('slots')
        mode = part.get('grasp', grasp)
        start = list(start_joints)
        geometry = pick_place.plan_move(move, occupied, board, cfg, mode, slots, cfg_place=cfg_place)
        self.log('move_geometry', {k: v for k, v in geometry.items() if k not in ('orientations', 'finger_objects')})
        if not geometry['feasible']:
            raise RuntimeError(geometry['reason'])
        source, target = geometry['move']['from'], geometry['move']['to']
        board_obj = pick_place.board_object(board, cfg)
        pieces = (pick_place.piece_objects(geometry['occupied_before'], board, cfg, slots=geometry['slots'])
                  + pick_place.board_rim_objects(board, cfg))
        placed = pick_place.piece_objects([target], board, cfg, slots=geometry['slots'])[0]
        # Fingers modelled at this move's open width (an edge grip opens wider).
        self.adapter.set_fingers(geometry['finger_objects'])
        self.adapter.set_board(board_obj, pieces)
        scene = self.adapter.scene_id()
        ordered, ik_errors = [], []
        for orientation in geometry['orientations']:
            try:
                pose = orientation['poses']['pre_pick']['T_base_tool0']
                q = self.ik(pose, start)
                ordered.append((float(np.abs(np.subtract(q, start)).sum()), orientation, q))
            except RuntimeError as error:
                if self.cancelled():
                    raise
                self.log('move_ik_rejected', {'sign': orientation['sign'], 'error': str(error)})
                ik_errors.append(f"orientation {orientation['sign']:+d}: pre_pick IK: {error}")
        errors = []
        segments = chosen = None
        # Smallest joint distance from the start first.
        for _, orientation, q in sorted(ordered, key=lambda item: item[0]):
            try:
                segments = self._sequence(start, orientation, q, geometry, placed, to_camera)
                chosen = orientation
                break
            except RuntimeError as error:
                if self.cancelled():
                    raise
                errors.append(f"orientation {orientation['sign']:+d}: {error}")
            finally:
                self.adapter.set_board(board_obj, pieces)  # planning rollback
                self.adapter.set_fingers(geometry['finger_objects'])
        if segments is None:
            raise RuntimeError('No executable piece move. ' + '; '.join(ik_errors+errors))
        if self.adapter.scene_id() != scene:
            raise RuntimeError('Planning scene rollback mismatch')
        for seg in segments:          # scene actions carry their own objects (two moves in one plan)
            if seg['type'] == 'scene':
                seg.update(source_id='piece_'+source, carried=chosen['carried'], placed=placed,
                           move=geometry['move'])
        return {'geometry': geometry, 'segments': segments, 'board_obj': board_obj, 'pieces': pieces,
                'placed': placed, 'chosen': chosen, 'scene': scene, 'fingers': geometry['finger_objects'],
                'source': source, 'mode': mode}

    def _sequence(self, start, orientation, q_approach, geometry, placed, to_camera=False):
        """All segments of one move in one tool orientation; the planning scene follows the grasp and the release."""
        a, g, poses = self.adapter, self.guard, orientation['poses']
        tool = {k: v['T_base_tool0'] for k, v in poses.items()}

        def step(name, call):
            try:
                return call()
            except RuntimeError as error:
                raise RuntimeError(f'{name}: {error}') from error
        approach = step('approach', lambda: self.free_plan(q_approach, start))
        down = step('descend_pick', lambda: a.cartesian(approach['end_joints'], [tool['pick']], g))
        a.grasp_scene('piece_'+geometry['move']['from'], orientation['carried'])
        grasp_scene = a.scene_id()
        grasp_dump = a.scene_id(dump=True) if self.scene_debug else None
        # A narrower release side: after the grasp the fingers are modelled at the release width.
        place_fingers = geometry.get('finger_objects_place')
        swap = place_fingers is not None and place_fingers != geometry['finger_objects']
        if swap:
            a.set_fingers(place_fingers)
            fingers_scene = a.scene_id()
        lift = step('lift', lambda: a.cartesian(down['end_joints'], [tool['lift']], g))
        q_place = step('pre_place IK', lambda: self.ik(tool['pre_place'], lift['end_joints']))
        transfer = step('transfer', lambda: self.free_plan(q_place, lift['end_joints']))
        place = step('descend_place', lambda: a.cartesian(transfer['end_joints'], [tool['place']], g))
        a.release_scene(placed)
        release_scene = a.scene_id()
        release_dump = a.scene_id(dump=True) if self.scene_debug else None
        retreat = step('retreat', lambda: a.cartesian(place['end_joints'], [tool['retreat']], g))
        # The return to the camera view is planned after the release, in the scene the robot will really find, and
        # executed in the same run.
        camera = (step('to_camera', lambda: self.free_plan(self.camera_goal(retreat['end_joints']),
                                                           retreat['end_joints']))
                  if to_camera else None)
        for name, plan in (('descend_pick', down), ('lift', lift), ('descend_place', place), ('retreat', retreat)):
            step(name, lambda plan=plan: check_joint_travel(plan, self.max_pan_travel_rad))
        grip = geometry['gripper']
        seg = trajectory_segment
        merged = merge_trajectories(a, [
            {'name': 'open', 'type': 'gripper', 'width_mm': grip['open_width_mm'], 'force_n': grip['force_n'],
             'duration': 0.},
            seg('approach', approach), seg('descend_pick', down),
            {'name': 'close', 'type': 'gripper', 'width_mm': grip['grip_width_mm'], 'force_n': grip['force_n'],
             'expect_width_mm': grip['grasped_width_mm'], 'turned_width_mm': grip.get('turned_width_mm'),
             'duration': 0.},
            {'name': 'attach', 'type': 'scene', 'action': 'grasp', 'expected_scene': grasp_scene,
             'expected_dump': grasp_dump, 'duration': 0.}]
            + ([{'name': 'place_fingers', 'type': 'scene', 'action': 'fingers', 'fingers': place_fingers,
                 'expected_scene': fingers_scene, 'duration': 0.}] if swap else [])
            + [seg('lift', lift), seg('transfer', transfer), seg('descend_place', place),
               {'name': 'release', 'type': 'gripper', 'width_mm': grip.get('release_width_mm', grip['open_width_mm']),
                'force_n': grip['force_n'], 'duration': 0.},
               {'name': 'detach', 'type': 'scene', 'action': 'release', 'expected_scene': release_scene,
                'expected_dump': release_dump, 'duration': 0.},
               seg('retreat', retreat)] + ([seg('to_camera', camera)] if camera else []))
        for s in merged:   # merged segments: the travel over the whole concatenated trajectory
            if s['type'] == 'trajectory' and s.get('parts'):
                step(s['name'], lambda s=s: check_joint_travel(s, self.max_pan_travel_rad))
        return merged

    def _check_chain(self, first, second, then, link):
        """The second chained move is planned in its own start scene. Replay the first part's scene actions now
        and refuse the plan if the result is not that scene (instead of stopping between the parts during
        execution)."""
        after, occupied = first['geometry']['occupied_after'], sorted(set(then['occupied']))
        if occupied != after:
            raise RuntimeError(f'then: occupied places {occupied} differ from those after the first move {after}')
        s1, s2 = first['geometry']['slots'], second['geometry']['slots']
        moved = [n for n in sorted(set(s1) & set(s2)) if s1[n] != s2[n]]
        if moved:
            raise RuntimeError(f"then: side slot(s) {', '.join(moved)} differ between the two moves")
        self.adapter.set_fingers(first['fingers'])
        self.adapter.set_board(first['board_obj'], first['pieces'])
        if self.adapter.scene_id() != first['scene']:
            raise RuntimeError('Planning scene rollback mismatch (chained move)')
        for seg in first['segments']+[link]:
            if seg['type'] == 'scene':
                apply_scene_action(self.adapter, seg)
                if self.adapter.scene_id() != seg['expected_scene']:
                    where = 'the planned start of the second move' if seg is link else f"the plan after {seg['name']}"
                    raise RuntimeError(f'then: the scene after the first move differs from {where}')

    # ---- board-point check ----------------------------------------------------------------------------------------
    def point_request(self, request):
        """Validate a /plan-point request; returns the checked values."""
        square, occupied, board = request['square'], request['occupied'], request['T_base_board']
        height, dwell = float(request.get('height_m', .003)), float(request.get('dwell_s', 8.))
        if not pick_place.is_square(square):
            raise ValueError('square must be a board square, e.g. a1')
        if (not isinstance(occupied, list) or len(occupied) > 63+32 or len(set(occupied)) != len(occupied)
                or square in occupied):
            raise ValueError('occupied: the other occupied places (the tested square must be empty)')
        if request.get('slots') is not None and not isinstance(request['slots'], dict):
            raise ValueError('slots must map names to board-frame [x, y] in metres')
        if not (.001 <= height <= .05) or not (0. <= dwell <= 30.):
            raise ValueError('height_m 0.001…0.05, dwell_s 0…30')
        b = pick_place.upright_board(board)
        slots = pick_place.validate_slots(request.get('slots'), b, self.cfg)
        for name in occupied:
            pick_place.check_place(name, slots)
        return {'square': square, 'occupied': occupied, 'board': b, 'height_m': height, 'dwell_s': dwell,
                'slots': slots}

    def point(self, point, start):
        """Board-placement check: closed gripper, travel above the pieces to an EMPTY square, straight down until the
        closed fingertip is `height_m` above the square centre, wait `dwell_s`, straight up again. The places in
        `occupied` (squares and side slots) are obstacles."""
        cfg, b = self.cfg, point['board']
        square, occupied, slots = point['square'], point['occupied'], point['slots']
        board_obj = pick_place.board_object(b, cfg)
        pieces = (pick_place.piece_objects(occupied, b, cfg, slots=slots)
                  + pick_place.board_rim_objects(b, cfg))
        self.adapter.set_fingers(pick_place.finger_objects(cfg, 0.))   # closed fingers
        self.adapter.set_board(board_obj, pieces)
        scene = self.adapter.scene_id()
        a, g = self.adapter, self.guard
        xy = pick_place.place_xy(square, cfg['square_m'])
        travel = cfg['piece_size_m'][2]+cfg['approach_clearance_m']+cfg['pad_half_height_m']
        low = point['height_m']+cfg['pad_half_height_m']          # TCP = fingertip + pad half height
        tcp_inv = np.linalg.inv(cfg['T_tool0_tcp'])
        errors, segs = [], None
        for angle in POINT_ANGLES_DEG:
            for sign in (1, -1):
                r = pick_place.tcp_rotation(angle, sign, cfg['close_axis'])

                def pose(z):
                    t = np.eye(4)
                    t[:3, :3], t[:2, 3], t[2, 3] = r, xy, z
                    return (b @ t @ tcp_inv).tolist()
                try:
                    q = self.ik(pose(travel), start)
                    approach = self.free_plan(q, start)
                    down = a.cartesian(approach['end_joints'], [pose(low)], g)
                    up = a.cartesian(down['end_joints'], [pose(travel)], g)
                    for plan in (down, up):
                        check_joint_travel(plan, self.max_pan_travel_rad)
                    segs = (approach, down, up)
                    break
                except RuntimeError as error:
                    if self.cancelled():
                        raise
                    errors.append(f'{angle:g}° {sign:+d}: {error}')
            if segs:
                break
        if segs is None:
            hint = (' – the descent would collide: the gripper housing is low, keep the neighbouring squares free '
                    'of pieces' if any('blocked' in e for e in errors) else '')
            raise RuntimeError('No plan to the square: '+'; '.join(errors)+hint)
        if self.adapter.scene_id() != scene:
            raise RuntimeError('Planning scene changed while planning')
        dwell = point['dwell_s']
        segments = [{'name': 'close', 'type': 'gripper', 'width_mm': 0., 'force_n': cfg['force_n'],
                     'expect_width_mm': [-5., 3.], 'duration': 0.},
                    trajectory_segment('approach', segs[0]), trajectory_segment('descend', segs[1]),
                    {'name': 'dwell', 'type': 'wait', 'seconds': dwell, 'duration': dwell},
                    trajectory_segment('retreat', segs[2])]
        self.adapter.display_all([s for s in segments if s['type'] == 'trajectory'])
        return {'kind': 'move', 'move': {'from': square, 'to': square, 'check': 'board_point'},
                'point': {'square': square, 'height_m': point['height_m'], 'dwell_s': dwell},
                'board_object': board_obj, 'pieces': pieces, 'occupied_after': sorted(occupied),
                'slots': slots,
                'segments': segments, 'duration': float(sum(s['duration'] for s in segments)),
                'start': list(start), 'scene_id': scene}
