import math
import unittest

import numpy as np

import pick_place
from pick_place import (finger_objects, piece_objects, board_object, plan_move, quaternion_xyzw,
                        validate_config, square_xy, tool_overlaps, polygon_gap, body_in_gaps, validate_slots)

START = [f+r for r in '1278' for f in 'abcdefgh']


def rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def scene(thickness=.019, tcp_z=.2, width=.030):
    tcp = np.eye(4)
    tcp[2, 3] = tcp_z
    return {
        'gripper_model': {'source': 'synthetic_test_only', 'close_axis': 'y', 'finger_thickness_m': thickness,
                          'finger_width_m': width, 'finger_height_m': .045, 'pad_half_height_m': .015,
                          'opening_clearance_m': .003, 'max_opening_m': .100, 'force_n': 10.,
                          'grasp_width_tolerance_m': .002, 'T_tool0_tcp': tcp.tolist()},
        'piece': {'source': 'synthetic_test_only', 'size_m': [.025, .025, .055], 'grip_height_m': .035,
                  'position_tolerance_m': .002, 'square_m': .045, 'approach_clearance_m': .02,
                  'release_gap_m': .002, 'min_finger_gap_m': .003}}


def insert_scene(grip_height=.035):
    """Printed extension: 5 mm x 14 mm plate below the stock finger body (hardware/gripper_finger)."""
    s = scene(thickness=.005, tcp_z=.24, width=.014)
    s['gripper_model'].update(finger_height_m=.037, pad_half_height_m=.012, width_offset_m=.010, force_n=5.,
                              finger_body={'thickness_m': .019, 'width_m': .030, 'height_m': .030,
                                           'bottom_above_tcp_m': .025})
    s['piece']['grip_height_m'] = grip_height
    return s


def board_pose(angle=.3, origin=(.1, -.6, -.12)):
    t = np.eye(4)
    t[:3, :3] = rz(angle)
    t[:3, 3] = origin
    return t


class PickPlaceTests(unittest.TestCase):
    def test_standard_rg2ft_fingers_do_not_fit_start_position(self):
        cfg = validate_config(scene(), 'mock')
        result = plan_move({'from': 'e2', 'to': 'e4'}, START, board_pose(), cfg)
        self.assertFalse(result['feasible'])
        for c in result['candidates']:
            # finger 15.5…34.5 mm from the centre; neighbour footprint starts at 45-14.5 = 30.5 mm
            self.assertAlmostEqual(c['clearance_m'], -.004, places=9)
        self.assertIn('No collision-free grasp direction', result['reason'])

    def test_edge_grip_does_not_help_standard_fingers(self):
        cfg = validate_config(scene(), 'mock')
        result = plan_move({'from': 'e2', 'to': 'e4'}, START, board_pose(), cfg, mode='diagonal')
        self.assertFalse(result['feasible'])
        # sqrt(2) more room between the corners, but the 30 mm wide fingertip reaches the side neighbours.
        self.assertEqual([c['direction'] for c in result['candidates']], ['a1→h8', 'h1→a8'])
        for c in result['candidates']:
            self.assertAlmostEqual(c['clearance_m'], -.0037, delta=.0001)
        # A narrower but thick finger gains from the edge grip; face grips stay blocked.
        narrow = validate_config(scene(width=.020), 'mock')
        narrow['min_finger_gap_m'] = .001
        result = plan_move({'from': 'e2', 'to': 'e4'}, START, board_pose(), narrow, mode='any')
        self.assertTrue(result['feasible'])
        self.assertIn(result['grasp']['direction'], ('a1→h8', 'h1→a8'))  # symmetric tie
        self.assertAlmostEqual(result['grasp']['finger_clearance_m'], .0013, delta=.0001)
        self.assertFalse([c for c in result['candidates'] if not c['edge_grip'] and c['ok']])

    def test_edge_grip_widths_and_carried_orientation(self):
        cfg = validate_config(scene(), 'mock')
        result = plan_move({'from': 'e2', 'to': 'e4'}, ['c2', 'e2', 'g2'], board_pose(0.), cfg, mode='diagonal')
        self.assertTrue(result['feasible'], result.get('reason'))
        self.assertTrue(result['grasp']['edge_grip'])
        g = result['gripper']
        diagonal = 25*math.sqrt(2)
        self.assertAlmostEqual(g['open_width_mm'], diagonal+6)
        self.assertAlmostEqual(g['grasped_width_mm'][0], diagonal-2)
        self.assertAlmostEqual(g['grasped_width_mm'][1], diagonal+2)
        self.assertAlmostEqual(g['grip_width_mm'], 25-4-3)
        self.assertAlmostEqual(g['turned_width_mm'], 25.)
        tcp = np.array(result['orientations'][0]['poses']['pick']['T_base_tcp'])
        np.testing.assert_allclose(tcp[:3, 1], [math.sqrt(.5), math.sqrt(.5), 0], atol=1e-12)  # closing a1->h8
        carried = result['orientations'][0]['carried']
        x, y, z, w = carried['quaternion_xyzw']
        r = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        # The piece keeps its board orientation: its faces stand at 45 degrees to the closing axis (TCP y),
        # its height along the TCP z axis.
        self.assertAlmostEqual(abs(r[1, 0]), math.sqrt(.5), places=12)
        self.assertAlmostEqual(abs(r[2, 2]), 1., places=12)
        fingers = {f['id']: f for f in result['finger_objects']}
        self.assertAlmostEqual(abs(fingers['finger_a']['xyz_m'][1]), (diagonal/2+3+9.5)/1000)
        # Carried box at the pick pose: 1 mm clear of the board, top at the piece top.
        tool = np.array(result['orientations'][0]['poses']['pick']['T_base_tool0'])
        centre = tool @ np.r_[carried['xyz_m'], 1]
        self.assertAlmostEqual(centre[2]-carried['size_m'][2]/2, -.12+.001, places=12)  # board top at z=-0.12
        self.assertAlmostEqual(centre[2]+carried['size_m'][2]/2, -.12+.055, places=12)

    def test_printed_insert_fits_start_position(self):
        cfg = validate_config(insert_scene(), 'mock')
        self.assertFalse(body_in_gaps(cfg))  # body underside 60 mm above the board, piece tops 55 mm
        for mode in ('axis', 'diagonal'):
            result = plan_move({'from': 'e2', 'to': 'e4'}, START, board_pose(), cfg, mode=mode)
            self.assertTrue(result['feasible'], result.get('reason'))
        result = plan_move({'from': 'g1', 'to': 'f3'}, START, board_pose(), cfg)
        self.assertTrue(result['feasible'], result.get('reason'))
        self.assertAlmostEqual(result['grasp']['finger_clearance_m'], .010, places=9)
        self.assertAlmostEqual(result['gripper']['open_width_mm'], 31+10)  # reported = gap + 2 x 5 mm
        ids = [f['id'] for f in result['finger_objects']]
        self.assertEqual(ids, ['finger_a', 'finger_b', 'finger_body_a', 'finger_body_b'])
        low = validate_config(insert_scene(grip_height=.025), 'mock')  # body would dip between the pieces
        self.assertTrue(body_in_gaps(low))
        self.assertFalse(plan_move({'from': 'e2', 'to': 'e4'}, START, board_pose(), low)['feasible'])

    def test_polygon_gap(self):
        square = lambda x, y, h: np.array([[x+h, y+h], [x-h, y+h], [x-h, y-h], [x+h, y-h]], float)
        self.assertAlmostEqual(polygon_gap(square(0, 0, 1), square(5, 0, 1)), 3.)
        self.assertAlmostEqual(polygon_gap(square(0, 0, 1), square(5, 5, 1)), math.hypot(3, 3))
        self.assertAlmostEqual(polygon_gap(square(0, 0, 1), square(1.5, 0, 1)), -.5)

    def test_thin_fingers_plan_and_pose_consistency(self):
        cfg = validate_config(scene(thickness=.005), 'mock')
        board = board_pose()
        result = plan_move({'from': 'e2', 'to': 'e4'}, START, board, cfg)
        self.assertTrue(result['feasible'])
        self.assertAlmostEqual(result['grasp']['finger_clearance_m'], .010, places=9)
        self.assertEqual(result['heights_m']['pre_pick'], .055+.02+.035)
        self.assertAlmostEqual(result['heights_m']['place'], .037)
        self.assertEqual(result['occupied_after'], sorted(set(START)-{'e2'} | {'e4'}))
        a, b = result['orientations']
        for o in (a, b):
            for stage, pose in o['poses'].items():
                tcp, tool = np.array(pose['T_base_tcp']), np.array(pose['T_base_tool0'])
                np.testing.assert_allclose(tool @ cfg['T_tool0_tcp'], tcp, atol=1e-12)
                local = np.linalg.inv(board) @ tcp
                np.testing.assert_allclose(local[:3, 2], [0, 0, -1], atol=1e-12)
                sq = 'e2' if stage in ('pre_pick', 'pick', 'lift') else 'e4'
                np.testing.assert_allclose(local[:2, 3], square_xy(sq, .045), atol=1e-12)
                self.assertAlmostEqual(local[2, 3], result['heights_m'][stage])
        ra = np.array(a['poses']['pick']['T_base_tcp'])[:3, :3]
        rb = np.array(b['poses']['pick']['T_base_tcp'])[:3, :3]
        np.testing.assert_allclose(ra.T @ rb, rz(math.pi), atol=1e-12)
        self.assertAlmostEqual(result['gripper']['open_width_mm'], 31.)

    def test_closing_axis_follows_free_direction(self):
        cfg = validate_config(scene(thickness=.012), 'mock')
        # e2 with d2 and f2 occupied only: closing along files is blocked, along ranks free.
        result = plan_move({'from': 'e2', 'to': 'e3'}, ['d2', 'e2', 'f2'], board_pose(0.), cfg)
        self.assertTrue(result['feasible'])
        self.assertEqual(result['grasp']['direction'], '1→8')
        local = np.array(result['orientations'][0]['poses']['pick']['T_base_tcp'])
        np.testing.assert_allclose(np.abs(local[:3, 1]), [0, 1, 0], atol=1e-12)  # TCP y (closing) ∥ board y

    def test_rejections(self):
        cfg = validate_config(scene(thickness=.005), 'mock')
        with self.assertRaisesRegex(ValueError, 'occupied'):
            plan_move({'from': 'e2', 'to': 'e7'}, START, board_pose(), cfg)
        with self.assertRaisesRegex(ValueError, 'No piece'):
            plan_move({'from': 'e4', 'to': 'e5'}, START, board_pose(), cfg)
        with self.assertRaisesRegex(ValueError, 'Invalid square'):
            plan_move({'from': 'e9', 'to': 'e5'}, START, board_pose(), cfg)
        upside = board_pose()
        upside[:3, :3] = np.diag([1, -1, -1])
        with self.assertRaisesRegex(ValueError, 'not up'):
            plan_move({'from': 'e2', 'to': 'e4'}, START, upside, cfg)
        bad = scene()
        bad['piece']['position_tolerance_m'] = .003
        with self.assertRaisesRegex(ValueError, 'must exceed'):
            validate_config(bad, 'mock')
        with self.assertRaisesRegex(ValueError, 'Measured'):
            validate_config(scene(), 'real')
        skew = scene()
        skew['gripper_model']['T_tool0_tcp'][0][1] = .1
        with self.assertRaisesRegex(ValueError, 'orthonormal'):
            validate_config(skew, 'mock')

    def test_collision_objects(self):
        cfg = validate_config(scene(thickness=.005), 'mock')
        board = board_pose()
        pieces = piece_objects(['a1', 'h8'], board, cfg)
        self.assertEqual([p['id'] for p in pieces], ['piece_a1', 'piece_h8'])
        np.testing.assert_allclose(pieces[1]['xyz_m'], (board @ [.3375, .3375, .0275, 1])[:3], atol=1e-12)
        np.testing.assert_allclose(pieces[0]['size_m'], [.029, .029, .055])
        q = np.array(pieces[0]['quaternion_xyzw'])
        self.assertAlmostEqual(q[2], math.sin(.15))
        self.assertAlmostEqual(q[3], math.cos(.15))
        fingers = finger_objects(cfg)
        # Inner finger faces 15.5 mm from the TCP axis, carried piece faces at 12.5 mm: no overlap.
        for f in fingers:
            self.assertAlmostEqual(abs(f['xyz_m'][1]), .0155+.0025)
            self.assertAlmostEqual(f['xyz_m'][2], .2+.015-.0225)
        b = board_object(board, cfg)
        np.testing.assert_allclose(b['xyz_m'], (board @ [.18, .18, -.005, 1])[:3], atol=1e-12)

    def test_tool_boxes_must_clear_carried_piece(self):
        cfg = validate_config(scene(thickness=.005), 'mock')
        body = {'id': 'gripper', 'frame': 'tool0', 'size_m': [.05, .05, .15], 'xyz_m': [0, 0, .085]}
        self.assertEqual(tool_overlaps([body], cfg), [])  # body ends at 0.16 m, piece top at 0.18 m
        long_body = dict(body, size_m=[.05, .05, .19], xyz_m=[0, 0, .105])  # reaches 0.2 m
        self.assertEqual(tool_overlaps([long_body], cfg), ['gripper'])
        world = {'id': 'table', 'frame': 'base', 'size_m': [1, 1, 1], 'xyz_m': [0, 0, .2]}
        self.assertEqual(tool_overlaps([world], cfg), [])

    def test_quaternion_round_trip(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            a, b, c = rng.normal(size=3)
            r = rz(a) @ np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]]) @ rz(c)
            x, y, z, w = quaternion_xyzw(r)
            back = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                             [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                             [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
            np.testing.assert_allclose(back, r, atol=1e-12)


def table_scene(thickness=.005, board_z=-.12, below=.004):
    """Synthetic scene with a horizontal table `below` m under the board plane (board thickness)."""
    s = scene(thickness=thickness)
    s['objects'] = [{'id': 'table', 'frame': 'base', 'size_m': [1.5, 1.5, .05],
                     'xyz_m': [0., 0., board_z-below-.025], 'quaternion_xyzw': [0., 0., 0., 1.]}]
    return s


SIDE = {'th1': [8*.045+.055, 7.5*.045], 'th2': [8*.045+.055, 6.5*.045]}


class SideSlotTests(unittest.TestCase):
    """Captured pieces go to named places beside the board, on the table plane."""
    def test_capture_to_side_slot_on_table_plane(self):
        cfg = validate_config(table_scene(), 'mock')
        self.assertAlmostEqual(cfg['table_top_z_m'], -.124)
        board = board_pose()
        result = plan_move({'from': 'h8', 'to': 'th2'}, ['g7', 'h8', 'th1'], board, cfg, slots=SIDE)
        self.assertTrue(result['feasible'], result.get('reason'))
        self.assertEqual(result['occupied_after'], ['g7', 'th1', 'th2'])
        self.assertAlmostEqual(result['slots']['th2']['dz'], -.004)
        for o in result['orientations']:
            for stage, pose in o['poses'].items():
                local = np.linalg.inv(board) @ np.array(pose['T_base_tcp'])
                at_slot = stage in ('pre_place', 'place', 'retreat')
                xy = SIDE['th2'] if at_slot else square_xy('h8', .045)
                np.testing.assert_allclose(local[:2, 3], xy, atol=1e-12)
                self.assertAlmostEqual(local[2, 3], result['heights_m'][stage]-(.004 if at_slot else 0.))
        pieces = {p['id']: p for p in piece_objects(result['occupied_after'], board, cfg, slots=result['slots'])}
        self.assertAlmostEqual(pieces['piece_th1']['xyz_m'][2], -.12-.004+.055/2)
        self.assertAlmostEqual(pieces['piece_g7']['xyz_m'][2], -.12+.055/2)
        local = np.linalg.inv(board) @ np.r_[pieces['piece_th1']['xyz_m'], 1.]
        np.testing.assert_allclose(local[:2], SIDE['th1'], atol=1e-12)

    def test_piece_back_from_slot(self):
        cfg = validate_config(table_scene(), 'mock')
        result = plan_move({'from': 'th1', 'to': 'e4'}, ['th1'], board_pose(), cfg, slots=SIDE)
        self.assertTrue(result['feasible'])
        carried = result['orientations'][0]['carried']
        # The carried box keeps its place relative to the TCP: the slot surface offset cancels out.
        flat = plan_move({'from': 'e2', 'to': 'e4'}, ['e2'], board_pose(), cfg)['orientations'][0]['carried']
        np.testing.assert_allclose(carried['xyz_m'], flat['xyz_m'], atol=1e-12)

    def test_slot_rejections(self):
        cfg = validate_config(table_scene(), 'mock')
        board = board_pose()
        for slots, message in (({'th1': [8*.045+.030, .1]}, 'too close to the board'),
                               ({'th1': [-.035, .1]}, 'too close to the board'),
                               ({'th1': [8*.045+.40, .1]}, 'outside the playing area'),
                               ({'h1x': [-.06, .1], 'h2x': [-.06, .12]}, 'overlap'),
                               ({'e4': [-.06, .1]}, 'Invalid slot name'),
                               ({'Th1': [-.06, .1]}, 'Invalid slot name'),
                               ({'th1': [-.06]}, 'finite'),
                               ({'th1': ['x', .1]}, 'finite'),
                               ({'th1': [float('nan'), .1]}, 'finite')):
            with self.assertRaisesRegex(ValueError, message):
                validate_slots(slots, board, cfg)
        with self.assertRaisesRegex(ValueError, 'is occupied'):
            plan_move({'from': 'h8', 'to': 'th1'}, ['h8', 'th1'], board, cfg, slots=SIDE)
        with self.assertRaisesRegex(ValueError, 'Invalid square'):
            plan_move({'from': 'h8', 'to': 'th3'}, ['h8'], board, cfg, slots=SIDE)
        with self.assertRaisesRegex(ValueError, 'table'):
            plan_move({'from': 'h8', 'to': 'th1'}, ['h8'], board, validate_config(scene(thickness=.005), 'mock'),
                      slots=SIDE)
        deep = validate_config(table_scene(below=.07), 'mock')
        with self.assertRaisesRegex(ValueError, 'table plane'):
            validate_slots(SIDE, board, deep)
        # Without slots the squares-only behaviour is unchanged (no table needed).
        self.assertTrue(plan_move({'from': 'h8', 'to': 'h6'}, ['h8'], board,
                                  validate_config(scene(thickness=.005), 'mock'))['feasible'])


class BoardRimTest(unittest.TestCase):
    """Measured rim (24 mm wide, 5 mm high), playing surface 32 mm above the table."""

    def cfg(self, rim=True):
        cfg = {'square_m': .046, 'table_top_z_m': -.165, 'board_rim_width_m': None, 'board_rim_height_m': None}
        if rim:
            cfg.update(board_rim_width_m=.024, board_rim_height_m=.005)
        return cfg

    def test_board_reaches_the_table_and_rim_strips_surround_the_playing_area(self):
        T = np.eye(4)
        T[2, 3] = -.133
        board = pick_place.board_object(T, self.cfg())
        self.assertAlmostEqual(board['size_m'][0], 8*.046+2*.028)
        self.assertAlmostEqual(board['size_m'][2], .032)
        self.assertAlmostEqual(board['xyz_m'][2]-board['size_m'][2]/2, -.165)
        rims = {r['id']: r for r in pick_place.board_rim_objects(T, self.cfg())}
        self.assertEqual(sorted(rims), ['board_rim_1', 'board_rim_8', 'board_rim_a', 'board_rim_h'])
        h = rims['board_rim_h']
        self.assertAlmostEqual(h['xyz_m'][0]-h['size_m'][0]/2, 8*.046)       # starts at the playing-area edge
        self.assertAlmostEqual(h['xyz_m'][2]-h['size_m'][2]/2, -.133)        # on the playing surface
        self.assertAlmostEqual(h['xyz_m'][2]+h['size_m'][2]/2, -.128)

    def test_without_board_model_nothing_changes(self):
        T = np.eye(4)
        board = pick_place.board_object(T, self.cfg(rim=False))
        self.assertAlmostEqual(board['size_m'][0], 8*.046+.04)
        self.assertAlmostEqual(board['size_m'][2], .01)
        self.assertEqual(pick_place.board_rim_objects(T, self.cfg(rim=False)), [])


class TurnedPiecesTest(unittest.TestCase):
    """PIECE_YAW_DEG=45: the neighbours are turned too; no grip direction skips the finger check."""

    def test_diagonal_face_grip_is_checked_against_turned_neighbours(self):
        # Stock 30 mm fingers on 45 mm squares: 45/sqrt(2) - 14.5 - 15 = 2.32 mm to the side neighbours (< 3 mm).
        cfg = validate_config(scene(), 'mock', piece_yaw_deg=45.)
        result = plan_move({'from': 'e2', 'to': 'e4'}, ['d2', 'e2', 'f2'], board_pose(0.), cfg, mode='diagonal')
        self.assertFalse(result['feasible'])
        for c in result['candidates']:
            self.assertFalse(c['edge_grip'])           # at 45 deg yaw the diagonal grip holds two faces
            self.assertAlmostEqual(c['clearance_m'], .045/math.sqrt(2)-.0145-.015, places=9)
            self.assertNotIn('finger_gap_check_skipped', c)
        # Narrower fingers (28 mm wide, 6 mm opening clearance, 46 mm squares): 46/sqrt(2) - 14.5 - 14 = 4.03 mm in the
        # full start position, where the axis-aligned model reports an overlap.
        narrow = scene(thickness=.018, width=.028)
        narrow['gripper_model']['opening_clearance_m'] = .006
        narrow['piece']['square_m'] = .046
        cfg = validate_config(narrow, 'mock', piece_yaw_deg=45.)
        result = plan_move({'from': 'e2', 'to': 'e4'}, START, board_pose(), cfg, mode='diagonal')
        self.assertTrue(result['feasible'], result.get('reason'))
        self.assertAlmostEqual(result['grasp']['finger_clearance_m'], .046/math.sqrt(2)-.0145-.014, places=9)
        # The axis (now edge) grips meet the corners of the turned neighbours.
        result = plan_move({'from': 'e2', 'to': 'e4'}, START, board_pose(), cfg, mode='axis')
        self.assertFalse(result['feasible'])
        # Turned pieces in the collision boxes; only 0 and 45 degrees are supported.
        q = piece_objects(['e2'], np.eye(4), cfg)[0]['quaternion_xyzw']
        self.assertAlmostEqual(q[2], math.sin(math.radians(22.5)))
        with self.assertRaisesRegex(ValueError, 'PIECE_YAW_DEG'):
            validate_config(narrow, 'mock', piece_yaw_deg=30.)


if __name__ == '__main__':
    unittest.main()
