import unittest

import cv2
import numpy as np

from board_touch import CORNERS, fit_board, compare_boards, squares, shift_board, reach_hint
from metric_geometry import SQUARE_MM, transform

SQUARE = SQUARE_MM/1000
OFFSET = [0, 0, .233, 0, 0, 0]


def board_pose(tilt=.008):
    return transform(cv2.Rodrigues(np.array([tilt, -tilt/2, .52]))[0], [.12, -.47, -.118])


def touches(pose, corners=('a1', 'h1', 'a8', 'h8'), noise=0., repeat=1, seed=4):
    rng = np.random.default_rng(seed)
    out = []
    for corner in corners:
        x, y = CORNERS[corner]
        for _ in range(repeat):
            point = (pose @ [x*SQUARE, y*SQUARE, 0, 1])[:3]+rng.normal(0, noise, 3)
            out.append({'corner': corner, 'position_m': point.tolist(), 'tcp_offset': OFFSET})
    return out


class TouchTests(unittest.TestCase):
    def test_noisy_four_corner_fit(self):
        pose = board_pose()
        result = fit_board(touches(pose, noise=.0003, repeat=2))
        self.assertTrue(result['valid'], result['reasons'])
        self.assertEqual(result['touch_counts'], {c: 2 for c in CORNERS})
        self.assertLess(np.linalg.norm(np.asarray(result['T_base_board'])[:3, 3]-pose[:3, 3]), .001)
        self.assertEqual(len(result['squares']), 64)
        np.testing.assert_allclose(result['squares'][0]['centre_base_m'], (pose @ [SQUARE/2, SQUARE/2, 0, 1])[:3], atol=.001)

    def test_three_corners_suffice_and_exact(self):
        pose = board_pose()
        result = fit_board(touches(pose, ('a1', 'h1', 'a8')))
        self.assertTrue(result['valid'])
        np.testing.assert_allclose(result['T_base_board'], pose, atol=1e-9)

    def test_swapped_corners_wrong_size_missing_and_tcp_change(self):
        pose = board_pose()
        swapped = touches(pose, ('a1', 'h1', 'a8'))
        swapped[1]['corner'], swapped[2]['corner'] = 'a8', 'h1'
        self.assertFalse(fit_board(swapped)['valid'])
        larger = touches(pose)  # 2% oversized board, scaled about a1.
        for t in larger:
            t['position_m'] = (np.asarray(t['position_m'])-pose[:3, 3])*1.02+pose[:3, 3]
        self.assertFalse(fit_board(larger)['valid'])
        with self.assertRaises(ValueError):
            fit_board(touches(pose, ('a1', 'h1')))
        changed = touches(pose)
        changed[-1]['tcp_offset'] = [0, 0, .2, 0, 0, 0]
        with self.assertRaises(ValueError):
            fit_board(changed)

    def test_camera_comparison(self):
        pose = board_pose()
        touch = fit_board(touches(pose))
        def metric(shift):
            camera = transform(pose[:3, :3], pose[:3, 3]+shift)
            return {'robot_valid': True, 'configuration': {'square_mm': SQUARE*1000}, 'T_base_board': camera.tolist(),
                    'squares': [{'square': s['square'], 'centre_robot_m': s['centre_base_m']} for s in squares(camera, SQUARE)],
                    'handeye_calibration_id': 'synthetic'}
        same = compare_boards(metric([0, 0, 0]), touch)
        self.assertTrue(same['valid'])
        self.assertLess(same['max_error_m'], 1e-9)
        near = compare_boards(metric([.002, 0, 0]), touch)
        self.assertTrue(near['valid'])
        self.assertAlmostEqual(near['max_error_m'], .002, places=9)
        far = compare_boards(metric([0, .004, 0]), touch)
        self.assertFalse(far['valid'])
        with self.assertRaises(ValueError):
            compare_boards(dict(metric([0, 0, 0]), robot_valid=False), touch)


# A recorded accepted touch fit (46 mm squares); the robot base faces the 8th rank. Also used by panel/test_rtde.py.
LAB_POSE = np.array([[0.9998930403099979, 0.014623454361759962, -0.0002500443132058292, -0.1892192782208055],
                     [-0.01462266227581799, 0.9998888180078912, 0.002920508645749942, -0.46232798486614174],
                     [0.00029272443767522035, -0.0029165399555045463, 0.9999957040443181, -0.14792242345606743],
                     [0., 0., 0., 1.]])


def lab_touch(pose=LAB_POSE):
    result = fit_board(touches(pose), SQUARE)
    return dict(result, T_base_board=pose.tolist(), square_m=.046, squares=squares(pose, .046))


def corner_base(pose, name, square=.046):
    x, y = CORNERS[name]
    return (np.asarray(pose) @ [x*square, y*square, 0, 1])[:3]


class ShiftTests(unittest.TestCase):
    """Board moved on the table after the touch fit, without re-touching."""

    def test_straight_push_moves_robot_side_corners_away_from_the_base(self):
        touch = lab_touch()
        moved = shift_board(touch, 70)
        pose = np.asarray(moved['T_base_board'])
        np.testing.assert_allclose(pose[:3, :3], LAB_POSE[:3, :3], atol=1e-12)
        away = -LAB_POSE[:3, 1]  # from the 8th rank towards the 1st
        for name in ('a8', 'h8', 'a1', 'h1'):
            np.testing.assert_allclose(corner_base(pose, name)-corner_base(LAB_POSE, name), .07*away, atol=1e-12)
        self.assertGreater(np.hypot(*corner_base(pose, 'a8')[:2]), np.hypot(*corner_base(LAB_POSE, 'a8')[:2]))
        self.assertEqual(moved['shifts'][-1]['measured_corners'], ['a8', 'h8'])
        self.assertEqual(moved['source'], 'tcp_touch+shift')
        self.assertEqual(moved['T_base_board_touched'], LAB_POSE.tolist())
        self.assertEqual(moved['residuals_m'], touch['residuals_m'])
        self.assertEqual([s['square'] for s in moved['squares']][:2], ['a1', 'b1'])

    def test_unequal_sides_turn_the_board_and_match_both_corners(self):
        moved = shift_board(lab_touch(), 60, 66, lateral_mm=4)
        pose = np.asarray(moved['T_base_board'])
        away, side = -LAB_POSE[:3, 1], LAB_POSE[:3, 0]
        for name, d in (('a8', .060), ('h8', .066)):
            # Two-point rigid motion: exact up to the 6 mm/368 mm stretch of the measured edge (< 0.1 mm).
            np.testing.assert_allclose(corner_base(pose, name)-corner_base(LAB_POSE, name), d*away+.004*side, atol=1e-4)
        self.assertAlmostEqual(moved['shifts'][-1]['rotation_deg'], np.degrees(np.arctan2(-.006, .368)), places=9)
        self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1.)

    def test_board_with_the_first_rank_at_the_robot(self):
        turned = LAB_POSE @ transform(cv2.Rodrigues(np.array([0, 0, np.pi]))[0], [.368, .368, 0])
        moved = shift_board(lab_touch(turned), 50)
        self.assertEqual(moved['shifts'][-1]['measured_corners'], ['a1', 'h1'])
        np.testing.assert_allclose(np.asarray(moved['T_base_board'])[:3, 3]-turned[:3, 3], .05*turned[:3, 1], atol=1e-12)
        self.assertGreater(np.hypot(*corner_base(moved['T_base_board'], 'a1')[:2]), np.hypot(*corner_base(turned, 'a1')[:2]))

    def test_chained_shifts_keep_the_touched_pose(self):
        once = shift_board(lab_touch(), 40)
        twice = shift_board(once, 30, lateral_mm=-5)
        np.testing.assert_allclose(twice['T_base_board'], shift_board(lab_touch(), 70, lateral_mm=-5)['T_base_board'], atol=1e-12)
        self.assertEqual(len(twice['shifts']), 2)
        self.assertEqual(twice['T_base_board_touched'], LAB_POSE.tolist())

    def test_vertical_shift_raises_the_board_along_its_normal(self):
        # A 15 mm sheet put under the board after the touch; chained with a later push.
        up = shift_board(lab_touch(), 0, vertical_mm=15)
        np.testing.assert_allclose(np.asarray(up['T_base_board'])[:3, 3]-LAB_POSE[:3, 3], .015*LAB_POSE[:3, 2], atol=1e-12)
        np.testing.assert_allclose(np.asarray(up['T_base_board'])[:3, :3], LAB_POSE[:3, :3], atol=1e-12)
        self.assertEqual(up['shifts'][-1]['vertical_mm'], 15.)
        both = shift_board(up, 70)
        np.testing.assert_allclose(both['T_base_board'], shift_board(lab_touch(), 70, vertical_mm=15)['T_base_board'], atol=1e-12)
        with self.assertRaises(ValueError):
            shift_board(lab_touch(), 0, vertical_mm=51)

    def test_limits_and_invalid_input(self):
        touch = lab_touch()
        for args in ((151,), (0, 0, 101), (0, 40), (float('nan'),)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                shift_board(touch, *args)
        with self.assertRaises(ValueError):
            shift_board(None, 70)
        with self.assertRaises(ValueError):
            shift_board(dict(touch, valid=False), 70)

    def test_reach_hint_matches_the_offline_study(self):
        # Offline reach study at this pose: 54/64 squares reachable, 70 mm further 64/64, 90 mm further a1/h1 out of
        # reach.
        cases = ((0, 'not all squares'), (70, 'all 64 squares'), (90, 'far rank too far'), (63, 'borderline'),
                 (55, 'robot-side rank too close'))
        for shift, phrase in cases:
            with self.subTest(shift=shift):
                hint = shift_board(lab_touch(), shift)['reach'] if shift else reach_hint(LAB_POSE, .046)
                self.assertIn(phrase, hint['verdict'])
        self.assertAlmostEqual(reach_hint(LAB_POSE, .046)['nearest_square_mm'], 121.8, delta=.5)


if __name__ == '__main__':
    unittest.main()
