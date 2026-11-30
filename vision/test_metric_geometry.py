import copy
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from metric_geometry import (rays, transform, piece_foot, planar_pose, metric_result,
                             lattice_to_board, geometry_id, square_centres, SQUARE_MM)


def camera():
    return {'serial': 'synthetic', 'width': 1280, 'height': 720,
            'intrinsics': {'fx': 800., 'fy': 805., 'ppx': 640., 'ppy': 360.,
                           'model': 'none', 'coeffs': [0.]*5}}


def pixels(points, pose, cam):
    p = np.asarray(points) @ pose[:3, :3].T+pose[:3, 3]
    k = cam['intrinsics']
    return p[:, :2]/p[:, 2:]*[k['fx'], k['fy']]+[k['ppx'], k['ppy']]


class MetricTests(unittest.TestCase):
    def test_real_sdk_reference_rays(self):
        # Fixture written by sdk_ray_reference.py with pyrealsense2 2.59.1.
        fixture = json.loads(Path(__file__).with_name('realsense_rays_2.59.1.json').read_text(encoding='utf-8'))
        for sample in fixture['samples']:
            np.testing.assert_allclose(rays(sample['pixels'], sample['camera']), sample['rays'], atol=2e-7, rtol=2e-6)

    def test_pose_and_elevated_foot_from_independent_projection(self):
        cam = camera()
        rotation = cv2.Rodrigues(np.array([2.7, .15, .1]))[0]
        pose = transform(rotation, [-.18, .15, .8])
        obj = lattice_to_board([(x, y) for y in range(1, 8) for x in range(1, 8)], 'bottom-left')
        estimated, errors = planar_pose(obj, pixels(obj, pose, cam), cam)
        np.testing.assert_allclose(estimated, pose, atol=1e-7)
        for centre in ([.0225, .0225], [.3375, .3375], [.2, .12]):
            corners = np.array([[x, y, .053] for x, y in np.array(centre)+[[-.01, -.01], [.01, -.01], [.01, .01], [-.01, .01]]])
            foot = piece_foot(pixels(corners, pose, cam), cam, estimated)
            np.testing.assert_allclose(foot, [*centre, 0], atol=1e-7)
            wrong = piece_foot(pixels(corners, pose, cam), cam, estimated, .001)
            self.assertGreater(np.linalg.norm(wrong-foot), .005)

    def test_missing_orientation_camera_profile_and_ambiguous_pose(self):
        cam = camera()
        board = {'status': 'board_found', 'observed_grid_corners': {'lattice_xy': [[x, y] for x in range(1, 8) for y in range(1, 8)]}}
        # Pinned to a 45 mm board: this exactly fronto-parallel case is rejected only because IPPE
        # degenerates there (both solutions ~ 262 px); at 46 mm it returns a unique 0.2 px pose.
        obj = lattice_to_board(board['observed_grid_corners']['lattice_xy'], 'bottom-left', .045)
        pose = transform(cv2.Rodrigues(np.array([np.pi, 0, 0]))[0], [-.18, .18, .8])
        board['observed_grid_corners']['image_px'] = pixels(obj, pose, cam).tolist()
        for config, shape, c in [({}, (720, 1280), cam), ({'a1_corner': 'bottom-left'}, (480, 640), cam),
                                  ({'a1_corner': 'bottom-left'}, (720, 1280), None),
                                  ({'a1_corner': 'bottom-left', 'square_mm': 45.}, (720, 1280), cam)]:
            self.assertFalse(metric_result(board, [], c, shape, config)['valid'])
        altered = copy.deepcopy(cam)
        altered['width'] = 640
        self.assertNotEqual(geometry_id(cam), geometry_id(altered))

    def test_explicit_lattice_conventions(self):
        for corner, point in [('bottom-left', [0, 8]), ('bottom-right', [8, 8]),
                              ('top-right', [8, 0]), ('top-left', [0, 0])]:
            np.testing.assert_allclose(lattice_to_board([point], corner), [[0, 0, 0]])

    def test_square_centres_order_and_frame(self):
        centres = square_centres(.05)
        self.assertEqual([name for name, _ in centres[:2]] + [centres[8][0], centres[-1][0]], ['a1', 'b1', 'a2', 'h8'])
        np.testing.assert_allclose(centres[0][1], [.025, .025, 0])
        np.testing.assert_allclose(centres[-1][1], [.375, .375, 0])

    def test_robot_chain_and_square_coordinates(self):
        cam = camera()
        pose = transform(cv2.Rodrigues(np.array([2.7, .15, .1]))[0], [-.18, .15, .8])
        xy = [[x, y] for y in range(1, 8) for x in range(1, 8)]
        obj = lattice_to_board(xy, 'bottom-left')
        board = {'status': 'board_found', 'observed_grid_corners':
                 {'lattice_xy': xy, 'image_px': pixels(obj, pose, cam).tolist()}}
        foot = np.array([.1, .2, 0.])
        corners = np.array([[.09, .19, .053], [.11, .19, .053], [.11, .21, .053], [.09, .21, .053]])
        pieces = [{'id': 1, 'corners_px': pixels(corners, pose, cam).tolist()}]
        flange = transform(cv2.Rodrigues(np.array([.1, .3, .2]))[0], [.4, -.3, .2])
        mount = transform(cv2.Rodrigues(np.array([.2, 0, .1]))[0], [.05, .02, .1])
        pair = {'stationary_verified': True, 'camera_geometry_id': geometry_id(cam), 'T_base_flange': flange.tolist()}
        calibration = {'valid': True, 'camera_geometry_id': geometry_id(cam),
                       'calibration_id': 'synthetic', 'T_flange_camera': mount.tolist()}
        args = (board, pieces, cam, (720, 1280), {'a1_corner': 'bottom-left'}, pair, calibration)
        result = metric_result(*args)
        self.assertTrue(result['robot_valid'], result)
        np.testing.assert_allclose(result['T_base_board'], flange@mount@pose, atol=1e-7)
        np.testing.assert_allclose(result['pieces'][0]['foot_robot_m'], (flange@mount@pose@np.r_[foot, 1])[:3], atol=1e-7)
        self.assertEqual(len(result['squares']), 64)
        half = SQUARE_MM/2000
        for square, centre in [(result['squares'][0], [half, half, 0]), (result['squares'][-1], [15*half, 15*half, 0])]:
            np.testing.assert_allclose(square['centre_board_m'], centre)
            np.testing.assert_allclose(square['centre_robot_m'], (flange@mount@pose@np.r_[centre, 1])[:3], atol=1e-7)
        calibration['camera_geometry_id'] = 'another-camera'
        self.assertFalse(metric_result(*args)['robot_valid'])
        self.assertEqual(metric_result(*args)['pieces'], [])


if __name__ == '__main__':
    unittest.main()
