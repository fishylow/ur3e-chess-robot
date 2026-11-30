import unittest
from unittest.mock import patch
import cv2
import numpy as np
from grid_detector import detect_grid, outputs, project
from homography import board_in_front
from metric_geometry import SQUARE_MM


def scene(occluded=False):
    im = np.full((650, 850, 3), 125, np.uint8)
    for row in range(8):
        for col in range(8):
            im[90+row*55:90+(row+1)*55, 170+col*55:170+(col+1)*55] = 220 if (row+col)%2 else 25
    if occluded:
        cells = ([(c,r) for c in range(8) for r in (0,1,6,7)] if occluded == 'dense'
                 else [(1, 2), (3, 3), (5, 5), (6, 1), (2, 6)])
        for col, row in cells:
            cv2.rectangle(im, (180+col*55, 72+row*55), (205+col*55, 125+row*55), (90, 90, 90), -1)
    src = np.float32([[0, 0], [849, 0], [849, 649], [0, 649]])
    dst = np.float32([[70, 20], [800, 65], [840, 620], [15, 630]])
    h = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(im, h, (850, 650), borderValue=(125, 125, 125))
    truth = h @ np.array([[55., 0, 170], [0, 55., 90], [0, 0, 1]])
    return warped, truth


class GridTests(unittest.TestCase):
    def test_perspective_and_occlusion_geometry_without_aruco(self):
        for occluded in (False, True, 'dense'):
            with self.subTest(occluded=occluded):
                im, truth = scene(occluded)
                with patch.object(cv2, "aruco", None):
                    result, h = detect_grid(im)
                self.assertEqual(result["status"], "board_found")
                pts = [[x+.5, y+.5] for y in range(8) for x in range(8)]
                error = np.linalg.norm(project(pts, h)-project(pts, truth), axis=1)
                self.assertLess(float(error.max()), 4.)
                _, top = outputs(im, result, h)
                self.assertEqual(top.shape[:2], (800, 800))
                self.assertEqual(len(result["squares"]), 64)
                self.assertEqual(result["square_mm"], SQUARE_MM)
                self.assertEqual(result["squares"][0]["centre_board_mm"], [SQUARE_MM/2, SQUARE_MM/2, 0.])
                self.assertEqual(result["squares"][-1]["centre_board_mm"], [7.5*SQUARE_MM, 7.5*SQUARE_MM, 0.])
                self.assertNotIn("square", result["squares"][0])

    def test_manual_chess_orientation(self):
        im, h = scene()
        outline = project([[0, 0], [8, 0], [8, 8], [0, 8]], h)
        for i, name in enumerate(["top-left", "top-right", "bottom-right", "bottom-left"]):
            result = {}
            outputs(im, result, h, 45, name)
            a1 = next(s for s in result["squares"] if s["square"] == "a1")
            self.assertEqual(a1["centre_board_mm"], [22.5, 337.5, 0.])
            np.testing.assert_allclose(a1["corners_image_px"][3], outline[i], atol=.001)

    def test_negative_inputs(self):
        rng = np.random.default_rng(10)
        blank = np.full((450, 600, 3), 180, np.uint8)
        stripes = blank.copy()
        for x in range(0, 600, 60):
            stripes[:, x:x+30] = 20
        noise = rng.integers(0, 256, blank.shape, dtype=np.uint8)
        for name, im in [("blank", blank), ("stripes", stripes), ("noise", noise)]:
            with self.subTest(name=name):
                result, h = detect_grid(im)
                self.assertEqual(result["status"], "board_not_found")
                self.assertIsNone(h)

    def test_cropped_board_not_shifted_to_background(self):
        im, _ = scene()
        for cropped in (im[:430], im[200:], im[:, :500], im[:, 300:]):
            result, h = detect_grid(cropped)
            self.assertNotEqual(result["status"], "board_found")
            self.assertIsNone(h)

    def test_dense_board_rotated_geometry(self):
        im, truth = scene('dense')
        result, h = detect_grid(cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE))
        self.assertEqual(result['status'], 'board_found')
        rotation = np.array([[0., -1., im.shape[0]-1], [1., 0., 0.], [0., 0., 1.]])
        from grid_detector import ordered_quad
        expected = ordered_quad(project([[0,0],[8,0],[8,8],[0,8]], rotation@truth))
        actual = project([[0,0],[8,0],[8,8],[0,8]], h)
        self.assertLess(float(np.linalg.norm(expected-actual, axis=1).max()), 4.)

    def test_projection_to_infinity_is_nan(self):
        h = np.array([[90., 10., 200.], [4., 70., 90.], [.01, .02, 1.]])
        points = np.array([[0., 0.], [3.5, 2.], [-7., 1.]])
        np.testing.assert_allclose(project(points, h), cv2.perspectiveTransform(points.reshape(1, -1, 2), h)[0])
        degenerate = np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., 0.]])    # w = x
        out = project([[0., 5.], [1e-14, 5.], [2., 5.]], degenerate)
        self.assertTrue(np.isnan(out[:2]).all())
        np.testing.assert_allclose(out[2], [1., 2.5])
        # cv2 maps w = 0 to (0, 0), which looks like a valid board corner.
        self.assertTrue(np.isfinite(cv2.perspectiveTransform(np.array([[[0., 5.]]]), degenerate)).all())

    def test_board_in_front_rejects_horizon_crossing(self):
        self.assertTrue(board_in_front(np.array([[90., 10., 200.], [4., 70., 90.], [.01, .02, 1.]])))
        # w = 1 - x/4: the horizon line x = 4 splits the board; x = 8 lies beyond infinity.
        self.assertFalse(board_in_front(np.array([[1., 0., 0.], [0., 1., 0.], [-.25, 0., 1.]])))
        # w = x: the a-file corners lie on the horizon.
        self.assertFalse(board_in_front(np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., 0.]])))
        self.assertFalse(board_in_front(np.full((3, 3), np.nan)))


if __name__ == "__main__":
    unittest.main()
