import unittest
import cv2
import numpy as np
from metric_geometry import SQUARE_MM
from piece_detector import detect_pieces


def markers(ids):
    im = np.full((300, 180*len(ids), 3), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    for i, marker_id in enumerate(ids):
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 90)
        im[100:190, 45+i*180:135+i*180] = marker[..., None]
    return im


class PieceTests(unittest.TestCase):
    def test_only_piece_ids_1_to_32_are_reported(self):
        pieces = detect_pieces(markers([0, 1, 32, 33, 98, 99]))
        self.assertEqual([p['id'] for p in pieces], [1, 32])
        for p in pieces:
            self.assertIsNone(p['type'])
            self.assertIsNone(p['color'])
            self.assertFalse(p['base_position_known'])

    def test_multiple_passes_deduplicate_but_repeated_id_is_kept(self):
        pieces = detect_pieces(markers([5, 5]))
        self.assertEqual(len(pieces), 2)
        self.assertTrue(all(p['duplicate_id'] for p in pieces))

    def test_projection_is_not_base_position(self):
        h = np.diag([100., 100., 1.])
        piece = detect_pieces(markers([1]), h)[0]
        np.testing.assert_allclose(piece['top_projected_to_board_mm'], [.895*SQUARE_MM, 1.445*SQUARE_MM], atol=.5)
        piece = detect_pieces(markers([1]), h, 45.)[0]
        np.testing.assert_allclose(piece['top_projected_to_board_mm'], [89.5*.45, 144.5*.45], atol=.5)
        self.assertEqual(piece['approximate_top_cell'], {'row': 1, 'column': 0})
        self.assertFalse(piece['base_position_known'])

    def test_blank(self):
        self.assertEqual(detect_pieces(np.full((300, 400, 3), 255, np.uint8)), [])


if __name__ == '__main__':
    unittest.main()
