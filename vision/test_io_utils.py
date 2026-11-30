import tempfile
import unittest
from pathlib import Path

import numpy as np

from io_utils import read_image, read_json, save_image, write_json


class IoTests(unittest.TestCase):
    def test_json_round_trip_and_strict_json(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'value.json'
            value = {'square': 'e4', 'note': 'α ≤ 5°', 'xy': [1.5, 2]}
            write_json(path, value)
            self.assertEqual(read_json(path), value)
            with self.assertRaises(ValueError):
                write_json(path, {'x': float('nan')})

    def test_image_round_trip_keeps_bgr_order(self):
        image = np.zeros((4, 6, 3), np.uint8)
        image[..., 0] = 200      # blue channel in OpenCV order
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'frame.png'
            save_image(path, image)
            np.testing.assert_array_equal(read_image(path), image)
            gray = np.arange(24, dtype=np.uint8).reshape(4, 6)
            save_image(path, gray)
            np.testing.assert_array_equal(read_image(path)[..., 0], gray)


if __name__ == '__main__':
    unittest.main()
