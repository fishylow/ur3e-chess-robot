"""Synthetic piece tops rendered from the templates: both classifiers recover army, type and position."""
import unittest

import cv2
import numpy as np

import symbol_detector
from symbol_detector import TYPES, as_marker_pieces, detect_symbols, detect_symbols_fast

INSERT = 34


def piece_top(kind, white, angle):
    """60 x 60 px piece top: prism colour, insert in the inverse contrast, filled glyph in the prism contrast."""
    template = cv2.imread(str(symbol_detector.TEMPLATE_DIR/f'{kind}.png'), cv2.IMREAD_GRAYSCALE)
    glyph = cv2.resize(template, (INSERT, INSERT), interpolation=cv2.INTER_AREA) > 128
    top = np.full((60, 60), 230 if white else 25, np.uint8)
    insert = np.zeros((60, 60), bool)
    insert[13:13+INSERT, 13:13+INSERT] = True
    shape = np.zeros((60, 60), bool)
    shape[13:13+INSERT, 13:13+INSERT] = glyph
    turn = cv2.getRotationMatrix2D((29.5, 29.5), angle, 1.)
    insert = cv2.warpAffine(insert.astype(np.uint8), turn, (60, 60), flags=cv2.INTER_NEAREST) > 0
    shape = cv2.warpAffine(shape.astype(np.uint8), turn, (60, 60), flags=cv2.INTER_NEAREST) > 0
    # White piece: black glyph on a white insert; black piece: white glyph on a black insert.
    top[insert] = 235 if white else 20
    top[insert & shape] = 15 if white else 240
    return top


def scene(pieces):
    image = np.full((400, 700), 120, np.uint8)
    for (x, y), kind, white, angle in pieces:
        image[y-30:y+30, x-30:x+30] = piece_top(kind, white, angle)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


PIECES = [((80, 80), 'king', True, 0.), ((200, 80), 'queen', False, 30.), ((320, 80), 'rook', True, 95.),
          ((440, 80), 'bishop', False, 180.), ((560, 80), 'knight', True, 250.), ((80, 250), 'pawn', False, 10.),
          ((200, 250), 'knight', False, 45.), ((320, 250), 'pawn', True, 300.)]


class SymbolDetectorTests(unittest.TestCase):
    def test_templates_for_every_type(self):
        self.assertEqual(sorted(symbol_detector.templates()), sorted(TYPES))
        vectors, labels = symbol_detector.bank()
        self.assertEqual(len(vectors), len(TYPES)*24)
        self.assertEqual({kind for kind, _ in labels}, set(TYPES))

    def test_both_classifiers_find_army_type_and_centre(self):
        image = scene(PIECES)
        for detect in (detect_symbols, detect_symbols_fast):
            with self.subTest(detect=detect.__name__):
                found = detect(image, INSERT)
                self.assertEqual(len(found), len(PIECES))
                for (x, y), kind, white, _ in PIECES:
                    d = min(found, key=lambda d: np.hypot(d['centre_px'][0]-x, d['centre_px'][1]-y))
                    self.assertLess(np.hypot(d['centre_px'][0]-x, d['centre_px'][1]-y), 4, (x, y))
                    self.assertEqual((d['color'], d['type']), ('white' if white else 'black', kind), (x, y))

    def test_marker_records_and_empty_image(self):
        records = as_marker_pieces(detect_symbols_fast(scene(PIECES), INSERT), INSERT)
        self.assertEqual([r['id'] for r in records], list(range(1, len(PIECES)+1)))
        self.assertTrue(all(r['identity_source'] == 'symbol' and not r['duplicate_id'] for r in records))
        ys = [r['marker_centre_px'][1] for r in records]
        self.assertEqual(ys, sorted(ys))
        self.assertEqual(detect_symbols_fast(np.full((200, 300, 3), 120, np.uint8), INSERT), [])


if __name__ == '__main__':
    unittest.main()
