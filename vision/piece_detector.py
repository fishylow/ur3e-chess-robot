"""ArUco piece identity (alternative to chess symbols): one DICT_4X4_50 marker, ID 1..32, on each piece top.

Board detection stays marker-free (grid_detector). Selected in the panel with [vision] pieces = "aruco".
"""
import argparse
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from drawing import annotate_pieces  # also imported from here by the panel
from grid_detector import detect_grid, outputs
from homography import project
from io_utils import read_image, save_image, write_json
from metric_geometry import SQUARE_MM

DICTIONARY = 'DICT_4X4_50'
PIECE_IDS = range(1, 33)
# Two adaptive-threshold window maxima: small markers far away and large markers close up are found in one pass each.
THRESHOLD_WINDOWS = (23, 63)
# The same ID found again within this distance (px) in another pass is the same marker.
SAME_MARKER_PX = 8


def detect_pieces(image, h=None, square_mm=SQUARE_MM):
    """Piece-top markers with IDs 1..32. Repeated IDs at different places are kept and flagged `duplicate_id`.

    With the grid homography h (lattice -> image px) the marker centre is also projected to the board plane; the
    marker sits on the piece top, so that projection is only an approximate square, not the piece base."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    candidates = []
    # Merge spatially, not by ID: repeated IDs at different places remain ambiguous.
    for window in THRESHOLD_WINDOWS:
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.adaptiveThreshWinSizeMax = window
        corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(image)
        if ids is None:
            continue
        for marker_id, points in zip(ids.ravel(), corners):
            marker_id = int(marker_id)
            if marker_id not in PIECE_IDS:
                continue
            points = points.reshape(4, 2)
            centre = points.mean(axis=0)
            if any(item['id'] == marker_id
                   and np.linalg.norm(centre-np.mean(item['corners_px'], axis=0)) < SAME_MARKER_PX
                   for item in candidates):
                continue
            item = {'id': marker_id, 'corners_px': points.tolist(), 'marker_centre_px': centre.tolist(),
                    'type': None, 'color': None, 'identity_source': 'marker_id_only',
                    'base_position_known': False}
            if h is not None:
                xy = project([centre], np.linalg.inv(h))[0]
                item['top_projected_to_board_mm'] = (xy*square_mm).tolist()
                item['top_projection_inside_board'] = bool(np.all(xy >= 0) and np.all(xy < 8))
                item['approximate_top_cell'] = ({'row': int(np.floor(xy[1])), 'column': int(np.floor(xy[0]))}
                                                if item['top_projection_inside_board'] else None)
            candidates.append(item)
    counts = {i: sum(p['id'] == i for p in candidates) for i in {p['id'] for p in candidates}}
    for item in candidates:
        item['duplicate_id'] = counts[item['id']] > 1
    return sorted(candidates, key=lambda p: (p['id'], p['marker_centre_px'][0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    parser.add_argument('--output', required=True, help='New output directory')
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        parser.error('Output directory already exists')
    started = time.perf_counter()
    image = read_image(args.image)
    board, h = detect_grid(image)
    grid_image, top = outputs(image, board, h)
    pieces = detect_pieces(image, h)
    result = {'board': board, 'pieces': pieces, 'detected_piece_markers': len(pieces),
              'input': str(Path(args.image).resolve()), 'elapsed_seconds': time.perf_counter()-started,
              'input_sha256': hashlib.sha256(Path(args.image).read_bytes()).hexdigest(),
              'opencv': cv2.__version__, 'dictionary': DICTIONARY, 'accepted_ids': [PIECE_IDS[0], PIECE_IDS[-1]],
              'warnings': ['Top-marker detection, not physical base localisation.',
                           'Unseen markers are not evidence of an empty square.',
                           'Top projection is approximate: pieces extend above the board plane.'],
              'robot_ready': False}
    out.mkdir(parents=True)
    save_image(out/'grid.png', grid_image)
    save_image(out/'annotated.png', annotate_pieces(grid_image, pieces))
    if top is not None:
        save_image(out/'board.png', top)
    write_json(out/'result.json', result)
    print(board['status'], 'piece IDs:', [p['id'] for p in pieces])


if __name__ == '__main__':
    main()
