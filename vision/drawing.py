"""Annotation drawing shared by the detectors, the match tracker and the panel."""
import cv2
import numpy as np

from homography import project

OUTLINE_BGR = (15, 15, 15)
GRID_BGR = (255, 255, 0)
PIECE_BGR = (255, 0, 255)


def label_scale(image):
    """Font scale that keeps labels readable on large frames."""
    return max(.6, max(image.shape[:2])/1800)


def draw_grid(canvas, h):
    """Draw the 9 + 9 lattice lines of the 8 x 8 board homography h (lattice units -> image px) in place."""
    thickness = max(2, round(max(canvas.shape[:2])/1000))
    for i in range(9):
        for line in ([[i, 0], [i, 8]], [[0, i], [8, i]]):
            p = np.rint(project(line, h)).astype(int)
            cv2.line(canvas, tuple(p[0]), tuple(p[1]), OUTLINE_BGR, thickness+4)
            cv2.line(canvas, tuple(p[0]), tuple(p[1]), GRID_BGR, thickness)
    return canvas


def annotate_pieces(image, pieces):
    """Copy of `image` with each piece record's `corners_px` outlined and labelled with its ID."""
    out = image.copy()
    scale = label_scale(image)
    thick = max(2, round(scale*2))
    for piece in pieces:
        polygon = np.rint(piece['corners_px']).astype(np.int32)
        cv2.polylines(out, [polygon], True, (0, 0, 0), thick+4)
        cv2.polylines(out, [polygon], True, PIECE_BGR, thick)
        label = f"ID {piece['id']:02d}" + (' DUPLICATE' if piece['duplicate_id'] else '')
        x, y = polygon.min(axis=0)
        (w, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        x = int(np.clip(x, 0, max(0, out.shape[1]-w-8)))
        y = int(np.clip(y-8, height+8, out.shape[0]-baseline-1))
        cv2.rectangle(out, (x, y-height-6), (x+w+8, y+baseline), (10, 10, 10), -1)
        cv2.putText(out, label, (x+4, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out
