"""Marker-free 8x8 board detection from square contours and the checker pattern."""
import argparse
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from drawing import draw_grid
from homography import BOARD_OUTLINE, board_in_front, project  # project: also imported from here by the panel
from io_utils import read_image, save_image, write_json
from metric_geometry import SQUARE_MM

# Detection runs on a copy whose longer side is at most this many px (speed; results are scaled back).
DETECTION_MAX_SIDE = 1008
# Fixed intensity cuts tried in addition to Otsu: board squares separate at different levels under uneven light.
THRESHOLD_LEVELS = (45, 65, 85, 105, 125, 145, 165, 185)
# Square-contour filter: area (px, fraction of the image), polygon tolerance, side length and aspect, de-duplication.
QUAD_MIN_AREA_PX, QUAD_MAX_AREA_FRACTION = 90, .025
QUAD_APPROX_EPS = .025
QUAD_MIN_SIDE_PX, QUAD_MAX_SIDE_RATIO = 7, 3
QUAD_DEDUP_PX = 3
# Contour corners within this lattice distance of an integer node support a hypothesis (|lattice| < 12 squares).
LATTICE_SNAP, LATTICE_EXTENT = .16, 12
# Minimum independent lattice points (contour corners or refined inner grid corners) for a homography.
MIN_GRID_POINTS = 16
# Checker-pattern acceptance. A cell agrees if its median lies CELL_SIGN_MARGIN gray levels on its parity side of the
# light/dark mid-level; the light/dark medians must differ by MIN_CELL_CONTRAST; at least MIN_AGREEMENT of the cells
# and of each outer row/column must agree (a 7x8 interior patch must not be completed with a row on the table).
CELL_SIGN_MARGIN = 10
MIN_CELL_CONTRAST = 35
MIN_AGREEMENT = .75
MIN_PATTERN_SCORE = .55
# Inner grid corner refinement: four alternating quadrants with this contrast; same-colour quadrants must differ by
# less than CORNER_SAME_RATIO of it; the subpixel corner may move at most CORNER_MAX_MOVE square.
CORNER_SAMPLE_OFFSET = .15
CORNER_SAME_RATIO = .65
CORNER_MAX_MOVE = .3
# The board must cover this fraction of the (downscaled) image.
MIN_BOARD_AREA_FRACTION = .02

OFFSETS = np.array([(x, y) for y in range(-7, 1) for x in range(-7, 1)], float)
CELLS = np.array([(x, y) for y in range(8) for x in range(8)], float)
SAMPLES = np.array([(x, y) for y in (.12, .5, .88) for x in (.12, .5, .88)])
PARITY = ((CELLS[:, 0]+CELLS[:, 1]) % 2).astype(bool)
CORNER_NAMES = ['top-left', 'top-right', 'bottom-right', 'bottom-left']


def ordered_quad(points):
    """Four points ordered clockwise in the image (y down), starting with the one nearest the image origin."""
    p = np.asarray(points, np.float32).reshape(4, 2)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1]-c[1], p[:, 0]-c[0]))]
    return np.roll(p, -np.argmin(p.sum(axis=1)), axis=0)


def square_quads(gray):
    """Convex quadrilaterals of square size at several intensity cuts; no colour or marker assumptions."""
    quads = []
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    for threshold in sorted(set([int(otsu), *THRESHOLD_LEVELS])):
        _, binary = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
        for inv in (binary, 255-binary):
            contours, _ = cv2.findContours(inv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = abs(cv2.contourArea(contour))
                if not QUAD_MIN_AREA_PX < area < gray.size * QUAD_MAX_AREA_FRACTION:
                    continue
                approx = cv2.approxPolyDP(contour, QUAD_APPROX_EPS*cv2.arcLength(contour, True), True)
                if len(approx) != 4 or not cv2.isContourConvex(approx):
                    continue
                q = ordered_quad(approx)
                sides = np.linalg.norm(q-np.roll(q, 1, axis=0), axis=1)
                if sides.min() < QUAD_MIN_SIDE_PX or sides.max()/sides.min() > QUAD_MAX_SIDE_RATIO:
                    continue
                if any(np.linalg.norm(q.mean(axis=0)-old.mean(axis=0)) < QUAD_DEDUP_PX for old in quads):
                    continue
                quads.append(q)
    return quads


def score_hypotheses(gray, h, occlusion=False):
    """Best of the 64 placements of an 8x8 window on the lattice h: (score, offset, agreement, contrast)."""
    pts = OFFSETS[:, None, None, :] + CELLS[None, :, None, :] + SAMPLES[None, None, :, :]
    pix = project(pts, h).reshape(64, 64, 9, 2)
    valid = ((pix[..., 0] >= 1) & (pix[..., 0] < gray.shape[1]-1) &
             (pix[..., 1] >= 1) & (pix[..., 1] < gray.shape[0]-1)).all(axis=(1, 2))
    vals = cv2.remap(gray, pix[..., 0].reshape(64, -1).astype(np.float32),
                     pix[..., 1].reshape(64, -1).astype(np.float32), cv2.INTER_LINEAR).reshape(64, 64, 9)
    med = np.median(vals, axis=2)
    a, b = np.median(med[:, PARITY], axis=1), np.median(med[:, ~PARITY], axis=1)
    contrast = np.abs(a-b)
    if occlusion:
        # Require three consistent samples per cell (pieces may cover the rest); acceptance additionally requires
        # independent alternating four-quadrant grid-corner support (refine_grid).
        sample_signed = ((vals-(a+b)[:, None, None]/2) *
                         np.where(PARITY, 1, -1)[None, :, None] * np.sign(a-b)[:, None, None])
        signed = np.sort(sample_signed, axis=2)[:, :, -3]
    else:
        signed = (med-(a+b)[:, None]/2) * np.where(PARITY, 1, -1)[None] * np.sign(a-b)[:, None]
    agreement = np.mean(signed > CELL_SIGN_MARGIN, axis=1)
    # An interior 7x8 patch must not be completed with a fictitious row on the table frame.
    good = (signed > CELL_SIGN_MARGIN).reshape(64, 8, 8)
    boundary = np.stack([good[:, 0].mean(axis=1), good[:, -1].mean(axis=1),
                         good[:, :, 0].mean(axis=1), good[:, :, -1].mean(axis=1)], axis=1).min(axis=1)
    scores = np.mean(np.clip(signed/np.maximum(contrast[:, None]/2, 1), -1, 1), axis=1)
    scores[(~valid) | (contrast < MIN_CELL_CONTRAST) | (agreement < MIN_AGREEMENT) | (boundary < MIN_AGREEMENT)] = -1
    best = int(np.argmax(scores))
    return float(scores[best]), OFFSETS[best], float(agreement[best]), float(contrast[best])


def refine_grid(gray, h, observed=None):
    """Refit h to subpixel inner grid corners. Returns (h, supporting corner count, rms px); count 0 = rejected."""
    lattice = np.array([(x, y) for y in range(1, 8) for x in range(1, 8)], float)
    initial = project(lattice, h)
    spacing = np.median(np.linalg.norm(project(lattice+[1, 0], h)-initial, axis=1))
    window = int(np.clip(spacing*.23, 4, 16))
    valid = ((initial[:, 0] > window+2) & (initial[:, 0] < gray.shape[1]-window-2) &
             (initial[:, 1] > window+2) & (initial[:, 1] < gray.shape[0]-window-2))
    lattice, initial = lattice[valid], initial[valid]
    if len(initial) < MIN_GRID_POINTS:
        return h, 0, None
    refined = cv2.cornerSubPix(gray, np.float32(initial).reshape(-1, 1, 2), (window, window), (-1, -1),
                              (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 40, .01)).reshape(-1, 2)
    # Validate the alternating four quadrants in local projective coordinates.
    delta = refined-initial
    o = CORNER_SAMPLE_OFFSET
    samples = np.array([[-o, -o], [o, -o], [o, o], [-o, o]])
    pix = project(lattice[:, None]+samples, h).reshape(-1, 4, 2)+delta[:, None]
    vals = cv2.remap(gray, np.float32(pix[..., 0]), np.float32(pix[..., 1]), cv2.INTER_LINEAR).astype(float)
    contrast = np.abs((vals[:, 0]+vals[:, 2]-vals[:, 1]-vals[:, 3])/2)
    same = np.maximum(np.abs(vals[:, 0]-vals[:, 2]), np.abs(vals[:, 1]-vals[:, 3]))
    keep = ((contrast > MIN_CELL_CONTRAST) & (same < contrast*CORNER_SAME_RATIO)
            & (np.linalg.norm(delta, axis=1) < spacing*CORNER_MAX_MOVE))
    if keep.sum() < MIN_GRID_POINTS:
        return h, 0, None
    fitted, inliers = cv2.findHomography(lattice[keep], refined[keep], cv2.RANSAC, 1.5)
    if fitted is None or np.count_nonzero(inliers) < MIN_GRID_POINTS:
        return h, 0, None
    support = lattice[keep][inliers.ravel() > 0]
    if np.ptp(support, axis=0).min() < 4:
        return h, 0, None
    residual = np.linalg.norm(project(lattice[keep], fitted)-refined[keep], axis=1)[inliers.ravel() > 0]
    if observed is not None:
        observed['pixels'] = refined[keep][inliers.ravel() > 0]
    return fitted, len(support), float(np.sqrt(np.mean(residual**2)))


def detect_grid(image):
    """Find the 8x8 playing area. Returns (result dict, H lattice -> image px or None).

    The lattice frame is image-relative (origin at the board corner nearest the image origin, x right, y down, one
    unit per square); chess orientation is not known here."""
    scale = min(1., DETECTION_MAX_SIDE/max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    quads = square_quads(gray)
    result = {"status": "board_not_found", "method": "square_contours_checker_pattern",
              "aruco_used": False, "quad_candidates": len(quads), "robot_ready": False}
    if len(quads) < 8:
        return result, None
    all_points = np.concatenate(quads).astype(float)
    best = None
    hypotheses = []
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    for q in quads:
        h = cv2.getPerspectiveTransform(unit, q)
        try:
            # Pool compatible tile boundaries, snap to the integer lattice, then robustly refit.
            for _ in range(2):
                lattice = project(all_points, np.linalg.inv(h))
                nearest = np.rint(lattice)
                keep = ((np.linalg.norm(lattice-nearest, axis=1) < LATTICE_SNAP)
                        & (np.abs(lattice).max(axis=1) < LATTICE_EXTENT))
                if keep.sum() < MIN_GRID_POINTS:
                    break
                fitted, inliers = cv2.findHomography(nearest[keep], all_points[keep], cv2.RANSAC, 2.)
                if fitted is None or np.count_nonzero(inliers) < MIN_GRID_POINTS:
                    break
                h = fitted
            hypotheses.append(h)
            score, offset, agreement, contrast = score_hypotheses(gray, h)
            if best is None or score > best[0]:
                shift = np.eye(3); shift[:2, 2] = offset
                best = (score, h@shift, agreement, contrast)
        except (np.linalg.LinAlgError, cv2.error):
            continue
    result['sampling_mode'] = 'cell_median'
    if best is None or best[0] < MIN_PATTERN_SCORE:
        # Pieces cover many cells: retry with per-sample voting, accepted only with grid-corner support.
        result['sampling_mode'] = 'occlusion_with_grid_corner_validation'
        for candidate in hypotheses:
            score, offset, agreement, contrast = score_hypotheses(gray, candidate, occlusion=True)
            if score < MIN_PATTERN_SCORE or (best is not None and score <= best[0]):
                continue
            shift = np.eye(3); shift[:2, 2] = offset
            fitted, support, _ = refine_grid(gray, candidate@shift)
            if support < MIN_GRID_POINTS:
                continue
            best = (score, fitted, agreement, contrast)
    if best is None or best[0] < MIN_PATTERN_SCORE:
        result["best_pattern_score"] = None if best is None else best[0]
        return result, None
    score, h, agreement, contrast = best
    observed = {}
    h, support, rms = refine_grid(gray, h, observed)
    result["refined_grid_corners"] = support
    result["grid_corner_rms_px"] = None if rms is None else rms/scale
    if not board_in_front(h):
        return result, None
    outline = project(BOARD_OUTLINE, h)
    if (outline[:, 0].min() < 0 or outline[:, 1].min() < 0 or
            outline[:, 0].max() >= gray.shape[1] or outline[:, 1].max() >= gray.shape[0]):
        result["status"] = "board_partially_visible"
        return result, None
    if (not cv2.isContourConvex(np.float32(outline))
            or abs(cv2.contourArea(np.float32(outline))) < gray.size*MIN_BOARD_AREA_FRACTION):
        return result, None
    # Present a stable image-relative frame, without claiming a1/h8 identity.
    canonical = ordered_quad(outline)
    h = cv2.getPerspectiveTransform(np.float32(BOARD_OUTLINE), canonical)
    h = np.diag([1/scale, 1/scale, 1.]) @ h
    if 'pixels' in observed:
        pixels = observed['pixels'] / scale
        # Preserve measured subpixel corners, not projections of the fitted model.
        result['observed_grid_corners'] = {
            'image_px': pixels.tolist(),
            'lattice_xy': np.rint(project(pixels, np.linalg.inv(h))).tolist(),
            'frame': 'image_relative_top_left_x_right_y_down'}
    result.update(status="board_found", pattern_score=score, consistent_cells_fraction=agreement,
                  gray_contrast=contrast, orientation="image-relative; chess orientation unknown",
                  board_corners_px=project(BOARD_OUTLINE, h).tolist())
    return result, h


def outputs(image, result, h, square_mm=SQUARE_MM, a1_corner=None):
    """Annotated image, 800x800 top view and per-square geometry (added to `result`) for a detected grid.

    a1_corner (one of CORNER_NAMES) optionally names the image-relative board corner that is the a1 outer corner."""
    annotated = image.copy()
    if h is None:
        return annotated, None
    if not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("square_mm must be positive")
    if a1_corner is not None:
        index = CORNER_NAMES.index(a1_corner)
        outline = project(BOARD_OUTLINE, h)
        named = np.roll(outline, -(index+1) % 4, axis=0)
        h = cv2.getPerspectiveTransform(np.float32(BOARD_OUTLINE), np.float32(named))
        result["orientation"] = "user-specified a1 corner: " + a1_corner
    metric = h @ np.diag([1/square_mm, 1/square_mm, 1.])
    result.update(square_mm=square_mm, board_mm=8*square_mm,
                  H_board_mm_to_image_px=metric.tolist(),
                  frame="origin: image-relative top-left board corner; x: right edge, y: down edge; z=0",
                  warnings=["Chess square names require a separate orientation convention.",
                            "Planar estimate without lens calibration; not robot base coordinates."])
    result["squares"] = []
    if a1_corner is not None:
        result["frame"] = "origin: a8 outer corner; x towards h8, y towards a1; z=0"
        result["warnings"] = result["warnings"][1:]
    for row in range(8):
        for col in range(8):
            corners = [[col, row], [col+1, row], [col+1, row+1], [col, row+1]]
            centre = [col+.5, row+.5]
            result["squares"].append({"row": row, "column": col,
                "centre_board_mm": [centre[0]*square_mm, centre[1]*square_mm, 0.],
                "centre_image_px": project([centre], h)[0].tolist(),
                "corners_image_px": project(corners, h).tolist()})
            if a1_corner is not None:
                result["squares"][-1]["square"] = f"{'abcdefgh'[col]}{8-row}"
    draw_grid(annotated, h)
    top = cv2.warpPerspective(image, np.diag([100., 100., 1.])@np.linalg.inv(h), (800, 800))
    return annotated, top


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--square-mm", type=float, default=SQUARE_MM)
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--a1-corner", choices=CORNER_NAMES,
                        help="Optional manual chess orientation relative to the detected image quadrilateral")
    args = parser.parse_args()
    if not np.isfinite(args.square_mm) or args.square_mm <= 0:
        parser.error("square-mm must be positive")
    out = Path(args.output)
    if out.exists():
        parser.error("Output directory already exists")
    started = time.perf_counter()
    image = read_image(args.image)
    result, h = detect_grid(image)
    annotated, top = outputs(image, result, h, args.square_mm, args.a1_corner)
    result.update(input=str(Path(args.image).resolve()),
                  input_sha256=hashlib.sha256(Path(args.image).read_bytes()).hexdigest(),
                  opencv=cv2.__version__, elapsed_seconds=time.perf_counter()-started)
    out.mkdir(parents=True)
    save_image(out/"annotated.png", annotated)
    if top is not None:
        save_image(out/"board.png", top)
    write_json(out/"result.json", result)
    print(result["status"], result.get("pattern_score"), result["elapsed_seconds"])
    return 0 if h is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
