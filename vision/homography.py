"""Planar homography helpers: lattice / board units <-> image pixels."""
import numpy as np

# |w| <= W_EPS * max(|x'|, |y'|): the projected coordinate would exceed 1e12, i.e. the point is at infinity.
W_EPS = 1e-12
# A board corner whose homogeneous w is this close to zero lies on the horizon line of the homography.
HORIZON_EPS = 1e-8
BOARD_OUTLINE = np.array([[0., 0.], [8., 0.], [8., 8.], [0., 8.]])


def project(points, h):
    """Apply the homography h to N x 2 points. Points mapped to infinity (|w| ~ 0) come back as NaN
    (cv2.perspectiveTransform returns (0, 0) there, which looks like a valid point)."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    h = np.asarray(h, np.float64)
    q = p @ h[:, :2].T + h[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        out = q[:, :2]/q[:, 2:]
    out[~(np.abs(q[:, 2]) > W_EPS*np.abs(q[:, :2]).max(axis=1))] = np.nan
    return out


def board_in_front(h, outline=BOARD_OUTLINE):
    """True if every outline corner maps to a finite point on the same side of the horizon line.

    Then w has one sign over the whole (convex) board, so no square is split or mirrored through infinity."""
    w = np.c_[np.asarray(outline, float), np.ones(len(outline))] @ np.asarray(h, float)[2]
    return bool(np.all(np.abs(w) >= HORIZON_EPS) and np.all(np.sign(w) == np.sign(w[0])))
