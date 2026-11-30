"""Calibrated camera rays, board pose and piece feet in metres. All transforms T_A_B map B to A.

Ray algorithm: librealsense v2.59.1 src/rs.cpp rs2_deproject_pixel_to_point,
lines 4077-4117 (Apache-2.0). No inverse-Brown coefficients are passed to OpenCV.
Board frame `board_a1`: origin at the outer a1 corner of the playing area, +x towards h1, +y towards a8, +z up.
"""
import hashlib
import json

import cv2
import numpy as np

# Default playing-square edge (mm) of the reference board: 368 mm playing area / 8. Every metric conversion takes
# the configured value (panel [geometry] square_mm) explicitly; this is only the fallback.
SQUARE_MM = 46.
# Height of the piece-top insert above the board plane (mm): 55 mm piece minus the 2 mm insert recess.
MARKER_HEIGHT_MM = 53.
# Board pose acceptance: reprojection error limit and the minimum error gap between the two planar (IPPE)
# solutions; a smaller gap means the pose is ambiguous (typically a fronto-parallel view).
POSE_MAX_ERROR_PX = 2.
POSE_AMBIGUITY_PX = .25


def geometry_id(camera):
    """Stable hash of the camera identity and stream profile; results and calibrations are tied to it."""
    identity = {k: camera[k] for k in ('serial', 'width', 'height', 'intrinsics')}
    identity.update({k: camera.get(k) for k in ('fps', 'format', 'firmware')})
    return hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


def rays(pixels, camera):
    """Normalised camera rays (x, y, 1) of image pixels, undistorted as librealsense does."""
    intr = camera['intrinsics']
    fx, fy = float(intr['fx']), float(intr['fy'])
    if not np.isfinite([fx, fy, intr['ppx'], intr['ppy']]).all() or min(fx, fy) <= 0:
        raise ValueError('Invalid camera intrinsics')
    p = np.asarray(pixels, float).reshape(-1, 2)
    if not np.isfinite(p).all():
        raise ValueError('Non-finite pixels')
    x0, y0 = (p[:, 0]-intr['ppx'])/fx, (p[:, 1]-intr['ppy'])/fy
    x, y = x0.copy(), y0.copy()
    model = intr['model'].split('.')[-1]
    k = np.asarray(intr['coeffs'], float)
    if k.shape != (5,) or not np.isfinite(k).all():
        raise ValueError('Invalid distortion coefficients')
    if model in ('inverse_brown_conrady', 'brown_conrady'):
        for _ in range(10):
            r2 = x*x+y*y
            ic = 1/(1+((k[4]*r2+k[1])*r2+k[0])*r2)
            xq, yq = (x/ic, y/ic) if model == 'inverse_brown_conrady' else (x, y)
            dx = 2*k[2]*xq*yq+k[3]*(r2+2*xq*xq)
            dy = 2*k[3]*xq*yq+k[2]*(r2+2*yq*yq)
            x, y = (x0-dx)*ic, (y0-dy)*ic
    elif model != 'none':
        raise ValueError('Unsupported distortion model: '+model)
    result = np.c_[x, y, np.ones(len(x))]
    if not np.isfinite(result).all():
        raise ValueError('Invalid camera rays')
    return result


def transform(rotation, translation):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rotation, np.asarray(translation).reshape(3)
    return t


def rigid(value):
    """Validated 4x4 rigid transform (proper rotation, finite, last row 0 0 0 1)."""
    t = np.asarray(value, float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or abs(np.linalg.det(t[:3, :3])-1) > 1e-6):
        raise ValueError('Invalid rigid transform')
    return t


def square_centres(square):
    """(name, centre) of the 64 squares in `board_a1` (a1, b1, ..., h8); `square` is the edge length."""
    return [(f'{chr(97+file)}{rank+1}', np.array([(file+.5)*square, (rank+.5)*square, 0.]))
            for rank in range(8) for file in range(8)]


def lattice_to_board(xy, a1_corner, square_m=SQUARE_MM/1000):
    """Image-relative lattice (origin top-left, y down, one unit per square) -> `board_a1` points (z = 0)."""
    p = np.asarray(xy, float)
    u, v = p[:, 0], p[:, 1]
    options = {'bottom-left': (u, 8-v), 'bottom-right': (8-v, 8-u),
               'top-right': (8-u, v), 'top-left': (v, u)}
    if a1_corner not in options:
        raise ValueError('The chess orientation needs the image-relative corner of the outer a1 corner (a1_corner).')
    return np.c_[*options[a1_corner], np.zeros(len(p))]*square_m


def planar_pose(objects, pixels, camera, max_error_px=POSE_MAX_ERROR_PX, ambiguity_px=POSE_AMBIGUITY_PX):
    """T_camera_plane from >= 6 distributed planar points; refuses large errors and ambiguous IPPE solutions."""
    objects = np.asarray(objects, float).reshape(-1, 3)
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    if len(objects) < 6 or len(objects) != len(pixels):
        raise ValueError('Insufficient measured corners')
    if np.linalg.matrix_rank(objects-objects.mean(axis=0)) != 2:
        raise ValueError('Planar, distributed corners required')
    normalized = np.ascontiguousarray(rays(pixels, camera)[:, :2])
    answer = cv2.solvePnPGeneric(objects, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    scale = np.array([camera['intrinsics']['fx'], camera['intrinsics']['fy']])
    for rv, tv in zip(answer[1], answer[2]):
        rotation = cv2.Rodrigues(rv)[0]
        points = objects @ rotation.T + tv.reshape(3)
        if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
            continue
        error = float(np.sqrt(np.mean(np.sum(((points[:, :2]/points[:, 2:]-normalized)*scale)**2, axis=1))))
        candidates.append((error, transform(rotation, tv)))
    candidates.sort(key=lambda entry: entry[0])
    if not candidates or candidates[0][0] > max_error_px:
        raise ValueError('Board pose: reprojection error too large.')
    if len(candidates) > 1 and candidates[1][0]-candidates[0][0] < ambiguity_px:
        raise ValueError('Ambiguous planar pose; an oblique view of the board is needed.')
    return candidates[0][1], [c[0] for c in candidates]


def piece_foot(corners, camera, camera_from_board, marker_height_m=MARKER_HEIGHT_MM/1000):
    """Board-plane point below the centre of a piece-top marker: its corner rays meet the plane z = marker height."""
    t = rigid(camera_from_board)
    if not np.isfinite(marker_height_m) or not 0 < marker_height_m < .2:
        raise ValueError('Invalid marker height')
    # Camera centre and ray directions in board coordinates; intersect z = marker height.
    origin = -t[:3, :3].T @ t[:3, 3]
    directions = rays(corners, camera) @ t[:3, :3]
    if len(directions) != 4 or np.any(np.abs(directions[:, 2]) < 1e-8):
        raise ValueError('Invalid marker-plane intersection')
    distance = (marker_height_m-origin[2])/directions[:, 2]
    if np.any(distance <= 0):
        raise ValueError('Marker plane is behind the camera')
    top = (origin+distance[:, None]*directions).mean(axis=0)
    return np.array([top[0], top[1], 0.])


def metric_result(board, pieces, camera, image_shape, config, robot_sample=None, handeye=None):
    """Metric board pose, piece feet and square centres in `board_a1` (and robot `base` with a hand-eye chain).

    Never raises for invalid input: returns valid=False with a `reason`."""
    out = {'valid': False, 'unit': 'm', 'frame': 'board_a1', 'pieces': [],
           'source': 'measured_grid_corners_and_marker_plane_rays',
           'configuration': config, 'robot_valid': False}
    try:
        if camera is None:
            raise ValueError('No camera calibration bound to this image.')
        out['camera_geometry_id'] = geometry_id(camera)
        if tuple(image_shape[:2]) != (camera['height'], camera['width']):
            raise ValueError('Image size does not match the camera calibration.')
        if board['status'] != 'board_found':
            raise ValueError('No accepted board grid.')
        if len({p['id'] for p in pieces}) != len(pieces) or any(p.get('duplicate_id') for p in pieces):
            raise ValueError('Repeated piece ID.')
        observed = board['observed_grid_corners']
        square = config.get('square_mm', SQUARE_MM)/1000
        if not np.isfinite(square) or square <= 0:
            raise ValueError('Invalid square size')
        marker_height = config.get('marker_height_mm', MARKER_HEIGHT_MM)/1000
        objects = lattice_to_board(observed['lattice_xy'], config.get('a1_corner'), square)
        t, errors = planar_pose(objects, observed['image_px'], camera)
        # Board +z points towards the observing camera (upright pieces).
        if (-t[:3, :3].T @ t[:3, 3])[2] <= marker_height:
            raise ValueError('Invalid board normal or camera height.')
        out.update(T_camera_board=t.tolist(), pose_errors_px=errors)
        robot_transform = None
        if handeye is not None and robot_sample is not None:
            if (not handeye.get('valid') or handeye['camera_geometry_id'] != out['camera_geometry_id']
                    or not robot_sample.get('stationary_verified')
                    or robot_sample.get('camera_geometry_id') != out['camera_geometry_id']):
                raise ValueError('Invalid hand-eye calibration or robot sample pair.')
            robot_transform = rigid(robot_sample['T_base_flange']) @ rigid(handeye['T_flange_camera']) @ t
            out['handeye_calibration_id'] = handeye['calibration_id']
            out['T_base_board'] = robot_transform.tolist()
        for piece in pieces:
            foot = piece_foot(piece['corners_px'], camera, t, marker_height)
            entry = {'id': piece['id'], 'foot_board_m': foot.tolist(), 'valid': True}
            if robot_transform is not None:
                entry['foot_robot_m'] = (robot_transform @ np.r_[foot, 1])[:3].tolist()
                entry['robot_frame'] = 'base'
            out['pieces'].append(entry)
        out['squares'] = []
        for name, centre in square_centres(square):
            item = {'square': name, 'centre_board_m': centre.tolist()}
            if robot_transform is not None:
                item['centre_robot_m'] = (robot_transform @ np.r_[centre, 1])[:3].tolist()
                item['robot_frame'] = 'base'
            out['squares'].append(item)
        out.update(valid=True, robot_valid=robot_transform is not None)
    except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as error:
        out.update(valid=False, robot_valid=False, pieces=[], reason=str(error))
    return out
