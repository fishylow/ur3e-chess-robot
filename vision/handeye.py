"""Eye-in-hand calibration tied to the flange, validated on separate held-out poses (metres).

Flange = UR tool flange with zero TCP = ROS `tool0`; robot samples must state tool_frame 'tool0'.
Print the ChArUco target with `python handeye.py --print-target <folder>` (see printables/charuco/).
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from metric_geometry import planar_pose, rigid, transform


# Robot pose freshness and stillness around an image: sample age, joint change, flange translation / rotation.
MAX_SAMPLE_AGE_S = .5
STILL_JOINT_RAD, STILL_TRANSLATION_M, STILL_ROTATION_RAD = .0005, .0005, .001
# Minimum ChArUco corners for a target pose.
MIN_CHARUCO_CORNERS = 10
# Minimum fit and held-out check samples. 15 + 5 poses are recommended; fewer poses give weaker rotation diversity
# (visible in method_comparison_vs_park). The accuracy limits below do not depend on the count.
MIN_FIT, MIN_CHECK = 5, 3
# Rotation diversity: second singular value of the relative fit rotations (rad).
MIN_ROTATION_SPREAD = .15
# Held-out validation: each sample's base->target estimate must agree with the mean within these limits.
VALIDATION_LIMIT_M, VALIDATION_LIMIT_RAD = .003, .02


def charuco_board():
    # 150 x 210 mm target, printed at 100%; fits A4 with margins.
    return cv2.aruco.CharucoBoard((5, 7), .030, .022,
                                cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100))


def target_pose(image, camera):
    board = charuco_board()
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(image)
    if ids is None or len(ids) < MIN_CHARUCO_CORNERS:
        raise ValueError(f'At least {MIN_CHARUCO_CORNERS} ChArUco corners are required.')
    obj = board.getChessboardCorners()[ids.ravel()].astype(float)
    t, errors = planar_pose(obj, corners.reshape(-1, 2), camera)
    return {'T_camera_target': t.tolist(), 'pose_errors_px': errors,
            'corner_ids': ids.ravel().tolist(), 'corners_px': corners.reshape(-1, 2).tolist()}


def flange_from_tcp(base_tcp, flange_tcp):
    return rigid(base_tcp) @ np.linalg.inv(rigid(flange_tcp))


def stationary_pair(before, after, joint_tolerance=STILL_JOINT_RAD):
    """Robot states read before and after an image: both fresh, `tool0`, and the robot did not move in between."""
    # Reception ages are server-local monotonic ages, not differences between PC clocks.
    for sample in (before, after):
        if sample['age_seconds'] > MAX_SAMPLE_AGE_S or not sample.get('stationary'):
            raise ValueError('A fresh, stationary robot pose is required.')
        if sample.get('tool_frame') != 'tool0':
            raise ValueError('The robot pose is not in the tool0 (UR flange) frame.')
        rigid(sample['T_base_flange'])
        joints = np.asarray(sample['joints_rad'], float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError('Invalid robot joints.')
    if before['sample_id'] == after['sample_id']:
        raise ValueError('No new robot state after the image.')
    if np.max(np.abs(np.array(before['joints_rad'])-after['joints_rad'])) > joint_tolerance:
        raise ValueError('The robot moved while the image was taken.')
    delta = np.linalg.inv(rigid(before['T_base_flange'])) @ rigid(after['T_base_flange'])
    if (np.linalg.norm(delta[:3, 3]) > STILL_TRANSLATION_M
            or np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0]) > STILL_ROTATION_RAD):
        raise ValueError('The flange pose changed while the image was taken.')
    return {'stationary_verified': True, 'T_base_flange': before['T_base_flange'],
            'before': before, 'after': after}


def calibrate(samples, validation_limit_m=VALIDATION_LIMIT_M, validation_limit_rad=VALIDATION_LIMIT_RAD):
    """T_flange_camera (OpenCV Park) from the `fit` samples, validated on the separate `check` samples."""
    fit = [s for s in samples if s['role'] == 'fit']
    check = [s for s in samples if s['role'] == 'check']
    if len(fit) < MIN_FIT or len(check) < MIN_CHECK:
        raise ValueError(f'At least {MIN_FIT} fit and {MIN_CHECK} separate check samples are required.')
    if len({s['image_sha256'] for s in samples}) != len(samples):
        raise ValueError('Repeated image in the calibration.')
    identities = {s['camera_geometry_id'] for s in samples}
    if len(identities) != 1:
        raise ValueError('The camera or its profile changed between samples.')
    for s in samples:
        if not s.get('stationary_verified'):
            raise ValueError('Robot sample not verified as stationary.')
        stationary_pair(s['before'], s['after'])
        rigid(s['T_base_flange'])
        rigid(s['T_camera_target'])
    gripper = [rigid(s['T_base_flange']) for s in fit]
    target = [rigid(s['T_camera_target']) for s in fit]
    rotations = np.array([cv2.Rodrigues(gripper[0][:3, :3].T @ g[:3, :3])[0].ravel() for g in gripper[1:]])
    singular = np.linalg.svd(rotations, compute_uv=False)
    if singular[1] < MIN_ROTATION_SPREAD:
        raise ValueError('Too few distinct rotation axes in the samples.')
    if not hasattr(cv2, 'calibrateHandEye'):
        raise ValueError('OpenCV with calibrateHandEye is required; install requirements.txt.')
    def solve(method):
        r, t = cv2.calibrateHandEye([g[:3, :3] for g in gripper], [g[:3, 3] for g in gripper],
                                   [c[:3, :3] for c in target], [c[:3, 3] for c in target], method=method)
        return rigid(transform(r, t))
    x = solve(cv2.CALIB_HAND_EYE_PARK)
    # Diagnostic only: a large spread between methods indicates poorly distributed poses.
    comparison = {}
    for name in ('TSAI', 'HORAUD', 'ANDREFF', 'DANIILIDIS'):
        try:
            delta = np.linalg.inv(x) @ solve(getattr(cv2, 'CALIB_HAND_EYE_'+name))
            comparison[name] = {'translation_m': float(np.linalg.norm(delta[:3, 3])),
                                'rotation_rad': float(np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0]))}
        except (cv2.error, ValueError) as error:
            comparison[name] = {'error': str(error)}
    base_targets = [g @ x @ c for g, c in zip(gripper, target)]
    u, _, vt = np.linalg.svd(sum(b[:3, :3] for b in base_targets))
    mean_r = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    fixed_target = transform(mean_r, np.mean([b[:3, 3] for b in base_targets], axis=0))
    residuals = []
    for s in samples:
        b = rigid(s['T_base_flange']) @ x @ rigid(s['T_camera_target'])
        residuals.append({'role': s['role'], 'image_sha256': s['image_sha256'],
                          'translation_error_m': float(np.linalg.norm(b[:3, 3]-fixed_target[:3, 3])),
                          'rotation_error_rad': float(np.linalg.norm(cv2.Rodrigues(mean_r.T @ b[:3, :3])[0]))})
    valid = all(s['translation_error_m'] <= validation_limit_m and s['rotation_error_rad'] <= validation_limit_rad
                for s in residuals)
    result = {'valid': valid, 'method': 'OpenCV CALIB_HAND_EYE_PARK', 'opencv': cv2.__version__,
              'method_comparison_vs_park': comparison,
              'camera_geometry_id': next(iter(identities)), 'frame': 'tool0', 'unit': 'm',
              'T_flange_camera': x.tolist(), 'T_base_target': fixed_target.tolist(),
              'residuals': residuals, 'fit_count': len(fit), 'check_count': len(check),
              'limits': {'translation_m': validation_limit_m, 'rotation_rad': validation_limit_rad},
              'independent_board_accuracy_verified': False}
    result['calibration_id'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


def print_target(folder):
    """Write charuco.png, an A4 PDF at 100 % scale and target.json for the hand-eye target."""
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pixels = charuco_board().generateImage((1500, 2100), marginSize=0, borderBits=1)
    image = Image.fromarray(pixels)
    image.save(folder/'charuco.png')
    pdf = canvas.Canvas(str(folder/'charuco_A4.pdf'), pagesize=(210*72/25.4, 297*72/25.4))
    pdf.drawImage(ImageReader(image), 30*72/25.4, 44*72/25.4, 150*72/25.4, 210*72/25.4)
    pdf.setFont('Helvetica', 10)
    pdf.drawString(30*72/25.4, 270*72/25.4, 'ChArUco 5 x 7 | squares 30 mm | markers 22 mm')
    pdf.drawString(30*72/25.4, 263*72/25.4, 'DICT_4X4_100 | Print 100% | Verify 150 x 210 mm')
    pdf.save()
    (folder/'target.json').write_text(json.dumps({'squares': [5,7], 'square_m': .030, 'marker_m': .022,
        'dictionary': 'DICT_4X4_100', 'opencv': cv2.__version__}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--print-target', type=Path)
    p.add_argument('--samples', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.print_target:
        print_target(args.print_target)
    elif args.samples and args.output:
        data = [json.loads(f.read_text(encoding='utf-8')) for f in sorted(args.samples.glob('*/sample.json'))]
        with args.output.open('x', encoding='utf-8') as f:
            json.dump(calibrate(data), f, indent=2, allow_nan=False)
    else:
        p.error('--print-target, or --samples and --output, is required')
