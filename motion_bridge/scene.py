"""Scene validation and joint-range rules without ROS imports (bridge, configure_model.py, site tools, tests).

Wrist 3 of the UR3e is mechanically continuous; the camera and gripper cables are not. The operator gives the
cable-safe range `wrist3_range_rad` (absolute controller angle, winding included). The UR driver's URDF has a
safety controller whose soft limits lie `safety_pos_margin` (default 0.15 rad) inside the joint limits, and
MoveIt plans within the soft limits. Written without this margin, a start state at the edge of the operator's
range would be rejected as outside the soft limits; configure_model.py therefore widens the written limits by the
margin, so that MoveIt's effective range equals the operator's range.
"""
import math

import numpy as np

REQUIRED = {'table', 'board', 'pieces', 'gripper', 'camera', 'red_mount'}
TOOL = {'gripper', 'camera', 'red_mount'}
SOFT_MARGIN_RAD = .15  # ur_robot_driver ur_control.launch.py default `safety_pos_margin`
TWO_PI = 2*math.pi
JOINT_NAMES = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
               'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
# Shoulder-pan working window (rad, absolute controller angle), written as a joint limit by configure_model.py.
# Safety: with the full ±2π range an IK goal can come back one turn away (q + 2π), and the joint-space transfer then
# swings the arm a full turn around the base, through space the planning scene does not model. A window narrower
# than 2π has exactly one representative of every pan angle and no path through the excluded sector, so MoveIt can
# neither return a wound goal nor plan around the back of the base.
# This window suits a board in front of the robot (base −y): it must contain, with some margin, the pan angle of
# every square, side slot and camera view of the layout; it excludes +1.0…+π (arm pointing behind-left of the base).
# Check it against your own layout before use.
SHOULDER_PAN_RANGE_RAD = (-math.pi, 1.)


def extra_world(name):
    """Optional measured base-frame obstacles besides the six required objects."""
    return name == 'pedestal' or name.startswith('wall_')


def validate_scene(config, hardware):
    if config.get('unit') != 'm' or config.get('frame') != 'base':
        raise ValueError('Scene must use metres in base frame')
    if hardware == 'real' and (config.get('source') != 'measured' or not config.get('measurement_id')):
        raise ValueError('Measured scene required for real hardware')
    if hardware == 'ursim' and config.get('source') == 'measured':
        raise ValueError('URSim runs use a synthetic scene, never the measured site scene')
    objects = config['objects']
    ids = [o['id'] for o in objects]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate scene object id')
    unknown = [i for i in ids if i not in REQUIRED and not extra_world(i)]
    if not REQUIRED <= set(ids) or unknown:
        raise ValueError('All six scene objects must be configured; optional extras: pedestal, wall_*'
                         + (' (unknown: '+', '.join(unknown)+')' if unknown else ''))
    for obj in objects:
        # tool0 = UR tool flange (z out of the flange); ROS `flange` is rotated relative to it.
        if obj['id'] in TOOL and obj.get('frame') != 'tool0':
            raise ValueError('Tool objects must be measured relative to tool0 (UR tool flange)')
        if obj['id'] not in TOOL and obj.get('frame') != 'base':
            raise ValueError('World objects must be measured in base')
        dims = np.asarray(obj['size_m'], float)
        xyz = np.asarray(obj['xyz_m'], float)
        quat = np.asarray(obj.get('quaternion_xyzw', [0, 0, 0, 1]), float)
        if (dims.shape != (3,) or xyz.shape != (3,) or quat.shape != (4,)
                or not np.isfinite(np.r_[dims, xyz, quat]).all() or np.any(dims <= 0)
                or abs(np.linalg.norm(quat)-1) > 1e-6):
            raise ValueError('Missing/invalid scene dimensions or pose: '+obj['id'])
    if hardware == 'real':
        wrist_range(config, hardware)
    return config


def wrist_range(config, hardware):
    """Operator's cable-safe wrist-3 range [lo, hi] in rad; ±2π only for virtual hardware."""
    limits = config.get('wrist3_range_rad')
    if limits is None and hardware in ('mock', 'ursim'):
        return [-TWO_PI, TWO_PI]
    if (not isinstance(limits, list) or len(limits) != 2
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in limits)):
        raise ValueError('Explicit wrist3_range_rad [lo, hi] required (cable-safe wrist 3 range)')
    lo, hi = map(float, limits)
    if not .5 <= hi-lo <= 2*TWO_PI:
        raise ValueError('wrist3_range_rad must span 0.5 rad … 4π')
    return [lo, hi]


def unwrap_wrist(joints, lo, hi):
    """The same tool orientation with wrist 3 shifted by k·2π into [lo, hi], nearest to the range centre."""
    q = [float(v) for v in joints]
    if len(q) != 6 or not all(math.isfinite(v) for v in q):
        raise ValueError('Six finite joints required')
    centre = (lo+hi)/2
    k = round((centre-q[5])/TWO_PI)
    inside = [q[5]+TWO_PI*(k+d) for d in (-1, 0, 1) if lo <= q[5]+TWO_PI*(k+d) <= hi]
    if not inside:
        raise ValueError(f'Target wrist 3 {q[5]:.3f} rad has no 2π-equivalent inside {lo:.3f}…{hi:.3f} rad')
    q[5] = min(inside, key=lambda v: abs(v-centre))
    return q


def check_start_wrist(joints, lo, hi):
    """Refuse planning outside the cable-safe range instead of MoveIt's generic 99999 failure."""
    w = float(joints[5])
    if not lo <= w <= hi:
        raise RuntimeError(f'Wrist 3 is at {w:.3f} rad ({math.degrees(w):.0f}°), outside the cable-safe range '
                           f'{lo:.3f}…{hi:.3f} rad ({math.degrees(lo):.0f}°…{math.degrees(hi):.0f}°). '
                           'Rotate wrist 3 into the range with the pendant (check the cables) or re-measure the range.')


def check_start_pan(joints, lo=SHOULDER_PAN_RANGE_RAD[0], hi=SHOULDER_PAN_RANGE_RAD[1]):
    """Refuse planning with the shoulder pan outside the working window (MoveIt would reject the start state)."""
    p = float(joints[0])
    if not lo <= p <= hi:
        raise RuntimeError(f'Shoulder pan is at {p:.3f} rad ({math.degrees(p):.0f}°), outside the working window '
                           f'{lo:.3f}…{hi:.3f} rad ({math.degrees(lo):.0f}°…{math.degrees(hi):.0f}°). '
                           'Move it into the window with the pendant (the arm over the board side; unwind a full turn '
                           'if needed).')


def joint_limits(wrist=None, pan=SHOULDER_PAN_RANGE_RAD):
    """Effective MoveIt position range per joint (JOINT_NAMES order). configure_model.py writes the pan window and the
    wrist-3 range widened by the soft margin, so those are effective as given; the other joints keep the UR3e URDF
    limits (±2π, elbow ±π) minus the safety controller's soft margin."""
    full, half = TWO_PI-SOFT_MARGIN_RAD, math.pi-SOFT_MARGIN_RAD
    w3 = (-TWO_PI, TWO_PI) if wrist is None else tuple(map(float, wrist))
    return [tuple(map(float, pan)), (-full, full), (-half, half), (-full, full), (-full, full), w3]


def nearest_equivalent(joints, reference, limits):
    """The same configuration with every joint shifted by k·2π to the value nearest `reference` inside `limits`.
    A revolute joint at q and q ± 2π is physically identical; the planner, however, moves the long way round."""
    q, ref = [float(v) for v in joints], [float(v) for v in reference]
    if len(q) != 6 or len(ref) != 6 or not all(math.isfinite(v) for v in q+ref):
        raise ValueError('Six finite joints required')
    out = []
    for name, v, r, (lo, hi) in zip(JOINT_NAMES, q, ref, limits):
        k = round((r-v)/TWO_PI)
        inside = [v+TWO_PI*(k+d) for d in (-1, 0, 1) if lo <= v+TWO_PI*(k+d) <= hi]
        if not inside:
            raise RuntimeError(f'{name} {v:.3f} rad has no 2π-equivalent inside {lo:.3f}…{hi:.3f} rad')
        out.append(min(inside, key=lambda c: abs(c-r)))
    return out


def camera_target(poses, lo, hi, name):
    """Joints of the camera view `name` (CAMERA_POSE): wrist 3 inside the cable-safe range [lo, hi], pan inside the
    working window (each shifted by k·2π if needed); raises if either has no equivalent there."""
    if name not in poses or 'joints_rad' not in poses[name]:
        raise ValueError(f'CAMERA_POSE {name!r} is not a pose in poses.json')
    q = unwrap_wrist(poses[name]['joints_rad'], lo, hi)
    plo, phi = SHOULDER_PAN_RANGE_RAD
    pan = [q[0]+TWO_PI*k for k in range(-2, 3) if plo <= q[0]+TWO_PI*k <= phi]
    if not pan:
        raise ValueError(f'Camera view {name}: shoulder pan {q[0]:.3f} rad has no 2π-equivalent inside the working '
                         f'window {plo:.3f}…{phi:.3f} rad')
    q[0] = min(pan, key=lambda v: abs(v-q[0]))
    return q
