"""Measured site scene (`site/scene.json`) from the measurement sheet and the accepted touch board fit.

Usage (project root, after the panel's touch board fit):
    bash panel/lab.sh scene --measurements <sheet.toml> --board-touch <path>/board-touch.json
    python3 motion_bridge/site_scene.py --measurements <sheet.toml> --board-touch <board-touch.json>
                                        [--config panel/config.toml] [--out motion_bridge/site/scene.json]

The sheet format is motion_bridge/measurements.example.toml. Pure Python/NumPy, no ROS. A missing (`nan`) or
implausible value stops the build with the field name: the tool never invents a dimension. World objects come from
the touch fit (board pose, table plane), tool objects and the gripper model from the sheet (caliper/ruler,
tool0 = UR tool flange, z out of the flange). The grasp TCP is the configured closed-fingertip TCP of the panel
configuration (calibration.fingertip_tcp_mm) raised by the pad half height (finger model in
pick_place.finger_objects: the fingertip lies pad_half_height below the TCP). The result is checked exactly as the
bridge checks it at start-up (config.load_config, real hardware), with the settings of the compose .env file.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import tomllib

import numpy as np

import pick_place
from config import ENV_FILE, POSES_FILE, Settings, load_config

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent/'panel'
TOOL_OBJECTS = ('gripper', 'camera', 'red_mount')


def value(sheet, path, count=None, low=None, high=None):
    """Number or vector from the sheet (mm/deg as written); refuses nan, wrong length and implausible values."""
    node = sheet
    for key in path.split('.'):
        if not isinstance(node, dict) or key not in node:
            raise ValueError(f'Missing measurement: {path}')
        node = node[key]
    items = node if isinstance(node, list) else [node]
    if count is not None and (not isinstance(node, list) or len(items) != count):
        raise ValueError(f'{path}: a list of {count} values is required')
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in items):
        raise ValueError(f'Unfilled or invalid measurement: {path} = {node!r}')
    if any((low is not None and v < low) or (high is not None and v > high) for v in items):
        raise ValueError(f'{path} = {node!r} outside the expected range {low}…{high}')
    return [float(v) for v in items] if isinstance(node, list) else float(node)


def box(name, frame, size_mm, xyz_mm, quaternion=(0, 0, 0, 1), source=''):
    return {'id': name, 'frame': frame, 'size_m': [v/1000 for v in size_mm], 'xyz_m': [v/1000 for v in xyz_mm],
            'quaternion_xyzw': [float(q) for q in quaternion], 'source': source}


def build(sheet, touch, fingertip_mm, settings=None, poses=None):
    """(scene, summary) from the parsed sheet, the board-touch result and the closed-fingertip TCP (tool0, mm)."""
    settings = settings or Settings()
    measurement_id = sheet.get('measurement_id')
    if not isinstance(measurement_id, str) or not measurement_id.strip():
        raise ValueError('measurement_id: the identifier of the measurement record is required')
    if not touch.get('valid'):
        raise ValueError('Only an accepted touch board fit can be used')
    board = pick_place.rigid(touch['T_base_board'], 'T_base_board')
    if board[2, 2] < .99:
        raise ValueError('The board normal does not point up in base (swapped corners?)')
    square = value(sheet, 'board.square_mm', low=30, high=60)
    board_thickness = value(sheet, 'board.thickness_mm', low=0, high=60)
    quat = pick_place.quaternion_xyzw(board[:3, :3])
    corners = [board @ [x*8*square/1000, y*8*square/1000, 0, 1] for x in (0, 1) for y in (0, 1)]
    top_z = min(c[2] for c in corners)*1000
    centre = board @ [4*square/1000, 4*square/1000, 0, 1]
    piece_size = value(sheet, 'piece.size_mm', 3, 10, 80)
    # Optional measured rim (board.rim_width_mm / rim_height_mm): the board is modelled down to the table and the rim
    # strips above the surface (pick_place.board_object / board_rim_objects); else a 10 mm slab with a 20 mm margin.
    board_model = None
    if 'rim_width_mm' in sheet.get('board', {}):
        board_model = {'source': 'measured', 'measurement_id': measurement_id,
                       'rim_width_m': value(sheet, 'board.rim_width_mm', low=0, high=100)/1000,
                       'rim_height_m': value(sheet, 'board.rim_height_mm', low=0, high=30)/1000}
    model_cfg = {'square_m': square/1000, 'table_top_z_m': (top_z-board_thickness)/1000}
    if board_model:
        model_cfg.update(board_rim_width_m=board_model['rim_width_m'], board_rim_height_m=board_model['rim_height_m'])
    board_box = dict(pick_place.board_object(board, model_cfg),
                     source='touch fit; ' + ('measured rim + 4 mm, down to the table' if board_model else '20 mm margin'))
    objects = [
        box('table', 'base', [1500, 1500, 50], [0, 0, top_z-board_thickness-25],
            source='horizontal plane below the lowest touched board corner minus the board thickness'),
        board_box,
        box('pieces', 'base', [8*square+40, 8*square+40, piece_size[2]],
            (centre[:3]*1000 + board[:3, 2]*piece_size[2]/2).tolist(), quat,
            'all squares up to the piece height; replaced by per-square boxes for a piece move'),
    ]
    # The rim strips are added by the bridge for piece moves (planner); the static scene keeps the fixed ids.
    pedestal = value(sheet, 'pedestal.size_mm', 3, 50, 1000)
    objects.append(box('pedestal', 'base', pedestal, [0, 0, -5-pedestal[2]/2],
                       source='operator measurement; top 5 mm below the robot base plane'))
    distance = value(sheet, 'walls.distance_mm', low=0, high=2000)
    if distance > 0:
        forward = np.array([centre[0], centre[1], 0.])
        forward /= np.linalg.norm(forward)
        side = np.array([-forward[1], forward[0], 0.])
        yaw = math.atan2(side[1], side[0])
        q_side = (0, 0, math.sin(yaw/2), math.cos(yaw/2))
        height, z = 1000., top_z-board_thickness+500
        for name, normal in (('wall_back', -forward), ('wall_left', side), ('wall_right', -side)):
            xyz = (normal*(distance+10)).tolist()
            xyz[2] = z
            # Thin vertical panel 20 mm thick, 1.2 m long, parallel to the base axis it faces.
            size = [20, 1200, height] if name != 'wall_back' else [1200, 20, height]
            objects.append(box(name, 'base', size, xyz, q_side, f'operator: free space {distance:g} mm from the base centre'))
    # Optional no-go zone BEHIND the base (away from the board), e.g. for unmodelled equipment there: from
    # `start_mm` behind the base centre, `length_mm` long, `width_mm` wide, up to `top_mm` above the base plane and
    # 2 m deep.
    if 'back_zone' in sheet:
        length = value(sheet, 'back_zone.length_mm', low=100, high=3000)
        width = value(sheet, 'back_zone.width_mm', low=100, high=3000)
        start = value(sheet, 'back_zone.start_mm', low=60, high=500)
        top = value(sheet, 'back_zone.top_mm', low=0, high=500)
        forward = np.array([centre[0], centre[1], 0.])
        forward /= np.linalg.norm(forward)
        side = np.array([-forward[1], forward[0], 0.])
        yaw = math.atan2(side[1], side[0])
        depth = 2000.
        xyz = (-forward*(start+length/2)).tolist()
        xyz[2] = top-depth/2
        objects.append(box('wall_back_zone', 'base', [width, length, depth], xyz,
                           (0, 0, math.sin(yaw/2), math.cos(yaw/2)),
                           f'operator: no-go zone behind the base, {start:g}–{start+length:g} mm, top +{top:g} mm'))
    for name in TOOL_OBJECTS:
        objects.append(box(name, 'tool0', value(sheet, f'tool.{name}.size_mm', 3, 1, 400),
                           value(sheet, f'tool.{name}.center_mm', 3, -400, 400), source='caliper/ruler, tool0'))
    axis = sheet.get('finger', {}).get('close_axis')
    if axis not in ('x', 'y'):
        raise ValueError('finger.close_axis: "x" or "y" (the closing direction in the tool0 frame)')
    pad_half = value(sheet, 'finger.pad_half_height_mm', low=1, high=40)
    tcp = np.eye(4)
    tcp[:3, 3] = (np.asarray(fingertip_mm, float) - [0, 0, pad_half])/1000
    gripper_model = {
        'source': 'measured', 'measurement_id': measurement_id, 'close_axis': axis,
        'finger_thickness_m': value(sheet, 'finger.thickness_mm', low=1, high=40)/1000,
        'finger_width_m': value(sheet, 'finger.width_mm', low=1, high=60)/1000,
        'finger_height_m': value(sheet, 'finger.height_mm', low=5, high=150)/1000,
        'pad_half_height_m': pad_half/1000,
        # optional piece.opening_clearance_mm (per side; default 3 mm)
        'opening_clearance_m': (value(sheet, 'piece.opening_clearance_mm', low=2.5, high=10)
                                if 'opening_clearance_mm' in sheet.get('piece', {}) else 3.)/1000, 'max_opening_m': .1,
        'force_n': value(sheet, 'finger.force_n', low=3, high=40),
        'grasp_width_tolerance_m': .002,
        'width_offset_m': value(sheet, 'finger.width_offset_mm', low=-20, high=20)/1000,
        'T_tool0_tcp': tcp.tolist(),
        'tcp_note': f'closed fingertip TCP {fingertip_mm} mm (panel configuration) raised by the pad half height',
    }
    piece = {
        'source': 'measured', 'measurement_id': measurement_id, 'size_m': [v/1000 for v in piece_size],
        'grip_height_m': value(sheet, 'piece.grip_height_mm', low=1, high=80)/1000,
        'position_tolerance_m': value(sheet, 'piece.position_tolerance_mm', low=.5, high=2.9)/1000,
        'square_m': square/1000, 'approach_clearance_m': .02, 'release_gap_m': .002, 'min_finger_gap_m': .003,
    }
    # Absolute controller angle (winding included) with the cables hanging freely: RTDE joints_rad[5].
    neutral = value(sheet, 'wrist3.neutral_rad', low=-40, high=40)
    half = math.radians(value(sheet, 'wrist3.half_range_deg', low=30, high=360))
    scene = {'source': 'measured', 'measurement_id': measurement_id, 'unit': 'm', 'frame': 'base',
             'wrist3_range_rad': [neutral-half, neutral+half], 'objects': objects,
             'gripper_model': gripper_model, 'piece': piece, **({'board_model': board_model} if board_model else {}),
             'board_touch': {'T_base_board': board.tolist(), 'residuals_m': touch.get('residuals_m'),
                             'source': touch.get('source')},
             'notes': ['Built by site_scene.py from the measurement sheet and the touch fit.',
                       'Valid for this board placement only; re-touch and rebuild after moving the board.']}
    poses = json.loads(POSES_FILE.read_text(encoding='utf-8')) if poses is None else poses
    config = load_config(scene, poses, 'real', settings)   # exactly the bridge's start-up checks
    lo, hi = config.wrist_range
    return scene, {'table_top_z_mm': round(top_z-board_thickness, 1), 'board_centre_mm': np.round(centre[:3]*1000, 1).tolist(),
                   'grasp_tcp_mm': np.round(tcp[:3, 3]*1000, 1).tolist(), 'wrist3_range_deg':
                   [round(math.degrees(lo)), round(math.degrees(hi))],
                   'camera_target_wrist3_deg': round(math.degrees(config.camera_target[5])),
                   'camera_pose': settings.camera_pose}


def default_config():
    """panel/config.toml if it exists, else panel/config.example.toml."""
    local = PANEL/'config.toml'
    return local if local.is_file() else PANEL/'config.example.toml'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--measurements', type=Path, required=True, help='filled-in measurement sheet (TOML)')
    parser.add_argument('--board-touch', type=Path, required=True, help="the panel's board-touch.json")
    parser.add_argument('--config', type=Path, default=None,
                        help='panel configuration with calibration.fingertip_tcp_mm (default: panel/config.toml, '
                             'else panel/config.example.toml)')
    parser.add_argument('--out', type=Path, default=HERE/'site'/'scene.json')
    args = parser.parse_args(argv)
    sheet = tomllib.loads(args.measurements.read_text(encoding='utf-8'))
    config_path = args.config or default_config()
    fingertip = tomllib.loads(config_path.read_text(encoding='utf-8'))['calibration']['fingertip_tcp_mm']
    settings = Settings.from_env(env_file=ENV_FILE)
    scene, summary = build(sheet, json.loads(args.board_touch.read_text(encoding='utf-8')), fingertip, settings)
    scene['inputs'] = {'measurement_sheet': str(args.measurements.resolve()),
                       'board_touch': str(args.board_touch.resolve())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        backup = args.out.with_name(args.out.stem+'.previous.json')
        backup.write_bytes(args.out.read_bytes())
        print('Previous scene saved:', backup)
    args.out.write_text(json.dumps(scene, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print('Scene written:', args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    try:
        main()
    except ValueError as error:
        sys.exit('ERROR: '+str(error))
