"""Wrist-3 winding and soft limits, the shoulder-pan window, settings, the measured site scene, deployment traps and
the direct gripper path."""
import copy
import ipaddress
import json
import math
from pathlib import Path
import re
import tempfile
import tomllib
import unittest

import numpy as np

import configure_model
from config import PRECISE_SCALE, Settings, load_config
from gripper_robot import DirectGripper, checked_state
from scene import (SHOULDER_PAN_RANGE_RAD, SOFT_MARGIN_RAD, camera_target, check_start_wrist, joint_limits,
                   nearest_equivalent, unwrap_wrist, validate_scene, wrist_range)
from service import MotionService
import site_scene
from test_motion import FakeAdapter, wait

HERE = Path(__file__).parent
POSES = json.loads((HERE/'poses.json').read_text(encoding='utf-8'))
CAMERA = POSES['camera_view']['joints_rad']
WOUND_WRIST = -9.27479      # a wrist-3 reading one turn below the camera view's wrist 3
FINGERTIP = [0., 1., 197.]  # closed-fingertip TCP in tool0 (mm), as in the panel configuration
ENV_VARS = ('FREE_MOTION_SCALE', 'MAX_PAN_TRAVEL_RAD', 'PIECE_YAW_DEG', 'CAMERA_POSE', 'GRIPPER_WIDTH_BIAS_MM',
                  'ROBOT_RECEIVE_TIMEOUT', 'ROBOT_IP', 'GRIPPER_PATH', 'GRIPPER_STATE_PATH', 'GRIPPER_RPC_URL',
                  'GRIPPER_TOOL_INDEX', 'GRIPPER_CALLBACK_HOST', 'GRIPPER_CALLBACK_PORT', 'MOVE_SCENE_DEBUG',
                  'MOTION_TOKEN', 'HARDWARE', 'SCENE_FILE', 'KINEMATICS_FILE', 'HEADLESS', 'ROS_DOMAIN_ID')


def sheet():
    return {
        'measurement_id': 'test-sheet',
        'board': {'square_mm': 46.0, 'thickness_mm': 0.0},
        'piece': {'size_mm': [25.0, 25.0, 55.0], 'grip_height_mm': 30.0, 'position_tolerance_mm': 2.0},
        'finger': {'close_axis': 'y', 'thickness_mm': 19.0, 'width_mm': 30.0, 'height_mm': 30.0,
                   'pad_half_height_mm': 10.0, 'force_n': 10.0, 'width_offset_mm': 0.0},
        'tool': {'gripper': {'size_mm': [90.0, 70.0, 120.0], 'center_mm': [0.0, 0.0, 70.0]},
                 'camera': {'size_mm': [45.0, 45.0, 30.0], 'center_mm': [70.0, 0.0, 60.0]},
                 'red_mount': {'size_mm': [30.0, 50.0, 60.0], 'center_mm': [45.0, 0.0, 40.0]}},
        'pedestal': {'size_mm': [136.0, 136.0, 180.0]},
        'walls': {'distance_mm': 500.0},
        'wrist3': {'neutral_rad': WOUND_WRIST, 'half_range_deg': 150.0},
    }


def touch():
    # Board in front of the base (−y), top 150.7 mm below the base.
    t = np.eye(4)
    t[:3, 3] = [-.18, -.42, -.1507]
    return {'valid': True, 'T_base_board': t.tolist(), 'residuals_m': {'a1': .0005}, 'source': 'tcp_touch'}


def unfilled(node):
    return (isinstance(node, float) and math.isnan(node)) or node == '?' or (
        isinstance(node, list) and any(unfilled(v) for v in node))


def fill(template, values):
    """The template with every `nan`/'?' field taken from `values` (KeyError if `values` lacks it)."""
    if isinstance(template, dict):
        return {k: (values[k] if unfilled(v) else fill(v, values[k]) if isinstance(v, dict) else v)
                for k, v in template.items()}
    return template


class WristTests(unittest.TestCase):
    def test_camera_target_unwraps_one_turn_down(self):
        lo, hi = WOUND_WRIST-math.pi, WOUND_WRIST+math.pi
        q = unwrap_wrist(CAMERA, lo, hi)
        self.assertAlmostEqual(q[5], CAMERA[5]-2*math.pi, places=9)
        self.assertEqual(q[:5], CAMERA[:5])
        self.assertAlmostEqual(unwrap_wrist(CAMERA, -2*math.pi, 2*math.pi)[5], CAMERA[5])  # mock: unchanged
        with self.assertRaises(ValueError):
            unwrap_wrist(CAMERA, -1.0, -0.4)

    def test_start_outside_range_is_explained(self):
        lo, hi = -9.4236, -8.4906
        check_start_wrist([0]*5+[-8.4906], lo, hi)
        with self.assertRaisesRegex(RuntimeError, 'cable-safe range'):
            check_start_wrist([0]*5+[-8.49055+.001], lo, hi)

    def test_written_limits_include_the_soft_margin(self):
        # Layout of ur_description config/ur3e/joint_limits.yaml (keys per joint, alphabetical, 4-space indent).
        original = ('joint_limits:\n  shoulder_pan_joint:\n    # comment\n    has_position_limits: true\n'
                    '    max_position: !degrees  360.0\n    max_velocity: !degrees  180.0\n'
                    '    min_position: !degrees -360.0\n  wrist_2_joint:\n    has_position_limits: true\n'
                    '  wrist_3_joint:\n    has_position_limits: false\n    max_position: !degrees  360.0\n'
                    '    max_velocity: 6.28\n    min_position: !degrees -360.0\n')
        text = configure_model.limits_text(original, -9.4, -8.3)
        sections = dict(re.findall(r'  (\w+_joint):\n((?:    .*\n)*)', text))
        wrist, pan = sections['wrist_3_joint'], sections['shoulder_pan_joint']
        self.assertIn(f'min_position: {-9.4-SOFT_MARGIN_RAD}', wrist)
        self.assertIn(f'max_position: {-8.3+SOFT_MARGIN_RAD}', wrist)
        lo, hi = SHOULDER_PAN_RANGE_RAD
        self.assertIn(f'min_position: {lo-SOFT_MARGIN_RAD}', pan)
        self.assertIn(f'max_position: {hi+SOFT_MARGIN_RAD}', pan)
        for section in (wrist, pan):   # one value per key: a duplicate YAML key would keep the last one
            self.assertEqual((section.count('min_position'), section.count('max_position')), (1, 1))
            self.assertIn('max_velocity', section)
        self.assertIn('# comment', pan)
        self.assertEqual(text.count('has_position_limits: true'), 3)
        with self.assertRaises(ValueError):
            configure_model.limits_text(original.replace('  shoulder_pan_joint:', '  shoulder_joint:'), -9.4, -8.3)

    def test_pan_window_contains_every_camera_view_and_unwraps(self):
        lo, hi = SHOULDER_PAN_RANGE_RAD
        for name, pose in POSES.items():
            self.assertTrue(lo+.3 <= pose['joints_rad'][0] <= hi-.3, name)
        limits = joint_limits((-9.4, -8.3))
        # A place goal one turn away (4.847 = -1.436 + 2pi) is brought back next to the reference.
        q = nearest_equivalent([4.847, -1., 1., -1., -1., -8.5+2*math.pi], [-1.3, -1., 1., -1., -1., -8.4], limits)
        self.assertAlmostEqual(q[0], 4.847-2*math.pi)
        self.assertAlmostEqual(q[5], -8.5)
        self.assertAlmostEqual(nearest_equivalent([0, 1., 0, 0, 0, 0], [0, -5., 0, 0, 0, 0], joint_limits())[1],
                               1.-2*math.pi)
        with self.assertRaisesRegex(RuntimeError, 'elbow_joint 3.100 rad has no 2π-equivalent'):
            nearest_equivalent([0, 0, 3.1, 0, 0, 0], [0]*6, joint_limits())

    def test_configured_camera_pose_is_the_validated_one(self):
        lo, hi = WOUND_WRIST-math.pi, WOUND_WRIST+math.pi
        high = Settings(camera_pose='camera_view_high')
        q = camera_target(POSES, lo, hi, high.camera_pose)
        _, summary = site_scene.build(sheet(), touch(), FINGERTIP, high)
        self.assertEqual(q[:5], POSES['camera_view_high']['joints_rad'][:5])
        self.assertEqual(summary['camera_pose'], 'camera_view_high')
        missing = Settings(camera_pose='no_such_view')
        with self.assertRaisesRegex(ValueError, 'no_such_view'):
            camera_target(POSES, lo, hi, missing.camera_pose)
        with self.assertRaisesRegex(ValueError, 'no_such_view'):
            site_scene.build(sheet(), touch(), FINGERTIP, missing)

    def test_description_sets_receive_timeout(self):
        original = ('<robot>\n  <xacro:arg name="reverse_ip" default="0.0.0.0"/>\n  <xacro:ur_ros2_control\n'
                    '    name="$(arg name)"\n    reverse_ip="$(arg reverse_ip)"\n  />\n</robot>\n')
        text = configure_model.description_text(original, .1)
        self.assertIn('<xacro:ur_ros2_control\n    robot_receive_timeout="0.1"\n    name=', text)
        self.assertEqual(text.count('robot_receive_timeout'), 1)
        for broken in (original.replace('<xacro:ur_ros2_control', '<xacro:other'), original*2,
                       original.replace('reverse_ip="$(arg reverse_ip)"', ''),
                       original.replace('name="$(arg name)"', 'robot_receive_timeout="0.04"')):
            with self.assertRaises(ValueError):
                configure_model.description_text(broken, .1)

    def test_real_scene_requires_explicit_range(self):
        self.assertEqual(wrist_range({}, 'mock'), [-2*math.pi, 2*math.pi])
        with self.assertRaises(ValueError):
            wrist_range({}, 'real')
        with self.assertRaises(ValueError):
            wrist_range({'wrist3_range_rad': [-1, -.9]}, 'real')

    def test_planning_refuses_start_outside_range(self):
        adapter = FakeAdapter()
        adapter.q = [0.]*5+[-8.0]
        service = MotionService(adapter, [.2]*5+[-8.5], lease_seconds=1., wrist_range=(-9.4, -8.3))
        service.set_mode('moveit')
        service.plan()
        result = wait(service)
        self.assertEqual(result['state'], 'failed')
        self.assertIn('cable-safe range', result['error'])
        adapter.q = [0.]*5+[-8.4]
        service.plan()
        self.assertEqual(wait(service)['state'], 'planned')


class SettingsTests(unittest.TestCase):
    def test_defaults_and_environment(self):
        s = Settings.from_env({})
        self.assertEqual((s.free_motion_scale, s.max_pan_travel_rad, s.piece_yaw_deg, s.camera_pose),
                         (PRECISE_SCALE, 2.6, 0., 'camera_view'))
        self.assertEqual((s.gripper_path, s.gripper_state_path, s.gripper_tool_index, s.gripper_callback_port),
                         ('robot', 'robot', 0, 50010))
        self.assertEqual((s.robot_receive_timeout_s, s.gripper_width_bias_mm, s.scene_debug), (.1, (0., 0.), False))
        s = Settings.from_env({'FREE_MOTION_SCALE': '0.2', 'PIECE_YAW_DEG': '45', 'GRIPPER_WIDTH_BIAS_MM': '1.4,0.4',
                               'ROBOT_RECEIVE_TIMEOUT': '0.04', 'GRIPPER_TOOL_INDEX': '1', 'MOVE_SCENE_DEBUG': '1',
                               'CAMERA_POSE': ''})
        self.assertEqual((s.free_motion_scale, s.piece_yaw_deg, s.gripper_width_bias_mm, s.robot_receive_timeout_s,
                          s.gripper_tool_index, s.scene_debug, s.camera_pose),
                         (.2, 45., (1.4, .4), .04, 1, True, 'camera_view'))

    def test_out_of_range_values_are_refused_with_the_variable_name(self):
        for name, text in (('FREE_MOTION_SCALE', '0.3'), ('FREE_MOTION_SCALE', 'nan'), ('MAX_PAN_TRAVEL_RAD', '4'),
                           ('PIECE_YAW_DEG', '30'), ('ROBOT_RECEIVE_TIMEOUT', '0.01'),
                           ('ROBOT_RECEIVE_TIMEOUT', '0.25'), ('ROBOT_RECEIVE_TIMEOUT', '-1'),
                           ('GRIPPER_PATH', 'usb'), ('GRIPPER_STATE_PATH', 'x'), ('GRIPPER_TOOL_INDEX', '3'),
                           ('GRIPPER_TOOL_INDEX', 'one'), ('GRIPPER_WIDTH_BIAS_MM', '5,0')):
            with self.subTest(name=name, text=text), self.assertRaisesRegex(ValueError, name):
                Settings.from_env({name: text})

    def test_env_file_fills_unset_variables(self):
        # Outside the container (site_scene.py) the compose .env file supplies what the container would get.
        with tempfile.TemporaryDirectory() as folder:
            env = Path(folder)/'.env'
            env.write_text('# comment\nPIECE_YAW_DEG=45\nCAMERA_POSE="camera_view_high"\n', encoding='utf-8')
            s = Settings.from_env({'CAMERA_POSE': ''}, env)
            self.assertEqual((s.camera_pose, s.piece_yaw_deg), ('camera_view_high', 45.))
            self.assertEqual(Settings.from_env({'CAMERA_POSE': 'camera_view'}, env).camera_pose, 'camera_view')
            self.assertEqual(Settings.from_env({}, Path(folder)/'missing.env').camera_pose, 'camera_view')

    def test_load_config_applies_the_piece_yaw(self):
        scene = json.loads((HERE/'scene.mock.json').read_text(encoding='utf-8'))
        config = load_config(scene, POSES, 'mock', Settings(piece_yaw_deg=45.))
        self.assertEqual(config.move_config['piece_yaw_deg'], 45.)
        self.assertEqual(config.wrist_range, (-2*math.pi, 2*math.pi))
        self.assertEqual(config.camera_target[:5], CAMERA[:5])


class SiteSceneTests(unittest.TestCase):
    def test_build_valid_measured_scene(self):
        scene, summary = site_scene.build(sheet(), touch(), FINGERTIP)
        validate_scene(scene, 'real')
        ids = {o['id'] for o in scene['objects']}
        self.assertTrue({'table', 'board', 'pieces', 'gripper', 'camera', 'red_mount', 'pedestal'} <= ids)
        self.assertEqual({i for i in ids if i.startswith('wall_')}, {'wall_back', 'wall_left', 'wall_right'})
        np.testing.assert_allclose(scene['gripper_model']['T_tool0_tcp'][1][3], .001)
        np.testing.assert_allclose(scene['gripper_model']['T_tool0_tcp'][2][3], .187)  # 197 − pad half height
        self.assertAlmostEqual(scene['piece']['square_m'], .046)
        self.assertAlmostEqual(summary['table_top_z_mm'], -150.7, places=6)
        self.assertEqual(summary['camera_target_wrist3_deg'], round(math.degrees(CAMERA[5]-2*math.pi)))
        table = next(o for o in scene['objects'] if o['id'] == 'table')
        self.assertAlmostEqual(table['xyz_m'][2]+table['size_m'][2]/2, -.1507, places=9)
        back = next(o for o in scene['objects'] if o['id'] == 'wall_back')
        self.assertGreater(back['xyz_m'][1], .5)  # behind the base, opposite the board

    def test_optional_rim_and_back_zone(self):
        filled = sheet()
        filled['board'].update(rim_width_mm=24., rim_height_mm=5.)
        filled['back_zone'] = {'start_mm': 100., 'length_mm': 500., 'width_mm': 800., 'top_mm': 300.}
        scene, _ = site_scene.build(filled, touch(), FINGERTIP)
        self.assertEqual(scene['board_model']['rim_width_m'], .024)
        zone = next(o for o in scene['objects'] if o['id'] == 'wall_back_zone')
        self.assertGreater(zone['xyz_m'][1], .3)   # behind the base
        self.assertAlmostEqual(zone['xyz_m'][2]+zone['size_m'][2]/2, .3)

    def test_missing_or_bad_values_are_refused(self):
        bad = sheet()
        bad['finger']['thickness_mm'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finger.thickness_mm'):
            site_scene.build(bad, touch(), FINGERTIP)
        bad = sheet()
        bad['finger']['close_axis'] = '?'
        with self.assertRaisesRegex(ValueError, 'close_axis'):
            site_scene.build(bad, touch(), FINGERTIP)
        bad = sheet()
        bad['measurement_id'] = ''
        with self.assertRaisesRegex(ValueError, 'measurement_id'):
            site_scene.build(bad, touch(), FINGERTIP)
        bad = sheet()
        del bad['pedestal']
        with self.assertRaisesRegex(ValueError, 'Missing measurement: pedestal.size_mm'):
            site_scene.build(bad, touch(), FINGERTIP)
        rejected = touch()
        rejected['valid'] = False
        with self.assertRaises(ValueError):
            site_scene.build(sheet(), rejected, FINGERTIP)

    def test_tool_box_in_the_piece_is_refused(self):
        bad = sheet()
        bad['tool']['gripper'] = {'size_mm': [90.0, 70.0, 200.0], 'center_mm': [0.0, 0.0, 100.0]}
        with self.assertRaisesRegex(ValueError, 'gripper'):
            site_scene.build(bad, touch(), FINGERTIP)

    def test_unknown_or_duplicate_objects_rejected(self):
        scene, _ = site_scene.build(sheet(), touch(), FINGERTIP)
        extra = copy.deepcopy(scene)
        extra['objects'].append(dict(extra['objects'][0], id='chair'))
        with self.assertRaisesRegex(ValueError, 'chair'):
            validate_scene(extra, 'real')
        extra['objects'][-1]['id'] = 'table'
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_scene(extra, 'real')

    def test_example_sheet_is_refused_until_filled_and_matches_the_reader(self):
        template = tomllib.loads((HERE/'measurements.example.toml').read_text(encoding='utf-8'))
        with self.assertRaises(ValueError):
            site_scene.build(template, touch(), FINGERTIP)
        # Filling exactly the unfilled fields gives a valid scene: the example has every key site_scene.py reads.
        scene, _ = site_scene.build(fill(template, sheet()), touch(), FINGERTIP)
        validate_scene(scene, 'real')

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder/'sheet.toml').write_text((HERE/'measurements.example.toml').read_text(encoding='utf-8'),
                                             encoding='utf-8')
            (folder/'board-touch.json').write_text(json.dumps(touch()), encoding='utf-8')
            (folder/'config.toml').write_text('[calibration]\nfingertip_tcp_mm = [0.0, 1.0, 197.0]\n', encoding='utf-8')
            args = ['--measurements', str(folder/'sheet.toml'), '--board-touch', str(folder/'board-touch.json'),
                    '--config', str(folder/'config.toml'), '--out', str(folder/'site'/'scene.json')]
            with self.assertRaisesRegex(ValueError, 'piece.size_mm'):   # the unfilled example is refused
                site_scene.main(args)
            self.assertFalse((folder/'site'/'scene.json').exists())


class DeploymentTests(unittest.TestCase):
    def test_config_traps(self):
        compose = (HERE/'compose.yaml').read_text(encoding='utf-8')
        start = (HERE/'start.sh').read_text(encoding='utf-8')
        launch = (HERE/'moveit.launch.py').read_text(encoding='utf-8')
        # No ROBOT_IP default in compose: it would satisfy start.sh's ${ROBOT_IP:?} for real hardware.
        self.assertIn('ROBOT_IP: "${ROBOT_IP:-}"', compose)
        self.assertIn(': "${ROBOT_IP:?', start)
        for text in (compose, start, launch):   # abandoned options are gone
            for name in ('TRAJECTORY_CONTROLLER', 'passthrough', 'PICK_TILT_DEG', 'GRIPPER_PREOPEN'):
                self.assertNotIn(name, text)
        self.assertIn('scaled_joint_trajectory_controller', launch)
        self.assertIn('image: ur3e-chess-bridge:jazzy', compose)
        self.assertIn('.:/opt/bridge:ro', compose)
        self.assertIn('ros2 launch /opt/bridge/moveit.launch.py', start)

    def test_every_variable_is_passed_and_documented(self):
        compose = (HERE/'compose.yaml').read_text(encoding='utf-8')
        example = (HERE/'.env.example').read_text(encoding='utf-8')
        readme = (HERE/'README.md').read_text(encoding='utf-8')
        for name in ENV_VARS:
            with self.subTest(name=name):
                self.assertIn(f'      {name}: ', compose)
                self.assertRegex(example, rf'(?m)^{name}=')
                self.assertIn(f'`{name}`', readme)

    def test_example_files_hold_documentation_addresses_only(self):
        documentation = [ipaddress.ip_network(n) for n in ('192.0.2.0/24', '198.51.100.0/24', '203.0.113.0/24',
                                                           '127.0.0.0/8', '192.168.56.0/24', '0.0.0.0/32')]
        for path in sorted(HERE.glob('*')):
            if path.suffix not in ('.py', '.json', '.toml', '.yaml', '.sh', '.example', '.md') or not path.is_file():
                continue
            for address in re.findall(r'(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])', path.read_text(encoding='utf-8')):
                with self.subTest(file=path.name, address=address):
                    ip = ipaddress.ip_address(address)
                    self.assertTrue(any(ip in net for net in documentation))


class FakeProxy:
    def __init__(self, width=40.):
        self.width, self.target, self.calls = width, None, []

    def rg_get_width(self, i):
        if self.target is not None:
            self.width += max(-5., min(5., self.target-self.width))
        return self.width

    def rg_get_busy(self, i):
        return self.target is not None and abs(self.target-self.width) > .01

    def rg_get_safety_failed(self, i):
        return False

    def rg_grip(self, i, width, force):
        self.calls.append((i, width, force))
        self.target = width
        return 0

    def rg_stop(self, i):
        self.target = None
        return 0


BOX_URL = 'http://192.0.2.20:41414'


class GripperTests(unittest.TestCase):
    def test_minus_999_is_reported_as_undetected_gripper(self):
        with self.assertRaisesRegex(RuntimeError, 'not detected'):
            checked_state(-999., False, False)
        with self.assertRaisesRegex(RuntimeError, 'cable'):
            DirectGripper(BOX_URL, proxy=FakeProxy(-999.)).state()

    def test_closed_empty_gripper_is_valid(self):
        # A closed, empty RG2-FT reads slightly negative; the bridge must not report a cable fault.
        self.assertAlmostEqual(checked_state(-0.452649, False, False)['width_mm'], -0.452649)
        gripper = DirectGripper(BOX_URL, poll_seconds=.001, proxy=FakeProxy(-0.45))
        result = gripper.move(30., 10.)
        self.assertAlmostEqual(result['before']['width_mm'], -0.45)
        with self.assertRaisesRegex(RuntimeError, 'not detected'):
            checked_state(-5.01, False, False)
        with self.assertRaisesRegex(RuntimeError, 'not detected'):
            checked_state(float('nan'), False, False)

    def test_direct_url_uses_root_path(self):
        # The compute box serves XML-RPC at /; Python's default path would be /RPC2.
        for url in (BOX_URL, BOX_URL+'/'):
            self.assertEqual(DirectGripper(url).proxy._ServerProxy__handler, '/')

    def test_direct_fallback_moves_and_reads_back(self):
        proxy = FakeProxy(40.)
        gripper = DirectGripper(BOX_URL, poll_seconds=.001, proxy=proxy)
        result = gripper.move(28., 10.)
        self.assertEqual(proxy.calls, [(0, 28.0, 10.0)])
        self.assertAlmostEqual(result['after']['width_mm'], 28.)
        self.assertEqual(gripper.hardware, 'direct_xmlrpc')
        with self.assertRaises(ValueError):
            DirectGripper('http://user:pw@192.0.2.20:41414', proxy=proxy)


if __name__ == '__main__':
    unittest.main()
