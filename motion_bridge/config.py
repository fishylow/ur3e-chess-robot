"""Bridge configuration: environment settings and the validated runtime configuration.

`Settings.from_env()` parses and range-checks every environment option of the bridge once, at start-up (see the
table in README.md). `load_config()` combines the settings with the scene file and the saved poses; server.py,
configure_model.py and site_scene.py share it, so they accept and refuse exactly the same configurations.
The variables that only the shell scripts read (HARDWARE, SCENE_FILE, KINEMATICS_FILE, HEADLESS, ROS_DOMAIN_ID)
and the secret MOTION_TOKEN (server.py) are not part of `Settings`.
"""
from dataclasses import dataclass
import math
import os
from pathlib import Path

import pick_place
from scene import camera_target, validate_scene, wrist_range

HERE = Path(__file__).resolve().parent
ENV_FILE = HERE/'.env'
POSES_FILE = HERE/'poses.json'

# Velocity/acceleration scale of the Cartesian descents and lifts at the pieces (fixed). Joint-space moves (camera
# view, approach above the piece, transfer between squares) use FREE_MOTION_SCALE, which may be faster.
PRECISE_SCALE = .05
FREE_MOTION_SCALE_MAX = .25
# Default largest shoulder-pan travel of one trajectory (149°). It must cover the largest legitimate pan travel of
# the layout (e.g. far corner square ↔ farthest side slot, plus a little room for planner detours) and still refuse
# every wrap (≈ 2π) and any swing of the arm across the back half.
MAX_PAN_TRAVEL_DEFAULT_RAD = 2.6
CAMERA_POSE_DEFAULT = 'camera_view'
# Robot-side command timeout of the External Control script (see configure_model.py). ur_client_library caps the
# real-time control modes at 0.2 s.
RECEIVE_TIMEOUT_DEFAULT_S = .1
RECEIVE_TIMEOUT_RANGE_S = (.02, .2)
GRIPPER_BIAS_MAX_MM = 3.
GRIPPER_PATHS = ('robot', 'direct')


def read_env_file(path):
    """KEY=VALUE lines of a docker compose .env file (comments and blank lines skipped, quotes stripped)."""
    values = {}
    if path is None or not os.path.isfile(path):
        return values
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, _, value = line.partition('=')
            values[key.strip()] = value.strip().strip('"\'')
    return values


def parse_width_bias(text):
    """GRIPPER_WIDTH_BIAS_MM="closing,opening" (mm) → (closing, opening); empty = (0, 0)."""
    if not text or not text.strip():
        return (0., 0.)
    message = f'GRIPPER_WIDTH_BIAS_MM: two numbers 0…{GRIPPER_BIAS_MAX_MM:g} mm, "closing,opening"'
    try:
        values = [float(v) for v in text.split(',')]
    except ValueError:
        raise ValueError(message) from None
    if len(values) != 2 or not all(0 <= v <= GRIPPER_BIAS_MAX_MM for v in values):   # also rejects nan
        raise ValueError(message)
    return tuple(values)


def _within(name, value, low, high, text):
    if not low <= value <= high:   # also rejects nan
        raise ValueError(f'{name} must be {text}')


@dataclass(frozen=True)
class Settings:
    """Environment options of the bridge; the defaults apply to unset or empty variables."""
    free_motion_scale: float = PRECISE_SCALE          # FREE_MOTION_SCALE
    max_pan_travel_rad: float = MAX_PAN_TRAVEL_DEFAULT_RAD   # MAX_PAN_TRAVEL_RAD
    piece_yaw_deg: float = 0.                         # PIECE_YAW_DEG
    camera_pose: str = CAMERA_POSE_DEFAULT            # CAMERA_POSE
    gripper_width_bias_mm: tuple = (0., 0.)           # GRIPPER_WIDTH_BIAS_MM
    robot_receive_timeout_s: float = RECEIVE_TIMEOUT_DEFAULT_S   # ROBOT_RECEIVE_TIMEOUT
    robot_ip: str = ''                                # ROBOT_IP
    gripper_path: str = 'robot'                       # GRIPPER_PATH
    gripper_state_path: str = 'robot'                 # GRIPPER_STATE_PATH
    gripper_rpc_url: str = ''                         # GRIPPER_RPC_URL
    gripper_tool_index: int = 0                       # GRIPPER_TOOL_INDEX
    gripper_callback_host: str = ''                   # GRIPPER_CALLBACK_HOST
    gripper_callback_port: int = 50010                # GRIPPER_CALLBACK_PORT
    scene_debug: bool = False                         # MOVE_SCENE_DEBUG

    def __post_init__(self):
        _within('FREE_MOTION_SCALE', self.free_motion_scale, PRECISE_SCALE, FREE_MOTION_SCALE_MAX,
                f'{PRECISE_SCALE:g}…{FREE_MOTION_SCALE_MAX:g}')
        _within('MAX_PAN_TRAVEL_RAD', self.max_pan_travel_rad, .5, math.pi, '0.5…π')
        if self.piece_yaw_deg not in (0., 45.):
            raise ValueError('PIECE_YAW_DEG must be 0 or 45')
        if not self.camera_pose:
            raise ValueError('CAMERA_POSE must name a pose in poses.json')
        lo, hi = RECEIVE_TIMEOUT_RANGE_S
        if not lo <= self.robot_receive_timeout_s <= hi:
            raise ValueError(f'ROBOT_RECEIVE_TIMEOUT {self.robot_receive_timeout_s} s outside {lo}…{hi} s')
        if self.gripper_path not in GRIPPER_PATHS:
            raise ValueError('GRIPPER_PATH must be robot or direct')
        if self.gripper_state_path not in GRIPPER_PATHS:
            raise ValueError('GRIPPER_STATE_PATH must be robot or direct')
        if self.gripper_tool_index not in (0, 1, 2):
            raise ValueError('GRIPPER_TOOL_INDEX must be 0, 1 or 2')
        _within('GRIPPER_CALLBACK_PORT', self.gripper_callback_port, 0, 65535, '0…65535')

    @classmethod
    def from_env(cls, environ=None, env_file=None):
        """Settings from `environ` (default: os.environ). Tools that run outside the bridge container pass
        `env_file` (the compose .env beside this module): its values fill the variables that are unset or empty
        in `environ`, as docker compose would pass them to the container."""
        values = read_env_file(env_file)
        values.update({k: v for k, v in (os.environ if environ is None else environ).items() if v.strip()})

        def get(name, convert=str, default=None):
            text = values.get(name, '').strip()
            if not text:
                return default
            try:
                return convert(text)
            except ValueError:
                raise ValueError(f'{name}: invalid value {text!r}') from None
        defaults = cls()
        return cls(
            free_motion_scale=get('FREE_MOTION_SCALE', float, defaults.free_motion_scale),
            max_pan_travel_rad=get('MAX_PAN_TRAVEL_RAD', float, defaults.max_pan_travel_rad),
            piece_yaw_deg=get('PIECE_YAW_DEG', float, defaults.piece_yaw_deg),
            camera_pose=get('CAMERA_POSE', str, defaults.camera_pose),
            gripper_width_bias_mm=parse_width_bias(values.get('GRIPPER_WIDTH_BIAS_MM', '')),
            robot_receive_timeout_s=get('ROBOT_RECEIVE_TIMEOUT', float, defaults.robot_receive_timeout_s),
            robot_ip=get('ROBOT_IP', str, ''),
            gripper_path=get('GRIPPER_PATH', str, defaults.gripper_path),
            gripper_state_path=get('GRIPPER_STATE_PATH', str, defaults.gripper_state_path),
            gripper_rpc_url=get('GRIPPER_RPC_URL', str, ''),
            gripper_tool_index=get('GRIPPER_TOOL_INDEX', int, defaults.gripper_tool_index),
            gripper_callback_host=get('GRIPPER_CALLBACK_HOST', str, ''),
            gripper_callback_port=get('GRIPPER_CALLBACK_PORT', int, defaults.gripper_callback_port),
            scene_debug=get('MOVE_SCENE_DEBUG', str, '0') == '1')


@dataclass(frozen=True)
class BridgeConfig:
    """Validated runtime configuration: what the bridge plans and executes with."""
    hardware: str              # mock | ursim | real
    settings: Settings
    scene: dict                # the scene file
    move_config: dict | None   # pick_place configuration (metres); None: the scene allows camera views only
    wrist_range: tuple         # cable-safe wrist-3 range (rad)
    camera_target: list        # CAMERA_POSE inside the wrist-3 range and the shoulder-pan window (rad)


def load_config(scene, poses, hardware, settings):
    """Scene file + saved poses + settings → BridgeConfig; raises ValueError naming the first problem."""
    validate_scene(scene, hardware)
    move_config = None
    if 'gripper_model' in scene or 'piece' in scene:
        move_config = pick_place.validate_config(scene, hardware, piece_yaw_deg=settings.piece_yaw_deg)
        hits = pick_place.tool_overlaps(scene['objects'], move_config)
        if hits:
            raise ValueError('Tool boxes overlap the carried piece: '+', '.join(hits))
    lo, hi = wrist_range(scene, hardware)
    # The saved pose with wrist 3 and the shoulder pan shifted by k·2π into their ranges; each plan re-unwraps all
    # six joints to the equivalent nearest the actual start state (planner.Planner.camera_goal).
    target = camera_target(poses, lo, hi, settings.camera_pose)
    return BridgeConfig(hardware, settings, scene, move_config, (lo, hi), target)
