"""Validate the bridge configuration and write the UR joint-limit file and the robot description used by the driver.

Run by start.sh before the driver starts: `python3 configure_model.py <scene.json> <mock|ursim|real>`. It loads the
full bridge configuration (config.load_config), so an invalid scene, gripper model or camera pose stops the start.

Joint limits: the operator's cable-safe wrist-3 range (winding preserved) and the shoulder-pan working window
(scene.SHOULDER_PAN_RANGE_RAD). The written limits are widened by the URDF soft-limit margin so that MoveIt's
effective range equals the configured one (see scene.py). The configured camera pose (CAMERA_POSE) must have a
2π-equivalent inside both; the bridge plans to the equivalent nearest the start state.

Robot description: the installed ur.urdf.xacro with an explicit robot_receive_timeout (ROBOT_RECEIVE_TIMEOUT,
default 0.1 s). With an active trajectory controller the External Control script on the robot exits when no command
arrives within this time ("Socket timed out waiting for command on reverse_socket"). The driver default
(ur.ros2_control.xacro, ur_robot_driver 3.9.0) is 0.04 s, which a host with irregular control cycles (e.g. a virtual
machine) can miss. ur_client_library caps the real-time modes at 0.2 s. Trade-off: after a stalled command stream
the robot keeps the last servo target for up to this long before stopping.
"""
import json
from pathlib import Path
import sys

from config import POSES_FILE, Settings, load_config
from scene import SHOULDER_PAN_RANGE_RAD, SOFT_MARGIN_RAD

LIMITS_PATH = '/tmp/bridge_joint_limits.yaml'
DESCRIPTION_PATH = '/tmp/bridge_ur.urdf.xacro'


def position_limits(original, joint, lo, hi, expect):
    """`joint`'s section with position limits [lo, hi] widened by the soft margin. Any existing min/max_position line
    of the section is replaced (a duplicate YAML key would silently keep the last value)."""
    head = f'  {joint}:\n'
    if original.count(head) != 1:
        raise ValueError(f'Unexpected UR joint limits ({joint}); inspect installed driver version')
    before, rest = original.split(head, 1)
    lines = rest.split('\n')
    end = next((i for i, line in enumerate(lines) if line.strip() and not line.startswith('    ')), len(lines))
    section, after = lines[:end], lines[end:]
    if f'    has_position_limits: {expect}' not in section:
        raise ValueError(f'Unexpected UR joint model ({joint}); inspect installed driver version')
    out = []
    for line in section:
        key = line.strip().split(':', 1)[0]
        if key in ('min_position', 'max_position'):
            continue
        if key == 'has_position_limits':
            line = (f'    has_position_limits: true\n    min_position: {lo-SOFT_MARGIN_RAD}\n'
                    f'    max_position: {hi+SOFT_MARGIN_RAD}')
        out.append(line)
    return before+head+'\n'.join(out+after)


def limits_text(original, lo, hi, pan=SHOULDER_PAN_RANGE_RAD):
    text = position_limits(original, 'wrist_3_joint', lo, hi, 'false')
    return position_limits(text, 'shoulder_pan_joint', pan[0], pan[1], 'true')


def description_text(original, timeout):
    """ur.urdf.xacro with robot_receive_timeout passed to the ur_ros2_control macro; refuses unknown layouts."""
    call = '<xacro:ur_ros2_control'
    if original.count(call) != 1 or 'robot_receive_timeout' in original or 'reverse_ip="$(arg reverse_ip)"' not in original:
        raise ValueError('Unexpected ur.urdf.xacro; inspect installed driver version')
    return original.replace(call, f'{call}\n    robot_receive_timeout="{timeout!r}"', 1)


def main():
    from ament_index_python.packages import get_package_share_directory
    scene_path, hardware = Path(sys.argv[1]), sys.argv[2]
    settings = Settings.from_env()
    config = load_config(json.loads(scene_path.read_text()), json.loads(POSES_FILE.read_text()), hardware, settings)
    lo, hi = config.wrist_range
    path = Path(get_package_share_directory('ur_description'))/'config/ur3e/joint_limits.yaml'
    Path(LIMITS_PATH).write_text(limits_text(path.read_text(), lo, hi))
    timeout = settings.robot_receive_timeout_s
    xacro = Path(get_package_share_directory('ur_robot_driver'))/'urdf/ur.urdf.xacro'
    Path(DESCRIPTION_PATH).write_text(description_text(xacro.read_text(), timeout))
    print(f'robot_receive_timeout {timeout} s → {DESCRIPTION_PATH}', flush=True)


if __name__ == '__main__':
    main()
