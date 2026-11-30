#!/usr/bin/env bash
# Container entry point: validate the configuration, then run the UR driver, move_group and the HTTP bridge.
# The container stops when any of the three exits.
set -eo pipefail
source /opt/ros/jazzy/setup.bash
set -u
cd /opt/bridge
hardware="${HARDWARE:-mock}"
scene="${SCENE_FILE:-/opt/bridge/scene.mock.json}"
extra=()
if [[ "$hardware" == real ]]; then
  : "${ROBOT_IP:?Set ROBOT_IP}"
  : "${KINEMATICS_FILE:?Set KINEMATICS_FILE to the robot factory calibration (ur_calibration output)}"
  : "${GRIPPER_CALLBACK_HOST:?Set the bridge host address seen from the robot (gripper replies, reverse interface)}"
  [[ -s "$KINEMATICS_FILE" ]]
  extra+=("kinematics_params_file:=$KINEMATICS_FILE")
  # Headless (default): the driver sends the External Control script itself (robot in Remote Control), so there is
  # no pendant program and no URCap host IP to keep in sync. HEADLESS=0 uses the URCap program workflow instead.
  if [[ "${HEADLESS:-1}" == 1 ]]; then
    extra+=("headless_mode:=true" "reverse_ip:=$GRIPPER_CALLBACK_HOST")
  fi
  mock=false
  controller=scaled_joint_trajectory_controller
elif [[ "$hardware" == ursim ]]; then
  # Safety: ursim mode accepts only the URSim Docker network, so it can never address a real robot (ursim mode
  # skips the measured-scene requirement of real mode). Headless: no URCap in URSim.
  [[ "${ROBOT_IP:-}" =~ ^192\.168\.56\.[0-9]+$ ]] || { echo "ursim requires ROBOT_IP in 192.168.56.0/24" >&2; exit 1; }
  : "${GRIPPER_CALLBACK_HOST:?Set the bridge address seen from URSim}"
  [[ -n "${KINEMATICS_FILE:-}" ]] && extra+=("kinematics_params_file:=$KINEMATICS_FILE")
  extra+=("headless_mode:=true")
  mock=false
  controller=scaled_joint_trajectory_controller
else
  [[ "$hardware" == mock ]]
  mock=true
  controller=joint_trajectory_controller
fi
echo "trajectory controller: $controller"
# Validates scene, gripper model and camera pose (config.load_config); writes the joint limits and the description.
python3 configure_model.py "$scene" "$hardware"
pids=()
cleanup() { for pid in "${pids[@]}"; do kill -INT "$pid" 2>/dev/null || true; done; wait || true; }
trap cleanup EXIT INT TERM
# description_file: written by configure_model.py (robot_receive_timeout).
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur3e robot_ip:="${ROBOT_IP:-127.0.0.1}" \
  use_mock_hardware:="$mock" initial_joint_controller:="$controller" launch_rviz:=false \
  joint_limit_params_file:=/tmp/bridge_joint_limits.yaml description_file:=/tmp/bridge_ur.urdf.xacro \
  "${extra[@]}" &
pids+=("$!")
ros2 launch /opt/bridge/moveit.launch.py &
pids+=("$!")
# Service readiness is checked in RosAdapter, independently of launch timing.
python3 server.py --hardware "$hardware" --scene "$scene" &
pids+=("$!")
wait -n "${pids[@]}"
