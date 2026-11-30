#!/usr/bin/env bash
# RViz with the UR MoveIt configuration, in a second container from the bridge image (same ROS domain):
#   docker run --rm --network host -e DISPLAY ... --entrypoint bash ur3e-chess-bridge:jazzy /opt/bridge/rviz.sh
# The planned paths appear on /display_planned_path (MotionPlanning display).
set -eo pipefail
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
exec rviz2 -d /opt/ros/jazzy/share/ur_moveit_config/config/moveit.rviz
