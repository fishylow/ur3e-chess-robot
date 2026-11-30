"""Official UR MoveIt configuration with an explicit RRTConnect configuration."""
from pathlib import Path
import os
from launch import LaunchDescription
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    config = (MoveItConfigsBuilder(robot_name='ur', package_name='ur_moveit_config')
              .robot_description_semantic(Path('srdf')/'ur.srdf.xacro', {'name':'ur3e'})
              .to_moveit_configs())
    params = config.to_dict()
    params['ompl']['planner_configs'] = {'RRTConnect': {'type':'geometric::RRTConnect', 'range':0.0}}
    # Default edge checking is too coarse for the ±2π joint space: ValidateSolution then rejects
    # planned paths whose interpolated states touch the attached tool boxes.
    params['ompl']['ur_manipulator'] = {'planner_configs':['RRTConnect'], 'default_planner_config':'RRTConnect',
                                        'longest_valid_segment_fraction':0.0005}
    params['publish_robot_description_semantic'] = True
    controller = ('joint_trajectory_controller' if os.getenv('HARDWARE', 'mock') == 'mock'
                  else 'scaled_joint_trajectory_controller')
    manager = params['moveit_simple_controller_manager']
    manager['controller_names'] = [controller]
    manager[controller]['default'] = True
    waiting = Node(package='ur_robot_driver', executable='wait_for_robot_description', output='screen')
    move_group = Node(package='moveit_ros_move_group', executable='move_group', output='screen', parameters=[params])
    return LaunchDescription([RegisterEventHandler(OnProcessExit(target_action=waiting, on_exit=[move_group])), waiting])
