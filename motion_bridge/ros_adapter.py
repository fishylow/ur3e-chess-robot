"""ROS 2 Jazzy adapter: joint states and robot-program state from the official UR driver; planning, IK, straight-line
paths, state validity, the planning scene and trajectory execution through MoveIt's move_group services/actions."""
import copy
import hashlib
import json
import threading
import time
from collections import deque

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from rclpy.serialization import serialize_message
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.action import MoveGroup, ExecuteTrajectory
from moveit_msgs.msg import (Constraints, JointConstraint, RobotState, PlanningScene,
                             CollisionObject, AttachedCollisionObject, DisplayTrajectory,
                             PlanningSceneComponents)
from moveit_msgs.srv import (GetPlanningScene, ApplyPlanningScene, GetPositionIK, GetCartesianPath,
                             GetStateValidity)
from tf2_ros import Buffer, TransformListener

from config import PRECISE_SCALE
from pick_place import finger_objects, quaternion_xyzw
from scene import validate_scene
from trajectory import JOINTS, near


def quaternion_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class RosAdapter:
    def __init__(self, scene, hardware='mock', move_config=None, free_motion_scale=PRECISE_SCALE):
        self.hardware = hardware
        # Speed scales: joint-space plans use free_motion_scale (FREE_MOTION_SCALE); straight-line paths at the
        # pieces always PRECISE_SCALE.
        self.free_motion_scale = free_motion_scale
        validate_scene(scene, hardware)
        rclpy.init()
        self.node = Node('motion_bridge')
        self.executor = MultiThreadedExecutor(num_threads=3)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.lock = threading.RLock()
        self.goal_lock = threading.Lock()
        self.generation = 0
        self.goals = []
        self.samples = deque(maxlen=500)
        self.sample_counter = 0
        self.node.create_subscription(JointState, '/joint_states', self.on_joint, 20)
        # The robot can end the External Control script on its own (e.g. a missed command receive timeout); planning
        # and execution would then go on against a dead connection and fail with a bare MoveIt error code. Track the
        # driver's program state so that the service can refuse with the real cause. None until the first message.
        self.program = None
        if hardware in ('real', 'ursim'):
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.node.create_subscription(Bool, '/io_and_status_controller/robot_program_running',
                                          self.on_program, qos)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self.node)
        self.move = ActionClient(self.node, MoveGroup, '/move_action')
        self.execution = ActionClient(self.node, ExecuteTrajectory, '/execute_trajectory')
        self.get_scene = self.node.create_client(GetPlanningScene, '/get_planning_scene')
        self.apply_scene = self.node.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.ik_client = self.node.create_client(GetPositionIK, '/compute_ik')
        self.cartesian_client = self.node.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.validity_client = self.node.create_client(GetStateValidity, '/check_state_validity')
        self.display = self.node.create_publisher(DisplayTrajectory, '/display_planned_path', 10)
        self.execution_event = self.node.create_publisher(String, '/trajectory_execution_event', 10)
        self.thread.start()
        self.dynamic = set()  # board/piece ids installed for piece moves
        self.install_scene(scene, move_config)

    def on_joint(self, msg):
        try:
            indices = [msg.name.index(n) for n in JOINTS]
            q = [msg.position[i] for i in indices]
            v = [msg.velocity[i] for i in indices]
            if not near(q, q) or not np.isfinite(v).all():
                return
        except (ValueError, IndexError):
            return
        with self.lock:
            self.sample_counter += 1
            self.samples.append((time.monotonic(), self.sample_counter, q, v, msg))

    def on_program(self, msg):
        running = bool(msg.data)
        with self.lock:
            changed = self.program is None or self.program[0] != running
            self.program = (running, time.monotonic())
        if changed:
            print(json.dumps({'event': 'robot_program_running', 'data': running}), flush=True)

    def program_running(self):
        """True/False from the driver; None before the first message (mock hardware: always None)."""
        with self.lock:
            return None if self.program is None else self.program[0]

    def robot_state(self, pose=False):
        tf = None
        with self.lock:
            if not self.samples:
                raise RuntimeError('No joint state')
            samples = list(self.samples)
        sample = samples[-1]
        if pose:
            # Use the freshest state for which the matching TF is already available.
            # Never wait for a future TF or pair latest joints with an unrelated pose.
            for candidate in reversed(samples):
                if time.monotonic()-candidate[0] > .4:
                    break
                stamp = Time.from_msg(candidate[4].header.stamp)
                if self.tf.can_transform('base', 'tool0', stamp):
                    tf = self.tf.lookup_transform('base', 'tool0', stamp)
                    sample = candidate
                    break
            if tf is None:
                raise RuntimeError('No fresh joint state with matching tool0 TF')
        with self.lock:
            received, number, q, v, msg = sample
            window = [s for s in samples if 0 <= received-s[0] <= .3]
            stationary = (len(window) >= 2 and received-window[0][0] >= .2
                          and all(near(q, s[2], .0005) and max(abs(x) for x in s[3]) <= .001 for s in window))
        result = {'sample_id': number, 'joints_rad': q, 'stationary': stationary,
                'age_seconds': time.monotonic()-received,
                'frame': 'base', 'tool_frame': 'tool0', 'unit': 'm', 'hardware': self.hardware}
        if tf is not None:
            t = np.eye(4)
            t[:3, :3] = quaternion_matrix(tf.transform.rotation)
            t[:3, 3] = [getattr(tf.transform.translation, k) for k in 'xyz']
            result['T_base_flange'] = t.tolist()
        return result

    def wait(self, future, timeout, guard=lambda: None):
        deadline = time.monotonic()+timeout
        while not future.done():
            guard()
            if time.monotonic() > deadline:
                raise RuntimeError('ROS request timed out')
            time.sleep(.02)
        guard()
        return future.result()

    def service(self, client, request):
        if not client.wait_for_service(timeout_sec=10.):
            raise RuntimeError('ROS service unavailable')
        return self.wait(client.call_async(request), 10.)

    @staticmethod
    def collision(obj, operation=CollisionObject.ADD):
        collision = CollisionObject()
        collision.id, collision.header.frame_id = obj['id'], obj.get('frame', 'base')
        collision.operation = operation
        if operation == CollisionObject.REMOVE:
            return collision
        box = SolidPrimitive()
        box.type, box.dimensions = SolidPrimitive.BOX, list(map(float, obj['size_m']))
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, obj['xyz_m'])
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, obj.get('quaternion_xyzw', [0,0,0,1]))
        collision.primitives, collision.primitive_poses = [box], [pose]
        return collision

    @classmethod
    def attached(cls, obj, operation=CollisionObject.ADD):
        attached = AttachedCollisionObject()
        attached.link_name, attached.object = 'tool0', cls.collision(dict(obj, frame='tool0'), operation)
        attached.touch_links = ['flange', 'tool0', 'wrist_3_link']
        return attached

    def apply(self, world_add=(), world_remove=(), attach=(), detach=()):
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        for obj in attach:
            scene.robot_state.attached_collision_objects.append(self.attached(obj))
        for name in detach:
            scene.robot_state.attached_collision_objects.append(self.attached({'id': name}, CollisionObject.REMOVE))
        for name in world_remove:
            scene.world.collision_objects.append(self.collision({'id': name}, CollisionObject.REMOVE))
        for obj in world_add:
            scene.world.collision_objects.append(self.collision(obj))
        request = ApplyPlanningScene.Request()
        request.scene = scene
        if not self.service(self.apply_scene, request).success:
            raise RuntimeError('Collision scene was not accepted')

    def install_scene(self, config, move_config=None):
        tool = [o for o in config['objects'] if o['frame'] == 'tool0']
        if move_config is not None:
            tool += finger_objects(move_config)
        self.apply(world_add=[o for o in config['objects'] if o['frame'] != 'tool0'], attach=tool)

    def scene_objects(self):
        req = GetPlanningScene.Request()
        req.components.components = (PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
                                      PlanningSceneComponents.WORLD_OBJECT_NAMES)
        scene = self.service(self.get_scene, req).scene
        return ({o.id for o in scene.world.collision_objects},
                {a.object.id for a in scene.robot_state.attached_collision_objects})

    def remove_world(self, names):
        # MoveIt rejects the whole diff if one REMOVE names a missing object.
        present = self.scene_objects()[0] & set(names)
        if present:
            self.apply(world_remove=sorted(present))

    def set_fingers(self, fingers):
        """Re-attach the finger boxes for an open width (a detached box returns to the world: remove it)."""
        old = {'finger_a', 'finger_b', 'finger_body_a', 'finger_body_b'} & self.scene_objects()[1]
        if old:
            self.apply(detach=sorted(old))
            self.remove_world(old)
        self.apply(attach=fingers)

    def set_board(self, board, pieces):
        """Replace the coarse board/pieces boxes (and earlier move objects) with the measured board."""
        # A detached object returns to the world, so detach first and clean the world in a second diff.
        if 'carried_piece' in self.scene_objects()[1]:
            self.apply(detach=['carried_piece'])
        self.remove_world({'board', 'pieces', 'carried_piece'} | self.dynamic)
        self.apply(world_add=[board]+pieces)
        self.dynamic = {board['id']} | {p['id'] for p in pieces}

    def clear_carried(self):
        """Operator confirmed that the held piece was removed/placed by hand: drop `carried_piece` from the scene."""
        if 'carried_piece' in self.scene_objects()[1]:
            self.apply(detach=['carried_piece'])  # MoveIt returns a detached object to the world
        self.remove_world({'carried_piece'})

    def grasp_scene(self, piece_id, carried):
        self.apply(world_remove=[piece_id], attach=[dict(carried, id='carried_piece')])
        self.dynamic.discard(piece_id)

    def release_scene(self, placed):
        self.apply(detach=['carried_piece'])  # MoveIt returns a detached object to the world
        self.remove_world({'carried_piece'})
        self.apply(world_add=[placed])
        self.dynamic.add(placed['id'])

    def scene_id(self, dump=False):
        req = GetPlanningScene.Request()
        c = PlanningSceneComponents
        # TRANSFORMS is left out: on real/URSim controllers it contains the driver's live `tool0_controller`
        # TCP frame, which changes with every motion. Collision objects are
        # stored in the planning frame when inserted, so those TFs do not change collision geometry.
        req.components.components = (c.WORLD_OBJECT_GEOMETRY | c.ROBOT_STATE_ATTACHED_OBJECTS |
                                      c.ALLOWED_COLLISION_MATRIX | c.LINK_PADDING_AND_SCALING | c.OCTOMAP)
        scene = self.service(self.get_scene, req).scene
        # Joint positions change during motion; attached geometry remains part of the fingerprint.
        scene.robot_state.joint_state = JointState()
        scene.robot_state.multi_dof_joint_state.header.stamp.sec = 0
        # Attached poses are re-derived through the current link transform: 1e-16 noise that depends on the
        # joint state at attach time. Round geometry to 1 nm (and fold -0.0) so equal scenes hash equally.
        r = lambda v: round(float(v), 9)+0.
        def poses(items):
            for pose in items:
                for v in (pose.position, pose.orientation):
                    for k in ('x', 'y', 'z', 'w') if v is pose.orientation else ('x', 'y', 'z'):
                        setattr(v, k, r(getattr(v, k)))
        def clean(obj):
            obj.header.stamp.sec = obj.header.stamp.nanosec = 0
            poses([obj.pose, *obj.primitive_poses, *obj.mesh_poses, *obj.plane_poses, *obj.subframe_poses])
            for primitive in obj.primitives:
                primitive.dimensions = [r(v) for v in primitive.dimensions]
        for obj in scene.world.collision_objects:
            clean(obj)
        for obj in scene.robot_state.attached_collision_objects:
            clean(obj.object)
        scene.fixed_frame_transforms = []
        if dump:
            from rosidl_runtime_py import message_to_ordereddict
            return message_to_ordereddict(scene)
        return hashlib.sha256(serialize_message(scene)).hexdigest()

    def action(self, client, goal, timeout, guard):
        if not client.wait_for_server(timeout_sec=5.):
            raise RuntimeError('MoveIt action unavailable')
        guard()
        with self.goal_lock:
            guard()
            generation = self.generation
            future = client.send_goal_async(goal)
        def accepted(f):
            handle = f.result()
            if handle is not None and handle.accepted:
                with self.goal_lock:
                    if generation != self.generation:
                        handle.cancel_goal_async()
                        self.execution_event.publish(String(data='stop'))
                    else:
                        self.goals.append(handle)
        future.add_done_callback(accepted)
        result_future = None
        handle = None
        try:
            handle = self.wait(future, 10, guard)
            if not handle.accepted:
                raise RuntimeError('MoveIt rejected action')
            result_future = handle.get_result_async()
            wrapped = self.wait(result_future, timeout, guard)
            if wrapped.status != 4 or wrapped.result.error_code.val != 1:
                code = wrapped.result.error_code
                raise RuntimeError(f'MoveIt failed: {code.val}' + (f' ({code.message})' if code.message else ''))
            return wrapped.result
        except Exception as error:
            self.stop()  # Also cancels a goal accepted after the request timed out.
            # Do not allow another operation to overlap the previous action's teardown.
            # Cancellation acknowledgement alone is not a terminal action result.
            try:
                if handle is None:
                    handle = self.wait(future, 10.)
                if handle.accepted:
                    handle.cancel_goal_async()
                    self.execution_event.publish(String(data='stop'))
                    self.wait(result_future or handle.get_result_async(), 10.)
            except Exception as teardown:
                # Keep the original cause (STOP, lease, timeout) visible to the panel.
                raise RuntimeError(f'{error}; action teardown not confirmed: {teardown}') from error
            raise
        finally:
            if handle is not None and (not handle.accepted or (result_future is not None and result_future.done())):
                with self.goal_lock:
                    if handle in self.goals:
                        self.goals.remove(handle)

    def plan(self, target, start, guard):
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name, request.pipeline_id, request.planner_id = 'ur_manipulator', 'ompl', 'RRTConnect'
        request.allowed_planning_time, request.num_planning_attempts = 10., 3
        request.max_velocity_scaling_factor = request.max_acceleration_scaling_factor = self.free_motion_scale
        request.start_state.is_diff = True
        request.start_state.joint_state.name = JOINTS
        request.start_state.joint_state.position = start['joints_rad']
        constraints = Constraints()
        for name, q in zip(JOINTS, target):
            c = JointConstraint()
            c.joint_name, c.position, c.weight = name, float(q), 1.
            c.tolerance_above = c.tolerance_below = .0001
            constraints.joint_constraints.append(c)
        request.goal_constraints = [constraints]
        goal.planning_options.plan_only = True
        result = self.action(self.move, goal, 40., guard)
        out = self.trajectory_result(result.planned_trajectory, start['joints_rad'])
        display = DisplayTrajectory()
        display.trajectory_start, display.trajectory = result.trajectory_start, [result.planned_trajectory]
        self.display.publish(display)
        return out

    @staticmethod
    def pose_msg(t):
        t = np.asarray(t, float)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, t[:3, 3])
        q = quaternion_xyzw(t[:3, :3])
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, q)
        return pose

    @staticmethod
    def start_msg(joints):
        state = RobotState()
        state.is_diff = True
        state.joint_state.name = JOINTS
        state.joint_state.position = list(map(float, joints))
        return state

    def ik(self, t_base_tool0, seed, guard):
        request = GetPositionIK.Request()
        r = request.ik_request
        r.group_name, r.ik_link_name, r.avoid_collisions = 'ur_manipulator', 'tool0', True
        r.robot_state = self.start_msg(seed)
        r.pose_stamped.header.frame_id = 'base'
        r.pose_stamped.pose = self.pose_msg(t_base_tool0)
        r.timeout.sec = 1
        guard()
        response = self.service(self.ik_client, request)
        if response.error_code.val != 1:
            raise RuntimeError(f'No collision-free IK solution (MoveIt {response.error_code.val})')
        names = list(response.solution.joint_state.name)
        return [response.solution.joint_state.position[names.index(n)] for n in JOINTS]

    def trajectory_result(self, trajectory, start):
        joint = trajectory.joint_trajectory
        if not joint.points or set(joint.joint_names) != set(JOINTS):
            raise RuntimeError('Empty or wrong-joint trajectory')
        indices = [joint.joint_names.index(n) for n in JOINTS]
        positions = [[p.positions[i] for i in indices] for p in joint.points]
        if not near(positions[0], start, .001):
            raise RuntimeError('Planner used a different start state')
        steps = np.abs(np.diff(np.asarray(positions), axis=0)) if len(positions) > 1 else np.zeros((1, 6))
        duration = joint.points[-1].time_from_start
        return {'trajectory': trajectory, 'duration': duration.sec+duration.nanosec/1e9,
                'joint_names': list(joint.joint_names), 'start_joints': list(start),
                'max_joint_step_rad': float(steps.max()),
                'trajectory_points': [{'positions':list(p.positions), 'velocities':list(p.velocities),
                                       'accelerations':list(p.accelerations),
                                       'time_seconds':p.time_from_start.sec+p.time_from_start.nanosec/1e9}
                                      for p in joint.points],
                'end_joints': positions[-1]}

    def cartesian(self, start, poses, guard, max_step=.002, max_joint_step=.05):
        request = GetCartesianPath.Request()
        request.header.frame_id = 'base'
        request.start_state = self.start_msg(start)
        request.group_name, request.link_name = 'ur_manipulator', 'tool0'
        request.waypoints = [self.pose_msg(t) for t in poses]
        request.max_step, request.jump_threshold, request.avoid_collisions = max_step, 0., True
        request.max_velocity_scaling_factor = request.max_acceleration_scaling_factor = PRECISE_SCALE
        guard()
        response = self.service(self.cartesian_client, request)
        if response.error_code.val != 1 or response.fraction < .9999:
            raise RuntimeError(f'Straight-line path blocked: {response.fraction*100:.1f}% '
                               f'(MoveIt {response.error_code.val})')
        result = self.trajectory_result(response.solution, start)
        # jump_threshold is disabled; reject joint-space jumps ourselves (2 mm Cartesian steps).
        if result['max_joint_step_rad'] > max_joint_step:
            raise RuntimeError(f"Joint jump {result['max_joint_step_rad']:.3f} rad in straight-line path")
        return result

    def validate(self, plan, guard):
        """Re-check every trajectory point against the current planning scene."""
        indices = [plan['joint_names'].index(n) for n in JOINTS]
        for point in plan['trajectory_points']:
            guard()
            request = GetStateValidity.Request()
            request.group_name = 'ur_manipulator'
            request.robot_state = self.start_msg([point['positions'][i] for i in indices])
            response = self.service(self.validity_client, request)
            if not response.valid:
                names = sorted({c.contact_body_1+'/'+c.contact_body_2 for c in response.contacts})
                raise RuntimeError('Planned segment now in collision: '+(', '.join(names[:4]) or 'invalid state'))

    def concatenate(self, plans):
        """Consecutive segments as ONE trajectory (one execution, no stop/handshake in between).
        Every segment starts where the previous one ends at rest; the first point of each later segment is dropped
        and its times are shifted. The result is re-derived (start check, joint steps) like a planned one."""
        # Times in integer nanoseconds: splitting float seconds into sec/nanosec can round nanosec to 1e9.
        ns = lambda d: int(d.sec)*1_000_000_000+int(d.nanosec)
        merged = copy.deepcopy(plans[0]['trajectory'])
        jt = merged.joint_trajectory
        offset = ns(jt.points[-1].time_from_start)
        previous = plans[0]
        for p in plans[1:]:
            src = p['trajectory'].joint_trajectory
            if list(src.joint_names) != list(jt.joint_names):
                raise RuntimeError('Joint order differs between segments')
            if not near(p['start_joints'], previous['end_joints'], .001):
                raise RuntimeError('Segments do not join')
            for point in src.points[1:]:
                q = copy.deepcopy(point)
                q.time_from_start.sec, q.time_from_start.nanosec = divmod(ns(point.time_from_start)+offset,
                                                                          1_000_000_000)
                jt.points.append(q)
            offset += ns(src.points[-1].time_from_start)
            previous = p
        return self.trajectory_result(merged, plans[0]['start_joints'])

    def display_all(self, plans):
        display = DisplayTrajectory()
        display.trajectory_start = self.start_msg(plans[0]['start_joints'])
        display.trajectory = [p['trajectory'] for p in plans]
        self.display.publish(display)

    def execute(self, plan, monitor):
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = plan['trajectory']
        goal.controller_names = ['joint_trajectory_controller' if self.hardware == 'mock'
                                 else 'scaled_joint_trajectory_controller']
        self.action(self.execution, goal, max(10., plan['duration']*2+5), monitor)

    def stop(self):
        # MoveIt 2.12 ExecuteTrajectory's cancel callback only accepts cancellation;
        # the execution manager's stop event actually cancels controller execution.
        self.execution_event.publish(String(data='stop'))
        with self.goal_lock:
            self.generation += 1
            for goal in self.goals:
                goal.cancel_goal_async()
            self.goals.clear()

    def close(self):
        self.stop()
        self.executor.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()
        self.thread.join(timeout=3)
