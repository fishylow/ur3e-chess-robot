"""Collision and stale-scene regression using real MoveIt services, MOCK ONLY.

Run inside a fresh mock bridge container (the robot must start away from the camera view), e.g. after verify_ros.py:
    docker compose exec motion bash -c 'source /opt/ros/jazzy/setup.bash && python3 verify_ros_scene.py'
"""
import json

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import CollisionObject
from moveit_msgs.srv import ApplyPlanningScene, GetPositionFK, GetStateValidity

from trajectory import JOINTS
from verify_ros import request, wait


def main():
    assert request('/status')['hardware'] == 'mock', 'MOCK HARDWARE ONLY'
    request('/mode', {'mode':'moveit'})
    rclpy.init()
    node = Node('verify_ros_scene')
    apply = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
    fk = node.create_client(GetPositionFK, '/compute_fk')
    validity = node.create_client(GetStateValidity, '/check_state_validity')
    applied = set()
    def call(client, req):
        assert client.wait_for_service(timeout_sec=5.)
        future = client.call_async(req)
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.)
        assert future.done()
        return future.result()
    def box(name, centre=None, size=.05):
        if centre is None and name not in applied:
            return
        obj = CollisionObject()
        obj.id, obj.header.frame_id = name, 'base'
        obj.operation = CollisionObject.REMOVE if centre is None else CollisionObject.ADD
        if centre is not None:
            solid = SolidPrimitive()
            solid.type, solid.dimensions = SolidPrimitive.BOX, [float(size)]*3
            pose = Pose()
            pose.orientation.w = 1.
            pose.position.x, pose.position.y, pose.position.z = map(float, centre)
            obj.primitives, obj.primitive_poses = [solid], [pose]
        req = ApplyPlanningScene.Request()
        req.scene.is_diff = True
        req.scene.robot_state.is_diff = True
        req.scene.world.collision_objects = [obj]
        assert call(apply, req).success
        if centre is None:
            applied.discard(name)
        else:
            applied.add(name)
    def state(req, q):
        req.robot_state.is_diff = True
        req.robot_state.joint_state.name = JOINTS
        req.robot_state.joint_state.position = list(map(float,q))
        return req
    def valid(q):
        req = state(GetStateValidity.Request(), q)
        req.group_name = 'ur_manipulator'
        return call(validity, req).valid
    def position(q):
        req = state(GetPositionFK.Request(),q)
        req.fk_link_names = ['wrist_3_link']
        req.header.frame_id = 'base'
        answer = call(fk,req)
        assert answer.error_code.val == 1
        p = answer.pose_stamped[0].pose.position
        return [p.x,p.y,p.z]
    def plan():
        request('/plan-camera', {})
        return wait()
    def ordered_points(snapshot):
        indices = [snapshot['joint_names'].index(n) for n in JOINTS]
        return np.array([[p['positions'][i] for i in indices] for p in snapshot['trajectory_points']])
    results = {}
    try:
        first = plan()
        assert first['state'] == 'planned', first
        assert first['duration_seconds'] > 0, 'Start away from the camera pose: fresh mock container, before verify_ros.py'
        snapshot = request('/plan')
        points = ordered_points(snapshot)
        start, target = snapshot['start'], snapshot['end_joints']
        found = False
        for fraction in (.5,.35,.65,.2,.8):
            q = points[int((len(points)-1)*fraction)]
            centre = position(q)
            box('regression_obstacle',centre,.04)
            if not valid(start) or not valid(target) or valid(q):
                box('regression_obstacle')
                continue
            route = plan()
            if route['state'] != 'planned':
                box('regression_obstacle')
                continue
            detour = request('/plan')
            detour_points = ordered_points(detour)
            # Independent state-validity service at every planned trajectory sample.
            assert all(valid(p) for p in detour_points)
            found = True
            results['obstacle_avoidance'] = {'obstacle_centre_m':centre, 'cube_side_m':.04,
                'old_path_collides':True, 'new_path_valid_samples':len(detour_points),
                'new_plan':detour}
            break
        assert found, 'No verified detour found in the test scene'
        box('regression_change',[2.,2.,2.])
        request('/execute',{'plan_id':route['plan_id'],'confirmed':True})
        stale = wait()
        assert stale['state'] == 'failed' and 'scene changed' in stale['error'], stale
        np.testing.assert_allclose(request('/joint-state')['joints_rad'],start,atol=.0001)
        results['stale_scene'] = stale
        box('regression_obstacle')
        box('regression_change')
        box('regression_blocked_goal',position(target),.08)
        assert valid(start) and not valid(target)
        blocked = plan()
        assert blocked['state'] == 'failed', blocked
        np.testing.assert_allclose(request('/joint-state')['joints_rad'],start,atol=.0001)
        results['unreachable_goal'] = blocked
        print(json.dumps({'collision_checks':results}),flush=True)
    finally:
        for name in ('regression_obstacle','regression_change','regression_blocked_goal'):
            box(name)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
