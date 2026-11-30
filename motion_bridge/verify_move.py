"""Piece-move integration check against real MoveIt: MOCK HARDWARE OR URSIM ONLY.

Synthetic board in reach of the UR3e; the gripper geometry comes from the loaded scene file.
Stock RG2-FT fingers (scene.mock.json, datasheet estimate):
  1. start position e2→e4 rejected for face grips and for 45° edge grips;
  2. sparse position d2, e2, f2: e2→e4 and back with face grips;
  3. sparse position c2, e2, g2: e2→e4 and back with 45° edge grips;
  4. STOP during the transfer: cancelled with the piece still attached, the next move refused until
     /clear-attached; URSim only: 5. missed grasp, 6. edge-gripped piece turning flat.
Printed extension (scene.mock.insert.json): start position e2→e4 and back (face grip), g1→f3 and back (45°).
The 45° grips are edge grips only with axis-aligned pieces: the script refuses to run with PIECE_YAW_DEG=45.
The planning scene is read directly from MoveIt after every step. Run inside the bridge container:
    docker compose exec motion bash -c 'source /opt/ros/jazzy/setup.bash && python3 verify_move.py'
URSim steps 5–6 need a fake compute box with a test_set_object(width_mm) call at FAKE_BOX_URL.
"""
import json
import math
import os
import time
from xmlrpc.client import ServerProxy

import rclpy
from rclpy.node import Node
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import GetPlanningScene

from config import Settings
from verify_ros import request, wait

BOARD = [[1, 0, 0, -0.18], [0, 1, 0, -0.42], [0, 0, 1, -0.115], [0, 0, 0, 1]]
START = [f+r for r in '1278' for f in 'abcdefgh']


def scene_ids(node, client):
    req = GetPlanningScene.Request()
    req.components.components = (PlanningSceneComponents.WORLD_OBJECT_NAMES |
                                  PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future, timeout_sec=5.)
    scene = future.result().scene
    return (sorted(o.id for o in scene.world.collision_objects),
            sorted(a.object.id for a in scene.robot_state.attached_collision_objects))


def settle():
    deadline = time.monotonic()+10
    while time.monotonic() < deadline:
        state = request('/joint-state')
        if state['stationary']:
            return state
        time.sleep(.1)
    raise RuntimeError('Robot did not settle')


def plan(move, occupied, grasp='axis'):
    request('/plan-move', {'move': move, 'occupied': occupied, 'T_base_board': BOARD, 'grasp': grasp})
    return wait()


def after(occupied, move):
    return sorted(set(occupied)-{move['from']} | {move['to']})


def main():
    status = request('/status')
    hardware = status['hardware']
    assert hardware in ('mock', 'ursim'), 'NEVER run verification on real hardware'
    assert Settings.from_env().piece_yaw_deg == 0, 'Edge-grip steps assume axis-aligned pieces: run with PIECE_YAW_DEG=0'
    assert status['gripper'] in ('simulated', 'robot_secondary_program'), status
    insert = status['gripper_model']['finger_body']
    request('/mode', {'mode': 'moveit'})
    rclpy.init()
    node = Node('verify_move')
    client = node.create_client(GetPlanningScene, '/get_planning_scene')
    assert client.wait_for_service(timeout_sec=10.)
    out = {'hardware': hardware, 'gripper': status['gripper'], 'gripper_model': status['gripper_model'],
           'board': BOARD, 'steps': []}
    box = ServerProxy(os.environ.get('FAKE_BOX_URL', 'http://127.0.0.1:41414')) if hardware == 'ursim' else None
    offset = status['gripper_model']['width_offset_mm']

    def record(name, result, **extra):
        world, attached = scene_ids(node, client)
        entry = dict({'step': name, 'state': result['state'], 'error': result['error'],
                      'progress': result.get('progress'), 'world': world, 'attached': attached}, **extra)
        out['steps'].append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        return entry

    def move_ok(move, occupied, grasp='axis', grip_mm=None):
        before = settle()
        result = plan(move, occupied, grasp)
        moved = max(abs(a-b) for a, b in zip(before['joints_rad'], settle()['joints_rad']))
        assert result['state'] == 'planned', result
        snapshot = request('/plan')
        segments = [{'name': s['name'], 'type': s['type'], 'duration': s['duration'],
                     'points': len(s.get('trajectory_points', []))} for s in snapshot['segments']]
        tag = f"{move['from']}{move['to']}_{grasp}"
        e = record('plan_'+tag, result, grasp=snapshot['grasp'], segments=segments,
                   joint_change_during_planning_rad=moved)
        assert moved < 1e-4
        assert 'piece_'+move['from'] in e['world'] and 'carried_piece' not in e['attached']
        request('/execute', {'plan_id': result['plan_id'], 'confirmed': True})
        result = wait()
        final = settle()
        error = max(abs(a-b) for a, b in zip(final['joints_rad'], snapshot['segments'][-1]['end_joints']))
        grips = [{k: r[k] for k in ('segment', 'before', 'after', 'seconds')}
                 for r in (result.get('move_result') or {}).get('completed_segments', []) if 'after' in r]
        e = record('execute_'+tag, result, final_joint_error_rad=error, gripper=grips)
        assert result['state'] == 'completed', result
        assert 'piece_'+move['to'] in e['world'] and 'piece_'+move['from'] not in e['world']
        assert 'carried_piece' not in e['attached'] and error <= .002
        if grip_mm is not None:
            closed = [g['after']['width_mm'] for g in grips if g['segment'] == 'close'][0]
            assert abs(closed-grip_mm) < .05, (closed, grip_mm)
        return snapshot

    settle()
    out['gripper_state_read_only'] = request('/gripper')
    print(json.dumps({'gripper_state_read_only': out['gripper_state_read_only']}), flush=True)
    # Realistic start: the saved camera view above the board (the panel workflow starts there).
    request('/plan-camera', {})
    result = wait()
    assert result['state'] == 'planned', result
    request('/execute', {'plan_id': result['plan_id'], 'confirmed': True})
    result = wait()
    record('camera_view_start', result)
    assert result['state'] == 'completed', result
    settle()
    diagonal = 25*math.sqrt(2)

    if insert:
        for move, grasp, grip in (({'from': 'e2', 'to': 'e4'}, 'axis', 25.), ({'from': 'g1', 'to': 'f3'}, 'diagonal', diagonal)):
            occupied = START
            move_ok(move, occupied, grasp, grip+offset)
            back = {'from': move['to'], 'to': move['from']}
            move_ok(back, after(occupied, move), grasp, grip+offset)
        print('SUMMARY '+json.dumps(out, ensure_ascii=False), flush=True)
        return

    # 1. Stock fingers, full start position: no face grip and no edge grip.
    for grasp in ('axis', 'diagonal'):
        result = plan({'from': 'e2', 'to': 'e4'}, START, grasp)
        record('start_position_rejected_'+grasp, result)
        assert result['state'] == 'failed' and 'No collision-free grasp direction' in result['error'], result
    # 2. Face grips in a sparse position.
    for move, occupied in (({'from': 'e2', 'to': 'e4'}, ['d2', 'e2', 'f2']), ({'from': 'e4', 'to': 'e2'}, ['d2', 'e4', 'f2'])):
        move_ok(move, occupied, 'axis', 25.)
    # 3. Edge grips (45°): all four side neighbours free.
    if box:
        box.test_set_object(diagonal)
    for move, occupied in (({'from': 'e2', 'to': 'e4'}, ['c2', 'e2', 'g2']), ({'from': 'e4', 'to': 'e2'}, ['c2', 'e4', 'g2'])):
        snapshot = move_ok(move, occupied, 'diagonal', diagonal)
        assert snapshot['grasp']['edge_grip'], snapshot['grasp']
    if box:
        box.test_set_object(25.)

    # 4. STOP during the transfer of a new move (lift, transfer and descend_place run as one merged segment).
    settle()
    result = plan({'from': 'e2', 'to': 'e4'}, ['d2', 'e2', 'f2'])
    assert result['state'] == 'planned', result
    request('/execute', {'plan_id': result['plan_id'], 'confirmed': True})
    deadline = time.monotonic()+120
    s = request('/status')
    while s['state'] == 'executing' and time.monotonic() < deadline:
        if 'transfer' in ((s.get('progress') or {}).get('segment') or '').split('+'):
            break
        time.sleep(.2)
        s = request('/status')
    assert 'transfer' in s['progress']['segment'].split('+') and s['state'] == 'executing', s
    time.sleep(1.)
    request('/stop', {})
    result = wait()
    e = record('stop_during_transfer', result)
    assert result['state'] == 'cancelled', result
    assert 'carried_piece' in e['attached'] and result['held_piece']['piece_id'] == 'piece_e2', (e, result)
    try:
        request('/plan-move', {'move': {'from': 'e2', 'to': 'e4'}, 'occupied': ['d2', 'e2', 'f2'],
                               'T_base_board': BOARD})
        raise AssertionError('/plan-move accepted while a piece is held')
    except RuntimeError as error:
        assert 'Piece still held' in str(error), error
    cleared = request('/clear-attached', {})
    e = record('clear_attached', cleared)
    assert cleared['held_piece'] is None and 'carried_piece' not in e['attached'], (e, cleared)
    settle()

    if box:
        # 5. Missed grasp: the fake compute box holds no part.
        box.test_set_object(-1.)
        result = plan({'from': 'e2', 'to': 'e3'}, ['d2', 'e2', 'f2'])
        assert result['state'] == 'planned', result
        request('/execute', {'plan_id': result['plan_id'], 'confirmed': True})
        result = wait()
        record('missed_grasp', result)
        assert result['state'] == 'failed' and 'Grasp check failed' in result['error'], result
        assert result['progress']['segment'] == 'close', result
        # 6. Edge grip, but the piece turns flat between the fingers (reads as the face width).
        box.test_set_object(25.)
        settle()
        result = plan({'from': 'e2', 'to': 'e3'}, ['c2', 'e2', 'g2'], 'diagonal')
        assert result['state'] == 'planned', result
        request('/execute', {'plan_id': result['plan_id'], 'confirmed': True})
        result = wait()
        record('edge_grip_piece_turned', result)
        assert result['state'] == 'failed' and 'piece turned' in result['error'], result
        assert result['progress']['segment'] == 'close', result
    print('SUMMARY '+json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
