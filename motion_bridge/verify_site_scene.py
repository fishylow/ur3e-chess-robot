"""Site-scene check on MOCK HARDWARE ONLY with a site_scene.py scene: camera view, sparse e2→e4 and back, full start
position refused.

Run inside the mock container started with SCENE_FILE pointing to a site_scene.py output whose wrist-3 range
contains the mock start (wrist 3 = 0) and the camera target:
    docker compose exec motion bash -c 'source /opt/ros/jazzy/setup.bash && python3 verify_site_scene.py'
Checks that MoveIt accepts the generated objects (table, board, pieces, pedestal, walls, tool boxes, fingers), that
the stock-finger sparse move plans and executes, and that the full start position is refused.
"""
import json
import os
import sys

from verify_ros import request, settle, wait

START = [f+r for r in '1278' for f in 'abcdefgh']


def main():
    scene = json.load(open(os.environ['SCENE_FILE']))
    board = scene['board_touch']['T_base_board']
    status = request('/status')
    assert status['hardware'] == 'mock', 'NEVER run verification on real hardware'
    request('/mode', {'mode': 'moveit'})
    out = {'scene': scene['measurement_id'], 'steps': []}

    def step(name, path, body, expect):
        settle()
        request(path, body)
        result = wait()
        if result['state'] == 'planned' and expect == 'completed':
            request('/execute', {'plan_id': result['plan_id'], 'confirmed': True})
            result = wait()
        out['steps'].append({'step': name, 'state': result['state'], 'error': result['error']})
        assert result['state'] == expect, (name, result)
        return result

    step('camera_view', '/plan-camera', {}, 'completed')
    sparse = ['d2', 'e2', 'f2']
    step('e2e4_sparse', '/plan-move', {'move': {'from': 'e2', 'to': 'e4'}, 'occupied': sparse,
                                       'T_base_board': board, 'grasp': 'axis'}, 'completed')
    step('e4e2_back', '/plan-move', {'move': {'from': 'e4', 'to': 'e2'}, 'occupied': ['d2', 'e4', 'f2'],
                                     'T_base_board': board, 'grasp': 'axis'}, 'completed')
    result = step('start_position_refused', '/plan-move', {'move': {'from': 'e2', 'to': 'e4'}, 'occupied': START,
                                                           'T_base_board': board, 'grasp': 'axis'}, 'failed')
    assert 'finger gap' in result['error'], result
    out['final'] = request('/joint-state')
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except AssertionError as error:
        print('FAILED', error, flush=True)
        sys.exit(1)
