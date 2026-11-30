"""Integration checks against actual MoveIt + official UR mock hardware only: the preview does not move the robot,
STOP, loss of the panel connection (lease), and a completed camera view with the six-joint readback.

Run inside the mock bridge container (MOTION_TOKEN is set there):
    docker compose exec motion bash -c 'source /opt/ros/jazzy/setup.bash && python3 verify_ros.py'
Also provides the HTTP helpers of the other verify_*.py scripts.
"""
import json
import os
import time
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError


def request(path, body=None):
    req = Request('http://127.0.0.1:8081'+path,
                  data=None if body is None else json.dumps(body).encode(),
                  headers={'Authorization': 'Bearer '+os.environ['MOTION_TOKEN']})
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=3) as r:
            return json.load(r)
    except HTTPError as e:
        raise RuntimeError(e.read().decode()) from e


def wait():
    deadline = time.monotonic()+180
    while time.monotonic() < deadline:
        result = request('/status')
        if result['state'] not in ('executing','planning','cancelling'):
            print(json.dumps(result), flush=True)
            return result
        time.sleep(.2)
    raise RuntimeError('Integration test timeout')


def settle():
    deadline = time.monotonic()+5
    while time.monotonic()<deadline:
        state = request('/joint-state')
        if state['stationary']:
            return state
        time.sleep(.1)
    raise RuntimeError('Robot did not settle: '+str(state))


def main():
    state = request('/status')
    assert state['hardware'] == 'mock', 'NEVER run verification on real hardware'
    request('/mode', {'mode':'moveit'})
    before = settle()
    print(json.dumps({'initial_robot_state': before}), flush=True)
    request('/plan-camera', {})
    planned = wait()
    assert planned['state'] == 'planned', planned
    after = request('/joint-state')
    assert max(abs(a-b) for a,b in zip(before['joints_rad'],after['joints_rad'])) < .0001
    request('/execute', {'plan_id':planned['plan_id'], 'confirmed':True})
    time.sleep(.5)
    request('/stop', {})
    stopped = wait()
    assert stopped['state'] in ('failed','cancelled'), stopped
    settle()
    request('/plan-camera', {})
    planned = wait()
    assert planned['state'] == 'planned', planned
    request('/execute', {'plan_id':planned['plan_id'], 'confirmed':True})
    # Deliberately stop polling: server must cancel independently of this client.
    time.sleep(4.)
    disconnected = wait()
    assert disconnected['state'] == 'failed' and 'lease' in disconnected['error'], disconnected
    settle()
    request('/plan-camera', {})
    planned = wait()
    assert planned['state'] == 'planned', planned
    request('/execute', {'plan_id':planned['plan_id'], 'confirmed':True})
    completed = wait()
    assert completed['state'] == 'completed', completed
    print(json.dumps({'checks':['preview_did_not_move','stop','connection_loss','completed_six_joint_readback'],
                      'final':request('/joint-state')}), flush=True)


if __name__ == '__main__':
    main()
