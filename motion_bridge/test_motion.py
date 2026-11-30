import json
import math
import threading
import time
import unittest
from unittest import mock
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer

from config import PRECISE_SCALE, Settings
import executor
from server import handler
import service as service_module
from service import MotionService


class FakeAdapter:
    hardware = 'mock'
    def __init__(self):
        self.q = [0.]*6
        self.scene = 'a'
        self.stopped = False
        self.sample = 0
        self.executions = 0
        self.fail_plan = False
        self.long = False
        self.age = 0

    def robot_state(self):
        self.sample += 1
        return {'sample_id':self.sample, 'joints_rad':self.q.copy(), 'stationary':True, 'age_seconds':self.age}

    def scene_id(self):
        return self.scene

    def clear_carried(self):
        self.cleared = True

    def plan(self, target, start, guard):
        guard()
        if self.fail_plan:
            raise RuntimeError('No collision-free solution')
        self.planned_target = list(target)
        return {'end_joints':list(target), 'duration':1.}

    def execute(self, plan, monitor):
        self.executions += 1
        if self.long:
            while True:
                monitor()
                time.sleep(.01)
        monitor()
        self.q = plan['end_joints'].copy()

    def stop(self):
        self.stopped = True


def wait(service, polling=True):
    deadline = time.monotonic()+3
    while service.busy():
        if polling:
            service.status()
        if time.monotonic() > deadline:
            raise AssertionError('Worker did not complete')
        time.sleep(.01)
    return service.status()


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.adapter = FakeAdapter()
        self.service = MotionService(self.adapter, [.2]*6, lease_seconds=.15)
        self.service.set_mode('moveit')

    def plan(self):
        self.service.plan()
        result = wait(self.service)
        self.assertEqual(result['state'], 'planned')
        return result['plan_id']

    def test_plan_never_executes_and_confirmation_single_use(self):
        plan_id = self.plan()
        self.assertEqual(self.adapter.executions, 0)
        with self.assertRaises(ValueError):
            self.service.execute(plan_id)
        with self.assertRaises(ValueError):
            self.service.execute('wrong', True)
        self.service.execute(plan_id, True)
        self.assertEqual(wait(self.service)['state'], 'completed')
        with self.assertRaises(ValueError):
            self.service.execute(plan_id, True)

    def test_stale_start_scene_and_time_never_execute(self):
        for change in ('start', 'scene', 'time', 'age'):
            self.setUp()
            plan_id = self.plan()
            if change == 'start': self.adapter.q[2] += .1
            if change == 'scene': self.adapter.scene = 'changed'
            if change == 'time': self.service.plan_data['created'] -= 61
            if change == 'age': self.adapter.age = 1.
            self.service.execute(plan_id, True)
            self.assertEqual(wait(self.service)['state'], 'failed', change)
            self.assertEqual(self.adapter.executions, 0)

    def test_real_hardware_requires_running_robot_program(self):
        # External Control has ended: planning and execution are refused with the cause, not a bare MoveIt code.
        self.adapter.hardware = 'real'
        self.adapter.program = None
        self.adapter.program_running = lambda: self.adapter.program
        for value in (None, False):
            self.adapter.program = value
            self.service.plan()
            result = wait(self.service)
            self.assertEqual(result['state'], 'failed')
            self.assertIn('panel/lab.sh bridge resend', result['error'])
            self.assertIs(result['robot_program_running'], value)
        self.adapter.program = True
        plan_id = self.plan()
        self.adapter.program = False  # dropped after planning
        self.service.execute(plan_id, True)
        self.assertIn('External Control', wait(self.service)['error'])
        self.assertEqual(self.adapter.executions, 0)

    def test_program_drop_during_execution_stops_with_cause(self):
        self.adapter.hardware = 'ursim'
        self.adapter.program = True
        self.adapter.program_running = lambda: self.adapter.program
        plan_id = self.plan()
        self.adapter.long = True
        self.service.execute(plan_id, True)
        time.sleep(.05)
        self.service.status()
        self.adapter.program = False
        result = wait(self.service)
        self.assertEqual(result['state'], 'failed')
        self.assertIn('External Control', result['error'])
        self.assertTrue(self.adapter.stopped)

    def test_mock_hardware_ignores_program_state(self):
        self.assertIsNone(self.service.status()['robot_program_running'])
        self.service.execute(self.plan(), True)
        self.assertEqual(wait(self.service)['state'], 'completed')

    def test_unreachable_has_no_fallback(self):
        self.adapter.fail_plan = True
        self.service.plan()
        self.assertEqual(wait(self.service)['state'], 'failed')
        self.assertEqual(self.adapter.executions, 0)

    def test_zero_duration_requires_target_and_fresh_readback(self):
        self.adapter.plan = lambda target, start, guard: {'end_joints':target, 'duration':0.}
        self.service.plan()
        self.assertEqual(wait(self.service)['state'], 'failed')
        self.adapter.q = self.service.target.copy()
        plan_id = self.plan()
        self.service.execute(plan_id, True)
        self.assertEqual(wait(self.service)['state'], 'completed')
        self.assertEqual(self.adapter.executions, 0)

    def test_stop_and_connection_loss_cancel(self):
        # STOP -> cancelled; a lost panel (no status poll within the lease) -> failed with that cause.
        for stop in (True, False):
            self.setUp()
            plan_id = self.plan()
            self.adapter.long = True
            self.service.execute(plan_id, True)
            time.sleep(.02)
            with self.assertRaises(ValueError): self.service.set_mode('direct')
            if stop: self.service.stop()
            result = wait(self.service, polling=stop)
            if stop:
                self.assertEqual(result['state'], 'cancelled', result['error'])
                self.assertIn('STOP requested', result['error'])
            else:
                self.assertEqual(result['state'], 'failed')
                self.assertIn('poll lease expired', result['error'])
            self.assertTrue(self.adapter.stopped)

    def test_all_six_joints_required_after_success(self):
        # The execution reports success but wrist 3 stops 0.01 rad short: the fresh six-joint readback must fail
        # (a fast clock instead of waiting the 10 s readback deadline). A stale state fails as well.
        for stale in (False, True):
            self.setUp()
            self.service.lease_seconds = 1e6
            def execute(plan, monitor):
                self.adapter.q = [.2]*5+[.21]
                self.adapter.age = 2 if stale else 0
            self.adapter.execute = execute
            real = time.monotonic
            fast = mock.Mock(monotonic=lambda: real()*50, sleep=time.sleep)
            with mock.patch.object(executor, 'time', fast), mock.patch.object(service_module, 'time', fast):
                plan_id = self.plan()
                self.service.execute(plan_id, True)
                result = wait(self.service)
            self.assertEqual(result['state'], 'failed')
            self.assertIn('stale' if stale else 'Six-joint target readback failed', result['error'])

    def test_camera_goal_unwrapped_to_start(self):
        # The saved view is planned to the 2pi-equivalent of every joint nearest the start state (wrist 1 here),
        # never one turn away; the readback checks that goal.
        self.adapter.q = [0., 0., 0., -2*math.pi+.3, 0., 0.]
        plan_id = self.plan()
        self.assertAlmostEqual(self.adapter.planned_target[3], .2-2*math.pi)
        self.assertEqual(self.adapter.planned_target[:3], [.2]*3)
        self.service.execute(plan_id, True)
        self.assertEqual(wait(self.service)['state'], 'completed')
        # Near the other end the only equivalent inside the soft limits (±(2pi - 0.15)) is a full turn away: the
        # sweep guard refuses it instead of winding wrist 1 back by 5.8 rad.
        self.adapter.q = [0., 0., 0., 2*math.pi-.3, 0., 0.]
        self.service.plan()
        result = wait(self.service)
        self.assertEqual(result['state'], 'failed')
        self.assertIn('wrist_1_joint would travel 5.78 rad', result['error'])

    def test_camera_long_sweep_and_wound_pan_refused(self):
        # A planned path whose pan detours more than MAX_PAN_TRAVEL_RAD (max - min over the points) is refused.
        def plan(target, start, guard):
            pts = [start['joints_rad'], [3.]+start['joints_rad'][1:], list(target)]
            return {'end_joints': list(target), 'duration': 1., 'start_joints': start['joints_rad'],
                    'trajectory_points': [{'positions': q} for q in pts]}
        self.adapter.plan = plan
        self.service.plan()
        result = wait(self.service)
        self.assertEqual(result['state'], 'failed')
        self.assertIn('Joint sweep refused: shoulder_pan_joint would travel 3.00 rad', result['error'])
        # A start with the pan wound outside the working window is refused with the cause.
        del self.adapter.plan
        self.adapter.q = [4.847]+[0.]*5
        self.service.plan()
        result = wait(self.service)
        self.assertEqual(result['state'], 'failed')
        self.assertIn('Shoulder pan is at 4.847 rad', result['error'])
        self.assertEqual(self.adapter.executions, 0)

    def test_status_reports_configured_scales(self):
        status = self.service.status()
        self.assertEqual(status['velocity_scale'], PRECISE_SCALE)     # default: joint-space moves as slow as precise
        self.assertEqual(status['precise_motion_scale'], .05)
        self.assertIsNone(status['held_piece'])
        faster = MotionService(self.adapter, [.2]*6, settings=Settings(free_motion_scale=.15)).status()
        self.assertEqual((faster['velocity_scale'], faster['acceleration_scale'], faster['free_motion_scale']),
                         (.15, .15, .15))
        self.assertEqual(faster['precise_motion_scale'], .05)

    def test_direct_mode_cannot_plan(self):
        self.service.set_mode('direct')
        with self.assertRaises(RuntimeError): self.service.plan()
        operation = self.service.begin_direct()
        with self.assertRaises(ValueError): self.service.set_mode('moveit')
        with self.assertRaises(RuntimeError): self.service.begin_direct()
        self.service.end_direct(operation['operation_id'])
        self.service.set_mode('moveit')
        with self.assertRaises(RuntimeError): self.service.begin_direct()

    def test_http_authentication_and_mode(self):
        token = 'test-only-long-token-12345678'
        server = ThreadingHTTPServer(('127.0.0.1',0), handler(self.service,token))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        url = f'http://127.0.0.1:{server.server_port}'
        try:
            with self.assertRaises(HTTPError): urlopen(url+'/status')
            req = Request(url+'/mode', data=b'{"mode":"direct"}', headers={'Authorization':'Bearer '+token})
            with urlopen(req) as response:
                self.assertEqual(json.load(response)['mode'], 'direct')
            req = Request(url+'/stop', data=b'{}', headers={'Authorization':'Bearer '+token,'Origin':'http://example.com'})
            with self.assertRaises(HTTPError): urlopen(req)
            # /clear-attached: same authentication as every POST; returns the status with no held piece.
            with self.assertRaises(HTTPError): urlopen(Request(url+'/clear-attached', data=b'{}'))
            self.assertFalse(getattr(self.adapter, 'cleared', False))
            req = Request(url+'/clear-attached', data=b'{}', headers={'Authorization':'Bearer '+token})
            with urlopen(req) as response:
                self.assertIsNone(json.load(response)['held_piece'])
            self.assertTrue(self.adapter.cleared)
        finally:
            server.shutdown()
            server.server_close()
            worker.join()


if __name__ == '__main__':
    unittest.main()
