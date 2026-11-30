import re
import socket
import threading
import time
import unittest

from gripper_robot import RobotGripper, FakeGripper


class FakeBox:
    """Compute-box behaviour: width moves at 100 mm/s, stops at an object."""
    def __init__(self, width=40., obj=None, fail_after=None):
        self.width, self.target, self.obj, self.t = width, width, obj, time.monotonic()
        self.fail_after, self.calls = fail_after, []

    def update(self):
        now = time.monotonic()
        step, self.t = 100*(now-self.t), now
        stop = self.obj if (self.obj is not None and self.target < self.obj <= self.width) else self.target
        self.width = max(stop, self.width-step) if self.width > stop else min(stop, self.width+step)
        return stop

    def call(self, name, args):
        self.calls.append((name, args))
        stop = self.update()
        if name == 'rg_get_width':
            return self.width
        if name == 'rg_get_busy':
            return abs(self.width-stop) > 1e-6
        if name == 'rg_get_safety_failed':
            return self.fail_after is not None and len(self.calls) > self.fail_after
        if name == 'rg_grip':
            self.target = args[1]
            return 0
        if name == 'rg_stop':
            self.target = self.width
            return 0
        raise ValueError(name)


class FakeRobot:
    """Interprets only the generated `sec` program subset and answers on the callback socket.
    `drop`: True = no program runs; a set of report kinds = those programs run but their reply is lost.
    `delay`: seconds before the reply is sent."""
    def __init__(self, box, drop=False, delay=0.):
        self.box, self.drop, self.programs, self.delay = box, drop, [], delay

    def __call__(self, program):
        self.programs.append(program)
        if self.drop is True:
            return
        assert program.startswith('sec rg_') and '\ndef ' not in program
        host, port = re.search(r'socket_open\("([^"]+)", (\d+),', program).groups()
        env = {}
        for name, method, args in re.findall(r'(\w+) = g\.(\w+)\(([^)]*)\)', program):
            values = [float(a) if '.' in a else int(a) for a in args.split(', ')]
            env[name] = self.box.call(method, values)
        head = re.search(r'"(\w+ [A-Z]+)"', program).group(1)
        if self.drop and head.split()[1] in self.drop:
            return
        names = re.findall(r'to_str\((\w+)\)', program)
        text = lambda v: ('True' if v else 'False') if isinstance(v, bool) else str(v)
        line = ' '.join([head]+[text(env[n]) for n in names])
        def reply():
            time.sleep(self.delay)
            with socket.create_connection((host, int(port)), timeout=2) as s:
                s.sendall((line+'\n').encode())
        threading.Thread(target=reply, daemon=True).start()


def gripper(robot, **kw):
    return RobotGripper('127.0.0.1', '127.0.0.1', 'http://192.0.2.20:41414', callback_port=0,
                        sender=robot, poll_seconds=.02, **kw)


class GripperTests(unittest.TestCase):
    def test_close_on_object_through_secondary_programs(self):
        box = FakeBox(40., obj=25.)
        robot = FakeRobot(box)
        g = gripper(robot)
        try:
            result = g.move(23., 10.)
        finally:
            g.close()
        self.assertAlmostEqual(result['after']['width_mm'], 25.)
        self.assertFalse(result['after']['busy'])
        self.assertEqual(result['before']['width_mm'], 40.)
        self.assertIn(('rg_grip', [0, 23.0, 10.0]), box.calls)
        self.assertTrue(all(p.startswith('sec ') for p in robot.programs))
        self.assertTrue(all('rpc_factory("xmlrpc", "http://192.0.2.20:41414")' in p for p in robot.programs))
        nonces = [re.match(r'sec rg_(\w+)\(', p).group(1) for p in robot.programs]
        self.assertEqual(len(nonces), len(set(nonces)))

    def test_missing_reply_fails(self):
        g = gripper(FakeRobot(FakeBox(), drop=True), reply_timeout=.3)
        try:
            with self.assertRaisesRegex(RuntimeError, 'No gripper reply'):
                g.state()
        finally:
            g.close()

    def test_safety_failure_stops(self):
        box = FakeBox(40., fail_after=6)
        g = gripper(FakeRobot(box))
        try:
            with self.assertRaisesRegex(RuntimeError, 'safety'):
                g.move(10., 10.)
        finally:
            g.close()
        self.assertEqual(box.calls[-1][0], 'rg_stop')

    def test_guard_stop_sends_rg_stop(self):
        box = FakeBox(40.)
        g = gripper(FakeRobot(box))
        calls = {'n': 0}
        def guard():
            calls['n'] += 1
            if calls['n'] > 2:
                raise RuntimeError('STOP requested')
        try:
            with self.assertRaisesRegex(RuntimeError, 'STOP'):
                g.move(0., 10., guard)
        finally:
            g.close()
        self.assertEqual(box.calls[-1][0], 'rg_stop')

    def test_late_reply_is_not_kept(self):
        g = gripper(FakeRobot(FakeBox(), delay=.4), reply_timeout=.2)
        try:
            with self.assertRaisesRegex(RuntimeError, 'No gripper reply'):
                g.state()
            time.sleep(.5)   # the reply arrives after the timeout
            self.assertEqual(g.replies, {})
            self.assertEqual(g.pending, set())
        finally:
            g.close()

    def test_lost_grip_reply_still_stops_the_gripper(self):
        # The grip program ran (the fingers move) but its reply was lost: the timeout must send rg_stop.
        box = FakeBox(40.)
        g = gripper(FakeRobot(box, drop={'GRIP'}), reply_timeout=.3)
        try:
            with self.assertRaisesRegex(RuntimeError, r'No gripper reply through the robot \(GRIP\)'):
                g.move(10., 10.)
        finally:
            g.close()
        self.assertEqual(box.calls[-1][0], 'rg_stop')

    def test_failed_stop_does_not_mask_the_cause(self):
        box = FakeBox(40.)
        g = gripper(FakeRobot(box, drop={'STOP'}), reply_timeout=.3)
        calls = {'n': 0}
        def guard():
            calls['n'] += 1
            if calls['n'] > 2:
                raise RuntimeError('STOP requested')
        try:
            with self.assertRaises(RuntimeError) as caught:
                g.move(0., 10., guard)
        finally:
            g.close()
        self.assertIn('STOP requested', str(caught.exception))
        self.assertIn('gripper stop after it also failed: No gripper reply through the robot (STOP)',
                      str(caught.exception))
        self.assertEqual(str(caught.exception.__cause__), 'STOP requested')

    def test_input_validation(self):
        robot = FakeRobot(FakeBox())
        g = gripper(robot)
        try:
            with self.assertRaisesRegex(ValueError, 'width'):
                g.move(120., 10.)
            with self.assertRaisesRegex(ValueError, 'force'):
                g.move(20., 80.)
        finally:
            g.close()
        self.assertEqual(robot.programs, [])
        with self.assertRaisesRegex(ValueError, 'URL'):
            RobotGripper('127.0.0.1', '127.0.0.1', 'http://a"b', callback_port=0)
        with self.assertRaisesRegex(ValueError, 'callback'):
            RobotGripper('127.0.0.1', '192.0.2.4\n', 'http://192.0.2.20:41414', callback_port=0)

    def test_fake_gripper_never_claims_hardware(self):
        f = FakeGripper(40., object_mm=25.)
        self.assertEqual(f.move(23., 10.)['after']['width_mm'], 25.)
        self.assertEqual(f.move(31., 10.)['after']['width_mm'], 31.)
        self.assertEqual(f.hardware, 'simulated')


if __name__ == '__main__':
    unittest.main()
