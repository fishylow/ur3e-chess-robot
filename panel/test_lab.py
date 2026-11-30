"""panel/lab.py without docker, robot or bridge: bridge gates, External Control watch, callback check, token, CLI."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

import lab


def answer(data, code=200):
    return lambda: (code, json.dumps(data).encode() if code == 200 else data)


class WatchProgramTests(unittest.TestCase):
    """bridge real / resend: External Control must stay up, not just connect."""

    def watch(self, values, **kwargs):
        clock = {'t': 0.}
        readings = iter(values)

        def read():
            return next(readings, values[-1])

        def sleep(seconds):
            clock['t'] += seconds
        return lab.watch_program(read, clock=lambda: clock['t'], sleep=sleep, **kwargs)

    def test_stable_program_passes(self):
        ok, message = self.watch([None, None, True])
        self.assertTrue(ok, message)

    def test_drop_after_connect_fails_with_hint(self):
        ok, message = self.watch([None, True] + [True]*15 + [False])  # ended about 4 s after connecting
        self.assertFalse(ok)
        self.assertIn('stopped after', message)
        self.assertIn('panel/lab.sh bridge resend', message)

    def test_never_connected_fails(self):
        ok, message = self.watch([None], connect_timeout=5.)
        self.assertFalse(ok)
        self.assertIn('did not start', message)


class BridgeGateTests(unittest.TestCase):
    """down/resend/restart only on an idle bridge (unknown: --force), restart in the running mode, and the robot's
    safety status checked before (re)sending External Control."""
    def setUp(self):
        self.out = io.StringIO()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(self.out))
        # Nothing here may touch docker, the robot or the real bridge.
        for name in ('compose', 'run', 'dashboard', 'watch_program'):
            stack.enter_context(patch.object(lab, name, side_effect=AssertionError(f'unexpected {name}')))

    def test_unknown_or_busy_state_is_refused(self):
        running = lambda: 'c0ffee'
        idle = answer({'state': 'completed', 'hardware': 'real'})
        self.assertEqual(lab.require_idle('bridge down', read=idle, running=running)['hardware'], 'real')
        for state in ('executing', 'planning', 'cancelling', 'direct_active'):
            with self.assertRaisesRegex(SystemExit, 'working'):
                lab.require_idle('bridge down', force=True, read=answer({'state': state}), running=running)
        for read in (answer(b'HTTP Error 401: Unauthorized', 401), answer(b'timed out', None)):
            with self.assertRaisesRegex(SystemExit, 'unknown.*bridge down --force'):
                lab.require_idle('bridge down', read=read, running=running)
            self.assertIsNone(lab.require_idle('bridge down', force=True, read=read, running=running))
        self.assertEqual(lab.bridge_state(answer(b'refused', None), lambda: '')[0], 'down')
        self.assertIsNone(lab.require_idle('bridge down', read=answer(b'refused', None), running=lambda: ''))

    def test_down_and_resend_refused_while_executing(self):
        with patch.object(lab, 'status', answer({'state': 'executing', 'hardware': 'real'})), \
             patch.object(lab, 'container_id', return_value='c0ffee'):
            with self.assertRaisesRegex(SystemExit, 'working'):
                lab.bridge('down')
            with self.assertRaisesRegex(SystemExit, 'working'):
                lab.bridge('resend', force=True)

    def test_safety_status_blocks_start_and_resend(self):
        ready = {'robotmode': 'Robotmode: RUNNING', 'is in remote control': 'true',
                 'safetystatus': 'Safetystatus: NORMAL'}
        lab.require_robot_ready(ready)
        lab.require_robot_ready(dict(ready, safetystatus='Safetystatus: REDUCED'))
        for bad in ({'safetystatus': 'Safetystatus: PROTECTIVE_STOP'},
                    {'safetystatus': 'Safetystatus: ROBOT_EMERGENCY_STOP'},
                    {'robotmode': 'Robotmode: IDLE'}, {'is in remote control': 'false'}):
            with self.assertRaisesRegex(SystemExit, 'not ready'):
                lab.require_robot_ready(dict(ready, **bad))
        stopped = dict(ready, safetystatus='Safetystatus: PROTECTIVE_STOP')
        with patch.object(lab, 'status', answer({'state': 'failed', 'hardware': 'real'})), \
             patch.object(lab, 'container_id', return_value='c0ffee'), \
             patch.object(lab, 'dashboard', return_value=stopped):
            with self.assertRaisesRegex(SystemExit, 'PROTECTIVE_STOP'):
                lab.bridge('resend')  # compose (the resend) is never reached
            with self.assertRaisesRegex(SystemExit, 'PROTECTIVE_STOP'):
                lab.bridge('real')
        with patch.object(lab, 'status', answer(b'timed out', None)), \
             patch.object(lab, 'container_id', return_value='c0ffee'), \
             patch.object(lab, 'dashboard', return_value=stopped):
            with self.assertRaisesRegex(SystemExit, 'PROTECTIVE_STOP'):
                lab.bridge('resend', force=True)  # --force skips only the bridge state, not the robot check

    def test_restart_keeps_the_running_mode(self):
        original = lab.bridge
        calls = []

        def fake(action, gripper_path='robot', force=False):
            if action == 'restart':
                return original(action, gripper_path, force)
            calls.append((action, gripper_path))
        cases = [({'state': 'idle', 'hardware': 'mock', 'gripper': 'simulated'}, [('down', 'robot'), ('mock', 'robot')]),
                 ({'state': 'completed', 'hardware': 'real', 'gripper': 'robot_secondary_program'},
                  [('down', 'robot'), ('real', 'robot')]),
                 ({'state': 'failed', 'hardware': 'real', 'gripper': 'direct_xmlrpc'},
                  [('down', 'direct'), ('real', 'direct')])]
        for data, expected in cases:
            calls.clear()
            with patch.object(lab, 'bridge', fake), patch.object(lab, 'status', answer(data)), \
                 patch.object(lab, 'container_id', return_value='c0ffee'):
                lab.bridge('restart')
            self.assertEqual(calls, expected)
        for data, pattern in (({'state': 'idle', 'hardware': 'ursim'}, 'ursim'),
                              ({'state': 'executing', 'hardware': 'real'}, 'refused')):
            calls.clear()
            with patch.object(lab, 'bridge', fake), patch.object(lab, 'status', answer(data)), \
                 patch.object(lab, 'container_id', return_value='c0ffee'):
                with self.assertRaisesRegex(SystemExit, pattern):
                    lab.bridge('restart')
            self.assertEqual(calls, [])
        with patch.object(lab, 'bridge', fake), patch.object(lab, 'status', answer(b'timed out', None)), \
             patch.object(lab, 'container_id', return_value='c0ffee'):
            with self.assertRaisesRegex(SystemExit, 'unknown'):
                lab.bridge('restart')


class CommandLineTests(unittest.TestCase):
    def test_bridge_flags(self):
        with patch.object(lab, 'bridge') as bridge:
            lab.main(['bridge', 'down', '--force'])
            lab.main(['bridge', '--direct-gripper', 'real'])
        self.assertEqual(bridge.call_args_list[0].args, ('down', 'robot'))
        self.assertTrue(bridge.call_args_list[0].kwargs['force'])
        self.assertEqual(bridge.call_args_list[1].args, ('real', 'direct'))
        self.assertFalse(bridge.call_args_list[1].kwargs['force'])

    def test_scene_passes_its_arguments_to_site_scene(self):
        args = ['--measurements', 'm.toml', '--board-touch', 'b.json', '--config', 'c.toml', '--out', 'o.json']
        with patch.object(lab.subprocess, 'run') as run:
            run.return_value.returncode = 0
            self.assertEqual(lab.main(['scene', *args]), 0)
        command = run.call_args.args[0]
        self.assertEqual(Path(command[3]), lab.BRIDGE/'site_scene.py')
        self.assertEqual(command[4:], args)
        self.assertNotIn('cwd', run.call_args.kwargs)  # relative paths stay relative to the caller

    def test_unknown_command_prints_help(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(lab.main(['calibration-readout']), 2)
        self.assertIn('panel/lab.sh bridge', out.getvalue())

    def test_scene_check_uses_the_bridge_configuration(self):
        import config
        self.assertEqual(Path(config.__file__).resolve().parent, lab.BRIDGE)
        self.assertTrue(callable(config.load_config) and hasattr(config.Settings, 'from_env'))

    def test_token_created_once_and_private(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'ur3e-chess'/'motion-token'
            with patch.object(lab, 'TOKEN_FILE', path):
                first = lab.token()
                self.assertGreaterEqual(len(first), 24)
                self.assertEqual(lab.token(), first)
                if os.name == 'posix':
                    self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                path.write_text('short\n')
                with self.assertRaises(SystemExit):
                    lab.token()


class CallbackTests(unittest.TestCase):
    """The robot must be able to connect back to this PC (External Control, gripper replies)."""

    def fake_robot(self, call_back=True):
        """Accepts one URScript program on a local port; optionally runs its socket_open/send like the robot."""
        server = socket.socket()
        server.bind(('127.0.0.1', 0))
        server.listen(1)
        received = []

        def serve():
            connection, _ = server.accept()
            with connection:
                program = b''
                while not program.endswith(b'end\n'):
                    chunk = connection.recv(4096)
                    if not chunk:
                        break
                    program += chunk
            text = program.decode()
            received.append(text)
            if call_back:
                host, port = re.search(r'socket_open\("([\d.]+)", (\d+), ', text).groups()
                nonce = re.search(r'socket_send_line\("([0-9a-f]+)"', text).group(1)
                with socket.create_connection((host, int(port)), 2) as back:
                    back.sendall((nonce+'\n').encode())
            server.close()
        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        return server.getsockname()[1], received, thread

    def test_callback_succeeds_and_program_is_motionless(self):
        port, received, thread = self.fake_robot()
        ok, detail = lab.callback_test('127.0.0.1', '127.0.0.1', timeout=3., script_port=port)
        thread.join(3)
        self.assertTrue(ok, detail)
        program = received[0]
        self.assertTrue(program.startswith('sec callback_check_'))
        for forbidden in ('movej', 'movel', 'speed', 'rg_grip', 'def '):
            self.assertNotIn(forbidden, program)

    def test_callback_without_reply_fails(self):
        port, _, thread = self.fake_robot(call_back=False)
        ok, detail = lab.callback_test('127.0.0.1', '127.0.0.1', timeout=.3, script_port=port)
        thread.join(3)
        self.assertFalse(ok)
        self.assertIn('no connection', detail)
        self.assertFalse(lab.callback_test('127.0.0.1', '1.2.3.4"; x', timeout=.1)[0])

    def test_wsl_nat_address_detected(self):
        self.assertTrue(lab.wsl_nat_address('172.20.0.5'))  # Hyper-V NAT range
        for ip in ('192.0.2.10', '198.51.100.88', None, 'not-an-ip'):
            self.assertFalse(lab.wsl_nat_address(ip))

    def test_wslg_display_mount(self):
        with tempfile.TemporaryDirectory() as folder:
            args = lab.x11_args(True, 1000, ':0', wslg_socket=Path(folder))
            self.assertIn(f'{Path(folder)}:/tmp/.X11-unix:ro', args)
            self.assertNotIn('XAUTHORITY=/tmp/xauth', args)
        with self.assertRaises(SystemExit):
            lab.x11_args(True, 1000, ':0', wslg_socket=Path(folder))


if __name__ == '__main__':
    unittest.main()
