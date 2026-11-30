"""Dashboard status and the network STOP (hardware.py) without a robot."""
import copy
import unittest
from unittest.mock import MagicMock, patch

import hardware
from configuration import EXAMPLE_CONFIG, read_config
from hardware import Hardware


class FakeDashboard:
    commands = []
    replies = {'stop': 'Stopped'}

    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def command(self, command):
        FakeDashboard.commands.append(command)
        return FakeDashboard.replies.get(command, f'{command}: ok')


class HardwareTests(unittest.TestCase):
    def setUp(self):
        self.config = read_config(EXAMPLE_CONFIG)
        self.hardware = Hardware(self.config, lambda *args: None)
        FakeDashboard.commands = []

    def test_only_status_and_stop(self):
        # The panel sends no robot programs of its own besides the gripper stop.
        self.assertEqual({n for n in dir(Hardware) if not n.startswith('_')}, {'status', 'stop'})

    def test_stop_sends_dashboard_stop_and_gripper_stop_only(self):
        sent = []
        connection = MagicMock()
        connection.__enter__.return_value.sendall.side_effect = sent.append
        with patch('hardware.Dashboard', FakeDashboard), patch('hardware.time.sleep'), \
             patch('hardware.socket.create_connection', return_value=connection) as connect:
            result = self.hardware.stop()
        self.assertTrue(result['dashboard_stop_acknowledged'])
        self.assertTrue(result['gripper_stop_sent'])
        self.assertEqual(result['errors'], [])
        self.assertEqual(FakeDashboard.commands, ['stop'])
        connect.assert_called_once_with((self.config['robot']['host'], self.config['robot']['script_port']),
                                        hardware.TIMEOUT)
        script = sent[0].decode('ascii')
        self.assertIn(f'rpc_factory("xmlrpc", "{self.config["gripper"]["url"]}")', script)
        self.assertIn('grip.rg_stop(0)', script)
        for forbidden in ('movej', 'movel', 'rg_grip', 'socket_open', 'get_actual_joint_positions'):
            self.assertNotIn(forbidden, script)

    def test_stop_rejects_unsafe_gripper_address_without_sending(self):
        for value in ['http://bad/"oops', 'http://bad/\\oops', 'file:///tmp/x', 'http://user:pw@host:1/']:
            config = copy.deepcopy(self.config)
            config['gripper']['url'] = value
            with patch('hardware.Dashboard', FakeDashboard), \
                 patch('hardware.socket.create_connection', side_effect=AssertionError('unexpected network')):
                result = Hardware(config, lambda *_: None).stop()
            self.assertFalse(result['gripper_stop_sent'], value)
            self.assertTrue(result['dashboard_stop_acknowledged'])
        with self.assertRaises(ValueError):
            hardware.gripper_stop_script(dict(self.config, gripper=dict(self.config['gripper'], tool_index=7)))

    def test_status_reads_dashboard_only(self):
        with patch('hardware.Dashboard', FakeDashboard), \
             patch('hardware.socket.create_connection', side_effect=AssertionError('unexpected network')):
            status = self.hardware.status()
        self.assertEqual(list(status), list(hardware.STATUS_COMMANDS))
        self.assertEqual(FakeDashboard.commands, list(hardware.STATUS_COMMANDS))
        self.assertNotIn('stop', FakeDashboard.commands)

    def test_dashboard_refuses_multi_line_commands_and_long_replies(self):
        dashboard = hardware.Dashboard('192.0.2.10', 29999, lambda *_: None)
        dashboard.sock = MagicMock()
        with self.assertRaises(ValueError):
            dashboard.command('stop\nplay')
        dashboard.reader = MagicMock()
        dashboard.reader.readline.return_value = b'x' * (hardware.REPLY_LIMIT + 1)
        with self.assertRaises(RuntimeError):
            dashboard.read_line()


if __name__ == '__main__':
    unittest.main()
