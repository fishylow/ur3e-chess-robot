"""Read-only RTDE client against a minimal fake controller (no robot)."""
import json
import socket
import struct
import threading
import time
import unittest

import cv2
import numpy as np

import backend
from rtde_state import OUTPUTS, RtdeState, nominal_flange, pose_matrix, safety_text

POSES = json.loads((backend.ROOT/'motion_bridge/poses.json').read_text(encoding='utf-8'))
Q = POSES['camera_view']['joints_rad']
KINDS = {'timestamp': 'DOUBLE', 'robot_mode': 'INT32', 'safety_mode': 'INT32'}


def vector(t):
    return [*t[:3, 3], *cv2.Rodrigues(t[:3, :3])[0].ravel()]


class FakeController:
    """Minimal RTDE v2 controller: handshake, one output recipe, 250 Hz data, one text message."""
    def __init__(self, offset, missing=(), moving=False, tcp_shift=0., safety_mode=1, robot_mode=7):
        self.offset, self.missing, self.moving, self.tcp_shift = offset, set(missing), moving, tcp_shift
        self.safety_mode, self.robot_mode = safety_mode, robot_mode
        self.server = socket.create_server(('127.0.0.1', 0))
        self.port = self.server.getsockname()[1]
        self.done = threading.Event()
        threading.Thread(target=self.serve, daemon=True).start()

    def packet(self, connection, kind, payload=b''):
        connection.sendall(struct.pack('>HB', len(payload)+3, ord(kind))+payload)

    def serve(self):
        connection, _ = self.server.accept()
        with connection:
            def read(n):
                data = b''
                while len(data) < n:
                    chunk = connection.recv(n-len(data))
                    if not chunk:
                        raise ConnectionError
                    data += chunk
                return data
            try:
                while True:
                    size, kind = struct.unpack('>HB', read(3))
                    payload = read(size-3)
                    if kind == ord('V'):
                        self.packet(connection, 'V', b'\x01')
                    elif kind == ord('v'):
                        self.packet(connection, 'v', struct.pack('>IIII', 5, 16, 0, 127960))
                    elif kind == ord('O'):
                        names = payload[8:].decode().split(',')
                        types = ['NOT_FOUND' if n in self.missing else KINDS.get(n, 'VECTOR6D') for n in names]
                        self.packet(connection, 'O', bytes([0 if self.missing else 1])+','.join(types).encode())
                    elif kind == ord('S'):
                        self.packet(connection, 'S', b'\x01')
                        self.packet(connection, 'M', b'\x05hello\x04test\x03')
                        self.stream(connection)
                        return
            except OSError:
                return

    def stream(self, connection):
        start = time.monotonic()
        while not self.done.is_set():
            t = time.monotonic()-start
            q = np.array(Q)+(.01*np.sin(3*t) if self.moving else 0)
            qd = np.full(6, .03*np.cos(3*t) if self.moving else 0.)
            tcp = nominal_flange(q) @ pose_matrix(self.offset)
            tcp[0, 3] += self.tcp_shift
            data = struct.pack('>Bd6d6d6d6dii', 1, t, *q, *qd, *vector(tcp), *self.offset, self.robot_mode,
                               self.safety_mode)
            try:
                self.packet(connection, 'U', data)
            except OSError:
                return
            time.sleep(.004)

    def close(self):
        self.done.set()
        self.server.close()


class RtdeTests(unittest.TestCase):
    def reader(self, **kwargs):
        controller = FakeController(kwargs.pop('offset', [0, 0, .233, 0, 0, .3]), **kwargs)
        self.addCleanup(controller.close)
        reader = RtdeState('127.0.0.1', controller.port)
        self.addCleanup(reader.close)
        return reader

    def test_handshake_flange_from_tcp_offset_and_stationarity(self):
        reader = self.reader().start()
        time.sleep(.5)
        state = reader.robot_state()
        self.assertEqual(reader.controller_version, '5.16.0.127960')
        self.assertTrue(state['stationary'])
        self.assertEqual((state['tool_frame'], state['source']), ('tool0', 'rtde'))
        np.testing.assert_allclose(state['T_base_flange'], nominal_flange(Q), atol=1e-9)
        self.assertTrue(state['kinematics_check']['ok'])

    def test_moving_robot_not_stationary(self):
        reader = self.reader(moving=True).start()
        time.sleep(.5)
        self.assertFalse(reader.robot_state()['stationary'])

    def test_missing_output_and_inconsistent_pose_rejected(self):
        with self.assertRaisesRegex(ValueError, 'tcp_offset'):
            self.reader(missing=['tcp_offset']).start()
        reader = self.reader(tcp_shift=.05).start()
        time.sleep(.3)
        with self.assertRaises(ValueError):
            reader.robot_state()

    def test_safety_mode_reported(self):
        reader = self.reader().start()
        time.sleep(.3)
        state = reader.safety()
        self.assertTrue(state['ok'])
        self.assertEqual((state['safety_name'], state['robot_mode_name']), ('NORMAL', 'RUNNING'))
        stopped = self.reader(safety_mode=3).start()
        time.sleep(.3)
        state = stopped.safety()
        self.assertFalse(state['ok'])
        self.assertIn('PROTECTIVE STOP', state['text'])
        self.assertIn('EMERGENCY STOP', safety_text(7, 7))
        self.assertEqual(safety_text(2, 7), 'REDUCED · RUNNING')
        self.assertIn('99', safety_text(99))

    def test_outputs_are_read_only(self):
        self.assertFalse(any(name.startswith(('input_', 'standard_digital_output')) for name in OUTPUTS))

    def test_saved_poses_give_constant_tcp(self):
        # The controller's TCP pose of every saved bridge pose against the nominal UR3e kinematics.
        offsets = [np.linalg.inv(nominal_flange(p['joints_rad'])) @ pose_matrix(p['tcp_pose'])
                   for p in POSES.values() if 'tcp_pose' in p]
        for offset in offsets:
            delta = np.linalg.inv(offsets[0]) @ offset
            self.assertLess(np.linalg.norm(delta[:3, 3]), .001)
            self.assertLess(np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0]), .003)
            self.assertAlmostEqual(offset[2, 3], .233, delta=.002)


if __name__ == '__main__':
    unittest.main()
