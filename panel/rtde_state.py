"""Read-only RTDE robot state (port 30004). Never sends inputs, scripts or motion.

Protocol: Universal Robots RTDE guide (protocol v2), https://docs.universal-robots.com/
tutorials/communication-protocol-tutorials/rtde-guide.html. Network byte order.
Flange = UR tool flange with zero TCP = ROS `tool0`. T_A_B maps B to A, metres.
"""
import socket
import struct
import threading
import time
from collections import deque

import cv2
import numpy as np

# UR3e nominal DH ("DH parameters for calculations of kinematics and dynamics", Universal Robots).
# Only a gross-error check: the controller's calibrated pose deviates from it by millimetres.
DH = {'ur3e': {'a': [0, -.24355, -.2132, 0, 0, 0], 'd': [.15185, 0, 0, .13105, .08535, .0921],
               'alpha': [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0]}}
OUTPUTS = ('timestamp', 'actual_q', 'actual_qd', 'actual_TCP_pose', 'tcp_offset', 'robot_mode', 'safety_mode')
TYPES = {'DOUBLE': 'd', 'VECTOR6D': '6d', 'VECTOR3D': '3d', 'INT32': 'i', 'UINT32': 'I',
         'UINT64': 'Q', 'UINT8': 'B', 'BOOL': '?'}
ROBOT_MODE_RUNNING = 7
# Stationary: robot running, and over the last STATIONARY_WINDOW_S (spanning at least STATIONARY_MIN_SPAN_S) every
# joint within STATIONARY_JOINT_RAD of the latest sample at a speed of at most STATIONARY_SPEED_RAD_S.
STATIONARY_WINDOW_S, STATIONARY_MIN_SPAN_S = .3, .2
STATIONARY_JOINT_RAD, STATIONARY_SPEED_RAD_S = .0005, .001
# RTDE robot_mode / safety_mode values (UR RTDE guide, output table; same numbering as the client interface).
ROBOT_MODES = {-1: 'NO_CONTROLLER', 0: 'DISCONNECTED', 1: 'CONFIRM_SAFETY', 2: 'BOOTING', 3: 'POWER_OFF',
               4: 'POWER_ON', 5: 'IDLE', 6: 'BACKDRIVE', 7: 'RUNNING', 8: 'UPDATING_FIRMWARE'}
SAFETY_MODES = {1: 'NORMAL', 2: 'REDUCED', 3: 'PROTECTIVE_STOP', 4: 'RECOVERY', 5: 'SAFEGUARD_STOP',
                6: 'SYSTEM_EMERGENCY_STOP', 7: 'ROBOT_EMERGENCY_STOP', 8: 'VIOLATION', 9: 'FAULT',
                10: 'VALIDATE_JOINT_ID', 11: 'UNDEFINED_SAFETY_MODE', 12: 'AUTOMATIC_MODE_SAFEGUARD_STOP',
                13: 'SYSTEM_THREE_POSITION_ENABLING_STOP'}
SAFETY_OK = (1, 2)
# Operator text for a stopped robot: a protective or emergency stop otherwise shows up only as a bridge error such as
# "Execution timeout" or a failed six-joint readback.
SAFETY_HINTS = {3: 'PROTECTIVE STOP – check the arm and the pieces, then unlock on the pendant',
                4: 'RECOVERY mode – move the arm back into its limits on the pendant',
                5: 'SAFEGUARD STOP – check the safeguard input', 12: 'SAFEGUARD STOP – check the safeguard input',
                6: 'EMERGENCY STOP (system) – release it only when the cell is safe',
                7: 'EMERGENCY STOP (robot) – release it only when the cell is safe',
                8: 'SAFETY VIOLATION – see the pendant log', 9: 'SAFETY FAULT – see the pendant log',
                13: 'THREE-POSITION ENABLING STOP'}


def safety_text(safety_mode, robot_mode=None):
    """Short operator text, e.g. 'PROTECTIVE STOP – check the arm …' or 'NORMAL · RUNNING'."""
    name = SAFETY_MODES.get(safety_mode, f'safety mode {safety_mode}')
    robot = '' if robot_mode is None else ' · '+ROBOT_MODES.get(robot_mode, f'robot mode {robot_mode}')
    if safety_mode in SAFETY_OK:
        return name+robot
    return SAFETY_HINTS.get(safety_mode, name)+robot


def nominal_flange(q, model='ur3e'):
    dh = DH[model]
    t = np.eye(4)
    for theta, a, d, alpha in zip(q, dh['a'], dh['d'], dh['alpha']):
        ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
        t = t @ np.array([[ct, -st*ca, st*sa, a*ct], [st, ct*ca, -ct*sa, a*st], [0, sa, ca, d], [0, 0, 0, 1]])
    return t


def pose_matrix(pose):
    p = np.asarray(pose, float)
    if p.shape != (6,) or not np.isfinite(p).all():
        raise ValueError('Invalid UR pose.')
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = cv2.Rodrigues(p[3:])[0], p[:3]
    return t


def difference(a, b):
    delta = np.linalg.inv(a) @ b
    return float(np.linalg.norm(delta[:3, 3])), float(np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0]))


class RtdeState:
    def __init__(self, host, port=30004, frequency=125., model='ur3e', log=lambda *_: None,
                 kinematics_limits=(.02, .05)):
        self.host, self.port, self.frequency, self.model, self.log = host, port, frequency, model, log
        self.limits = kinematics_limits
        self.lock = threading.Lock()
        self.samples = deque(maxlen=250)
        self.counter = 0
        self.error = None
        self.controller_version = None
        self.socket = None
        self.thread = None
        self.stop = threading.Event()

    def send(self, kind, payload=b''):
        self.socket.sendall(struct.pack('>HB', len(payload)+3, ord(kind))+payload)

    def receive(self):
        header = self.read(3)
        size, kind = struct.unpack('>HB', header)
        if size < 3:
            raise ValueError('Invalid RTDE package size.')
        return chr(kind), self.read(size-3)

    def read(self, count):
        data = b''
        while len(data) < count:
            chunk = self.socket.recv(count-len(data))
            if not chunk:
                raise ConnectionError('The RTDE connection was closed.')
            data += chunk
        return data

    def reply(self, kind):
        while True:
            got, payload = self.receive()
            if got == kind:
                return payload
            if got != 'M':  # Text messages may arrive at any time.
                raise ValueError(f'Unexpected RTDE reply: {got!r}, expected: {kind!r}.')
            self.log('rtde_message', payload.decode('utf-8', 'replace'))

    def start(self, timeout=5.):
        if self.thread is not None and self.thread.is_alive():
            return self
        self.socket = socket.create_connection((self.host, self.port), timeout=timeout)
        self.send('V', struct.pack('>H', 2))
        if not struct.unpack('>B', self.reply('V'))[0]:
            raise ValueError('The controller refused RTDE protocol version 2.')
        self.send('v')
        self.controller_version = '.'.join(map(str, struct.unpack('>IIII', self.reply('v'))))
        self.send('O', struct.pack('>d', self.frequency)+','.join(OUTPUTS).encode())
        answer = self.reply('O')
        recipe, types = answer[0], answer[1:].decode().split(',')
        missing = [name for name, kind in zip(OUTPUTS, types) if kind == 'NOT_FOUND']
        if recipe == 0 or missing or len(types) != len(OUTPUTS):
            raise ValueError('RTDE output not available: '+(', '.join(missing) or ','.join(types)))
        self.format = '>B'+''.join(TYPES[kind] for kind in types)
        self.recipe = recipe
        self.send('S')
        if not struct.unpack('>B', self.reply('S'))[0]:
            raise ValueError('The controller refused to start the RTDE data stream.')
        self.socket.settimeout(1.)
        self.log('rtde_connected', {'host': self.host, 'controller': self.controller_version,
                                    'frequency_hz': self.frequency, 'outputs': OUTPUTS})
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def run(self):
        try:
            while not self.stop.is_set():
                kind, payload = self.receive()
                if kind == 'M':
                    self.log('rtde_message', payload.decode('utf-8', 'replace'))
                    continue
                if kind != 'U':
                    continue
                values = struct.unpack(self.format, payload)
                if values[0] != self.recipe:
                    continue
                received = time.monotonic()
                timestamp, rest = values[1], values[2:]
                q, qd, tcp, offset = rest[0:6], rest[6:12], rest[12:18], rest[18:24]
                with self.lock:
                    self.counter += 1
                    self.samples.append({'received': received, 'sample_id': self.counter,
                                         'controller_timestamp_s': timestamp, 'joints_rad': list(q),
                                         'joint_velocities_rad_s': list(qd), 'tcp_pose': list(tcp),
                                         'tcp_offset': list(offset), 'robot_mode': rest[24], 'safety_mode': rest[25]})
        except (OSError, ValueError, struct.error) as error:
            if not self.stop.is_set():
                self.error = str(error)
                self.log('rtde_error', self.error)

    def robot_state(self):
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError('No live RTDE connection'+(f': {self.error}' if self.error else '.'))
        with self.lock:
            if not self.samples:
                raise RuntimeError('No RTDE robot state received yet.')
            samples = list(self.samples)
        latest = samples[-1]
        window = [s for s in samples if latest['received']-s['received'] <= STATIONARY_WINDOW_S]
        q = np.asarray(latest['joints_rad'], float)
        stationary = (latest['robot_mode'] == ROBOT_MODE_RUNNING and len(window) >= 2
                      and latest['received']-window[0]['received'] >= STATIONARY_MIN_SPAN_S
                      and all(np.max(np.abs(np.asarray(s['joints_rad'])-q)) <= STATIONARY_JOINT_RAD
                              and np.max(np.abs(s['joint_velocities_rad_s'])) <= STATIONARY_SPEED_RAD_S
                              for s in window))
        base_tcp = pose_matrix(latest['tcp_pose'])
        flange_tcp = pose_matrix(latest['tcp_offset'])
        base_flange = base_tcp @ np.linalg.inv(flange_tcp)
        translation, rotation = difference(nominal_flange(q, self.model), base_flange)
        check = {'model': self.model, 'nominal_vs_controller_m': translation,
                 'nominal_vs_controller_rad': rotation, 'limits': list(self.limits),
                 'ok': translation <= self.limits[0] and rotation <= self.limits[1]}
        if not check['ok']:
            raise ValueError(f'The controller pose differs from the nominal {self.model} kinematics by '
                             f'{translation*1000:.1f} mm / {rotation:.3f} rad: wrong robot model or invalid RTDE data.')
        return {'sample_id': latest['sample_id'], 'joints_rad': latest['joints_rad'], 'stationary': stationary,
                'age_seconds': time.monotonic()-latest['received'], 'frame': 'base', 'tool_frame': 'tool0',
                'unit': 'm', 'source': 'rtde', 'controller_version': self.controller_version,
                'controller_timestamp_s': latest['controller_timestamp_s'],
                'robot_mode': latest['robot_mode'], 'safety_mode': latest['safety_mode'],
                'tcp_offset': latest['tcp_offset'], 'T_base_tcp': base_tcp.tolist(),
                'T_base_flange': base_flange.tolist(), 'kinematics_check': check}

    def safety(self):
        """Latest robot/safety mode without the pose checks (cheap; for the permanent status line and error text)."""
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError('No live RTDE connection'+(f': {self.error}' if self.error else '.'))
        with self.lock:
            if not self.samples:
                raise RuntimeError('No RTDE robot state received yet.')
            latest = self.samples[-1]
        return {'robot_mode': latest['robot_mode'], 'safety_mode': latest['safety_mode'],
                'safety_name': SAFETY_MODES.get(latest['safety_mode'], str(latest['safety_mode'])),
                'robot_mode_name': ROBOT_MODES.get(latest['robot_mode'], str(latest['robot_mode'])),
                'ok': latest['safety_mode'] in SAFETY_OK, 'age_seconds': time.monotonic()-latest['received'],
                'text': safety_text(latest['safety_mode'], latest['robot_mode'])}

    def close(self):
        self.stop.set()
        if self.socket is not None:
            try:
                self.send('P')
            except OSError:
                pass
            self.socket.close()
        if self.thread is not None:
            self.thread.join(timeout=2)
