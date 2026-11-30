"""OnRobot RG2-FT access for the bridge.

RobotGripper (GRIPPER_PATH=robot, default): the gripper is commanded through the robot. Every command is a URScript
*secondary* program sent to the robot's primary interface (port 30002); it calls the compute box over XML-RPC
(rpc_factory) and reports one line `<nonce> <KIND> <values…>` to a callback socket on the bridge host. A full `def`
program would replace the External Control program that MoveIt needs; a `sec` program runs beside it. No reply
within the timeout is a failure.

DirectGripper (GRIPPER_PATH=direct): XML-RPC from the bridge host straight to the compute box; with
GRIPPER_STATE_PATH=direct it serves only the read-only state polls of a RobotGripper.

FakeGripper: in-process stand-in for mock hardware.

Compute box XML-RPC calls used: rg_get_width(i), rg_get_busy(i), rg_get_safety_failed(i), rg_grip(i, width_mm,
force_n) and rg_stop(i), i = tool index. A move is judged by the width readback only (move() returns the states
before and after, without a success judgement).
"""
import math
import secrets
import socket
import threading
import time
import xmlrpc.client
from urllib.parse import urlsplit


def _literal(value, what):
    if not isinstance(value, str) or not value.isascii() or any(c in value for c in '\\"\r\n') or not value:
        raise ValueError('Invalid URScript '+what)
    return value


def _number(value, low, high, what):
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{what} outside {low}…{high}')
    return value


def _cat(*parts):
    """Nested two-argument URScript str_cat."""
    expr = parts[0]
    for part in parts[1:]:
        expr = f'str_cat({expr}, {part})'
    return expr


class RobotGripper:
    def __init__(self, robot_ip, callback_host, rpc_url, tool_index=0, callback_port=50010, robot_port=30002,
                 reply_timeout=3., motion_timeout=8., poll_seconds=.1, log=lambda *_: None, sender=None, state_reader=None):
        parsed = urlsplit(_literal(rpc_url, 'gripper URL'))
        if parsed.scheme != 'http' or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError('A plain HTTP gripper URL without credentials is required')
        if type(tool_index) is not int or tool_index not in (0, 1, 2):
            raise ValueError('Invalid tool index')
        self.robot = (_literal(robot_ip, 'robot address'), int(robot_port))
        self.callback = (_literal(callback_host, 'callback address'), int(callback_port))
        self.url, self.index = rpc_url, tool_index
        self.reply_timeout, self.motion_timeout, self.poll = reply_timeout, motion_timeout, poll_seconds
        self.log = log
        self.sender = sender or self._send
        # Optional read-only state source (direct XML-RPC to the compute box); commands still go through the robot.
        # Every state poll through a `sec` program costs a full robot round trip.
        self.state_reader = state_reader
        self.replies = {}
        self.pending = set()   # nonces of programs whose reply is awaited; other replies are dropped
        self.cond = threading.Condition()
        self.closed = False
        self.server = socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(('0.0.0.0', self.callback[1]))
        self.server.listen(4)
        self.callback = (self.callback[0], self.server.getsockname()[1])  # port 0 → ephemeral (tests)
        self.server.settimeout(.5)
        self.thread = threading.Thread(target=self._accept, daemon=True)
        self.thread.start()

    def _send(self, program):
        with socket.create_connection(self.robot, timeout=3.) as s:
            s.sendall(program.encode()+b'\n')

    def _accept(self):
        while not self.closed:
            try:
                conn, _ = self.server.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._read, args=(conn,), daemon=True).start()

    def _read(self, conn):
        with conn:
            conn.settimeout(5.)
            try:
                for line in conn.makefile('r', encoding='ascii', errors='replace'):
                    fields = line.split()
                    if len(fields) >= 2:
                        with self.cond:
                            if fields[0] in self.pending:   # a late reply after a timeout is not kept
                                self.replies[fields[0]] = fields[1:]
                                self.cond.notify_all()
            except OSError:
                pass

    def program(self, nonce, statements, report):
        """`sec` program: connect back, run statements, send one report line, close."""
        host, port = self.callback
        handle = 'rg'+nonce
        lines = [f'sec rg_{nonce}():',
                 f'  if socket_open("{host}", {port}, "{handle}"):',
                 f'    g = rpc_factory("xmlrpc", "{self.url}")']
        lines += ['    '+s for s in statements]
        lines += [f'    socket_send_line({report}, "{handle}")',
                  f'    socket_close("{handle}")',
                  '  end',
                  'end']
        return '\n'.join(lines)

    def _run(self, statements, kind, values):
        nonce = secrets.token_hex(6)
        parts = [f'"{nonce} {kind}"']
        for v in values:
            parts += ['" "', f'to_str({v})']
        program = self.program(nonce, statements, _cat(*parts))
        with self.cond:
            self.pending.add(nonce)
        try:
            self.sender(program)
            deadline = time.monotonic()+self.reply_timeout
            with self.cond:
                while nonce not in self.replies:
                    left = deadline-time.monotonic()
                    if left <= 0:
                        raise RuntimeError(f'No gripper reply through the robot ({kind}); check remote control, '
                                           'callback address/firewall and compute box')
                    self.cond.wait(left)
                fields = self.replies.pop(nonce)
        finally:
            with self.cond:
                self.pending.discard(nonce)
                self.replies.pop(nonce, None)
        if not fields or fields[0] != kind or len(fields) != len(values)+1:
            raise RuntimeError('Malformed gripper reply: '+' '.join(fields))
        return fields[1:]

    def state(self):
        if self.state_reader is not None:
            return self.state_reader.state()
        i = self.index
        width, busy, failed = self._run([f'w = g.rg_get_width({i})', f'b = g.rg_get_busy({i})',
                                         f'f = g.rg_get_safety_failed({i})'], 'STATE', ['w', 'b', 'f'])
        flags = {'True': True, 'False': False, 'true': True, 'false': False}
        if busy not in flags or failed not in flags:
            raise RuntimeError(f'Unexpected gripper flags: busy={busy}, safety_failed={failed}')
        return checked_state(float(width), flags[busy], flags[failed])

    def stop(self):
        try:
            return self._run([f'r = g.rg_stop({self.index})'], 'STOP', ['r'])
        except RuntimeError as error:
            self.log('gripper_stop_error', str(error))
            raise

    def move(self, width_mm, force_n, guard=lambda: None):
        """Command a width; wait until motion ends. Returns before/after states; no success judgement."""
        width = _number(width_mm, 0, 100, 'Gripper width (mm)')
        force = _number(force_n, 3, 40, 'Gripper force (N)')
        guard()
        before = self.state()
        if before['safety_failed'] or before['busy']:
            raise RuntimeError('Gripper not ready: '+str(before))
        previous = None
        try:
            # Inside the try: a lost reply (timeout) does not mean the command did not run; stop the gripper too.
            result = self._grip(width, force)
            started = time.monotonic()
            self.log('gripper_command', {'width_mm': width, 'force_n': force, 'result': result, 'before': before})
            while True:
                guard()
                time.sleep(self.poll)
                now = self.state()
                if now['safety_failed']:
                    raise RuntimeError('Gripper safety failure: '+str(now))
                settled = previous is not None and abs(now['width_mm']-previous['width_mm']) < .05
                if not now['busy'] and (time.monotonic()-started >= .3 or settled):
                    break
                if time.monotonic()-started > self.motion_timeout:
                    raise RuntimeError('Gripper motion timeout: '+str(now))
                previous = now
        except Exception as error:
            try:
                self.stop()
            except Exception as stop_error:  # keep the original cause visible; report the failed stop with it
                self.log('gripper_stop_error', str(stop_error))
                raise RuntimeError(f'{error} (gripper stop after it also failed: {stop_error})') from error
            raise
        out = {'command': {'width_mm': width, 'force_n': force, 'rg_grip_result': result[0]},
               'before': before, 'after': now, 'seconds': round(time.monotonic()-started, 3)}
        self.log('gripper_done', out)
        return out

    def _grip(self, width, force):
        return self._run([f'r = g.rg_grip({self.index}, {width:.2f}, {force:.1f})'], 'GRIP', ['r'])

    def close(self):
        self.closed = True
        self.server.close()


NO_DEVICE_BELOW_MM = -5.


def checked_state(width, busy, failed):
    # The compute box reports rg_get_width = -999 when it detects no gripper (e.g. a badly seated gripper cable):
    # report that cause instead of a generic width error. A closed, empty RG2-FT reads slightly negative (below
    # 1 mm); that is a valid closed state, so only widths below NO_DEVICE_BELOW_MM count as "not detected".
    if not math.isfinite(width) or width < NO_DEVICE_BELOW_MM:
        raise RuntimeError(f'Gripper not detected by the compute box (width {width:g}); check the gripper '
                           'cable seating and the Device LED on the compute box')
    return {'width_mm': width, 'busy': bool(busy), 'safety_failed': bool(failed)}


class DirectGripper:
    """Alternative path (GRIPPER_PATH=direct): XML-RPC from the bridge host straight to the compute box.

    The default path goes through the robot (RobotGripper). Same motion logic and readback as RobotGripper.
    """
    hardware = 'direct_xmlrpc'

    def __init__(self, rpc_url, tool_index=0, motion_timeout=8., poll_seconds=.1, log=lambda *_: None, proxy=None):
        parsed = urlsplit(_literal(rpc_url, 'gripper URL'))
        if parsed.scheme != 'http' or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError('A plain HTTP gripper URL without credentials is required')
        if type(tool_index) is not int or tool_index not in (0, 1, 2):
            raise ValueError('Invalid tool index')
        self.index, self.motion_timeout, self.poll, self.log = tool_index, motion_timeout, poll_seconds, log
        # The compute box serves XML-RPC at '/'; without an explicit path Python's ServerProxy requests /RPC2.
        self.proxy = proxy or xmlrpc.client.ServerProxy(rpc_url.rstrip('/')+'/', transport=_TimeoutTransport(3.))
        self.lock = threading.Lock()

    def _call(self, name, *args):
        with self.lock:
            try:
                return getattr(self.proxy, name)(*args)
            except (OSError, xmlrpc.client.Error) as error:
                raise RuntimeError(f'Compute box XML-RPC {name} failed: {error}') from error

    def state(self):
        return checked_state(float(self._call('rg_get_width', self.index)), self._call('rg_get_busy', self.index),
                             self._call('rg_get_safety_failed', self.index))

    def stop(self):
        return [str(self._call('rg_stop', self.index))]

    def _grip(self, width, force):
        return [str(self._call('rg_grip', self.index, float(width), float(force)))]

    move = RobotGripper.move

    def close(self):
        pass


class _TimeoutTransport(xmlrpc.client.Transport):
    def __init__(self, timeout):
        super().__init__()
        self.timeout = timeout

    def make_connection(self, host):
        connection = super().make_connection(host)
        connection.timeout = self.timeout
        return connection


class FakeGripper:
    """In-process stand-in for mock hardware; never claims a physical grasp."""
    hardware = 'simulated'

    def __init__(self, width_mm=40., object_mm=None):
        """object_mm: width(s) at which closing stops, e.g. a face and an edge grip of the same piece."""
        self.width = float(width_mm)
        values = [] if object_mm is None else (object_mm if isinstance(object_mm, (list, tuple)) else [object_mm])
        self.objects = sorted(float(v) for v in values)

    def state(self):
        return {'width_mm': self.width, 'busy': False, 'safety_failed': False}

    def move(self, width_mm, force_n, guard=lambda: None):
        guard()
        before = self.state()
        target = float(width_mm)
        # Only a grip command (below every part width) closes on the part; open/approach widths are reached.
        grip = bool(self.objects) and target < self.objects[0]
        stops = [v for v in self.objects if target < v <= self.width+1e-9] if grip else []
        self.width = max(stops) if stops else target
        return {'command': {'width_mm': float(width_mm), 'force_n': float(force_n), 'rg_grip_result': 'simulated'},
                'before': before, 'after': self.state(), 'seconds': 0.}

    def stop(self):
        return ['simulated']

    def close(self):
        pass
