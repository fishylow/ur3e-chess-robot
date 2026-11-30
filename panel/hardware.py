"""Read-only robot status and the network STOP (Dashboard `stop` + a gripper stop program); no motion.

The STOP is a network command, not an emergency stop. Gripper reads go through the MoveIt bridge, which owns the
robot program while it runs; the panel sends no other robot programs.
"""
import json
import socket
import threading
import time
from urllib.parse import urlsplit

TIMEOUT = 2.0
REPLY_LIMIT = 8192
STATUS_COMMANDS = ('PolyscopeVersion', 'get robot model', 'get serial number',
                   'robotmode', 'safetystatus', 'is in remote control', 'programState')
GRIPPER_STOP_SEND_S = .3   # keep the socket open until the controller has read the program


class Dashboard:
    """UR Dashboard server client (port 29999): one command per line, one reply line each."""
    def __init__(self, host, port, log):
        self.host, self.port, self.log = host, port, log

    def __enter__(self):
        self.sock = socket.create_connection((self.host, self.port), TIMEOUT)
        self.reader = self.sock.makefile('rb')
        try:
            self.log('dashboard', self.read_line())
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        self.reader.close()
        self.sock.close()

    def read_line(self):
        data = self.reader.readline(REPLY_LIMIT + 1)
        if not data or len(data) > REPLY_LIMIT or not data.endswith(b'\n'):
            raise RuntimeError('Incomplete or too long Dashboard reply.')
        return data.decode('utf-8', errors='replace').strip()

    def command(self, command):
        if '\n' in command or '\r' in command:
            raise ValueError('Multi-line Dashboard commands are not allowed.')
        self.log('send', command)
        self.sock.sendall((command + '\n').encode('utf-8'))
        reply = self.read_line()
        self.log('reply', reply)
        return reply


def gripper_stop_script(config):
    """URScript that stops the RG gripper; the URL and tool index are validated before interpolation."""
    grip = config['gripper']
    url, index = grip['url'], grip['tool_index']
    parsed = urlsplit(url)
    if parsed.scheme != 'http' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('A plain HTTP gripper URL without credentials is required.')
    if not url.isascii() or any(c in url for c in '\\"\r\n'):
        raise ValueError('Invalid URScript address.')
    if type(index) is not int or index not in (0, 1, 2):
        raise ValueError('Invalid tool index.')
    return ('def panel_gripper_stop():\n'
            f'  grip = rpc_factory("xmlrpc", {json.dumps(url)})\n'
            f'  grip.rg_stop({index})\nend\n')


class Hardware:
    def __init__(self, config, log):
        self.config, self.log = config, log
        self.stop_lock = threading.Lock()

    def status(self):
        robot = self.config['robot']
        with Dashboard(robot['host'], robot['port'], self.log) as dashboard:
            return {c: dashboard.command(c) for c in STATUS_COMMANDS}

    def stop(self):
        with self.stop_lock:
            return self._stop()

    def _stop(self):
        robot = self.config['robot']
        result = {'dashboard_stop_acknowledged': False, 'gripper_stop_sent': False,
                  'physical_stop_verified': False, 'errors': []}
        try:
            with Dashboard(robot['host'], robot['port'], self.log) as dashboard:
                result['dashboard_stop_acknowledged'] = dashboard.command('stop') == 'Stopped'
                if not result['dashboard_stop_acknowledged']:
                    result['errors'].append('The Dashboard did not acknowledge the stop command.')
        except Exception as error:
            result['errors'].append(str(error))
        # Independent best effort: the gripper can continue after a robot program stops.
        try:
            script = gripper_stop_script(self.config)
            with socket.create_connection((robot['host'], robot['script_port']), TIMEOUT) as sender:
                sender.sendall(script.encode('ascii'))
                time.sleep(GRIPPER_STOP_SEND_S)
            result['gripper_stop_sent'] = True
        except Exception as error:
            result['errors'].append(str(error))
        self.log('stop_result', result)
        return result
