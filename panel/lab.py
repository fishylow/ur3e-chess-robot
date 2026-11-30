"""Launcher and checks on the robot PC (Ubuntu or WSL2): preflight, MoveIt bridge, panel, RViz, site scene, tests.

    panel/lab.sh check [--mock]           read-only preflight: network, robot, gripper, camera, bridge image,
                                          site scene, RTDE (--mock: Remote Control only warned)
    panel/lab.sh callback                 can the robot connect back to this PC (sec program, no motion)
    panel/lab.sh bridge real [--direct-gripper]
                                          MoveIt bridge for the real robot (headless External Control);
                                          --direct-gripper: GRIPPER_PATH=direct
    panel/lab.sh bridge mock              MoveIt bridge with UR mock hardware
    panel/lab.sh bridge status | logs
    panel/lab.sh bridge resend [--force]  send the External Control program again
    panel/lab.sh bridge down [--force]    save the bridge logs, stop the bridge
    panel/lab.sh bridge restart           restart an idle bridge in the mode it runs
    panel/lab.sh panel [panel options]    the panel, with the bridge token
    panel/lab.sh rviz [down]              RViz in a second container (planned paths)
    panel/lab.sh scene --measurements SHEET --board-touch FILE [--config FILE] [--out FILE]
                                          site scene for the bridge (motion_bridge/site_scene.py)
    panel/lab.sh test                     unit tests of panel, vision, motion_bridge and camera_server

down, resend and restart are refused while the bridge works. With an unknown bridge state (no answer) down and
resend need --force. A robot in a protective or emergency stop blocks starting and resending. The token shared by
the panel and the bridge is created once in ~/.config/ur3e-chess/motion-token (mode 0600); `bridge down` saves the
bridge logs in <repo>/runs/bridge-logs.
"""
import ipaddress
import json
import os
import platform
import secrets
import socket
import subprocess
import sys
import time
import xmlrpc.client
from datetime import datetime
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BRIDGE = ROOT/'motion_bridge'
SITE = BRIDGE/'site'
TOKEN_FILE = Path.home()/'.config'/'ur3e-chess'/'motion-token'
LOGS = ROOT/'runs'/'bridge-logs'
IMAGE = 'ur3e-chess-bridge:jazzy'
RVIZ_CONTAINER = 'ur3e-chess-rviz'
BRIDGE_URL = 'http://127.0.0.1:8081'
ROS_DOMAIN_ID = '42'
# Bridge states in which no planning, execution or direct operation runs (motion_bridge/service.py MotionService).
IDLE_STATES = ('idle', 'planned', 'completed', 'failed', 'cancelled')
SAFE_STATUS = ('Safetystatus: NORMAL', 'Safetystatus: REDUCED')
BRIDGE_START_S = 120.
PROGRAM_STABLE_S = 10.
HEAVY_PROGRAMS = ('firefox', 'chrome', 'chromium', 'rviz2')
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(BRIDGE))

from configuration import config_path, read_config  # noqa: E402 (after the path setup)


def config():
    return read_config()


def run(*args, **kwargs):
    """Run a command and capture its output; a missing program gives return code 127."""
    try:
        return subprocess.run(args, capture_output=True, text=True, **kwargs)
    except FileNotFoundError as error:
        return subprocess.CompletedProcess(args, 127, '', str(error))


def token():
    """The local token shared by panel and bridge (never logged): created once, readable by the user only."""
    if not TOKEN_FILE.exists():
        TOKEN_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            descriptor = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass  # created meanwhile
        else:
            with os.fdopen(descriptor, 'w') as stream:
                stream.write(secrets.token_hex(24)+'\n')
    value = TOKEN_FILE.read_text().strip()
    if len(value) < 24 or not value.isalnum():
        raise SystemExit(f'Invalid token file: {TOKEN_FILE}')
    return value


def local_ip(robot):
    """Address of this machine on the route to the robot (External Control reverse IP and gripper callback)."""
    parts = run('ip', '-4', 'route', 'get', robot).stdout.split()
    return parts[parts.index('src')+1] if 'src' in parts else None


def is_wsl():
    return bool(os.environ.get('WSL_DISTRO_NAME')) or 'microsoft' in platform.uname().release.lower()


def wsl_nat_address(ip):
    """WSL2 NAT mode hands out 172.16.0.0/12 addresses; the robot cannot connect back to those."""
    try:
        return ip is not None and ipaddress.ip_address(ip) in ipaddress.ip_network('172.16.0.0/12')
    except ValueError:
        return False


NETWORK_HINT_WSL = ('WSL runs in NAT mode: the robot cannot connect back. Windows: %UserProfile%\\.wslconfig → '
                    '[wsl2] networkingMode=mirrored, then in PowerShell: wsl --shutdown (panel/README.md, WSL2).')


def callback_test(robot, host, timeout=8., script_port=30002):
    """Inbound check: a `sec` program (no motion) makes the robot connect back to host:<random port>.

    The robot connects back to this PC for External Control (50001–50004), the gripper replies (50010) and this
    check (random port); WSL2 needs mirrored networking and an inbound firewall rule for that. Needs Remote Control
    on e-Series (scripts on 30002). Returns (ok, detail)."""
    if not host or not all(ch.isdigit() or ch == '.' for ch in host):
        return False, f'invalid local address: {host!r}'
    nonce = secrets.token_hex(6)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind((host, 0))
        server.listen(1)
        server.settimeout(timeout)
        port = server.getsockname()[1]
        handle = 'cb'+nonce
        program = (f'sec callback_check_{nonce}():\n'
                   f'  if socket_open("{host}", {port}, "{handle}"):\n'
                   f'    socket_send_line("{nonce}", "{handle}")\n'
                   f'    socket_close("{handle}")\n'
                   '  end\n'
                   'end\n')
        try:
            with socket.create_connection((robot, script_port), 3.) as sender:
                sender.sendall(program.encode('ascii'))
        except OSError as error:
            return False, f'the program cannot be sent to {robot}:{script_port}: {error}'
        try:
            connection, peer = server.accept()
        except OSError:
            return False, f'no connection to {host}:{port} within {timeout:.0f} s'
        with connection:
            connection.settimeout(3.)
            try:
                data = connection.recv(256).decode('ascii', 'replace')
            except OSError:
                data = ''
        if nonce not in data:
            return False, f'a connection came ({peer[0]}), but with a wrong answer: {data!r}'
        return True, f'{peer[0]} → {host}:{port}'


def reachable(host, port, timeout=1.5):
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


def dashboard(host, commands, port=29999):
    from hardware import Dashboard
    with Dashboard(host, port, lambda *_: None) as d:
        return {c: d.command(c) for c in commands}


def http(url, timeout=4., headers=None):
    request = Request(url, headers=headers or {})
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            return response.status, response.read(4*1024*1024)
    except Exception as error:  # noqa: BLE001 - reported to the operator
        code = getattr(error, 'code', None)
        return code, str(error).encode()


class Report:
    def __init__(self):
        self.rows, self.errors = [], 0

    def add(self, level, name, detail, hint=''):
        self.rows.append((level, name, detail, hint))
        self.errors += level == 'ERROR'
        mark = {'OK': '\033[32mOK   \033[0m', 'ERROR': '\033[31mERROR\033[0m', 'WARN': '\033[33mWARN \033[0m',
                'INFO': 'INFO '}[level]
        print(f'{mark} {name}: {detail}' + (f'\n       → {hint}' if hint else ''))


def check(real=True):
    """Read-only preflight. Sends no motion or program; the gripper is only read."""
    path = config_path()
    c = read_config(path)
    robot = c['robot']['host']
    dashboard_port = c['robot'].get('port', 29999)
    r = Report()
    wsl = is_wsl()
    print(f'Check {datetime.now():%Y-%m-%d %H:%M:%S} ({"WSL2" if wsl else "Linux"}), configuration {path}\n')
    ip = local_ip(robot)
    if ip and ip.startswith(robot.rsplit('.', 1)[0]+'.'):
        r.add('OK', 'PC on the robot network', ip, f'The bridge uses this address (reverse interface, gripper callback): {ip}')
    elif wsl and wsl_nat_address(ip):
        r.add('ERROR', 'PC on the robot network', f'route to {robot}: {ip}', NETWORK_HINT_WSL)
    else:
        r.add('ERROR', 'PC on the robot network', f'route to {robot}: {ip}',
              'Is the PC wired to the robot network with an address in the robot subnet? '
              + ('Windows: ipconfig' if wsl else 'ip -4 addr'))
    sync = run('timedatectl', 'show', '-p', 'NTPSynchronized', '--value').stdout.strip()
    r.add('INFO' if sync == 'yes' else 'WARN', 'Clock', f'{datetime.now():%Y-%m-%d %H:%M}, NTP synchronised: {sync or "?"}',
          '' if sync == 'yes' else
          ('WSL follows the Windows clock: in PowerShell w32tm /query /status, if needed w32tm /resync. ' if wsl else
           'Check the time synchronisation (timedatectl). ')
          + 'The clock must not step while the bridge runs (motion_bridge/clock_check.py).')
    ports = {dashboard_port: 'Dashboard', c['robot'].get('script_port', 30002): 'scripts (sec gripper programs)',
             c['robot'].get('rtde_port', 30004): 'RTDE'}
    for port, name in ports.items():
        ok = reachable(robot, port)
        r.add('OK' if ok else 'ERROR', f'Robot {port} ({name})', 'reachable' if ok else 'not reachable',
              '' if ok else f'Robot powered on? Network cable? ping {robot}')
    if reachable(robot, dashboard_port):
        try:
            d = dashboard(robot, ['PolyscopeVersion', 'robotmode', 'safetystatus', 'is in remote control',
                                  'programState', 'get loaded program'], dashboard_port)
            r.add('INFO', 'PolyScope', d['PolyscopeVersion'])
            running = d['robotmode'] == 'Robotmode: RUNNING'
            r.add('OK' if running else 'ERROR', 'Robot mode', d['robotmode'],
                  '' if running else 'Pendant: power on and release the brakes (ON → START)')
            r.add('OK' if d['safetystatus'] in SAFE_STATUS else 'ERROR', 'Safety status', d['safetystatus'])
            remote = d['is in remote control'] == 'true'
            r.add('OK' if remote else ('ERROR' if real else 'WARN'), 'Remote Control', d['is in remote control'],
                  '' if remote else 'Pendant, top right: Local → Remote. The headless bridge and the sec gripper '
                                    'programs need it.')
            r.add('INFO', 'Program', f"{d['programState']} · {d['get loaded program']}")
        except Exception as error:  # noqa: BLE001
            r.add('ERROR', 'Dashboard', str(error))
    grip_url = c['gripper']['url']
    host = grip_url.split('//')[1].split(':')[0]
    if reachable(host, int(grip_url.rsplit(':', 1)[1].strip('/'))):
        try:
            # The compute box serves XML-RPC at /, not Python's default /RPC2.
            proxy = xmlrpc.client.ServerProxy(grip_url.rstrip('/') + '/')
            socket.setdefaulttimeout(3.)
            width = float(proxy.rg_get_width(c['gripper']['tool_index']))
            # −999 = no device; a closed, empty gripper reads slightly negative.
            ok = width >= -5
            r.add('OK' if ok else 'ERROR', 'Gripper (read only)', f'width {width:g} mm',
                  '' if ok else '−999 = the compute box sees no gripper: check the gripper cable and the Device LED')
        except Exception as error:  # noqa: BLE001
            r.add('WARN', 'Gripper (read only)', f'XML-RPC: {error}')
        finally:
            socket.setdefaulttimeout(None)
    else:
        r.add('ERROR', 'Compute box', f'{grip_url} not reachable', f'Compute box power and network ({host})')
    camera = c['camera']['base_url'].rstrip('/')
    code, _ = http(camera+'/healthz')
    r.add('OK' if code == 200 else 'ERROR', 'Camera /healthz', f'HTTP {code}',
          '' if code == 200 else 'Camera PC: sudo bash camera_server/camera.sh start; USB cable; log: '
                                 'sudo bash camera_server/camera.sh logs')
    if code == 200:
        code, _ = http(camera+'/snapshot.json', timeout=8.)
        r.add('OK' if code == 200 else 'ERROR', 'Camera /snapshot.json', f'HTTP {code}',
              '' if code == 200 else '404 = a camera server without /snapshot.json: in camera_server/ run '
                                     'sudo bash camera.sh build && sudo bash camera.sh start')
    docker = run('docker', 'image', 'inspect', IMAGE, '--format', '{{.Id}}')
    r.add('OK' if docker.returncode == 0 else 'ERROR', 'Bridge image',
          IMAGE if docker.returncode == 0 else docker.stderr.strip()[:120],
          '' if docker.returncode == 0 else 'cd motion_bridge && docker compose build (motion_bridge/README.md)')
    calibration = SITE/'ur3e-calibration.yaml'
    present = calibration.is_file() and calibration.stat().st_size > 0
    r.add('OK' if present else 'ERROR', 'Factory calibration', str(calibration),
          '' if present else 'motion_bridge/README.md, "Site scene and calibration" (ur_calibration)')
    scene_file = SITE/'scene.json'
    wrist = None
    if scene_file.is_file():
        try:
            from config import POSES_FILE, Settings, load_config as bridge_config
            scene = json.loads(scene_file.read_text(encoding='utf-8'))
            poses = json.loads(POSES_FILE.read_text(encoding='utf-8'))
            # Exactly the bridge's start-up checks, with the settings of motion_bridge/.env.
            wrist = bridge_config(scene, poses, 'real', Settings.from_env(env_file=BRIDGE/'.env')).wrist_range
            r.add('OK', 'Measured scene', f"{scene.get('measurement_id', '?')}; wrist 3 range "
                  f'{wrist[0]:.2f}…{wrist[1]:.2f} rad')
        except Exception as error:  # noqa: BLE001
            r.add('ERROR', 'Measured scene', str(error), 'panel/lab.sh scene --measurements … --board-touch …')
    else:
        r.add('WARN', 'Measured scene', 'no motion_bridge/site/scene.json yet',
              'Order: board touch on the panel → measurement sheet → panel/lab.sh scene')
    if reachable(robot, c['robot'].get('rtde_port', 30004)):
        try:
            from rtde_state import RtdeState
            reader = RtdeState(robot, c['robot'].get('rtde_port', 30004), model=c['robot'].get('model', 'ur3e')).start()
            time.sleep(.5)
            state = reader.robot_state()
            reader.close()
            w = state['joints_rad'][5]
            tcp = [round(v*1000, 1) for v in state['tcp_offset'][:3]]
            r.add('INFO', 'Wrist 3 now', f'{w:.3f} rad ({w*57.2958:.0f}°); active TCP on the controller: {tcp} mm')
            if wrist and not wrist[0] <= w <= wrist[1]:
                r.add('ERROR', 'Wrist 3 in the cable-safe range', f'{w:.3f} ∉ [{wrist[0]:.3f}, {wrist[1]:.3f}]',
                      'Turn it back with the pendant (mind the cables), or measure the neutral position again on the '
                      'measurement sheet')
            r.add('OK' if state['kinematics_check']['ok'] else 'ERROR', 'RTDE kinematics check',
                  f"{state['kinematics_check']['nominal_vs_controller_m']*1000:.1f} mm")
        except Exception as error:  # noqa: BLE001
            r.add('WARN', 'RTDE', str(error))
    container = container_id()
    status_text = run('docker', 'ps', '--filter', 'id='+container, '--format', '{{.Status}}').stdout.strip() if container else ''
    r.add('INFO', 'MoveIt bridge', status_text or 'not running')
    busy = [p for p in HEAVY_PROGRAMS if run('pgrep', '-x', p).returncode == 0]
    load, cpus = os.getloadavg()[0], os.cpu_count()
    heavy = bool(busy) or load > cpus*.7
    r.add('WARN' if heavy else 'INFO', 'Load', f'load {load:.1f} / {cpus} CPUs' + (f'; running: {", ".join(busy)}' if busy else ''),
          'Close browsers and RViz before a real motion: a delayed ros2_control cycle makes the robot end External '
          'Control.' if heavy else '')
    print(f'\n{r.errors} error(s).' + (' Fix them before starting the bridge in real mode.' if r.errors else ''))
    return r.errors


def compose(*args, env=None):
    return subprocess.run(['docker', 'compose', *args], cwd=BRIDGE, env=env)


def bridge_env(mode, gripper_path):
    env = dict(os.environ, MOTION_TOKEN=token(), HARDWARE=mode, ROS_DOMAIN_ID=ROS_DOMAIN_ID)
    if mode == 'real':
        c = config()
        env.update(ROBOT_IP=c['robot']['host'], KINEMATICS_FILE='/site/ur3e-calibration.yaml',
                   SCENE_FILE='/site/scene.json', GRIPPER_CALLBACK_HOST=local_ip(c['robot']['host']) or '',
                   GRIPPER_PATH=gripper_path, GRIPPER_RPC_URL=c['gripper']['url'], HEADLESS='1')
    return env


def status(timeout=2.):
    return http(BRIDGE_URL+'/status', timeout, {'Authorization': 'Bearer '+token()})


def container_id():
    """ID of the running bridge container ('' if none), found through compose (independent of the project name)."""
    result = run('docker', 'compose', 'ps', '-q', 'motion', cwd=BRIDGE, env=bridge_env('mock', 'robot'))
    return result.stdout.strip().splitlines()[0] if result.returncode == 0 and result.stdout.strip() else ''


def bridge_state(read=None, running=None):
    """('idle' | 'busy' | 'unknown' | 'down', /status data or None, detail).

    Only a parsed /status in an idle state is idle; no answer and no container is down; anything else (a timeout,
    401) is unknown."""
    code, body = (read or status)()
    if code == 200:
        try:
            data = json.loads(body)
        except ValueError:
            return 'unknown', None, 'invalid /status answer'
        state = data.get('state')
        return ('idle' if state in IDLE_STATES else 'busy'), data, f'state {state}'
    if not (running or container_id)():
        return 'down', None, 'no bridge container'
    return 'unknown', None, f"HTTP {code}: {body.decode(errors='replace')[:160]}"


def require_idle(action, force=False, read=None, running=None):
    """Refuse `action` while the bridge works; with an unknown state only with --force. Returns /status or None."""
    kind, data, detail = bridge_state(read, running)
    if kind in ('idle', 'down'):
        return data
    if kind == 'busy':
        raise SystemExit(f'{action}: refused, the bridge is working ({detail}). Press STOP in the panel first, then '
                         'wait for an idle state (panel/lab.sh bridge status).')
    if force:
        print(f'WARNING: {action} with an unknown bridge state (--force): {detail}', flush=True)
        return None
    raise SystemExit(f'{action}: refused, the bridge state is unknown ({detail}). Check: panel/lab.sh bridge status. '
                     f'If it surely does not move (the robot stands still): panel/lab.sh {action} --force')


def require_robot_ready(d):
    """Dashboard answers before (re)sending External Control: RUNNING, Remote Control and a NORMAL/REDUCED safety
    status. A resend after a protective stop would restart the program on an arm that has just hit something."""
    problems = []
    if d.get('robotmode') != 'Robotmode: RUNNING':
        problems.append(f"{d.get('robotmode')} (pendant: ON → START, release the brakes)")
    if d.get('is in remote control') != 'true':
        problems.append('no Remote Control (pendant: Local → Remote)')
    if d.get('safetystatus') not in SAFE_STATUS:
        problems.append(f"{d.get('safetystatus')}: protective or emergency stop – check the arm and the pieces, then "
                        'unlock it on the pendant')
    if problems:
        raise SystemExit('The robot is not ready to start: '+'; '.join(problems)+'. The headless bridge sends the '
                         'External Control program itself.')


PROGRAM_HINT = ('"Socket timed out waiting for command on reverse_socket" in the pendant log means this PC did not send '
                'commands in time. Close heavy programs (browsers, RViz), then: panel/lab.sh bridge resend. If the '
                'robot cannot reach this PC at all: panel/lab.sh callback (firewall, WSL mirrored networking).')


def watch_program(read=None, stable=PROGRAM_STABLE_S, connect_timeout=30., clock=time.monotonic, sleep=time.sleep):
    """Real hardware: wait for External Control and require it to stay up for `stable` seconds.

    The robot may end the program seconds after the reverse connection (e.g. when commands arrive late), so a
    connection alone is no success. Returns (ok, message). `read` returns the bridge's robot_program_running."""
    if read is None:
        def read():
            code, body = status(2.)
            return json.loads(body).get('robot_program_running') if code == 200 else None
    start = clock()
    since = None
    while True:
        running, now = read(), clock()
        if running:
            since = now if since is None else since
            if now-since >= stable:
                return True, f'External Control running, {stable:.0f} s without interruption.'
        elif since is not None:
            return False, f'ERROR: External Control stopped after {now-since:.1f} s. {PROGRAM_HINT}'
        elif now-start > connect_timeout:
            return False, f'ERROR: External Control did not start within {connect_timeout:.0f} s. {PROGRAM_HINT}'
        sleep(.25)


def robot_ready_check(c):
    require_robot_ready(dashboard(c['robot']['host'], ['robotmode', 'is in remote control', 'safetystatus'],
                                  c['robot'].get('port', 29999)))


def bridge(action, gripper_path='robot', force=False):
    if action in ('real', 'mock'):
        if action == 'real':
            c = config()
            robot_ready_check(c)
            if not (SITE/'scene.json').is_file():
                raise SystemExit('No measured scene (motion_bridge/site/scene.json). First: board touch and '
                                 'panel/lab.sh scene.')
            ip = local_ip(c['robot']['host'])
            if not ip:
                raise SystemExit('No route to the robot.')
            if is_wsl() and wsl_nat_address(ip):
                raise SystemExit(NETWORK_HINT_WSL)
        if status(1.)[0] == 200:
            raise SystemExit('A bridge is already running. Stop it: panel/lab.sh bridge down')
        if compose('up', '-d', env=bridge_env(action, gripper_path)).returncode:
            raise SystemExit('docker compose up failed')
        print(f'Waiting for the bridge (at most {BRIDGE_START_S:.0f} s) …')
        deadline = time.monotonic()+BRIDGE_START_S
        while time.monotonic() < deadline:
            code, body = status(1.)
            if code == 200:
                print(json.dumps(json.loads(body), ensure_ascii=False, indent=1))
                if action == 'real':
                    print(f'Watching External Control ({PROGRAM_STABLE_S:.0f} s stability) …', flush=True)
                    ok, message = watch_program()
                    print(message)
                    if not ok:
                        raise SystemExit('The bridge runs, but the robot program does not: no motion possible. Log: '
                                         'panel/lab.sh bridge logs')
                print('The bridge is running. Panel: panel/lab.sh panel   (same token)')
                return
            if not container_id():
                break
            time.sleep(2)
        compose('logs', '--tail', '60', 'motion', env=bridge_env(action, gripper_path))
        raise SystemExit('The bridge did not start; the log above shows why.')
    if action == 'status':
        code, body = status()
        print(f'HTTP {code}', body.decode(errors='replace'))
    elif action == 'logs':
        compose('logs', '--tail', '200', 'motion', env=bridge_env('mock', gripper_path))
    elif action == 'restart':
        # Restart in the mode the bridge runs.
        kind, data, detail = bridge_state()
        if kind != 'idle':
            raise SystemExit(f'bridge restart: refused ({kind}: {detail}). Only an answering, idle bridge is '
                             'restarted; stop: panel/lab.sh bridge down, start: panel/lab.sh bridge real|mock')
        hardware = data.get('hardware')
        if hardware not in ('real', 'mock'):
            raise SystemExit(f'bridge restart: a {hardware!r} bridge is not started by panel/lab.sh; restart it the way '
                             'it was started.')
        path = 'direct' if data.get('gripper') == 'direct_xmlrpc' else 'robot'
        print(f'Restart in the same mode: bridge {hardware}' + (' --direct-gripper' if path == 'direct' else ''))
        bridge('down', path)
        bridge(hardware, path)
    elif action == 'resend':
        # After a panel STOP the External Control script must be sent again; not while the bridge works, not after a
        # protective/emergency stop that has not been cleared on the pendant.
        data = require_idle('bridge resend', force)
        if data is None or data.get('hardware') == 'real':  # unknown (--force): assume the real robot
            robot_ready_check(config())
        compose('exec', 'motion', 'bash', '-c', 'source /opt/ros/jazzy/setup.bash && ros2 service call '
                '/io_and_status_controller/resend_robot_program std_srvs/srv/Trigger', env=bridge_env('mock', gripper_path))
        code, body = status()
        if code == 200 and json.loads(body).get('hardware') in ('real', 'ursim'):
            ok, message = watch_program()
            print(message)
            if not ok:
                raise SystemExit(1)
    elif action == 'down':
        require_idle('bridge down', force)
        container = container_id()
        LOGS.mkdir(parents=True, exist_ok=True)
        stamp = f'{datetime.now():%Y%m%d-%H%M%S}'
        target = LOGS/f'bridge-{stamp}.log'
        # The compose environment is needed for the MOTION_TOKEN interpolation; the token is never part of the log.
        logs = run('docker', 'compose', 'logs', '--timestamps', '--no-color', 'motion', cwd=BRIDGE,
                   env=bridge_env('mock', gripper_path))
        target.write_text(logs.stdout+logs.stderr, encoding='utf-8')
        if logs.returncode != 0 or not logs.stdout.strip():
            print('WARNING: the bridge log could NOT be saved (', (logs.stderr.strip() or 'empty output')[:200], ')')
        else:
            print('Bridge log saved:', target)
        ros = run('docker', 'cp', container+':/root/.ros/log', str(LOGS/f'ros-log-{stamp}')) if container else None
        print('ROS log saved:', LOGS/f'ros-log-{stamp}' if ros is not None and ros.returncode == 0 else
              'failed ('+(ros.stderr.strip()[:120] if ros is not None else 'no running bridge')+')')
        compose('down', env=bridge_env('mock', gripper_path))
    else:
        raise SystemExit('bridge real | mock | status | logs | resend | down | restart [--force] [--direct-gripper]')


def x11_args(wsl, uid, display, wslg_socket=Path('/mnt/wslg/.X11-unix')):
    """docker run arguments for the X display: WSLg (no Xauthority, socket under /mnt/wslg) or a native desktop
    (X11 or GNOME Xwayland)."""
    if wsl:
        if not wslg_socket.is_dir():
            raise SystemExit('No WSLg (/mnt/wslg/.X11-unix): Windows 11 with an up-to-date WSL is needed (wsl --update).')
        return ['-e', 'DISPLAY='+display, '-v', f'{wslg_socket}:/tmp/.X11-unix:ro']
    auth = sorted(Path(f'/run/user/{uid}').glob('.mutter-Xwaylandauth.*')) or [Path.home()/'.Xauthority']
    if not auth[0].exists() or not Path('/tmp/.X11-unix').is_dir():
        raise SystemExit('No graphical session (X11/Xwayland): run it in a logged-in desktop session.')
    return ['-e', 'DISPLAY='+display, '-e', 'XAUTHORITY=/tmp/xauth',
            '-v', '/tmp/.X11-unix:/tmp/.X11-unix:ro', '-v', f'{auth[0]}:/tmp/xauth:ro']


def rviz(action=''):
    """RViz in a separate container from the bridge image, same ROS domain (planned paths: /display_planned_path).

    Software rendering is CPU-heavy: close it before a real motion."""
    if action == 'down':
        return run('docker', 'rm', '-f', RVIZ_CONTAINER).returncode
    display = os.environ.get('DISPLAY', ':0')
    x11 = x11_args(is_wsl(), os.getuid(), display)
    run('docker', 'rm', '-f', RVIZ_CONTAINER)
    result = subprocess.run(['docker', 'run', '-d', '--name', RVIZ_CONTAINER, '--network', 'host', *x11,
                             '-e', 'QT_X11_NO_MITSHM=1', '-e', 'LIBGL_ALWAYS_SOFTWARE=1',
                             '-e', 'ROS_DOMAIN_ID='+ROS_DOMAIN_ID, '-e', 'ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST',
                             '-v', f'{BRIDGE}:/opt/bridge:ro', '--entrypoint', 'bash', IMAGE, '/opt/bridge/rviz.sh'],
                            capture_output=True, text=True)
    if result.returncode:
        raise SystemExit('Starting RViz failed: '+result.stderr.strip())
    print(f'RViz is running ({RVIZ_CONTAINER}). The planned path appears on the MotionPlanning display; stop it: '
          'panel/lab.sh rviz down')
    return 0


def main(argv):
    if not argv or argv[0] in ('-h', '--help', 'help'):
        print(__doc__)
        return 0
    command, rest = argv[0], argv[1:]
    if command == 'check':
        return 1 if check(real='--mock' not in rest) else 0
    if command == 'bridge':
        gripper_path = 'direct' if '--direct-gripper' in rest else 'robot'
        actions = [a for a in rest if not a.startswith('--')]
        bridge(actions[0] if actions else '', gripper_path, force='--force' in rest)
        return 0
    if command == 'panel':
        os.environ['MOTION_TOKEN'] = token()
        os.execv('/bin/bash', ['bash', str(HERE/'panel.sh'), *rest])
    if command == 'rviz':
        return rviz(rest[0] if rest else '')
    if command == 'callback':
        c = config()
        robot, script_port = c['robot']['host'], c['robot'].get('script_port', 30002)
        ip = local_ip(robot)
        if is_wsl() and wsl_nat_address(ip):
            raise SystemExit(NETWORK_HINT_WSL)
        print(f'Callback check: sec program (no motion) → {robot}:{script_port}; the robot connects back to {ip}')
        ok, detail = callback_test(robot, ip, script_port=script_port)
        print(('OK    ' if ok else 'ERROR ')+detail)
        if not ok:
            print('→ Is the robot in Remote Control? WSL2: mirrored networking and an inbound Hyper-V firewall rule '
                  'for the robot subnet (panel/README.md). Ubuntu: the firewall (ufw).')
        return 0 if ok else 1
    if command == 'scene':
        # Relative paths are resolved from the caller's working directory.
        return subprocess.run([sys.executable, '-X', 'utf8', str(BRIDGE/'site_scene.py'), *rest]).returncode
    if command == 'test':
        failed = 0
        for folder in ('panel', 'vision', 'motion_bridge', 'camera_server'):
            print('==', folder)
            failed |= subprocess.run([sys.executable, '-X', 'utf8', '-m', 'unittest', 'discover', '-s', folder,
                                      '-p', 'test_*.py', '-t', folder], cwd=ROOT).returncode
        return failed
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
