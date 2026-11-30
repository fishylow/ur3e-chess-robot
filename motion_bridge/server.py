"""MoveIt bridge HTTP entry point: loopback-only JSON API (127.0.0.1:8081) in front of service.MotionService.

Every request needs `Authorization: Bearer $MOTION_TOKEN`; requests with an Origin header (browsers) are refused.
GET errors answer 503, POST errors 409, both as {"error": "..."}. Endpoints: see README.md.
"""
import argparse
import hmac
import json
import os
from pathlib import Path
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from config import POSES_FILE, Settings, load_config
from gripper_robot import DirectGripper, FakeGripper, RobotGripper
from service import MotionService

HOST, PORT = '127.0.0.1', 8081
MIN_TOKEN_LENGTH = 24
MAX_BODY_BYTES = 16384


def handler(service, token):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5.)

        def respond(self, code, data):
            raw = json.dumps(data, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def authorized(self):
            if self.headers.get('Origin') or not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer '+token):
                self.respond(403, {'error': 'Local token required'})
                return False
            return True

        def do_GET(self):
            if not self.authorized():
                return
            try:
                if self.path == '/status':
                    self.respond(200, service.status())
                elif self.path == '/robot-state':
                    self.respond(200, service.adapter.robot_state(pose=True))
                elif self.path == '/joint-state':
                    self.respond(200, service.fresh_state())
                elif self.path == '/plan':
                    self.respond(200, service.plan_snapshot())
                elif self.path == '/gripper':
                    self.respond(200, service.gripper_state())
                else:
                    self.respond(404, {'error': 'Unknown endpoint'})
            except Exception as error:
                self.respond(503, {'error': str(error)})

        def do_POST(self):
            if not self.authorized():
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length < 0 or length > MAX_BODY_BYTES:
                    raise ValueError('Invalid request length')
                body = json.loads(self.rfile.read(length) or b'{}')
                if self.path == '/plan-camera':
                    result = service.plan()
                elif self.path == '/plan-move':
                    result = service.plan_move(body)
                elif self.path == '/plan-point':
                    result = service.plan_point(body)
                elif self.path == '/clear-attached':
                    result = service.clear_attached()
                elif self.path == '/execute':
                    result = service.execute(body['plan_id'], body.get('confirmed') is True)
                elif self.path == '/stop':
                    result = service.stop()
                elif self.path == '/mode':
                    result = service.set_mode(body['mode'])
                elif self.path == '/direct-begin':
                    result = service.begin_direct()
                elif self.path == '/direct-end':
                    result = service.end_direct(body['operation_id'])
                else:
                    self.respond(404, {'error': 'Unknown endpoint'})
                    return
                self.respond(200, result)
            except Exception as error:
                self.respond(409, {'error': str(error)})
    return Handler


def build_gripper(hardware, move_config, settings, log):
    """The gripper for piece moves: simulated on mock hardware, else the RG2-FT through the robot (GRIPPER_PATH=
    robot) or directly over XML-RPC (GRIPPER_PATH=direct). None if the scene allows camera views only."""
    if move_config is None:
        return None
    if hardware == 'mock':
        # Simulated piece: face-grip and edge-grip widths (reported millimetres).
        w, offset = move_config['piece_size_m'][0], move_config['width_offset_m']
        return FakeGripper(45., object_mm=[(w+offset)*1000, (w*2**.5+offset)*1000])
    if not settings.gripper_rpc_url:
        raise ValueError('GRIPPER_RPC_URL (compute box XML-RPC, e.g. http://<compute box>:41414) is required for '
                         'piece moves on ursim/real hardware')

    def direct():
        return DirectGripper(settings.gripper_rpc_url, tool_index=settings.gripper_tool_index, log=log)
    if settings.gripper_path == 'direct':
        return direct()
    # GRIPPER_STATE_PATH=direct: read-only state polls straight from the compute box; commands still go through the
    # robot.
    return RobotGripper(settings.robot_ip, settings.gripper_callback_host, settings.gripper_rpc_url,
                        tool_index=settings.gripper_tool_index, callback_port=settings.gripper_callback_port, log=log,
                        state_reader=direct() if settings.gripper_state_path == 'direct' else None)


def main():
    from ros_adapter import RosAdapter   # imported here: needs ROS 2 (the tests import this module without it)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--poses', type=Path, default=POSES_FILE)
    parser.add_argument('--hardware', choices=['mock', 'ursim', 'real'], default='mock')
    args = parser.parse_args()
    token = os.environ.get('MOTION_TOKEN', '')
    if len(token) < MIN_TOKEN_LENGTH:
        raise ValueError(f'MOTION_TOKEN must contain at least {MIN_TOKEN_LENGTH} characters')
    log = lambda event, data: print(json.dumps({'event': event, 'data': data}), flush=True)
    settings = Settings.from_env()
    config = load_config(json.loads(args.scene.read_text()), json.loads(args.poses.read_text()), args.hardware,
                         settings)
    adapter = RosAdapter(config.scene, args.hardware, config.move_config,
                         free_motion_scale=settings.free_motion_scale)
    gripper = build_gripper(args.hardware, config.move_config, settings, log)
    service = MotionService(adapter, config.camera_target, log, move_config=config.move_config, gripper=gripper,
                            wrist_range=config.wrist_range, settings=settings)
    log('configuration', {'hardware': args.hardware, 'wrist3_range_rad': list(config.wrist_range),
                          'camera_target_rad': config.camera_target, 'camera_pose': settings.camera_pose,
                          'gripper': None if gripper is None else getattr(gripper, 'hardware', 'robot_secondary_program')})
    server = ThreadingHTTPServer((HOST, PORT), handler(service, token))
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    server.timeout = .25
    try:
        while not stop.is_set():
            server.handle_request()
    finally:
        service.stop()
        server.server_close()
        if gripper is not None:
            gripper.close()
        adapter.close()


if __name__ == '__main__':
    main()
