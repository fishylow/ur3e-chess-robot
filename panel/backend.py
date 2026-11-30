"""Panel session: captures, recognition, match state, calibration and robot requests, testable without the GUI.

Every operation writes its own numbered folder in the session folder (runs/<timestamp>-<id>/NNNN-<operation>/);
nothing is overwritten. Nothing here moves the robot: robot requests are only built and recorded.
"""
import base64
import copy
import csv
import hashlib
import io
import json
import platform
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'vision'))
import chess
import cv2
import numpy as np
from PIL import Image

from board_touch import CORNERS, REACH_MM, compare_boards, fit_board, shift_board
from chess_state import move_effects
from drawing import annotate_pieces
from grid_detector import detect_grid, outputs
from handeye import calibrate, stationary_pair, target_pose
from homography import project
from io_utils import read_image, save_image
from match_tracker import (assess_move, assign_symbol_ids, commit_reference, create_match, locate, render,
                           select_start_symbols, square_xy, symbol_type_check)
from metric_geometry import SQUARE_MM, geometry_id, metric_result
from piece_detector import detect_pieces
from stockfish_advisor import ACCEPTED, advise, resolve_engine
import symbol_detector

from configuration import config_path, read_config
import graveyard

DEFAULT_SQUARE_MM = SQUARE_MM            # [geometry] square_mm missing
ROBOT_COLORS = ('white', 'black')
GRASP_MODES = ('axis', 'diagonal', 'any')  # bridge grasp: faces (0°/90°), edges (±45°), faces first
CAMERA_TIMEOUT_S = 5.
CAMERA_RESPONSE_LIMIT = 24*1024*1024
MAX_CAPTURE_PAIR_S = 3.                   # robot sample → camera frame → robot sample
MAX_ROBOT_STATE_AGE_S = .5
TCP_MATCH_TOLERANCE_M = .002              # configured fingertip vs the controller's active TCP (recorded only)
FINGERTIP_RANGE_M = (.05, .4)             # plausible flange → closed fingertip distance
MAX_TYPE_MISMATCHES = 4                   # symbol glyph types that may differ from the starting position
MAX_OCCUPIED = 32                         # bridge limit for occupied places


def vision_warnings(*parts):
    """Optional `warnings` (short English strings, e.g. a reference shift) of locate/assess_move results."""
    out = []
    for part in parts:
        for warning in (part or {}).get('warnings') or []:
            if str(warning) not in out:
                out.append(str(warning))
    return out


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    """Create a new JSON file (never overwrites); a non-empty `token` value is redacted."""
    def public(value):
        if isinstance(value, dict):
            return {k: ('[REDACTED]' if k == 'token' and v else public(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [public(v) for v in value]
        return value
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(public(data), stream, ensure_ascii=False, indent=2, allow_nan=False)


def fetch(base_url, endpoint, limit=CAMERA_RESPONSE_LIMIT):
    parsed = urlsplit(base_url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('An HTTP(S) camera address without credentials in the URL is required.')
    request = Request(base_url.rstrip('/') + endpoint, headers={'Cache-Control': 'no-cache'})
    with build_opener(ProxyHandler({})).open(request, timeout=CAMERA_TIMEOUT_S) as response:
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError('Camera response too large.')
        return data, dict(response.headers)


def camera_frame(base_url):
    """Preview frame (/snapshot.png), not saved."""
    data, headers = fetch(base_url, '/snapshot.png')
    with Image.open(io.BytesIO(data)) as picture:
        if picture.format not in ('JPEG', 'PNG'):
            raise ValueError('The camera answer is not a JPEG/PNG image.')
        picture.load()
        image = cv2.cvtColor(np.array(picture.convert('RGB')), cv2.COLOR_RGB2BGR)
    return data, headers, image


def camera_capture(base_url):
    """Image and camera metadata of one frame (/snapshot.json)."""
    raw, _ = fetch(base_url, '/snapshot.json')
    bundle = json.loads(raw)
    if bundle.get('schema') != 1:
        raise ValueError('The camera server must provide the frame-bound /snapshot.json API (schema 1).')
    data = base64.b64decode(bundle.pop('image_png_base64'), validate=True)
    with Image.open(io.BytesIO(data)) as picture:
        picture.load()
        if picture.format != 'PNG' or picture.size != (bundle['camera']['width'], bundle['camera']['height']):
            raise ValueError('The image does not match the camera profile.')
        image = cv2.cvtColor(np.array(picture.convert('RGB')), cv2.COLOR_RGB2BGR)
    geometry_id(bundle['camera'])  # Validate completeness before saving.
    return data, bundle, image


class Session:
    def __init__(self, config=None, runs=None, emit=None, config_source=None):
        if config is None:
            config_source = config_source or config_path()
            config = read_config(config_source)
        self.config = copy.deepcopy(config)
        self.config_source = str(config_source) if config_source else None
        self.path = Path(runs or ROOT/'runs') / (datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:8])
        self.path.mkdir(parents=True, exist_ok=False)
        self.emit = emit or (lambda *args: None)
        self.lock = threading.Lock()
        self.current = None
        self.match = None
        self.board = chess.Board()
        self.positions = {}
        self.reports = []
        self.blocker = None
        self.used_frames = set()
        self.last_frame_key = None
        self.counter = 0
        self.handeye = None
        self.handeye_source = None
        self.calibration_samples = []
        self.touches = []
        self.board_touch = None
        # Touches loaded from (or shifted with) an earlier board position are closed: the next touch starts a new
        # series instead of being fitted together with them.
        self.touch_series_closed = False
        self.board_touch_file = None
        # Captured pieces the robot put on side slots beside the board: slot → details. Cleared by a new match.
        self.graveyard = {}
        sources = list(Path(__file__).parent.rglob('*.py')) + list((ROOT/'vision').glob('*.py'))
        write_json(self.path/'session.json', {
            'created_utc': utc(), 'config': self.config, 'config_source': self.config_source,
            'python': sys.version, 'platform': platform.platform(), 'opencv': cv2.__version__,
            'chess': chess.__version__, 'numpy': np.__version__, 'pillow': Image.__version__,
            'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            'robot_ready': False,
        })
        with (self.path/'summary.csv').open('x', encoding='utf-8', newline='') as f:
            csv.writer(f).writerow(['utc', 'operation', 'status', 'detail'])

    def log(self, event, detail):
        with self.lock:
            with (self.path/'events.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps({'utc': utc(), 'event': event, 'detail': detail}, ensure_ascii=False) + '\n')
        self.emit(event, detail)

    def record(self, operation, status, detail=''):
        with self.lock:
            with (self.path/'summary.csv').open('a', encoding='utf-8', newline='') as f:
                csv.writer(f).writerow([utc(), operation, status, detail])
        self.log(operation, f'{status}: {detail}')

    def folder(self, label):
        with self.lock:
            self.counter += 1
            path = self.path/f'{self.counter:04d}-{label}'
            path.mkdir()
        return path

    # ---- images ----
    def import_image(self, source):
        # Read before committing; invalid input cannot leave an old current frame selectable.
        self.current = None
        source = Path(source)
        folder = self.folder('image')
        target = folder/('source' + source.suffix.lower())
        data = source.read_bytes()
        target.write_bytes(data)
        image = read_image(target)
        write_json(folder/'capture.json', {'origin': 'file', 'source': str(source.resolve()),
                                           'received_utc': utc(), 'sha256': hashlib.sha256(data).hexdigest()})
        self.current = {'folder': folder, 'source': target, 'image': image, 'result': None}
        self.record('image', 'saved', str(target))
        return image

    def capture(self, base_url, robot=None):
        """Camera frame; with `robot` (RTDE reader) also the stationary flange pose around it (hand–eye chain)."""
        self.current = None
        before = robot.robot_state() if robot is not None else None
        started = time.monotonic()
        data, bundle, image = camera_capture(base_url)
        paired = None
        if robot is not None:
            after = robot.robot_state()
            paired = stationary_pair(before, after)
            if time.monotonic()-started > MAX_CAPTURE_PAIR_S:
                raise ValueError('The image–robot sample pair took too long.')
            paired['camera_geometry_id'] = geometry_id(bundle['camera'])
        key = (bundle['camera']['serial'], bundle['frame_number'], bundle['received_utc'])
        if all(key) and key == self.last_frame_key:
            raise ValueError('The camera sent the same frame again; no new image.')
        folder = self.folder('camera')
        source = folder/'source.png'
        # Preserve exact response bytes (camera contract is PNG).
        source.write_bytes(data)
        meta = {'origin': 'camera', 'url': base_url, 'received_utc': utc(), 'frame': bundle,
                'sha256': hashlib.sha256(data).hexdigest(), 'frame_identity_available': all(key)}
        write_json(folder/'capture.json', meta)
        self.last_frame_key = key
        self.current = {'folder': folder, 'source': source, 'image': image, 'result': None,
                        'camera': bundle['camera'], 'frame': bundle,
                        'robot_sample': paired, 'handeye': self.handeye}
        if paired is not None:
            write_json(folder/'robot-pair.json', paired)
        self.record('camera', 'saved', str(source))
        return image

    # ---- hand–eye calibration ----
    def calibration_sample(self, base_url, robot, role):
        if role not in ('fit', 'check'):
            raise ValueError('A fit or check sample is required.')
        image = self.capture(base_url, robot)
        current = self.current
        sample = dict(current['robot_sample'], role=role,
                      image_sha256=hashlib.sha256(current['source'].read_bytes()).hexdigest(),
                      image_path=str(current['source']), camera=current['camera'])
        sample.update(target_pose(image, current['camera']))
        if any(s['image_sha256'] == sample['image_sha256'] for s in self.calibration_samples):
            raise ValueError('This image is already part of the calibration.')
        write_json(current['folder']/'sample.json', sample)
        self.calibration_samples.append(sample)
        counts = {r: sum(s['role'] == r for s in self.calibration_samples) for r in ('fit', 'check')}
        self.record('hand-eye-sample', role, str(counts))
        return counts

    def solve_calibration(self):
        result = calibrate(self.calibration_samples)
        folder = self.folder('hand-eye-result')
        write_json(folder/'calibration.json', result)
        write_json(folder/'samples.json', self.calibration_samples)
        if result['valid']:
            self.handeye = result
            self.handeye_source = str(folder/'calibration.json')
        # The series is closed either way: the next sample starts a new one (rejected samples are not reused).
        self.calibration_samples = []
        self.record('hand-eye', 'accepted' if result['valid'] else 'rejected', str(folder))
        return result

    def reset_calibration(self):
        dropped = len(self.calibration_samples)
        self.calibration_samples = []
        self.record('hand-eye-series', 'new', f'{dropped} earlier sample(s) dropped (their images stay in the folders)')
        return {'fit': 0, 'check': 0}

    def load_handeye(self, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if not data.get('valid') or data.get('frame') != 'tool0' or not data.get('calibration_id'):
            raise ValueError('Not an accepted flange–camera calibration (valid, frame tool0, calibration_id): '
                             + str(path))
        self.handeye, self.handeye_source = data, str(Path(path).resolve())
        self.log('handeye_loaded', {'path': self.handeye_source, 'calibration_id': data['calibration_id'],
                                    'fit_count': data.get('fit_count'), 'check_count': data.get('check_count')})
        return data

    # ---- board pose from TCP touches ----
    def calibration_limits(self):
        c = self.config.get('calibration', {})
        return c.get('touch_fit_limit_mm', 4.)/1000, c.get('board_compare_limit_mm', 3.)/1000

    def fingertip_tcp(self):
        """Closed-fingertip TCP in tool0 (metres) from the configuration, independent of the controller's TCP."""
        value = self.config.get('calibration', {}).get('fingertip_tcp_mm')
        tcp = np.asarray(value if value is not None else [np.nan]*3, float)/1000
        low, high = FINGERTIP_RANGE_M
        if tcp.shape != (3,) or not np.isfinite(tcp).all() or not low <= np.linalg.norm(tcp) <= high:
            raise ValueError('[calibration] fingertip_tcp_mm is missing or invalid (closed fingertip from the flange, '
                             'mm).')
        return tcp

    def square_mm(self):
        return float(self.config.get('geometry', {}).get('square_mm', DEFAULT_SQUARE_MM))

    def touch_sample(self, robot, corner):
        """One stationary reading at a touched playing-area corner: flange pose · configured fingertip TCP.

        Returns {'counts': {corner: n}, 'new_series': bool}; new_series = the loaded/shifted touches were set aside."""
        if corner not in CORNERS:
            raise ValueError('Unknown corner.')
        tcp = self.fingertip_tcp()
        state = robot.robot_state()
        if not state['stationary'] or state['age_seconds'] > MAX_ROBOT_STATE_AGE_S:
            raise ValueError('A fresh, stationary robot pose is required for a touch.')
        if state.get('tool_frame') != 'tool0' or 'T_base_flange' not in state:
            raise ValueError('The flange pose is accepted from RTDE only.')
        position = (np.asarray(state['T_base_flange']) @ np.r_[tcp, 1])[:3]
        controller = np.asarray(state.get('tcp_offset', [np.nan]*3)[:3], float)
        # tcp_offset = the TCP actually used for position_m (fit_board rejects a TCP change within a series).
        touch = {'corner': corner, 'position_m': position.tolist(), 'fingertip_tcp_m': tcp.tolist(),
                 'tcp_offset': [*tcp.tolist(), 0., 0., 0.],
                 'tcp_source': 'panel configuration calibration.fingertip_tcp_mm',
                 'controller_tcp_offset': state.get('tcp_offset'),
                 'controller_tcp_matches': bool(np.all(np.abs(controller-tcp) <= TCP_MATCH_TOLERANCE_M)),
                 'utc': utc(), 'robot_state': state}
        new_series = self.touch_series_closed
        if new_series:
            # The active board pose (loaded or shifted) stays in use until the new series is solved.
            self.record('board-touch', 'new series',
                        f'{len(self.touches)} loaded/shifted touch(es) set aside ({self.board_touch_file or "-"})')
            self.touches, self.touch_series_closed = [], False
        write_json(self.folder('touch-'+corner)/'touch.json', touch)
        self.touches.append(touch)
        counts = {c: sum(t['corner'] == c for t in self.touches) for c in CORNERS}
        self.record('touch', corner, json.dumps(touch['position_m']))
        return {'counts': counts, 'new_series': new_series}

    def solve_touch(self):
        square = self.square_mm()/1000
        result = fit_board(self.touches, square, self.calibration_limits()[0])
        folder = self.folder('board-touch')
        write_json(folder/'board-touch.json', dict(result, touches=self.touches))
        self.board_touch = result if result['valid'] else None
        self.board_touch_file = str(folder/'board-touch.json') if result['valid'] else None
        self.record('board-touch', 'accepted' if result['valid'] else 'rejected',
                    f"max. residual {max(result['residuals_m'].values())*1000:.2f} mm")
        return result

    def reset_touch(self):
        # A moved board invalidates every earlier touch.
        self.touches, self.board_touch = [], None
        self.touch_series_closed, self.board_touch_file = False, None
        self.record('board-touch', 'cleared', 'new board position')

    def load_touch(self, path=None):
        """The newest accepted board-touch.json of the runs folder (or `path`), re-fitted with the current limits.

        A file written by a board shift is re-derived the same way: re-fit of its touches, then its recorded shifts.
        Valid only while the board has not moved since (the operator's responsibility). The newest file is searched
        in this session's runs folder (`--runs`); the result names the loaded file (`loaded_from`)."""
        if path is None:
            base = self.path.parent
            candidates = sorted([*base.glob('*/*-board-touch/board-touch.json'),
                                 *base.glob('*/*-board-shift/board-touch.json')],
                                key=lambda p: p.stat().st_mtime, reverse=True)
            path = next((p for p in candidates if json.loads(p.read_text(encoding='utf-8')).get('valid')), None)
            if path is None:
                raise ValueError('No accepted earlier board touch in the runs folder.')
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        touches = data['touches']
        square = self.square_mm()/1000
        result = fit_board(touches, square, self.calibration_limits()[0])
        if result['valid']:
            for shift in data.get('shifts', []):
                result = shift_board(result, shift['a_side_mm'], shift['h_side_mm'], shift['lateral_mm'],
                                     shift.get('vertical_mm', 0.))
        folder = self.folder('board-touch-loaded')
        write_json(folder/'board-touch.json', dict(result, touches=touches, loaded_from=str(path)))
        if not result['valid']:
            raise ValueError('The loaded touches are rejected with the current limit: '+' '.join(result.get('reasons', [])))
        self.touches, self.board_touch = touches, result
        self.touch_series_closed, self.board_touch_file = True, str(Path(path).resolve())
        shifted = (' · shifted: ' + ', '.join(f"{s['a_side_mm']:g}/{s['h_side_mm']:g} mm" for s in result['shifts'])
                   if result.get('shifts') else '')
        self.record('board-touch', 'loaded',
                    f"{path} · max. residual {max(result['residuals_m'].values())*1000:.2f} mm{shifted}")
        return dict(result, loaded_from=self.board_touch_file)

    def shift_touch(self, a_side_mm, h_side_mm=None, lateral_mm=0.):
        """Move the accepted (or loaded) touch pose by the measured displacement of the two robot-side corners.

        For a board pushed away from the robot without touching it again; a different value on the two sides also
        turns it. Saved as a loadable board-touch.json."""
        result = shift_board(self.board_touch, a_side_mm, h_side_mm, lateral_mm)
        folder = self.folder('board-shift')
        path = folder/'board-touch.json'
        write_json(path, dict(result, touches=self.touches))
        self.board_touch = result
        # The stored touches describe the board before the shift: a new touch starts a new series.
        self.touch_series_closed, self.board_touch_file = True, str(path)
        last = result['shifts'][-1]
        self.record('board-shift', f"{last['a_side_mm']:g}/{last['h_side_mm']:g} mm, sideways {last['lateral_mm']:g} mm",
                    f"rotation {last['rotation_deg']:.2f}° · reach: {result['reach']['verdict']} · {path}")
        return dict(result, path=str(path))

    def compare_board(self):
        if self.board_touch is None:
            raise ValueError('Compute an accepted board touch first.')
        metric = self.detected().get('metric', {})
        result = compare_boards(metric, self.board_touch, self.calibration_limits()[1])
        result['camera_result'] = str(self.current['result_path'])
        write_json(self.folder('board-comparison')/'comparison.json', result)
        self.record('board-comparison', 'agrees' if result['valid'] else 'differs',
                    f"max. {result['max_error_m']*1000:.2f} mm ({result['worst_square']})")
        return result

    # ---- graveyard (side slots for captured pieces) ----
    def graveyard_layout(self):
        """Graveyard slots in layout order from [graveyard], without those outside the reach model."""
        if self.board_touch is None:
            raise ValueError('Compute or load an accepted board touch first (the graveyard slots need it too).')
        return graveyard.layout(self.config.get('graveyard'), self.square_mm(), self.board_touch['T_base_board'],
                                (REACH_MM['near_ok'], REACH_MM['far_ok']))

    def free_slots(self, source=None):
        """Free graveyard slots; with the captured piece's square (`source`) the nearest first."""
        layout = self.graveyard_layout()
        free = [(name, xy) for name, xy in layout if name not in self.graveyard]
        if not free:
            raise ValueError(f'No free graveyard slot ({len(layout)} slots taken): remove the captured piece by hand.')
        if source:
            free = graveyard.order_slots(free, source, self.square_mm())
        return free

    def to_graveyard(self, slot, xy, remove, uci):
        """Mark a slot taken from the start of the execution (an interrupted move can leave the piece there)."""
        if slot in self.graveyard:
            raise ValueError(f'Graveyard slot {slot} is taken.')
        ids = [i for i, square in self.positions.items() if square == remove['square']]
        self.graveyard[slot] = {'xy_m': [float(v) for v in xy], 'square': remove['square'], 'piece': remove['piece'],
                                'symbol': remove.get('symbol', ''), 'id': ids[0] if ids else None, 'uci': uci,
                                'utc': utc()}
        write_json(self.folder('graveyard')/'graveyard.json',
                   {'slot': slot, 'graveyard': self.graveyard, 'board_source': self.board_touch['source'],
                    'note': 'Taken from the start of the execution; board frame, m.'})
        self.record('graveyard', slot, f"{remove['piece']} {remove['square']} → {slot} ({uci})")

    # ---- bridge requests ----
    def move_request(self, source, target, occupied_text='', grasp='axis', target_xy=None):
        """MoveIt piece-move request: board pose from the accepted touch fit, explicit occupancy.

        The graveyard pieces are always occupied side slots (obstacles). With `target_xy` the target is a free
        side slot of that board-frame position (a captured piece) instead of a square."""
        if self.board_touch is None:
            raise ValueError('Compute an accepted board touch first (the board pose in the robot base).')
        if occupied_text.strip():
            occupied, origin = sorted(set(occupied_text.lower().split())), 'manual'
        elif self.match is not None:
            occupied, origin = sorted(chess.square_name(s) for s in self.board.piece_map()), 'match position'
        else:
            raise ValueError('Enter the occupied squares (e.g. "d2 e2 f2") or start a match.')
        source, target = source.strip().lower(), target.strip().lower()
        for square in occupied+[source] + ([] if target_xy is not None else [target]):
            chess.parse_square(square)  # ValueError on a bad name
        slots = {name: entry['xy_m'] for name, entry in self.graveyard.items()}
        if target_xy is not None:
            if target in slots or target not in dict(self.graveyard_layout()):
                raise ValueError(f'{target} is not a free graveyard slot.')
            slots[target] = [float(v) for v in target_xy]
        occupied += sorted(self.graveyard)
        if len(occupied) > MAX_OCCUPIED:
            raise ValueError(f'At most {MAX_OCCUPIED} occupied places can be sent.')
        if grasp not in GRASP_MODES:
            raise ValueError('Unknown grasp mode: '+str(grasp))
        request = {'move': {'from': source, 'to': target}, 'occupied': occupied,
                   'T_base_board': self.board_touch['T_base_board'], 'grasp': grasp}
        if slots:
            request['slots'] = slots
        write_json(self.folder('piece-move-request')/'request.json',
                   dict(request, occupied_source=origin, board_source=self.board_touch['source'],
                        board_residuals_m=self.board_touch['residuals_m']))
        self.record('piece-move', f'{source}-{target}', f'{len(occupied)} occupied, {origin}, grasp: {grasp}')
        return request

    def point_request(self, square, height_m, dwell_s, clear_confirmed=False):
        """/plan-point request: the closed fingertip above an EMPTY square (board pose check).

        With a match the square and its 8 neighbours must be empty and the match position gives the obstacles;
        without one the operator confirms the 3×3 area is empty and every other square counts as occupied. The
        graveyard pieces are sent as side-slot obstacles as in /plan-move."""
        if self.board_touch is None:
            raise ValueError('No board touch loaded.')
        chess.parse_square(square)
        f0, r0 = 'abcdefgh'.index(square[0]), int(square[1])
        near = {'abcdefgh'[f]+str(r) for f in range(max(0, f0-1), min(8, f0+2))
                for r in range(max(1, r0-1), min(9, r0+2))}
        if self.match is not None:
            taken = sorted(near & set(self.positions.values()))
            if taken:
                raise ValueError(f"{square}: the match position has pieces on {', '.join(taken)}; the square and its "
                                 'neighbours must be empty.')
            occupied = sorted(set(self.positions.values()))
        else:
            if not clear_confirmed:
                raise ValueError('Confirm that the tested square and its 8 neighbours are empty (remove those pieces).')
            occupied = sorted({f+r for f in 'abcdefgh' for r in '12345678'} - near)
        slots = {name: entry['xy_m'] for name, entry in self.graveyard.items()}
        request = {'square': square, 'occupied': occupied+sorted(slots), 'height_m': height_m, 'dwell_s': dwell_s,
                   'T_base_board': self.board_touch['T_base_board']}
        if slots:
            request['slots'] = slots
        write_json(self.folder('board-test-request')/'request.json',
                   dict(request, board_source=self.board_touch['source'], board_touch_file=self.board_touch_file))
        return request

    # ---- recognition ----
    def detect(self, grid=True):
        if self.current is None:
            raise ValueError('Save or open an image first.')
        current = self.current
        current['result'] = None
        folder = self.folder('recognition')
        image = current['image']
        start = time.perf_counter()
        board, h = detect_grid(image) if grid else ({'status': 'not_requested'}, None)
        grid_image, top = outputs(image, board, h, square_mm=self.square_mm()) if grid else (image.copy(), None)
        pieces = self.detect_piece_tops(image, h)
        result = {'board': board, 'pieces': pieces, 'detected_piece_markers': len(pieces),
                  'input': str(current['source']),
                  'input_sha256': hashlib.sha256(current['source'].read_bytes()).hexdigest(),
                  'elapsed_seconds': time.perf_counter() - start, 'opencv': cv2.__version__, 'robot_ready': False}
        camera = current.get('camera')
        if camera:
            result['camera_geometry_id'] = geometry_id(camera)
        result['metric'] = metric_result(board, pieces, camera, image.shape, self.config.get('geometry', {}),
                                         current.get('robot_sample'), current.get('handeye'))
        annotated = annotate_pieces(grid_image, pieces)
        save_image(folder/'annotated.png', annotated)
        if top is not None:
            save_image(folder/'board.png', top)
        write_json(folder/'result.json', result)
        current.update(result=result, result_path=folder/'result.json', annotated=annotated, top=top)
        ids = sorted({p['id'] for p in pieces})
        self.record('recognition', board['status'], f'{len(ids)} IDs; {result["elapsed_seconds"]:.2f} s; {folder.name}')
        return result

    def uses_symbols(self):
        """Piece identity from chess-symbol inserts ([vision] pieces = "symbols") instead of ArUco IDs."""
        return self.config.get('vision', {}).get('pieces', 'aruco') == 'symbols'

    def detect_piece_tops(self, image, h=None):
        if not self.uses_symbols():
            return detect_pieces(image, h, square_mm=self.square_mm())
        vision = self.config.get('vision', {})
        insert = float(vision.get('insert_px', symbol_detector.DEFAULT_INSERT_PX))
        detect = (symbol_detector.detect_symbols if vision.get('classifier', 'fast') == 'full'
                  else symbol_detector.detect_symbols_fast)
        return symbol_detector.as_marker_pieces(detect(image, insert), insert)

    def identified(self, result):
        """Symbol pieces carry no IDs: per-match IDs from the expected positions (ArUco: unchanged)."""
        if not any(p.get('identity_source') == 'symbol' for p in result.get('pieces', [])):
            return result  # ArUco records (or saved ArUco results) keep their marker IDs
        if self.match is None:
            return select_start_symbols(result)
        return assign_symbol_ids(result, self.match, self.positions)

    def detected(self):
        if self.current is None or self.current['result'] is None:
            raise ValueError('Run the recognition on the current image first.')
        return self.current['result']

    # ---- match ----
    def start_match(self, white_side, confirmed=False, robot_color=None):
        """`robot_color` ('white' | 'black'): the side the robot plays, fixed for the whole match."""
        if not confirmed:
            raise ValueError('Confirm the standard starting position and the side of white.')
        if robot_color is not None and robot_color not in ROBOT_COLORS:
            raise ValueError('Robot colour must be white or black.')
        result = self.identified(self.detected())
        match = create_match(result, uuid4().hex, white_side)
        match['robot_color'] = robot_color
        if any(p.get('identity_source') == 'symbol' for p in result['pieces']):
            match['symbol_type_mismatches'] = symbol_type_check(match, result)
            if len(match['symbol_type_mismatches']) > MAX_TYPE_MISMATCHES:
                raise ValueError('Too many piece types differ from the starting position: '
                                 + ', '.join(f"{w['square']} {w['seen']}" for w in match['symbol_type_mismatches']))
        folder = self.folder('new-match')
        write_json(folder/'match.json', match)
        self.match = match
        self.board = chess.Board(match['starting_fen'])
        self.positions = {i: p['start_square'] for i, p in match['id_mapping'].items()}
        self.reports, self.blocker = [], None
        self.graveyard = {}  # every piece of the full starting position is on the board
        self.used_frames = {str(self.current['source'])}
        self.save_state(folder)
        self.record('match', 'started', match['match_id'])
        return match

    def end_match(self):
        """Close the current match (e.g. to choose another robot colour). The graveyard stays: its pieces are still
        physical obstacles until the next match starts from the full starting position."""
        if self.match is None:
            raise ValueError('No active match.')
        match_id = self.match['match_id']
        folder = self.folder('match-end')
        self.save_state(folder)
        self.match, self.board, self.positions = None, chess.Board(), {}
        self.reports, self.blocker = [], None
        self.record('match', 'ended', match_id)
        return {'match_id': match_id}

    def robot_color(self):
        color = (self.match or {}).get('robot_color')
        if color not in ROBOT_COLORS:
            raise ValueError('No robot colour is stored for this match: choose it and start a new match.')
        return color

    def robot_to_move(self):
        return self.board.turn == (self.robot_color() == 'white')

    def execution_failed(self, detail, uci=None, safety=None):
        """A failed robot execution (an interrupted castling or capture, a status poll that timed out although the
        bridge finished, a protective stop) leaves the physical board unknown. The blocker stops every further robot
        move until a recovery check (or the capture photo check) reconciles board and match."""
        self.blocker = {'reason': 'robot_execution_failed', 'detail': str(detail)[:600], 'uci': uci,
                        'safety': safety, 'frame': None, 'utc': utc()}
        if self.match is not None:
            self.save_state(self.folder('robot-failure'))
        self.record('robot-execution', 'robot_execution_failed', f'{uci or "-"}: {str(detail)[:300]}')
        return self.blocker

    def check_capture_removed(self, square):
        """Photo check before the robot continues a capture: on the current (new) frame the capture square is empty
        and every other piece stands where the accepted position expects it.

        Passing also reconciles a `robot_execution_failed` blocker: an interrupted capture leaves exactly this state.
        Returns the saved report; report['ok'] False lists the problems (nothing is committed)."""
        if self.match is None:
            raise ValueError('Start a match first.')
        if self.blocker and self.blocker.get('reason') != 'robot_execution_failed':
            raise ValueError('Restore the last accepted position first, then run the recovery check.')
        result = self.identified(self.detected())
        frame = str(self.current['source'])
        if frame in self.used_frames:
            raise ValueError('This saved image has already been used. Save a new image.')
        observation = locate(result, self.match, self.positions, self.match['match_id'])
        seen = observation.get('positions', {})
        others = {i: sq for i, sq in self.positions.items() if sq != square}
        on_square = sorted((i for i, sq in seen.items() if sq == square), key=int)
        moved = sorted((i for i, sq in seen.items() if i in others and sq != others[i]), key=int)
        unseen = sorted(set(others)-set(seen), key=int)
        problems = []
        if observation['status'] != 'positions_observed':
            problems.append(f"observation {observation['status']}")
        if on_square:
            problems.append(f"{square} is not empty (ID {', '.join(on_square)})")
        if moved:
            problems.append('moved: '+', '.join(f'ID {i} {others[i]}→{seen[i]}' for i in moved))
        if unseen:
            problems.append(f"{len(unseen)} other piece(s) not seen (hand over the board?)")
        report = {'kind': 'capture_removed_check', 'square': square, 'ok': not problems, 'problems': problems,
                  'frame': str(self.current['result_path']), 'image_sha256': result.get('input_sha256'),
                  'observation': observation, 'warnings': vision_warnings(observation),
                  'blocker_before': copy.deepcopy(self.blocker)}
        folder = self.folder('capture-check')
        write_json(folder/'check.json', report)
        self.used_frames.add(frame)
        if report['ok'] and self.blocker:
            self.blocker = None  # photo reconciliation of the interrupted capture
        self.save_state(folder)
        self.record('capture-check', 'ok' if report['ok'] else 'rejected', '; '.join(problems) or square)
        return report

    def sequence(self):
        return {'match_id': self.match['match_id'], 'reports': copy.deepcopy(self.reports),
                'last_accepted_fen': self.board.fen(), 'chess_version': chess.__version__}

    def save_state(self, folder):
        # Immutable snapshots. Failed attempts remain separately in their own operation folders.
        if not (folder/'match.json').exists():
            write_json(folder/'match.json', self.match)
        write_json(folder/'sequence.json', self.sequence())
        write_json(folder/'panel-state.json', {'positions': self.positions, 'blocker': self.blocker,
                   'used_frames': sorted(self.used_frames), 'graveyard': self.graveyard, 'robot_ready': False})

    def observe(self, recovery=False):
        if self.match is None:
            raise ValueError('Start a match from the full starting position first.')
        result = self.identified(self.detected())
        frame = str(self.current['source'])
        if frame in self.used_frames:
            raise ValueError('This saved image has already been used. Save a new image.')
        if self.blocker and not recovery:
            raise ValueError('Restore the last accepted position first, then run the recovery check.')
        try:
            observation = locate(result, self.match, self.positions, self.match['match_id'])
        except ValueError as error:
            self.blocker = {'frame': str(self.current['result_path']), 'reason': str(error)}
            folder = self.folder('rejected-frame')
            self.save_state(folder)
            raise
        folder = self.folder('recovery' if recovery else 'move')
        report = {'frame': str(self.current['result_path']), 'image_sha256': result['input_sha256'],
                  'kind': 'move', 'observation': observation}
        candidate_board = self.board.copy()
        if recovery:
            valid = (observation['status'] == 'positions_observed' and observation['positions'] == self.positions
                     and not observation.get('offboard_ids'))
            report['recovery_verified'] = valid
            status = 'recovery_verified' if valid else 'recovery_failed'
            candidate_positions = self.positions
        else:
            report['move'], candidate_positions = assess_move(candidate_board, self.positions, observation)
            status = report['move']['status']
        write_json(folder/'observation.json', report)
        annotated = render(self.current['image'], result['pieces'], report)
        save_image(folder/'annotated.png', annotated)
        self.used_frames.add(frame)
        if recovery:
            self.blocker = None if valid else {'frame': report['frame'], 'reason': status}
        elif status in ACCEPTED:
            commit_reference(self.match, observation, report['move'])
            self.board, self.positions = candidate_board, candidate_positions
            self.reports.append(report)
        elif status in ('uncertain_observation', 'ambiguous_move'):
            # Not every piece was seen (hand over the board), or a missed same-type piece leaves more than one
            # consistent move: no information, no lock; the next frame decides. Nothing is committed either way.
            pass
        elif status == 'no_observed_move' and all(self.positions.get(i) == sq
                                                  for i, sq in observation['positions'].items()):
            # Every SEEN piece is where expected; unseen ones (hand, missed glyph) are no evidence. An unchanged
            # board is an inspection, not a chess half-move.
            pass
        else:
            self.blocker = {'frame': report['frame'], 'reason': status}
        self.save_state(folder)
        self.record('recovery' if recovery else 'move', status, report.get('move', {}).get('uci', ''))
        return {'report': report, 'status': status, 'image': annotated,
                'warnings': vision_warnings(observation, report.get('move'))}

    # ---- automatic play ----
    def peek_result(self, result):
        """Move estimate from a recognition result without changing or saving the match state."""
        if self.match is None:
            raise ValueError('No match.')
        result = self.identified(result)
        try:
            observation = locate(result, self.match, self.positions, self.match['match_id'])
        except ValueError as error:
            return {'status': 'locate_error', 'detail': str(error), 'detected': len(result.get('pieces', [])),
                    'warnings': []}
        move, _ = assess_move(self.board.copy(), self.positions, observation)
        return {'status': move['status'], 'uci': move.get('uci'), 'san': move.get('san'),
                'missing': len(move.get('missing_ids', [])), 'detected': len(result.get('pieces', [])),
                'warnings': vision_warnings(observation, move)}

    def peek_move(self, base_url):
        """A fresh camera frame in memory only (not saved, not recorded): what does the board show now?"""
        _, bundle, image = camera_capture(base_url)
        pieces = self.detect_piece_tops(image, None)
        result = {'pieces': pieces, 'board': {'status': 'not_requested'},
                  'camera_geometry_id': geometry_id(bundle['camera'])}
        return dict(self.peek_result(result), frame=bundle.get('frame_number'))

    def commit_robot_move(self, uci, note=''):
        """Commit the robot's own executed move from the execution, not from a photo (the operator may already be
        moving). The photo afterwards only cross-checks it (peek), without locking the match."""
        if self.match is None:
            raise ValueError('No match.')
        move = chess.Move.from_uci(uci)
        updated, changes, removals, kind = move_effects(self.board, self.positions, move)
        h = np.asarray(self.match['H_reference_top_to_image'], float)
        points = dict(self.match['reference_points_px'])
        for change in changes:
            points[change['id']] = project([square_xy(change['to'])], h)[0].tolist()
        for removal in removals:
            points.pop(removal['id'], None)
        self.match['reference_points_px'] = points
        san = self.board.san(move)
        before = self.board.fen()
        self.board.push(move)
        self.positions = updated
        self.blocker = None
        # kind 'move' (the advisor replays only 'move'/'startup'); source tells it came from the execution.
        report = {'kind': 'move', 'frame': None, 'source': 'robot_execution', 'note': note,
                  'move': {'status': 'legal_move', 'uci': uci, 'san': san, 'changes': changes, 'removals': removals,
                           'move_kind': kind, 'state_updated': True, 'fen_before': before,
                           'fen_after': self.board.fen(), 'source': 'robot_execution'}}
        self.reports.append(report)
        folder = self.folder('robot-move')
        write_json(folder/'observation.json', report)
        self.save_state(folder)
        self.record('move', 'robot_executed', uci)
        return report

    def suggestion(self, engine_path='', seconds=2):
        if self.match is None:
            raise ValueError('No match yet.')
        result = advise(self.match, self.sequence(), resolve_engine(engine_path or None), seconds=seconds)
        if self.blocker:
            result['observation_blockers'].append(copy.deepcopy(self.blocker))
            result['physical_board_requires_verification'] = True
        folder = self.folder('stockfish')
        self.save_state(folder)
        write_json(folder/'suggestion.json', result)
        self.record('stockfish', result['status'], json.dumps(result['recommendation'], ensure_ascii=False))
        return result
