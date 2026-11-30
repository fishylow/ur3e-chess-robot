"""Panel session (backend.py) without hardware: match, moves, recovery, capture check, board touch, camera protocol,
configuration files."""
import base64
import copy
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import backend  # first: puts vision/ on sys.path
from board_touch import CORNERS, squares
import configuration
import graveyard
from configuration import EXAMPLE_CONFIG, read_config
from metric_geometry import rigid, transform

PHOTOS = backend.ROOT/'tests/fixtures/start_position_photos'
CONFIG = read_config(EXAMPLE_CONFIG)
HANDEYE_EXAMPLE = backend.ROOT/'panel/calibration/handeye.example.json'
# Keys of a vision/handeye.py calibrate() result.
HANDEYE_KEYS = {'valid', 'method', 'opencv', 'method_comparison_vs_park', 'camera_geometry_id', 'frame', 'unit',
                'T_flange_camera', 'T_base_target', 'residuals', 'fit_count', 'check_count', 'limits',
                'independent_board_accuracy_verified', 'calibration_id'}


class ConfigTests(unittest.TestCase):
    def test_site_config_is_preferred_else_the_example(self):
        with tempfile.TemporaryDirectory() as temp:
            site = Path(temp)/'config.toml'
            with patch.object(configuration, 'SITE_CONFIG', site):
                self.assertEqual(configuration.config_path(), EXAMPLE_CONFIG)
                session = backend.Session(runs=temp)
                self.assertEqual(session.config_source, str(EXAMPLE_CONFIG))
                self.assertTrue(configuration.is_example(session.config_source))
                site.write_text('[camera]\nbase_url = "http://192.0.2.99:8080"\n', encoding='utf-8')
                self.assertEqual(configuration.config_path(), site)
                self.assertEqual(read_config()['camera']['base_url'], 'http://192.0.2.99:8080')
                self.assertFalse(configuration.is_example(site))
        self.assertEqual(configuration.config_path('other.toml'), Path('other.toml'))

    def test_example_config_has_every_key_the_panel_reads(self):
        for section, keys in {'camera': ['base_url'], 'robot': ['host', 'port', 'script_port', 'rtde_port', 'model'],
                              'gripper': ['url', 'tool_index'], 'engine': ['path', 'seconds'],
                              'geometry': ['square_mm', 'marker_height_mm', 'a1_corner'],
                              'calibration': ['touch_fit_limit_mm', 'board_compare_limit_mm', 'fingertip_tcp_mm',
                                              'handeye_file'],
                              'motion': ['base_url'], 'vision': ['pieces', 'classifier', 'insert_px']}.items():
            for key in keys:
                self.assertIn(key, CONFIG[section], f'{section}.{key}')
        self.assertNotIn('mode', CONFIG['motion'])  # runtime state, not configuration
        with tempfile.TemporaryDirectory() as temp:
            session = backend.Session(copy.deepcopy(CONFIG), runs=temp)
            self.assertEqual(len(session.fingertip_tcp()), 3)
        self.assertEqual(graveyard.check_settings(CONFIG['graveyard']), graveyard.DEFAULT)
        self.assertTrue((backend.ROOT/CONFIG['calibration']['handeye_file']).samefile(HANDEYE_EXAMPLE))

    def test_handeye_example_has_the_result_schema_but_is_not_accepted(self):
        data = json.loads(HANDEYE_EXAMPLE.read_text(encoding='utf-8'))
        self.assertEqual(set(data), HANDEYE_KEYS)
        t = rigid(data['T_flange_camera'])
        self.assertAlmostEqual(np.linalg.norm(t[:3, 3]), .1, delta=.02)  # camera about 10 cm from the flange
        self.assertGreater(t[2, 2], .99)                                  # looking along tool0 +z
        self.assertFalse(data['valid'])
        self.assertEqual(len(data['residuals']), data['fit_count'] + data['check_count'])
        with tempfile.TemporaryDirectory() as temp:
            session = backend.Session(copy.deepcopy(CONFIG), runs=temp)
            with self.assertRaisesRegex(ValueError, 'Not an accepted'):
                session.load_handeye(HANDEYE_EXAMPLE)
            self.assertIsNone(session.handeye)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.session = backend.Session(copy.deepcopy(CONFIG), runs=self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def frame(self, number):
        result_path = PHOTOS / f'IMG_{number}/result.json'
        result = json.loads(result_path.read_text(encoding='utf-8'))
        folder = self.session.folder('test-frame')
        self.session.current = {'source': folder / 'input.jpg', 'folder': folder,
            'result': result, 'result_path': result_path,
            'image': backend.np.zeros((20, 20, 3), dtype=backend.np.uint8)}

    def start(self):
        self.frame(1339)
        return self.session.start_match('bottom', True)

    def test_start_requires_confirmation_and_unique_complete_reference(self):
        self.frame(1339)
        with self.assertRaises(ValueError):
            self.session.start_match('bottom')
        self.session.current['result']['pieces'].pop()
        with self.assertRaises(ValueError):
            self.session.start_match('bottom', True)
        self.assertIsNone(self.session.match)

    def test_photos_legal_illegal_recovery_then_replay(self):
        from stockfish_advisor import replay
        self.start()
        for n, status in [(1342, 'legal_move_partial_observation'), (1343, 'legal_move'), (1344, 'illegal_move')]:
            self.frame(n)
            self.assertEqual(self.session.observe()['status'], status)
        fen = self.session.board.fen()
        self.assertIsNotNone(self.session.blocker)
        self.frame(1343)
        with self.assertRaises(ValueError):
            self.session.observe()
        self.assertEqual(self.session.observe(recovery=True)['status'], 'recovery_verified')
        self.assertIsNone(self.session.blocker)
        self.assertEqual(self.session.board.fen(), fen)
        board, _, blockers = replay(self.session.match, self.session.sequence())
        self.assertEqual([m.uci() for m in board.move_stack], ['e2e4', 'd7d6'])
        self.assertEqual(blockers, [])
        attempts = list(self.session.path.glob('*/observation.json'))
        self.assertEqual(len(attempts), 4)
        self.assertTrue(any('illegal_move' in p.read_text() for p in attempts))

    def test_ambiguous_move_neither_commits_nor_locks(self):
        """A missed same-type piece can leave two consistent moves (vision returns ambiguous_move): nothing is
        committed and no blocker is set, so the next frame can decide."""
        self.start()
        fen = self.session.board.fen()
        original = backend.assess_move

        def ambiguous(board, expected, observation):
            move, positions = original(board, expected, observation)
            return dict(move, status='ambiguous_move', state_updated=False), dict(expected)
        backend.assess_move = ambiguous
        try:
            self.frame(1342)
            self.assertEqual(self.session.observe()['status'], 'ambiguous_move')
        finally:
            backend.assess_move = original
        self.assertIsNone(self.session.blocker)
        self.assertEqual(self.session.board.fen(), fen)
        self.frame(1342)
        self.assertEqual(self.session.observe()['status'], 'legal_move_partial_observation')

    def test_peek_does_not_change_the_match(self):
        # A peek commits nothing, saves nothing and sets no blocker.
        self.start()
        fen, before = self.session.board.fen(), set(self.session.path.iterdir())
        for n, status in [(1339, 'no_observed_move'), (1342, 'legal_move_partial_observation'), (1344, 'illegal_move')]:
            result = json.loads((PHOTOS / f'IMG_{n}/result.json').read_text(encoding='utf-8'))
            peek = self.session.peek_result(result)
            self.assertEqual(peek['status'], status)
        self.assertEqual(self.session.board.fen(), fen)
        self.assertIsNone(self.session.blocker)
        self.assertEqual(set(self.session.path.iterdir()), before)
        self.assertEqual(self.session.peek_result(json.loads((PHOTOS / 'IMG_1342/result.json').read_text(
            encoding='utf-8')))['uci'], 'e2e4')

    def test_reusing_capture_and_unchanged_board(self):
        self.start()
        with self.assertRaises(ValueError):
            self.session.observe()
        self.frame(1339)
        self.assertEqual(self.session.observe()['status'], 'no_observed_move')
        self.assertIsNone(self.session.blocker)
        self.assertEqual(len(self.session.reports), 0)

    def test_recovery_demands_complete_exact_positions(self):
        self.start()
        self.frame(1342)
        self.assertEqual(self.session.observe(True)['status'], 'recovery_failed')
        self.assertIsNotNone(self.session.blocker)
        self.assertEqual(self.session.board.fen(), backend.chess.STARTING_FEN)

    def test_duplicate_markers_block_progress(self):
        self.start()
        self.frame(1342)
        self.session.current['result']['pieces'].append(copy.deepcopy(self.session.current['result']['pieces'][0]))
        with self.assertRaises(ValueError):
            self.session.observe()
        self.assertIsNotNone(self.session.blocker)
        self.assertTrue(list(self.session.path.glob('*/panel-state.json')))

    def test_new_match_resets_ids_and_state_without_deleting_old_match(self):
        first = self.start()
        self.frame(1342)
        self.session.observe()
        second = self.start()
        self.assertNotEqual(first['match_id'], second['match_id'])
        self.assertEqual(self.session.reports, [])
        self.assertEqual(len(list(self.session.path.glob('*new-match/match.json'))), 2)

    def test_import_preserves_source_invalid_input_clears_current(self):
        source = Path(self.temp.name) / 'input.png'
        Image.new('RGB', (120, 120), 'white').save(source)
        original = source.read_bytes()
        self.session.import_image(source)
        self.assertEqual(self.session.current['source'].read_bytes(), original)
        result = self.session.detect(False)
        self.assertEqual(result['pieces'], [])
        self.assertEqual(source.read_bytes(), original)
        with self.assertRaises(Exception):
            self.session.import_image(Path(self.temp.name) / 'missing.jpg')
        self.assertIsNone(self.session.current)

    def remove_square(self, square):
        """The current frame without the piece expected on `square` (as if it had been taken off the board)."""
        ids = {i for i, sq in self.session.positions.items() if sq == square}
        result = self.session.current['result']
        result['pieces'] = [p for p in result['pieces'] if str(p['id']) not in ids]

    def test_robot_colour_is_fixed_per_match(self):
        match = self.start()
        self.assertIsNone(match['robot_color'])
        with self.assertRaisesRegex(ValueError, 'No robot colour'):
            self.session.robot_to_move()
        self.frame(1339)
        match = self.session.start_match('bottom', True, 'black')
        self.assertEqual(self.session.robot_color(), 'black')
        self.assertFalse(self.session.robot_to_move())  # white (human) starts
        saved = json.loads(next(self.session.path.glob('*-new-match/match.json'), None).read_text(encoding='utf-8'))
        self.assertIn('robot_color', saved)
        self.frame(1339)
        with self.assertRaisesRegex(ValueError, 'white or black'):
            self.session.start_match('bottom', True, 'red')
        self.assertEqual(self.session.match['match_id'], match['match_id'])
        self.assertEqual(self.session.end_match()['match_id'], match['match_id'])
        self.assertIsNone(self.session.match)
        with self.assertRaises(ValueError):
            self.session.end_match()

    def test_execution_failure_blocks_until_recovery(self):
        # A failed execution (e.g. a castling rook step, a status poll timeout) leaves the board unknown.
        self.start()
        blocker = self.session.execution_failed('Execution timeout (waiting for MoveIt result)', 'e1g1',
                                                {'safety_mode': 3, 'ok': False})
        self.assertEqual(blocker['reason'], 'robot_execution_failed')
        self.assertTrue(list(self.session.path.glob('*-robot-failure/panel-state.json')))
        self.frame(1342)
        with self.assertRaisesRegex(ValueError, 'Restore the last accepted position'):
            self.session.observe()
        self.frame(1339)
        self.assertEqual(self.session.observe(recovery=True)['status'], 'recovery_verified')
        self.assertIsNone(self.session.blocker)

    def test_capture_removed_needs_empty_square_and_unchanged_rest(self):
        # Before the robot continues a capture, a photo must show the capture square empty.
        self.start()
        self.frame(1339)
        report = self.session.check_capture_removed('d7')
        self.assertFalse(report['ok'])
        self.assertTrue(any('d7 is not empty' in p for p in report['problems']))
        self.frame(1342)  # e2-e4 played meanwhile: another piece moved
        self.remove_square('d7')
        report = self.session.check_capture_removed('d7')
        self.assertFalse(report['ok'])
        self.assertTrue(any(p.startswith('moved') or 'not seen' in p for p in report['problems']), report['problems'])
        self.frame(1339)
        self.remove_square('d7')
        self.session.execution_failed('Grasp check failed', 'e4d5')
        report = self.session.check_capture_removed('d7')
        self.assertTrue(report['ok'], report['problems'])
        self.assertIsNone(self.session.blocker)  # photo reconciliation of the interrupted capture
        with self.assertRaisesRegex(ValueError, 'already been used'):
            self.session.check_capture_removed('d7')
        self.assertEqual(len(list(self.session.path.glob('*-capture-check/check.json'))), 3)
        self.assertEqual(self.session.board.fen(), backend.chess.STARTING_FEN)  # nothing committed

    def test_capture_check_refuses_other_blockers(self):
        self.start()
        self.session.blocker = {'reason': 'illegal_move', 'frame': 'x'}
        self.frame(1339)
        self.remove_square('d7')
        with self.assertRaisesRegex(ValueError, 'Restore the last accepted position'):
            self.session.check_capture_removed('d7')

    def test_vision_warnings_are_passed_on(self):
        # Contract with vision/match_tracker.py: locate/assess_move may carry an optional `warnings` list.
        self.start()
        real = backend.locate
        with patch('backend.locate', side_effect=lambda *a: dict(real(*a), warnings=['reference shift 2.4 px'])):
            peek = self.session.peek_result(json.loads((PHOTOS / 'IMG_1342/result.json').read_text(encoding='utf-8')))
            self.assertEqual(peek['warnings'], ['reference shift 2.4 px'])
            self.frame(1342)
            self.assertEqual(self.session.observe()['warnings'], ['reference shift 2.4 px'])
        self.assertEqual(backend.vision_warnings({'warnings': ['a', 'b']}, {'warnings': ['b']}, None, {}), ['a', 'b'])

    def test_engine_retains_blocker_and_full_history(self):
        self.start()
        for n in (1342, 1343, 1344):
            self.frame(n)
            self.session.observe()
        try:
            engine = backend.resolve_engine()
        except ValueError:
            self.skipTest('The engine test needs Stockfish.')
        result = self.session.suggestion(engine, .1)
        self.assertEqual(result['accepted_moves_uci'], ['e2e4', 'd7d6'])
        self.assertTrue(result['physical_board_requires_verification'])
        self.assertEqual(result['observation_blockers'][-1]['reason'], 'illegal_move')
        self.assertFalse(result['robot_ready'])


class TouchSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.session = backend.Session(copy.deepcopy(CONFIG), runs=self.temp.name)
        # The synthetic touches below use a 45 mm square, a 4 mm limit and a 0/1/197 mm fingertip; pin them so the
        # fitting logic is tested independently of the configuration file.
        config = self.session.config
        config['geometry'] = dict(config.get('geometry', {}), square_mm=45.)
        config['calibration'] = dict(config.get('calibration', {}), touch_fit_limit_mm=4.,
                                     fingertip_tcp_mm=[0., 1., 197.])
        self.board = transform(cv2.Rodrigues(np.array([.004, 0, .4]))[0], [.1, -.45, -.12])
        self.corner = 'a1'
        self.offset, self.stationary = [0, 0, .233, 0, 0, 0], True

    def robot_state(self):
        # Fingertip (config 0/1/197 mm) on the corner; the controller's active TCP is deliberately different.
        x, y = CORNERS[self.corner]
        point = (self.board @ [x*.045, y*.045, 0, 1])[:3]
        rotation = cv2.Rodrigues(np.array([np.pi, 0, .3]))[0]  # flange z pointing down
        flange = transform(rotation, point - rotation @ [0, .001, .197])
        return {'stationary': self.stationary, 'age_seconds': .01, 'tool_frame': 'tool0',
                'T_base_flange': flange.tolist(), 'T_base_tcp': (flange @ transform(np.eye(3), self.offset[:3])).tolist(),
                'tcp_offset': self.offset}

    def touch(self, corner):
        self.corner = corner
        return self.session.touch_sample(self, corner)

    def test_touch_fit_and_camera_comparison(self):
        with self.assertRaises(ValueError):
            self.session.compare_board()
        for corner in CORNERS:
            counts = self.touch(corner)['counts']
        self.assertEqual(counts, {c: 1 for c in CORNERS})
        result = self.session.solve_touch()
        self.assertTrue(result['valid'], result['reasons'])
        np.testing.assert_allclose(result['T_base_board'], self.board, atol=1e-9)
        metric = {'robot_valid': True, 'configuration': {'square_mm': 45.}, 'T_base_board': self.board.tolist(),
                  'squares': [{'square': s['square'], 'centre_robot_m': s['centre_base_m']} for s in squares(self.board, .045)]}
        self.session.current = {'result': {'metric': metric}, 'result_path': self.session.path/'x.json'}
        self.assertTrue(self.session.compare_board()['valid'])
        self.session.reset_touch()
        self.assertIsNone(self.session.board_touch)

    def test_touch_accepts_below_four_mm_and_rejects_above(self):
        for residual, accepted in ((.0039, True), (.0041, False)):
            with self.subTest(residual=residual):
                self.session.reset_touch()
                for corner in CORNERS:
                    self.touch(corner)
                # Uniform expansion gives the same known residual at all four corners.
                scale = 1 + residual / (.18 * np.sqrt(2))
                for touch in self.session.touches:
                    point = np.asarray(touch['position_m'])
                    touch['position_m'] = ((point-self.board[:3, 3])*scale+self.board[:3, 3]).tolist()
                result = self.session.solve_touch()
                self.assertAlmostEqual(max(result['residuals_m'].values()), residual)
                self.assertEqual(result['valid'], accepted)
                self.assertEqual(result['limit_m'], .004)
                self.assertEqual(backend.fit_board(self.session.touches, .045)['valid'], accepted)
                self.assertEqual(self.session.board_touch is not None, accepted)

    def test_touch_uses_configured_fingertip_not_controller_tcp(self):
        # The controller's active TCP (here 0/0/30.6 mm) is recorded, but the configured fingertip is used.
        self.offset = [0, 0, .0306, 0, 0, 0]
        self.touch('a1')
        touch = self.session.touches[-1]
        np.testing.assert_allclose(touch['position_m'], self.board[:3, 3], atol=1e-9)
        self.assertFalse(touch['controller_tcp_matches'])
        self.assertEqual(touch['fingertip_tcp_m'], [0, .001, .197])
        self.stationary = False
        with self.assertRaises(ValueError):
            self.touch('h1')
        self.stationary = True
        del self.session.config['calibration']['fingertip_tcp_mm']
        with self.assertRaisesRegex(ValueError, 'fingertip_tcp_mm'):
            self.touch('h1')
        self.assertEqual(len(self.session.touches), 1)

    def test_shifted_board_is_saved_and_reloaded_without_retouching(self):
        # The board is pushed away from the robot and only the shift is entered.
        with self.assertRaisesRegex(ValueError, 'board touch'):
            self.session.shift_touch(30)
        for corner in CORNERS:
            self.touch(corner)
        touched = self.session.solve_touch()
        shifted = self.session.shift_touch(30, 34, 2)
        self.assertEqual(self.session.board_touch['T_base_board'], shifted['T_base_board'])
        self.assertNotEqual(shifted['T_base_board'], touched['T_base_board'])
        saved = json.loads(Path(shifted['path']).read_text(encoding='utf-8'))
        self.assertEqual(len(saved['touches']), 4)
        self.assertEqual(saved['shifts'][0]['a_side_mm'], 30)
        self.assertIn('reach', saved)
        self.session.reset_touch()
        loaded = self.session.load_touch(shifted['path'])
        np.testing.assert_allclose(loaded['T_base_board'], shifted['T_base_board'], atol=1e-9)
        self.assertEqual(loaded['source'], 'tcp_touch+shift')
        request = self.session.move_request('e2', 'e4', 'e2')
        self.assertEqual(request['T_base_board'], loaded['T_base_board'])

    def test_touch_after_load_or_shift_starts_new_series(self):
        # A touch after a load or a shift starts a new series: it is never fitted together with touches of an
        # earlier board position.
        for corner in CORNERS:
            self.touch(corner)
        solved = self.session.solve_touch()
        saved = next(self.session.path.glob('*-board-touch/board-touch.json'))
        loaded = self.session.load_touch(saved)
        self.assertEqual(loaded['loaded_from'], str(saved.resolve()))
        self.assertEqual(len(self.session.touches), 4)
        first = self.touch('a1')
        self.assertTrue(first['new_series'])
        self.assertEqual(first['counts'], {'a1': 1, 'h1': 0, 'a8': 0, 'h8': 0})
        self.assertEqual(len(self.session.touches), 1)
        np.testing.assert_allclose(self.session.board_touch['T_base_board'], solved['T_base_board'])  # until solved
        self.assertFalse(self.touch('h1')['new_series'])
        self.assertEqual(len(self.session.touches), 2)
        for corner in ('a8', 'h8'):
            self.touch(corner)
        self.session.solve_touch()
        self.session.shift_touch(10)
        self.assertTrue(self.touch('a1')['new_series'])
        self.assertEqual(len(self.session.touches), 1)

    def test_load_touch_searches_only_this_runs_folder(self):
        for corner in CORNERS:
            self.touch(corner)
        self.session.solve_touch()
        saved = next(self.session.path.glob('*-board-touch/board-touch.json')).resolve()
        later = backend.Session(self.session.config, runs=self.temp.name)
        self.assertEqual(later.load_touch()['loaded_from'], str(saved))
        self.assertTrue(list(later.path.glob('*-board-touch-loaded/board-touch.json')))
        with tempfile.TemporaryDirectory() as other:
            with self.assertRaisesRegex(ValueError, 'No accepted'):
                backend.Session(self.session.config, runs=other).load_touch()

    def test_square_default_matches_the_example_config(self):
        del self.session.config['geometry']['square_mm']
        self.assertEqual(self.session.square_mm(), 46.)
        self.assertEqual(backend.DEFAULT_SQUARE_MM, CONFIG['geometry']['square_mm'])

    def test_handeye_series_closes_after_solve_and_resets(self):
        self.session.calibration_samples = [{'role': 'fit'}]*3
        with self.assertRaises(ValueError):
            self.session.solve_calibration()  # too few samples: the series stays for more samples
        self.assertEqual(len(self.session.calibration_samples), 3)
        self.assertEqual(self.session.reset_calibration(), {'fit': 0, 'check': 0})
        self.assertEqual(self.session.calibration_samples, [])
        path = Path(self.temp.name)/'calibration.json'
        path.write_text(json.dumps({'valid': True, 'frame': 'tool0', 'calibration_id': 'x', 'fit_count': 5}))
        self.assertEqual(self.session.load_handeye(path)['calibration_id'], 'x')
        path.write_text(json.dumps({'valid': False, 'frame': 'tool0', 'calibration_id': 'y'}))
        with self.assertRaises(ValueError):
            self.session.load_handeye(path)
        self.assertEqual(self.session.handeye['calibration_id'], 'x')

    def test_move_request_needs_touch_fit_and_occupancy(self):
        with self.assertRaisesRegex(ValueError, 'board touch'):
            self.session.move_request('e2', 'e4', 'e2')
        for corner in CORNERS:
            self.touch(corner)
        self.assertTrue(self.session.solve_touch()['valid'])
        with self.assertRaisesRegex(ValueError, 'occupied squares'):
            self.session.move_request('e2', 'e4', '')  # no match, no manual occupancy
        request = self.session.move_request(' E2', 'e4 ', 'f2 d2 e2 d2')
        self.assertEqual(request['move'], {'from': 'e2', 'to': 'e4'})
        self.assertEqual(request['occupied'], ['d2', 'e2', 'f2'])
        np.testing.assert_allclose(request['T_base_board'], self.board, atol=1e-9)
        with self.assertRaises(ValueError):
            self.session.move_request('e2', 'e9', 'e2')
        self.assertEqual(request['grasp'], 'axis')
        self.assertEqual(self.session.move_request('e2', 'e4', 'e2', 'diagonal')['grasp'], 'diagonal')
        with self.assertRaisesRegex(ValueError, 'grasp mode'):
            self.session.move_request('e2', 'e4', 'e2', 'sideways')
        self.session.match = {'match_id': 'test'}  # occupancy from the tracked game (start position)
        self.assertEqual(len(self.session.move_request('e2', 'e4', '')['occupied']), 32)


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.session = backend.Session(copy.deepcopy(CONFIG), runs=self.temp.name)
        buffer = io.BytesIO()
        Image.new('RGB', (64, 48), 'green').save(buffer, format='PNG')
        self.png = buffer.getvalue()
        test = self
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/snapshot.json':
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps({'schema': 1, 'frame_number': 42,
                        'received_utc': 'test-timestamp', 'camera': {'serial': 'mock-camera',
                        'width': 64, 'height': 48, 'intrinsics': {'fx': 60, 'fy': 60,
                        'ppx': 32, 'ppy': 24, 'model': 'none', 'coeffs': [0]*5}},
                        'image_png_base64': base64.b64encode(test.png).decode()}).encode())
                elif self.path == '/snapshot.png':
                    self.send_response(200)
                    self.send_header('X-Frame-Number', '42')
                    self.send_header('X-Camera-Serial', 'mock-camera')
                    self.send_header('X-Received-UTC', 'test-timestamp')
                    self.end_headers()
                    self.wfile.write(test.png)
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"ready":true,"camera":{"serial":"mock-camera"}}')
            def log_message(self, *_):
                pass
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def test_snapshot_metadata_and_stale_frame_rejection(self):
        image = self.session.capture(self.url)
        self.assertEqual(image.shape, (48, 64, 3))
        self.assertEqual(self.session.current['source'].read_bytes(), self.png)
        meta = json.loads((self.session.current['folder'] / 'capture.json').read_text())
        self.assertEqual(meta['frame']['camera']['serial'], 'mock-camera')
        with self.assertRaises(ValueError):
            self.session.capture(self.url)
        self.assertIsNone(self.session.current)

    def test_invalid_camera_payload_does_not_create_current_image(self):
        self.png = b'not an image'
        with self.assertRaises(Exception):
            self.session.capture(self.url)
        self.assertIsNone(self.session.current)

if __name__ == '__main__':
    unittest.main()
