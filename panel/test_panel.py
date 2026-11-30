"""Panel window logic (Tk) without hardware: arming, STOP, event pump, safety line, automatic play, Robot tab
gates. Needs a Tk display; never touches the network."""
import copy
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import chess
import numpy as np

try:
    import tkinter as tk
    import app
except ImportError as error:  # tkinter missing
    tk = app = None
    IMPORT_ERROR = str(error)
from configuration import EXAMPLE_CONFIG, read_config

CONFIG = read_config(EXAMPLE_CONFIG)
FOOLS_MATE = 'rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3'
PROTECTIVE = {'ok': False, 'safety_mode': 3, 'safety_name': 'PROTECTIVE_STOP', 'robot_mode': 7,
              'text': 'PROTECTIVE STOP – check the arm and the pieces, then unlock on the pendant · RUNNING'}


class FakeReader:
    def __init__(self, state):
        self.state = state

    def safety(self):
        return dict(self.state)


@unittest.skipIf(app is None, 'tkinter missing')
class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as error:
            raise unittest.SkipTest(f'no Tk display: {error}')
        cls.root.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.window = tk.Toplevel(self.root)
        self.window.withdraw()
        self.panel = app.Panel(self.window, copy.deepcopy(CONFIG), runs=self.temp.name, rtde_monitor=False)
        self.addCleanup(self.close)
        self.panel.motion = MagicMock()
        self.panel.hardware = MagicMock()
        self.panel.hardware.config = self.panel.session.config
        self.panel.hardware.stop.return_value = {'dashboard_stop_acknowledged': True}
        self.game_tab = self.panel.game_tab

    def close(self):
        self.panel.closed = True
        self.panel.camera_tab.live.clear()
        self.window.destroy()

    def arm(self, robot_color='black'):
        self.panel.session.match = {'match_id': 'm1', 'robot_color': robot_color}
        self.game_tab.auto_armed.set(True)
        self.game_tab.auto_watch.set(True)

    def run_task_inline(self):
        """task() → synchronous call; returns the list of (kind, payload)."""
        outcome = []

        def task(label, function, done=None, robot=False):
            try:
                result = function()
                outcome.append(('done', result))
                if done:
                    done(result)
            except Exception as error:
                outcome.append(('error', error))
        return outcome, patch.object(self.panel, 'task', task)

    def test_controller_uses_the_panel_motion_client(self):
        self.assertIs(self.panel.game.motion, self.panel.motion)

    def test_switches_mirror_the_checkboxes(self):
        game = self.panel.game
        self.assertFalse(game.armed.is_set())
        self.game_tab.auto_armed.set(True)
        self.assertTrue(game.armed.is_set())
        game.require_armed()
        self.game_tab.auto_watch.set(True)
        self.assertTrue(game.auto.is_set())
        self.game_tab.auto_armed.set(False)
        with self.assertRaises(ValueError):
            game.require_armed()

    def test_automatic_play_needs_arming_first(self):
        self.game_tab.auto_watch.set(True)
        self.game_tab.watch_changed()
        self.assertFalse(self.game_tab.auto_watch.get())
        self.assertFalse(self.panel.game.auto.is_set())
        self.assertIn('Real execution enabled', self.game_tab.status.get())

    def test_stop_cancels_the_worker_disarms_and_always_stops_the_bridge(self):
        self.arm()
        self.panel.robot_tab.execute_enabled.set(True)
        self.panel.board_test_tab.armed.set(True)
        self.panel.motion.stop.return_value = {'state': 'cancelled'}
        self.panel.stop_robot()
        game = self.panel.game
        self.assertTrue(game.cancel.is_set())
        self.assertFalse(self.game_tab.auto_armed.get())
        self.assertFalse(game.armed.is_set())
        self.assertFalse(self.game_tab.auto_watch.get())
        self.assertFalse(self.panel.robot_tab.execute_enabled.get())
        self.assertFalse(self.panel.board_test_tab.armed.get())
        with self.assertRaisesRegex(RuntimeError, 'STOP'):
            game.check_cancel()
        event = self.panel.events.get(timeout=5)
        while event[0] != 'stop':
            event = self.panel.events.get(timeout=5)
        self.panel.motion.stop.assert_called_once()
        self.panel.hardware.stop.assert_called_once()
        self.panel._handle_event(event)
        self.assertFalse(self.panel.stop_active)

    def test_new_task_clears_the_stop_token(self):
        self.panel.game.cancel.set()
        with patch('app.threading.Thread'):
            self.panel.task('x', lambda: None)
        self.assertFalse(self.panel.game.cancel.is_set())

    def test_poll_survives_a_failing_callback(self):
        self.panel.busy = True
        self.panel.events.put(('done', 'x', {}, lambda _: 1/0))
        self.panel.events.put(('log', 'after', 'error'))
        self.panel.poll()
        self.assertFalse(self.panel.busy)
        self.assertIn('Internal display error', self.panel.status.get())
        self.assertIn('after: error', self.panel.log_text.get('1.0', 'end'))
        self.panel.stop_active = True
        self.panel.events.put(('stop', None))
        with patch.object(self.panel, 'set_text', side_effect=RuntimeError('boom')):
            self.panel.poll()
        self.assertFalse(self.panel.stop_active)

    def test_any_error_disarms(self):
        self.arm()
        self.panel.busy = True
        self.panel.events.put(('error', 'Camera view + photo', 'camera timeout'))
        self.panel.poll()
        self.assertFalse(self.panel.busy)
        self.assertFalse(self.game_tab.auto_armed.get())
        self.assertFalse(self.game_tab.auto_watch.get())
        self.assertIn('camera timeout', self.game_tab.status.get())

    def test_robot_colour_radios_locked_during_match(self):
        self.panel.robot_color.set('black')
        self.panel.session.match = {'match_id': 'm1', 'robot_color': 'white'}
        self.panel.lock_robot_color()
        self.assertEqual(self.panel.robot_color.get(), 'white')
        self.assertTrue(all(str(r.cget('state')) == 'disabled' for r in self.game_tab.color_radios))
        self.panel.session.match = None
        self.panel.lock_robot_color()
        self.assertTrue(all(str(r.cget('state')) == 'normal' for r in self.game_tab.color_radios))

    def test_image_labels_use_identified_pieces(self):
        # Symbol detections carry image-order IDs; they are labelled only after the per-match identification.
        raw = [{'id': 1, 'marker_centre_px': [10, 10], 'identity_source': 'symbol'}]
        identified = [{'id': 17, 'marker_centre_px': [10, 10], 'identity_source': 'symbol'}]
        session = self.panel.session
        session.current = {'image': np.zeros((40, 40, 3), np.uint8), 'result': {'pieces': raw}}
        session.match = {'match_id': 'm1', 'robot_color': 'black'}
        session.positions = {'17': 'e2'}
        with patch.object(session, 'identified', return_value={'pieces': identified}), \
             patch('tabs.game.label_image', return_value=np.zeros((40, 40, 3), np.uint8)) as label:
            self.game_tab.show()
        self.assertEqual(label.call_args.args[1], identified)

    def test_tick_moves_the_robot_or_watches(self):
        self.arm('white')
        with patch.object(self.game_tab, 'robot_move') as robot_move:
            self.game_tab.tick()
        robot_move.assert_called_once()
        self.panel.session.board.push_uci('e2e4')
        with patch('tabs.game.threading.Thread') as thread:
            self.game_tab.tick()
        thread.return_value.start.assert_called_once()
        self.assertTrue(self.game_tab.peeking)

    def test_confirmed_peeks_start_the_move_check(self):
        self.arm()  # robot black, white (the operator) to move
        seen = {'status': 'legal_move', 'uci': 'e2e4', 'san': 'e4', 'frame': 8}
        with patch.object(self.game_tab, 'human_move') as human_move:
            self.game_tab.peeked(dict(seen))
            human_move.assert_not_called()
            self.game_tab.peeked(dict(seen, frame=9))
        human_move.assert_called_once()

    def test_game_over_switches_automatic_play_off(self):
        self.arm('white')
        self.panel.session.board = chess.Board(FOOLS_MATE)
        self.game_tab.tick()
        self.assertFalse(self.game_tab.auto_watch.get())
        self.assertFalse(self.game_tab.auto_armed.get())
        self.assertIn('Game over', self.game_tab.status.get())
        self.arm('white')
        self.game_tab.robot_done({'game_over': '0-1', 'termination': 'CHECKMATE'})
        self.assertFalse(self.game_tab.auto_watch.get())
        self.assertFalse(self.game_tab.auto_armed.get())

    def test_restart_refuses_unknown_busy_or_foreign_bridges(self):
        outcome, inline = self.run_task_inline()
        robot_tab = self.panel.robot_tab
        with inline, patch('tabs.robot.messagebox.askyesno', return_value=True), \
             patch('tabs.robot.subprocess.run', side_effect=AssertionError('no restart')) as run:
            for status, pattern in ((TimeoutError('timed out'), 'unknown'), (RuntimeError('Unauthorized'), 'unknown'),
                                    ({'state': 'executing', 'hardware': 'real'}, 'busy'),
                                    ({'state': 'idle', 'hardware': 'ursim'}, 'ursim')):
                outcome.clear()
                self.panel.motion.request.side_effect = status if isinstance(status, Exception) else None
                self.panel.motion.request.return_value = None if isinstance(status, Exception) else status
                robot_tab.restart_bridge()
                self.assertEqual(outcome[0][0], 'error')
                self.assertRegex(str(outcome[0][1]), pattern)
            run.assert_not_called()
        outcome.clear()
        self.panel.motion.request.side_effect = None
        self.panel.motion.request.return_value = {'state': 'completed', 'hardware': 'mock', 'mode': 'moveit'}
        self.panel.game.mode = 'moveit'
        with inline, patch('tabs.robot.messagebox.askyesno', return_value=True), \
             patch('tabs.robot.subprocess.run', return_value=MagicMock(returncode=0, stdout='ok', stderr='')) as run:
            robot_tab.restart_bridge()
        self.assertEqual(run.call_args.args[0][-2:], ['bridge', 'restart'])
        self.assertTrue(run.call_args.args[0][1].endswith('lab.sh'))
        self.assertEqual(outcome[0][0], 'done')
        self.panel.motion.request.assert_called_with('/mode', {'mode': 'moveit'})  # the mode is restored

    def test_clear_attached_asks_first(self):
        outcome, inline = self.run_task_inline()
        with inline, patch('tabs.robot.messagebox.askyesno', return_value=False):
            self.panel.robot_tab.clear_attached()
        self.panel.motion.clear_attached.assert_not_called()
        self.panel.motion.clear_attached.return_value = {'attached': None}
        with inline, patch('tabs.robot.messagebox.askyesno', return_value=True):
            self.panel.robot_tab.clear_attached()
        self.panel.motion.clear_attached.assert_called_once()

    def test_each_execute_button_runs_only_its_own_plan(self):
        from tabs.robot import plan_for
        self.assertEqual(plan_for(('camera', 'p1'), 'camera'), 'p1')
        self.assertEqual(plan_for(('move', 'p2'), 'move'), 'p2')
        with self.assertRaisesRegex(ValueError, 'piece move, not a camera view'):
            plan_for(('move', 'p2'), 'camera')
        with self.assertRaisesRegex(ValueError, 'camera view, not a piece move'):
            plan_for(('camera', 'p1'), 'move')
        with self.assertRaisesRegex(ValueError, 'Plan first'):
            plan_for(None, 'move')

    def test_execute_without_the_tick_moves_nothing(self):
        outcome, inline = self.run_task_inline()
        self.panel.robot_tab.plan = ('move', 'p1')
        with inline:
            self.panel.robot_tab.execute_move()
        self.assertEqual(outcome[0][0], 'error')
        self.panel.motion.request.assert_not_called()

    def test_safety_line_and_automatic_disarm(self):
        self.panel.rtde = FakeReader({'ok': True, 'safety_mode': 1, 'safety_name': 'NORMAL', 'text': 'NORMAL · RUNNING'})
        self.arm()
        self.panel.safety_tick()
        self.assertEqual(self.panel.safety_status.get(), 'Robot: NORMAL · RUNNING')
        self.assertTrue(self.game_tab.auto_armed.get())
        self.panel.rtde = FakeReader(PROTECTIVE)
        self.panel.safety_tick()
        self.assertIn('PROTECTIVE STOP', self.panel.safety_status.get())
        self.assertFalse(self.game_tab.auto_armed.get())
        self.assertFalse(self.game_tab.auto_watch.get())
        self.assertIn('PROTECTIVE STOP', self.game_tab.status.get())


if __name__ == '__main__':
    unittest.main()
