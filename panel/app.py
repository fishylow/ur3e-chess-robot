"""Chess robot panel (Tk desktop app).

    python panel/app.py [--config FILE] [--runs DIR]      (Linux/WSL2: panel/lab.sh panel; Windows: panel.cmd)

The window shell: header with the robot safety line, the tabs (tabs/), the operation log, the worker that runs one
operation at a time, the event pump, STOP and the read-only RTDE monitor. The automatic game logic is in
autoplay.py, the session (files in runs/) in backend.py.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

import backend
from autoplay import GameController
from configuration import config_path, is_example, read_config
from hardware import Hardware
from motion_client import MotionClient
from rtde_state import RtdeState
from tabs.board_test import BoardTestTab
from tabs.calibration import CalibrationTab
from tabs.camera import CameraTab
from tabs.game import GameTab
from tabs.match import MatchTab
from tabs.robot import RobotTab

POLL_MS = 80                  # event pump
SAFETY_TICK_MS = 1000         # safety status line
RTDE_RETRY_S = 5.             # reconnect attempts of the RTDE monitor
RTDE_SETTLE_S = .4            # a new RTDE stream needs a 0.3 s window before it can report a stationary robot
SAFETY_RECHECK_S = .1
EVENTS_PER_POLL = 200
COMPACT_HEIGHT = 780          # below this window height: denser layout, maximised window
STOP_STYLE = {'bg': '#a52331', 'fg': 'white', 'activebackground': '#801b25'}
SAFETY_BG = {None: '#5b6670', True: '#2e7d4f', False: '#b3261e'}


class Panel:
    def __init__(self, root, config=None, runs=None, rtde_monitor=True, config_source=None):
        self.root = root
        root.title('Chess robot panel')
        width, height = min(1320, root.winfo_screenwidth() - 80), min(900, root.winfo_screenheight() - 120)
        self.compact = height < COMPACT_HEIGHT
        root.geometry(f'{width}x{height}')
        root.minsize(min(1080, width), min(760, height))
        if self.compact:
            if sys.platform == 'win32':
                root.state('zoomed')
            else:
                root.attributes('-zoomed', True)
        self.events = queue.Queue()
        self.session = backend.Session(config, runs, lambda event, detail: self.events.put(('log', event, detail)),
                                       config_source)
        self.hardware = Hardware(self.session.config, self.session.log)
        self.game = GameController(self.session, MotionClient(self.session.config.get('motion', {})),
                                   hardware_stop=lambda: self.hardware.stop(), safety=self._safety_snapshot,
                                   robot_reader=self.robot_reader, on_mode=self._mode_changed,
                                   on_off=self._automatic_off)
        self.rtde = None
        self.rtde_lock = threading.Lock()
        self.rtde_monitor = rtde_monitor
        self.rtde_connecting, self.rtde_next_try, self.rtde_problem = False, 0., None
        self.safety_state = None
        self.busy = False
        self.robot_active = False
        self.stop_active = False
        self.closed = False
        self.controls = []          # disabled while an operation runs
        self.one_shot_arms = []     # "real execution for the next operation" switches, cleared by STOP
        self.images = {}
        config = self.session.config
        self.base_url = tk.StringVar(value=config['camera']['base_url'])
        self.robot_host = tk.StringVar(value=config['robot']['host'])
        self.engine_path = tk.StringVar(value=config['engine']['path'])
        self.white_side = tk.StringVar(value='bottom')
        self.confirm_start = tk.BooleanVar(value=False)
        # Radio value = colour for the NEXT match; during a match the stored colour is shown and locked.
        self.robot_color = tk.StringVar(value='black')
        self.grid = tk.BooleanVar(value=False)
        self.a1_corner = tk.StringVar(value=config.get('geometry', {}).get('a1_corner', ''))
        self.status = tk.StringVar(value='Ready. Open a photo or take a camera image.')
        self.safety_status = tk.StringVar(value='Robot safety (RTDE): not connected yet')
        self._layout()
        self._load_startup_files()
        self.refresh_boards()
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.after(POLL_MS, self.poll)
        self.root.after(self.game_tab.TICK_MS, self.game_tab.tick)
        self.root.after(500, self.safety_tick)

    @property
    def motion(self):
        return self.game.motion

    @motion.setter
    def motion(self, client):
        self.game.motion = client

    def _load_startup_files(self):
        source = self.session.config_source
        if source:
            self.session.log('config_loaded', source)
            if is_example(source):
                self.status.set(f'Ready. Configuration: {source} (example values – copy it to panel/config.toml and '
                                'enter your site values).')
        handeye_file = self.session.config.get('calibration', {}).get('handeye_file', '')
        if handeye_file:
            path = Path(handeye_file)
            try:
                self.session.load_handeye(path if path.is_absolute() else backend.ROOT/path)
            except Exception as error:  # a missing or rejected calibration must not block the panel
                self.session.log('handeye_load_error', f'{error}; running without a hand–eye calibration')

    # ---- layout ----
    def button(self, parent, label, command, **kwargs):
        button = ttk.Button(parent, text=label, command=command, **kwargs)
        self.controls.append(button)
        return button

    def stop_button_in(self, parent, label='STOP · arm + gripper', size=11, **pack):
        button = tk.Button(parent, text=label, command=self.stop_robot, font=('Segoe UI', size, 'bold'), **STOP_STYLE)
        button.pack(fill='x', **pack)
        return button

    def _layout(self):
        style = ttk.Style()
        style.theme_use('clam')
        compact = self.compact
        style.configure('TButton', padding=(8, 4) if compact else (9, 7))
        style.configure('TNotebook.Tab', padding=(14, 5) if compact else (20, 9))
        style.configure('Title.TLabel', font=('Segoe UI', 19, 'bold'))
        style.configure('Status.TLabel', font=('Segoe UI', 11))
        outer = ttk.Frame(self.root, padding=8 if compact else 14)
        outer.pack(fill='both', expand=True)
        top = ttk.Frame(outer)
        top.pack(fill='x')
        ttk.Label(top, text='Chess robot', style='Title.TLabel').pack(side='left')
        ttk.Button(top, text='Open session folder', command=self.open_folder).pack(side='right')
        # Robot/safety mode from RTDE, always visible: a protective or emergency stop must not go unnoticed.
        self.safety_label = tk.Label(top, textvariable=self.safety_status, font=('Segoe UI', 11, 'bold'),
                                     bg=SAFETY_BG[None], fg='white', padx=8, pady=2)
        self.safety_label.pack(side='right', padx=10)
        if compact:
            ttk.Label(top, textvariable=self.status, style='Status.TLabel', wraplength=720).pack(side='left', fill='x',
                                                                                                  padx=18)
        else:
            ttk.Label(outer, textvariable=self.status, style='Status.TLabel', wraplength=1250).pack(fill='x',
                                                                                                     pady=(8, 12))
        # Packed before the notebook, so a short window shrinks the tabs instead of hiding the log.
        self.log_text = tk.Text(outer, height=3 if compact else 5, wrap='word', bg='#17212b', fg='#dce7ee',
                                font=('Consolas', 9), state='disabled')
        self.log_text.pack(side='bottom', fill='x')
        ttk.Label(outer, text='Operation log · every run has its own session folder').pack(
            side='bottom', anchor='w', pady=(6, 2) if compact else (10, 3))
        self.tabs = ttk.Notebook(outer)
        self.tabs.pack(fill='both', expand=True, pady=(6, 0) if compact else 0)
        padding = 6 if compact else 10
        self.camera_tab = CameraTab(self, self._frame(padding, '1 · Camera'))
        self.match_tab = MatchTab(self, self._frame(padding, '2 · Match'))
        self.game_tab = GameTab(self, self._frame(padding, '3 · Automatic game'))
        self.robot_tab = RobotTab(self, self._frame(padding, '4 · Robot'))
        self.calibration_tab = CalibrationTab(self, self._frame(padding, '5 · Calibration'))
        self.board_test_tab = BoardTestTab(self, self._frame(padding, '6 · Board test'))
        self.stop_button = self.robot_tab.stop_button

    def _frame(self, padding, title):
        frame = ttk.Frame(self.tabs, padding=padding)
        self.tabs.add(frame, text=title)
        return frame

    # ---- worker and event pump ----
    def ui(self, function):
        """Run `function` on the Tk thread (worker threads must not touch Tk)."""
        self.events.put(('ui', function))

    def task(self, label, function, done=None, robot=False):
        """Run `function` in a worker thread (one operation at a time); `done(result)` runs on the Tk thread."""
        if self.busy:
            return
        self.busy, self.robot_active = True, robot
        self.game.cancel.clear()  # a new operator action after a STOP
        self.game.camera_url = self.base_url.get().strip()
        self.status.set(label + '…')
        for control in self.controls:
            control.configure(state='disabled')

        def run():
            try:
                result = function()
                self.events.put(('done', label, result, done))
            except Exception as error:
                try:
                    self.session.record(label, 'error', str(error))
                finally:
                    self.events.put(('error', label, str(error)))
        threading.Thread(target=run, daemon=False).start()

    def _safety_prefix(self):
        safety = self.safety_state
        return f"{safety['text']} – " if safety is not None and not safety.get('ok', True) else ''

    def _task_finished(self, event):
        """Busy flag and controls first, then the done callback: a failing callback must not leave the panel busy."""
        kind, label = event[0], event[1]
        if kind == 'error' and (self.game.auto.is_set() or self.game.armed.is_set()):
            # Any error switches automatic play off AND disarms real execution.
            self.game.switch_off(f'Automatic play OFF, execution disarmed ({label}): {self._safety_prefix()}{event[2]}')
        self.busy, self.robot_active = False, False
        for control in self.controls:
            control.configure(state='normal')
        if kind == 'done':
            self.status.set(label + ': done.')
            if event[3]:
                event[3](event[2])
        else:
            self.status.set('Error: ' + self._safety_prefix() + event[2])
            self.camera_tab.show_current()

    def _handle_event(self, event):
        if event[0] == 'log':
            self.log_text.configure(state='normal')
            self.log_text.insert('end', f'{event[1]}: {event[2]}\n')
            self.log_text.see('end')
            self.log_text.configure(state='disabled')
        elif event[0] == 'peek':
            self.game_tab.peeked(event[1])
        elif event[0] == 'ui':
            event[1]()
        elif event[0] in ('done', 'error'):
            self._task_finished(event)
        elif event[0] == 'stop':
            self.stop_active = False
            self.stop_button.configure(state='normal')
            self.set_text(self.robot_tab.detail, event[1])
            self.status.set('STOP attempt finished; the answer is on the Robot tab.')

    def poll(self):
        """Event pump: each event is handled separately and the pump always reschedules itself, so one failing
        callback cannot leave the panel busy or the STOP button disabled."""
        if self.closed:
            return
        try:
            for _ in range(EVENTS_PER_POLL):
                try:
                    event = self.events.get_nowait()
                except queue.Empty:
                    break
                try:
                    self._handle_event(event)
                except Exception as error:  # report, keep pumping
                    if event[0] in ('done', 'error'):
                        self.busy, self.robot_active = False, False
                    if event[0] == 'stop':
                        self.stop_active = False
                    self.status.set(f'Internal display error ({event[0]}): {error}')
                    try:
                        self.session.log('panel_callback_error', f'{event[0]}: {error!r}')
                    except Exception:
                        pass
            self.camera_tab.poll_preview()
        finally:
            if not self.closed:
                self.root.after(POLL_MS, self.poll)

    # ---- shared helpers ----
    def show_image(self, label, image):
        picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        picture.thumbnail((max(300, label.winfo_width() - 8), max(200, label.winfo_height() - 8)))
        photo = ImageTk.PhotoImage(picture)
        self.images[label] = photo
        label.configure(image=photo, text='')

    @staticmethod
    def set_text(widget, value):
        widget.configure(state='normal')
        widget.delete('1.0', 'end')
        widget.insert('end', value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2))
        widget.configure(state='disabled')

    def show_json(self, title, data):
        window = tk.Toplevel(self.root)
        window.title(title)
        text = tk.Text(window, width=85, height=25, wrap='word')
        text.pack(fill='both', expand=True)
        text.insert('end', json.dumps(data, ensure_ascii=False, indent=2))
        text.configure(state='disabled')

    def refresh_boards(self):
        self.match_tab.draw()
        self.game_tab.show()

    def lock_robot_color(self):
        """During a match the robot-colour radios show the stored colour and are locked."""
        color = (self.session.match or {}).get('robot_color')
        if color in backend.ROBOT_COLORS:
            self.robot_color.set(color)
        for radio in self.game_tab.color_radios:
            radio.configure(state='disabled' if self.session.match is not None else 'normal')

    def start_match(self, done):
        """New match from the current image (Match and Automatic game tabs)."""
        side, confirmed, color = self.white_side.get(), self.confirm_start.get(), self.robot_color.get()

        def finish(result):
            self.confirm_start.set(False)
            self.game.pending = None
            self.game.watcher.reset()
            self.lock_robot_color()
            done(result)
        self.task('New match', lambda: self.session.start_match(side, confirmed, color), finish)

    def load_touch(self):
        """The newest accepted board touch of the runs folder (Calibration and Automatic game tabs)."""
        def done(r):
            text = (f"Board loaded: {r['loaded_from']} · max. corner residual "
                    f"{max(r['residuals_m'].values())*1000:.2f} mm. Valid only if the board has not moved since. The "
                    'next corner touch starts a NEW series (not mixed with the loaded touches).')
            self.game_tab.status.set(text)
            self.status.set(text)
        self.task('Load board touch', self.session.load_touch, done)

    def sync_hardware_config(self):
        self.hardware.config['robot']['host'] = self.robot_host.get().strip()
        self.session.log('robot_config', self.hardware.config['robot'].copy())

    def _mode_changed(self, mode):
        self.ui(lambda: self.robot_tab.motion_mode.set(mode))

    def _automatic_off(self, text, disarmed):
        if threading.current_thread() is threading.main_thread():
            self.game_tab.switched_off(text, disarmed)
        else:
            self.ui(lambda: self.game_tab.switched_off(text, disarmed))

    # ---- STOP ----
    def stop_robot(self):
        """STOP cancels the worker (token checked before every plan, execute and camera step), switches automatic
        play off, disarms real execution and always asks the bridge and the Dashboard to stop."""
        self.game.cancel.set()
        self.game.switch_off('Automatic play off, execution disarmed (STOP).')
        for switch in self.one_shot_arms:
            switch.set(False)
        if self.stop_active:
            return
        self.stop_active = True
        self.stop_button.configure(state='disabled')
        if not self.robot_active:
            try:
                self.sync_hardware_config()
            except Exception as error:  # the STOP itself must still be sent
                self.status.set(f'STOP: robot address not refreshed ({error}); sending with the previous one.')

        def worker():
            try:
                motion_result = self.motion.stop()  # whatever mode the panel last set
            except Exception as error:
                motion_result = {'error': str(error)}
            try:
                result = self.hardware.stop()
            except Exception as error:
                result = {'stop_error': str(error), 'physical_stop_verified': False}
            result['moveit_stop'] = motion_result
            self.events.put(('stop', result))
        threading.Thread(target=worker, daemon=False).start()

    # ---- RTDE (read only) ----
    def robot_reader(self, host=None):
        """One read-only RTDE stream for hand–eye samples, touches, calibrated captures and the safety line."""
        host = host or self.robot_host.get().strip()
        with self.rtde_lock:
            if self.rtde is not None and (self.rtde.host != host or not self.rtde.thread.is_alive()):
                self.rtde.close()
                self.rtde = None
            if self.rtde is None:
                robot = self.session.config['robot']
                reader = RtdeState(host, robot.get('rtde_port', 30004), model=robot.get('model', 'ur3e'),
                                   log=self.session.log)
                try:
                    reader.start()
                except Exception:
                    reader.close()
                    raise
                self.rtde = reader
                time.sleep(RTDE_SETTLE_S)
            return self.rtde

    def _safety_snapshot(self, wait=0.):
        """Latest RTDE robot/safety mode (None without a live stream). After a failed execution the controller may
        need a moment to report the stop, so a NORMAL reading is re-read for up to `wait` seconds."""
        reader = self.rtde
        if reader is None:
            return None
        deadline = time.monotonic()+wait
        while True:
            try:
                state = reader.safety()
            except Exception:
                return None
            if not state['ok'] or time.monotonic() >= deadline:
                return state
            time.sleep(SAFETY_RECHECK_S)

    def _rtde_connect_async(self):
        if not self.rtde_monitor or self.rtde_connecting or time.monotonic() < self.rtde_next_try:
            return
        self.rtde_connecting = True
        host = self.robot_host.get().strip()

        def run():
            try:
                self.robot_reader(host)
                problem = None
            except Exception as error:
                problem = str(error)
            if problem != self.rtde_problem:
                self.rtde_problem = problem
                if problem:
                    self.session.log('rtde_monitor', f'no RTDE stream from {host}: {problem}')
            self.rtde_next_try = time.monotonic()+RTDE_RETRY_S
            self.rtde_connecting = False
        threading.Thread(target=run, daemon=True).start()

    def safety_tick(self):
        """Permanent robot/safety mode line. A mode other than NORMAL/REDUCED switches automatic play off and
        disarms real execution."""
        if self.closed:
            return
        try:
            state = self._safety_snapshot()
            if state is None:
                self._rtde_connect_async()
                self.safety_status.set('Robot safety (RTDE): ' + ('no connection' if self.rtde_monitor else 'monitor off'))
                self.safety_label.configure(bg=SAFETY_BG[None])
            else:
                self.safety_status.set('Robot: ' + state['text'])
                self.safety_label.configure(bg=SAFETY_BG[bool(state['ok'])])
                previous = self.safety_state
                if not state['ok'] and (previous is None or previous.get('safety_mode') != state['safety_mode']):
                    self.session.record('safety', state['safety_name'], state['text'])
                    if self.game.auto.is_set() or self.game.armed.is_set():
                        self.game.switch_off(f"Automatic play OFF, execution disarmed: {state['text']}")
            self.safety_state = state
        except Exception as error:
            self.safety_status.set(f'Robot safety (RTDE): {error}')
        finally:
            self.root.after(SAFETY_TICK_MS, self.safety_tick)

    # ---- window ----
    def open_folder(self):
        if sys.platform == 'win32':
            os.startfile(self.session.path)
        else:
            subprocess.Popen(['xdg-open', str(self.session.path)])

    def close(self):
        if self.busy and not messagebox.askyesno(
                'Close panel', 'An operation is still running' + (' on the robot: closing sends STOP to the robot and '
                'the bridge' if self.robot_active else '') + '. Close anyway?'):
            return
        self.camera_tab.live.clear()
        if self.robot_active:
            self.stop_robot()
        if self.rtde is not None:
            self.rtde.close()
        self.closed = True
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description='Chess robot panel.')
    parser.add_argument('--config', type=Path, help='configuration file (default: panel/config.toml, else '
                                                    'panel/config.example.toml)')
    parser.add_argument('--runs', type=Path, help='session folder root (default: <repo>/runs)')
    args = parser.parse_args()
    source = config_path(args.config)
    root = tk.Tk()
    Panel(root, read_config(source), args.runs, config_source=source)
    root.mainloop()


if __name__ == '__main__':
    main()
