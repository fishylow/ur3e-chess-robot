"""Camera tab: live preview, saved image + recognition, metric readout, hand–eye calibration file."""
import json
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk

import backend

PREVIEW_PERIOD_S = .5      # live preview about 2 Hz; the worker checks the stop flag every PREVIEW_STEP_S
PREVIEW_STEP_S = .1
VIEWS = {'Original': 'image', 'IDs / grid': 'annotated', 'Top view': 'top'}
A1_CORNERS = ['', 'bottom-left', 'bottom-right', 'top-left', 'top-right']


class CameraTab:
    def __init__(self, panel, frame):
        self.panel, self.frame = panel, frame
        self.live = threading.Event()
        self.live_worker = None
        self.preview_frames = queue.Queue(maxsize=1)
        self.view = tk.StringVar(value='IDs / grid')
        self.status = tk.StringVar(value='Live preview off')
        self.detection_status = tk.StringVar(value='No saved image yet.')
        self._layout()

    def _layout(self):
        panel, frame = self.panel, self.frame
        line = ttk.Frame(frame)
        line.pack(fill='x')
        ttk.Label(line, text='Camera:').pack(side='left')
        ttk.Entry(line, textvariable=panel.base_url, width=35).pack(side='left', padx=8)
        self.live_button = ttk.Button(line, text='Start live preview', command=self.toggle_live)
        self.live_button.pack(side='left', padx=4)
        panel.button(line, 'Camera status', self.camera_info).pack(side='left', padx=4)
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=8)
        panel.button(line, 'Save image + recognise', self.capture).pack(side='left', padx=(0, 5))
        panel.button(line, 'Open photo', self.open_image).pack(side='left', padx=5)
        panel.button(line, 'Recognise again', self.detect).pack(side='left', padx=5)
        ttk.Checkbutton(line, text='Full board grid search (slower)', variable=panel.grid).pack(side='left', padx=12)
        line = ttk.Frame(frame)
        line.pack(fill='x')
        ttk.Label(line, text='Metric readout: outer a1 corner in the image').pack(side='left')
        ttk.Combobox(line, textvariable=panel.a1_corner, values=A1_CORNERS, state='readonly',
                     width=14).pack(side='left', padx=8)
        panel.button(line, 'Load hand–eye calibration', self.load_calibration).pack(side='left')
        panel.button(line, 'Piece-foot coordinates', self.show_metric).pack(side='left', padx=5)
        panes = ttk.Panedwindow(frame, orient='horizontal')
        panes.pack(fill='both', expand=True)
        left, right = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=1)
        panes.add(right, weight=1)
        ttk.Label(left, textvariable=self.status, wraplength=570).pack(anchor='w')
        self.preview_label = tk.Label(left, bg='#182631', fg='#c6d2da', anchor='center',
                                      text='Live camera view\nThe camera server must be running.')
        self.preview_label.pack(fill='both', expand=True, pady=8)
        line = ttk.Frame(right)
        line.pack(fill='x')
        ttk.Label(line, text='Saved image').pack(side='left')
        chooser = ttk.Combobox(line, textvariable=self.view, values=list(VIEWS), state='readonly', width=18)
        chooser.pack(side='right')
        chooser.bind('<<ComboboxSelected>>', lambda _: self.show_current())
        self.saved_label = tk.Label(right, bg='#182631', fg='#c6d2da', text='Open a photo or save a camera image.')
        self.saved_label.pack(fill='both', expand=True, pady=8)
        ttk.Label(frame, textvariable=self.detection_status, wraplength=1200).pack(anchor='w', pady=5)
        ttk.Label(frame, text='The live preview is for orientation only. Recognition and the match always use the '
                  'saved image on the right.').pack(anchor='w')

    def show_current(self):
        current = self.panel.session.current
        if current is None:
            self.saved_label.configure(image='', text='No valid current image.')
            self.detection_status.set('No current image to process.')
            return
        image = current.get(VIEWS[self.view.get()])
        if image is None:
            self.saved_label.configure(image='', text='No result for this view.\nThe top view needs the full grid '
                                                      'search.')
        else:
            self.panel.show_image(self.saved_label, image)
        result = current.get('result')
        if result:
            ids = sorted({p['id'] for p in result['pieces']})
            duplicate = [p['id'] for p in result['pieces'] if p.get('duplicate_id')]
            metric = result.get('metric', {})
            metric_text = ('Piece feet: robot and board coordinates [m]' if metric.get('robot_valid') else
                           'Piece feet: board coordinates [m]' if metric.get('valid') else
                           'No metric result: ' + metric.get('reason', 'no calibration'))
            self.detection_status.set(
                f'{current["folder"].name} · {len(ids)} different IDs · board: {result["board"]["status"]} · '
                f'{result["elapsed_seconds"]:.2f} s\nIDs: {ids}' + (f' · Repeated ID: {duplicate}' if duplicate else '')
                + '\n' + metric_text)

    # ---- live preview ----
    def toggle_live(self):
        if self.live.is_set():
            self.live.clear()
            self.live_button.configure(text='Start live preview')
            self.status.set('Live preview off · the last preview is not updated')
            return
        if self.live_worker is not None and self.live_worker.is_alive():
            self.status.set('The previous camera request is still closing; try again in a few seconds.')
            return
        url = self.panel.base_url.get().strip()
        self.live.set()
        self.live_button.configure(text='Stop live preview')

        def worker():
            while self.live.is_set():
                try:
                    _, _, image = backend.camera_frame(url)
                    item = ('image', image)
                except Exception as error:
                    item = ('error', str(error))
                try:
                    self.preview_frames.get_nowait()
                except queue.Empty:
                    pass
                self.preview_frames.put(item)
                for _ in range(round(PREVIEW_PERIOD_S/PREVIEW_STEP_S)):
                    if not self.live.is_set():
                        return
                    threading.Event().wait(PREVIEW_STEP_S)
        self.live_worker = threading.Thread(target=worker, daemon=True)
        self.live_worker.start()

    def poll_preview(self):
        """Called by the event pump: show the newest preview frame."""
        try:
            state, value = self.preview_frames.get_nowait()
            if self.live.is_set():
                if state == 'image':
                    self.panel.show_image(self.preview_label, value)
                    self.status.set('Live preview · ' + backend.utc()[11:19] + ' UTC')
                else:
                    self.status.set('Camera error: ' + value)
                    self.preview_label.configure(image='', text='No fresh camera image')
        except queue.Empty:
            pass
        except Exception as error:
            self.status.set(f'Preview error: {error}')

    # ---- operations ----
    def camera_info(self):
        panel = self.panel
        url = panel.base_url.get().strip()

        def run():
            data, _ = backend.fetch(url, '/camera-info', 1024 * 1024)
            info = json.loads(data)
            backend.write_json(panel.session.folder('camera-info')/'info.json', info)
            panel.session.log('camera_info', info)
            return info
        panel.task('Camera status', run, lambda data: self.status.set('Camera ready' if data.get('ready') else str(data)))

    def capture(self):
        panel = self.panel
        url, grid = panel.base_url.get().strip(), panel.grid.get()
        panel.session.config.setdefault('geometry', {})['a1_corner'] = panel.a1_corner.get()

        def run():
            panel.session.capture(url, panel.robot_reader() if panel.session.handeye else None)
            return panel.session.detect(grid)
        panel.task('Save image and recognise', run, lambda _: self.show_current())

    def open_image(self):
        path = filedialog.askopenfilename(initialdir=str(backend.ROOT),
                                          filetypes=[('Images', '*.png *.jpg *.jpeg *.heic'), ('All files', '*')])
        if path:
            panel, grid = self.panel, self.panel.grid.get()

            def run():
                panel.session.import_image(path)
                return panel.session.detect(grid)
            panel.task('Process photo', run, lambda _: self.show_current())

    def detect(self):
        panel = self.panel
        grid = panel.grid.get()
        panel.session.config.setdefault('geometry', {})['a1_corner'] = panel.a1_corner.get()
        panel.task('Recognition', lambda: panel.session.detect(grid), lambda _: self.show_current())

    def load_calibration(self):
        path = filedialog.askopenfilename(filetypes=[('Hand–eye calibration JSON', '*.json')])
        if path:
            self.panel.task('Load hand–eye calibration', lambda: self.panel.session.load_handeye(path))

    def show_metric(self):
        current = self.panel.session.current
        if current is None or current.get('result') is None:
            self.panel.status.set('Save and process an image first.')
            return
        self.panel.show_json('Piece feet · coordinates in metres', current['result'].get('metric', {}))
