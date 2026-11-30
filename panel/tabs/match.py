"""Match tab: start a match from a saved image, check moves and recoveries on saved images, Stockfish suggestion."""
import tkinter as tk
from tkinter import ttk

from autoplay import status_label
from board_view import draw_board
from watcher import warning_text


class MatchTab:
    def __init__(self, panel, frame):
        self.panel, self.frame = panel, frame
        self.status = tk.StringVar(value='No active match.')
        self._layout()

    def _layout(self):
        panel, frame = self.panel, self.frame
        left = ttk.Frame(frame)
        left.pack(side='left', fill='both', expand=True)
        right = ttk.Frame(frame, width=430)
        right.pack(side='right', fill='both', padx=(15, 0))
        ttk.Label(left, text='Last accepted logical position · piece + ID').pack(anchor='w')
        self.canvas = tk.Canvas(left, width=480, height=480, bg='#eef1f4', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _: self.draw())
        ttk.Label(right, text='Starting reference', font=('Segoe UI', 13, 'bold')).pack(anchor='w')
        ttk.Label(right, text='All 32 pieces must be visible in the saved image.').pack(anchor='w', pady=(5, 2))
        line = ttk.Frame(right)
        line.pack(fill='x')
        ttk.Label(line, text='White in the image:').pack(side='left')
        ttk.Radiobutton(line, text='Bottom', value='bottom', variable=panel.white_side).pack(side='left', padx=(10, 0))
        ttk.Radiobutton(line, text='Top', value='top', variable=panel.white_side).pack(side='left', padx=(10, 0))
        ttk.Checkbutton(right, text='Checked: standard starting position and correct orientation.',
                        variable=panel.confirm_start).pack(anchor='w', pady=(4, 6) if panel.compact else 8)
        panel.button(right, 'New match from this image', self.start_match).pack(fill='x')
        ttk.Separator(right).pack(fill='x', pady=6 if panel.compact else 12)
        panel.button(right, 'Saved image: check move', self.observe).pack(fill='x', pady=3)
        panel.button(right, 'Check restored position', lambda: self.observe(True)).pack(fill='x', pady=3)
        ttk.Label(right, text='Make one complete half-move between two checked images.\nAfter a rejection restore the '
                  'position shown on the left.', wraplength=410).pack(anchor='w', pady=6)
        ttk.Label(right, text='Stockfish path (empty: automatic):').pack(anchor='w')
        ttk.Entry(right, textvariable=panel.engine_path).pack(fill='x', pady=3)
        panel.button(right, 'Suggest next move', self.suggest).pack(fill='x', pady=3)
        ttk.Label(right, textvariable=self.status, wraplength=420).pack(anchor='w', pady=8)
        self.detail = tk.Text(right, height=7, width=51, wrap='word', state='disabled')
        self.detail.pack(fill='both', expand=True)

    def draw(self):
        session = self.panel.session
        draw_board(self.canvas, session.board, session.positions, session.match is not None, min_size=360)

    def start_match(self):
        self.panel.start_match(self.match_started)

    def match_started(self, result):
        color = result.get('robot_color') or '?'
        self.status.set(f'Starting position accepted. White to move. Robot colour in this match: {color}.')
        self.panel.set_text(self.detail, result['id_mapping'])
        self.panel.refresh_boards()

    def observe(self, recovery=False):
        session = self.panel.session
        self.panel.task('Recovery check' if recovery else 'Move check', lambda: session.observe(recovery), self.observed)

    def observed(self, result):
        panel = self.panel
        panel.game.pending = None  # any new observation invalidates a stored robot capture plan
        details = [f"ID {d['id']}: expected {d['expected_square']}, seen {d['observed_square'] or 'uncertain'}, "
                   f"off by {d['snap_error_squares']:.3f} square"
                   for d in result['report']['observation'].get('diagnostics', [])]
        self.status.set(status_label(result['status']) + ('\n'+'; '.join(details) if details else '')
                        + warning_text(result.get('warnings')))
        panel.set_text(self.detail, result['report'])
        if panel.session.current:
            panel.session.current['annotated'] = result['image']
        panel.camera_tab.show_current()
        panel.refresh_boards()

    def suggest(self):
        panel = self.panel
        engine, seconds = panel.engine_path.get().strip(), panel.session.config['engine']['seconds']

        def done(result):
            rec = result['recommendation']
            text = (f'Suggestion: {rec["san"]} · ID {rec["piece_id"]} · {rec["from"]} → {rec["to"]}' if rec
                    else 'Game over.')
            if result['physical_board_requires_verification']:
                text += '\nFor the accepted logical position; check the physical board.'
            self.status.set(text)
            panel.set_text(self.detail, result)
        panel.task('Stockfish', lambda: panel.session.suggestion(engine, seconds), done)
