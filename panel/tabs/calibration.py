"""Calibration tab: hand–eye samples, board pose by TCP touches, board shift without new touches, session notes."""
import tkinter as tk
from tkinter import ttk

import backend
from board_touch import CORNERS
from handeye import MIN_CHECK, MIN_FIT

RECOMMENDED_FIT, RECOMMENDED_CHECK = 15, 5


class CalibrationTab:
    def __init__(self, panel, frame):
        self.panel, self.frame = panel, frame
        self.shift_a, self.shift_h, self.shift_lateral = tk.StringVar(), tk.StringVar(), tk.StringVar(value='0')
        self._layout()

    def _layout(self):
        panel, frame = self.panel, self.frame
        ttk.Label(frame, text='Hand–eye calibration and board pose', font=('Segoe UI', 15, 'bold')).pack(anchor='w')
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=(10, 6))
        panel.button(line, f'Hand–eye: fit sample (min. {MIN_FIT})', lambda: self.sample('fit')).pack(side='left', padx=4)
        panel.button(line, f'Check sample (min. {MIN_CHECK})', lambda: self.sample('check')).pack(side='left', padx=4)
        panel.button(line, 'Compute calibration', self.solve_calibration).pack(side='left', padx=4)
        panel.button(line, 'New hand–eye series', self.reset_calibration).pack(side='left', padx=4)
        panel.button(line, 'Robot state (RTDE, read only)', self.show_robot_state).pack(side='left', padx=4)
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=(0, 6))
        tcp = panel.session.config.get('calibration', {}).get('fingertip_tcp_mm', ['?'] * 3)
        tcp_text = '/'.join(f'{v:g}' if isinstance(v, (int, float)) else str(v) for v in tcp)
        ttk.Label(line, text=f'Board by touch (closed fingertip, TCP {tcp_text} mm):').pack(side='left', padx=4)
        for corner in CORNERS:
            panel.button(line, corner, lambda c=corner: self.touch_corner(c), width=4).pack(side='left', padx=2)
        panel.button(line, 'Fit board', self.solve_touch).pack(side='left', padx=4)
        panel.button(line, 'Compare with camera', self.compare_board).pack(side='left', padx=4)
        panel.button(line, 'Clear touches', self.reset_touch).pack(side='left', padx=4)
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=(0, 6))
        panel.button(line, 'Load board touch', panel.load_touch).pack(side='left', padx=4)
        ttk.Label(line, text='Shift without new touches – robot-side corners moved away from the robot, mm: a-side'
                  ).pack(side='left', padx=(8, 2))
        ttk.Entry(line, textvariable=self.shift_a, width=6).pack(side='left')
        ttk.Label(line, text='h-side').pack(side='left', padx=(6, 2))
        ttk.Entry(line, textvariable=self.shift_h, width=6).pack(side='left')
        ttk.Label(line, text='sideways (a→h)').pack(side='left', padx=(6, 2))
        ttk.Entry(line, textvariable=self.shift_lateral, width=5).pack(side='left')
        panel.button(line, 'Shift board', self.shift_board).pack(side='left', padx=6)
        ttk.Label(frame, text='Session note (test, expected result, actual observation):').pack(anchor='w', pady=(12, 5))
        ttk.Label(frame, text=str(panel.session.path), wraplength=1150).pack(side='bottom', anchor='w')
        panel.button(frame, 'Save note', self.save_note).pack(side='bottom', anchor='w', pady=8)
        self.note = tk.Text(frame, height=7, wrap='word')
        self.note.pack(fill='both', expand=True)

    # ---- hand–eye ----
    def sample(self, role):
        panel = self.panel
        url = panel.base_url.get().strip()
        panel.task('ChArUco sample of the stationary robot',
                   lambda: panel.session.calibration_sample(url, panel.robot_reader(), role),
                   lambda r: panel.status.set(f"Hand–eye samples: {r['fit']} fit (min. {MIN_FIT}, {RECOMMENDED_FIT} "
                                              f"recommended), {r['check']} check (min. {MIN_CHECK}, {RECOMMENDED_CHECK} "
                                              'recommended)'))

    def solve_calibration(self):
        panel = self.panel
        panel.task('Hand–eye calibration', panel.session.solve_calibration,
                   lambda r: panel.status.set(('Calibration accepted; an independent board check is still needed.'
                                               if r['valid'] else 'Calibration rejected: residuals in the session '
                                               'folder.') + ' The next sample starts a new series.'))

    def reset_calibration(self):
        panel = self.panel
        panel.task('New hand–eye series', panel.session.reset_calibration,
                   lambda _: panel.status.set('Hand–eye samples cleared; a new series can start. Earlier results are '
                                              'kept.'))

    def show_robot_state(self):
        panel = self.panel
        panel.task('RTDE robot state', lambda: panel.robot_reader().robot_state(),
                   lambda r: panel.show_json('Robot state · RTDE, read only', r))

    # ---- board touch ----
    def touch_corner(self, corner):
        panel = self.panel

        def done(r):
            counts = 'Touches: ' + ', '.join(f'{c} {n}×' for c, n in r['counts'].items())
            panel.status.set(('NEW touch series started (the loaded/shifted touches are set aside; "Fit board" '
                              'replaces the board pose). ' if r['new_series'] else '') + counts)
        panel.task(f'Touch {corner}', lambda: panel.session.touch_sample(panel.robot_reader(), corner), done)

    def solve_touch(self):
        panel = self.panel

        def done(result):
            panel.show_json('Board touch fit', result)
            worst = max(result['residuals_m'].values())*1000
            panel.status.set(f'Board accepted, max. corner residual {worst:.2f} mm.' if result['valid']
                             else 'Board touch rejected: ' + ' '.join(result['reasons']))
        panel.task('Board touch fit', panel.session.solve_touch, done)

    def compare_board(self):
        panel = self.panel

        def done(result):
            panel.show_json('Camera ↔ touch', result)
            panel.status.set(f"Camera ↔ touch: max. {result['max_error_m']*1000:.2f} mm ({result['worst_square']}), "
                             + ('within the limit.' if result['valid'] else 'above the limit.'))
        panel.task('Camera ↔ touch comparison', panel.session.compare_board, done)

    def shift_board(self):
        panel = self.panel

        def number(var, default=None):
            text = var.get().strip().lower().removesuffix('mm').strip().replace(',', '.')
            if not text:
                if default is None:
                    raise ValueError('enter how many mm the board was pushed (a-side).')
                return default
            try:
                return float(text)
            except ValueError:
                raise ValueError(f'"{var.get()}" is not a number (mm).') from None
        try:
            a = number(self.shift_a)
            h, lateral = number(self.shift_h, a), number(self.shift_lateral, 0.)
        except ValueError as error:
            panel.status.set(f'Shift board: {error}')
            return

        def done(r):
            last, reach = r['shifts'][-1], r['reach']
            panel.show_json('Board shift (no new touches)', {
                'shift': last, 'all_shifts': r['shifts'], 'reach_model': reach, 'board_touch_json': r['path'],
                'next': f"panel/lab.sh scene --measurements <sheet.toml> --board-touch {r['path']}, then restart the "
                        'bridge'})
            text = (f"Board shifted ({', '.join(last['measured_corners'])}: {last['a_side_mm']:g}/{last['h_side_mm']:g} "
                    f"mm, rotation {last['rotation_deg']:.2f}°). Nearest square {reach['nearest_square_mm']:.0f} mm, "
                    f"farthest {reach['farthest_square_mm']:.0f} mm from the base axis: {reach['verdict']}. Rebuild "
                    'the site scene and restart the bridge.')
            panel.status.set(text)
            panel.game_tab.status.set(text)
        panel.task('Shift board', lambda: panel.session.shift_touch(a, h, lateral), done)

    def reset_touch(self):
        panel = self.panel
        panel.task('Clear touches', panel.session.reset_touch,
                   lambda _: panel.status.set('Touches cleared; the new board position can be touched.'))

    # ---- notes ----
    def save_note(self):
        session = self.panel.session
        note = self.note.get('1.0', 'end').strip()
        if note:
            path = session.folder('note')/'note.md'
            source = session.current['source'] if session.current else 'none'
            match_id = session.match['match_id'] if session.match else 'none'
            path.write_text(f'# Session note\n\n{backend.utc()}\n\nImage: `{source}`\n\nMatch: `{match_id}`\n\n{note}\n',
                            encoding='utf-8')
            session.record('note', 'saved', str(path))
            self.note.delete('1.0', 'end')
