"""Board test tab: lower the closed fingertip above an empty square to check the board pose by eye."""
import tkinter as tk
from tkinter import ttk

TEST_SQUARES = ('a8', 'h8', 'a1', 'h1', 'd4', 'e5')
DEFAULT_HEIGHT_MM, DEFAULT_DWELL_S = '3', '8'


class BoardTestTab:
    def __init__(self, panel, frame):
        self.panel, self.frame = panel, frame
        self.height = tk.StringVar(value=DEFAULT_HEIGHT_MM)
        self.dwell = tk.StringVar(value=DEFAULT_DWELL_S)
        self.armed = tk.BooleanVar(value=False)
        panel.one_shot_arms.append(self.armed)
        self.clear = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value='First: load a board touch (Calibration or Automatic game tab).')
        self._layout()

    def _layout(self):
        panel, frame = self.panel, self.frame
        ttk.Label(frame, wraplength=1150, text=(
            'Board pose check: the robot moves the CLOSED gripper above the centre of a square and lowers it slowly '
            'until the fingertip is at the given height above the square; it waits, then lifts again. The tested '
            'square must be EMPTY. With a match the other pieces come from the match position; without one every '
            'other square counts as occupied (the robot travels above the pieces).')).pack(anchor='w')
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=8)
        ttk.Label(line, text='fingertip above the square (mm):').pack(side='left')
        ttk.Entry(line, textvariable=self.height, width=5).pack(side='left', padx=(2, 12))
        ttk.Label(line, text='dwell (s):').pack(side='left')
        ttk.Entry(line, textvariable=self.dwell, width=5).pack(side='left', padx=(2, 12))
        ttk.Checkbutton(line, text='Real execution for the next point – I am at the robot',
                        variable=self.armed).pack(side='left', padx=10)
        ttk.Checkbutton(frame, text='The tested square AND its 8 neighbours are empty (lowered, the gripper body would '
                        'hit a piece on a neighbouring square)', variable=self.clear).pack(anchor='w')
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=8)
        for square in TEST_SQUARES:
            panel.button(line, square, lambda s=square: self.point_test(s), width=6).pack(side='left', padx=4)
        panel.stop_button_in(frame, pady=8)
        ttk.Label(frame, textvariable=self.status, wraplength=1150).pack(anchor='w')

    def point_test(self, square):
        armed, clear = self.armed.get(), self.clear.get()
        self.armed.set(False)            # one point per confirmation
        try:
            height, dwell = float(self.height.get())/1000, float(self.dwell.get())
        except ValueError:
            self.status.set('Invalid height or dwell.')
            return
        game, session = self.panel.game, self.panel.session

        def run():
            request = session.point_request(square, height, dwell, clear)
            game.ensure_moveit()
            planned = game.plan('/plan-point', request)
            session.record('board-test', 'planned', f'{square} {height*1000:g} mm')
            if not armed:
                return {'planned_only': True}
            result = game.execute(planned['plan_id'])
            session.record('board-test', 'executed', square)
            return result

        def done(result):
            if result.get('planned_only'):
                self.status.set(f'{square}: planned, not executed (tick "Real execution for the next point").')
            else:
                self.status.set(f'{square}: done. Check whether the fingertip was above the centre of the square; if '
                                'not, shift the board and touch or shift it again (Calibration tab).')
        self.panel.task(f'Board test {square}', run, done, robot=armed)
