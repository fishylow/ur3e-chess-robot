"""Automatic game tab: the operator plays against the robot; buttons for each turn and the AUTOMATIC mode.

The decisions are in autoplay.GameController; this tab holds the widgets, the once-a-second tick of automatic play
and the background camera peeks that watch for the operator's move.
"""
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from autoplay import (ARM_TEXT, HUMAN_BUTTON, RECOVER_BUTTON, REMOVED_BUTTON, ROBOT_BUTTON, status_label)
from backend import ACCEPTED
from board_view import draw_board, label_image
import moves
from tabs import GRASP_LABELS, grasp_mode
from watcher import warning_text

TICK_MS = 1000   # automatic play: one decision (and at most one camera peek) per second


class GameTab:
    TICK_MS = TICK_MS

    def __init__(self, panel, frame):
        self.panel, self.frame, self.game = panel, frame, panel.game
        # Tk mirrors of the controller's thread-safe switches (worker threads read only the Events).
        self.auto_armed = tk.BooleanVar(value=False)
        self.auto_armed.trace_add('write', lambda *_: self._mirror(self.auto_armed, self.game.armed))
        self.auto_watch = tk.BooleanVar(value=False)
        self.auto_watch.trace_add('write', lambda *_: self._mirror(self.auto_watch, self.game.auto))
        self.grasp = tk.StringVar(value=GRASP_LABELS[1])
        self.use_graveyard = tk.BooleanVar(value=True)   # off: the operator removes captured pieces by hand
        self.status = tk.StringVar(value=f'1) Load board touch  2) Camera view + photo  3) New match  4) in turn: '
                                         f'{ROBOT_BUTTON} / {HUMAN_BUTTON}')
        self.captured = tk.StringVar(value='')
        self.color_radios = []
        self.peeking = False
        self._layout()

    @staticmethod
    def _mirror(var, event):
        if var.get():
            event.set()
        else:
            event.clear()

    def _layout(self):
        panel, frame = self.panel, self.frame
        line = ttk.Frame(frame)
        line.pack(fill='x')
        panel.button(line, 'Load board touch', panel.load_touch).pack(side='left', padx=(0, 5))
        panel.button(line, 'Camera view + photo', self.camera).pack(side='left', padx=5)
        ttk.Label(line, text='White in the image:').pack(side='left', padx=(12, 2))
        ttk.Radiobutton(line, text='bottom', value='bottom', variable=panel.white_side).pack(side='left')
        ttk.Radiobutton(line, text='top', value='top', variable=panel.white_side).pack(side='left')
        ttk.Checkbutton(line, text='starting position checked', variable=panel.confirm_start).pack(side='left', padx=6)
        panel.button(line, 'New match', self.start).pack(side='left', padx=5)
        ttk.Label(line, text='Robot:').pack(side='left', padx=(12, 2))
        for text, value in (('white', 'white'), ('black', 'black')):
            radio = ttk.Radiobutton(line, text=text, value=value, variable=panel.robot_color)
            radio.pack(side='left')
            self.color_radios.append(radio)
        panel.button(line, 'End match', self.end_match).pack(side='left', padx=5)
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=6)
        panel.button(line, ROBOT_BUTTON, self.robot_move).pack(side='left', padx=(0, 5))
        panel.button(line, REMOVED_BUTTON, self.removed).pack(side='left', padx=5)
        panel.button(line, HUMAN_BUTTON, self.human_move).pack(side='left', padx=5)
        panel.button(line, RECOVER_BUTTON, self.recover).pack(side='left', padx=5)
        ttk.Label(line, text='grasp:').pack(side='left', padx=(12, 2))
        ttk.Combobox(line, textvariable=self.grasp, values=GRASP_LABELS, state='readonly', width=30).pack(side='left')
        ttk.Checkbutton(line, text='captured piece: the robot puts it in the graveyard',
                        variable=self.use_graveyard).pack(side='left', padx=(10, 0))
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=(0, 6))
        ttk.Checkbutton(line, text=ARM_TEXT + ' (STOP, errors, safety stops and the end of the match clear it)',
                        variable=self.auto_armed).pack(side='left')
        ttk.Checkbutton(line, text='⟳ AUTOMATIC: watch my move, then move the robot (an error, STOP or the end of the '
                        'game switches it off)', variable=self.auto_watch, command=self.watch_changed).pack(
                            side='left', padx=(16, 0))
        panel.stop_button_in(frame, pady=(0, 4))
        ttk.Label(frame, textvariable=self.status, style='Status.TLabel', wraplength=1250).pack(anchor='w', pady=(0, 4))
        panes = ttk.Panedwindow(frame, orient='horizontal')
        panes.pack(fill='both', expand=True)
        left, right = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=3)
        panes.add(right, weight=2)
        self.image_label = tk.Label(left, bg='#182631', fg='#c6d2da', text='Camera image with labels:\npiece + square '
                                    '+ ID.\nRed frame: under attack · yellow: to be removed.')
        self.image_label.pack(fill='both', expand=True)
        self.canvas = tk.Canvas(right, width=420, height=420, bg='#eef1f4', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _: self.draw())
        ttk.Label(right, textvariable=self.captured, font=('Segoe UI Symbol', 13)).pack(anchor='w', pady=4)

    def grasp_mode(self):
        return grasp_mode(self.grasp.get())

    # ---- automatic play ----
    def watch_changed(self):
        self.game.watcher.reset()
        if not self.auto_watch.get():
            self.status.set('Automatic play off.')
        elif not self.auto_armed.get():
            self.auto_watch.set(False)
            self.status.set(f'Automatic play: tick "{ARM_TEXT}" first.')
        else:
            self.status.set('Automatic play on: watching the board.')

    def switched_off(self, text, disarmed):
        """GUI side of GameController.switch_off (Tk thread)."""
        self.auto_watch.set(False)
        if disarmed:
            self.auto_armed.set(False)
        if text:
            self.status.set(text)

    def tick(self):
        panel = self.panel
        if panel.closed:
            return
        try:
            step = self.game.next_step(panel.busy)
            if step == 'robot' and not self.peeking:
                self.status.set('Robot to move → the robot starts (cancel: switch AUTOMATIC off or STOP).')
                self.robot_move()
            elif step == 'watch' and not self.peeking:
                self.peeking = True
                url, session = panel.base_url.get().strip(), panel.session

                def run():
                    try:
                        result = session.peek_move(url)
                    except Exception as error:
                        result = {'status': 'error', 'detail': str(error)}
                    panel.events.put(('peek', result))
                threading.Thread(target=run, daemon=True).start()
        except Exception as error:
            self.game.switch_off(f'Automatic play OFF: {error}')
        finally:
            panel.root.after(TICK_MS, self.tick)

    def peeked(self, result):
        self.peeking = False
        confirmed, text = self.game.watch(result, self.panel.busy)
        if text:
            self.status.set(text)
        if confirmed:
            self.human_move()

    # ---- turns ----
    def camera(self):
        grid = self.panel.grid.get()

        def done(result):
            ids = sorted({p['id'] for p in result['pieces']})
            self.status.set(f'Image ready: {len(ids)} pieces, board: {result["board"]["status"]}. '
                            + ('A new match needs all 32 pieces.' if not self.panel.session.match else ''))
            self.show()
        self.panel.task('Camera view + photo', lambda: self.game.camera_capture(grid), done, robot=True)

    def start(self):
        def done(result):
            who = (f'The robot (white) starts: {ROBOT_BUTTON}.' if result['robot_color'] == 'white'
                   else f'You start (white): make your move, then {HUMAN_BUTTON}.')
            self.status.set(f'Match started. {who} The robot colour is fixed until the end of the match.')
            self.panel.refresh_boards()
        self.panel.start_match(done)

    def end_match(self):
        panel = self.panel
        if panel.session.match is None:
            self.status.set('No active match.')
            return
        if not messagebox.askyesno('End match', 'End the current match? Its logical position is closed; the robot '
                                   'colour can be chosen again for the next match (full starting position needed).'):
            return

        def done(_):
            self.game.pending = None
            self.game.switch_off('Match ended: choose the robot colour, then start a new match.')
            panel.lock_robot_color()
            panel.match_tab.status.set('No active match.')
            panel.refresh_boards()
        panel.task('End match', panel.session.end_match, done)

    def human_move(self):
        def done(result):
            status = result['status']
            move = result['report'].get('move', {})
            text = status_label(status) + (f" · {move['san']}" if move.get('san') else '')
            if status in ACCEPTED:
                text += f' · Robot to move: {ROBOT_BUTTON}.'
            text += warning_text(result.get('warnings'))
            self.status.set(text)
            self.panel.refresh_boards()
            if status in ACCEPTED and self.game.ready(self.panel.busy):
                self.status.set(text + ' (automatic: starting)')
                self.robot_move()
        self.panel.task('Check my move', self.game.human_turn, done, robot=True)

    def recover(self):
        def done(result):
            self.status.set(status_label(result['status']) + ('' if result['status'] == 'recovery_verified' else
                            ' – the position differs from the last accepted one (board on the right; a piece moved to '
                            'the graveyard but not captured must go back to its square too).')
                            + warning_text(result.get('warnings')))
            self.panel.refresh_boards()
        self.panel.task('Check restored position', self.game.recover, done, robot=True)

    def robot_move(self):
        panel = self.panel
        engine, seconds = panel.engine_path.get().strip(), panel.session.config['engine']['seconds']
        use_graveyard, grasp = self.use_graveyard.get(), self.grasp_mode()
        panel.task('Robot move (Stockfish → motion)',
                   lambda: self.game.robot_turn(grasp, use_graveyard, engine, seconds), self.robot_done, robot=True)

    def removed(self):
        grasp = self.grasp_mode()
        self.panel.task('Robot move (after the capture)', lambda: self.game.continue_capture(grasp), self.robot_done,
                        robot=True)

    def robot_done(self, result):
        if result.get('game_over') is not None:
            self.game.switch_off(f"Game over: {result['game_over']} ({result['termination']}). Automatic play off.")
        elif result.get('need_remove'):
            plan = result['need_remove']
            self.status.set(f"Robot move: {plan['san']}. CAPTURE: remove the {plan['remove']['piece']} from "
                            f"{plan['remove']['square']}, then press \"{REMOVED_BUTTON}\".")
        else:
            plan = result['moved']
            self.status.set(f"Robot moved: {plan['san']} ({', '.join(result['steps_done'])}), {result['check']}. "
                            'Your move.')
        self.panel.refresh_boards()

    # ---- display ----
    def _remove_square(self):
        pending = self.game.pending
        return pending['remove']['square'] if pending and pending.get('remove') else None

    def show(self):
        session = self.panel.session
        current = session.current
        if current is not None and current.get('result'):
            match = session.match
            # Symbol detections carry image-order IDs: label them only after the per-match identification.
            try:
                pieces, positions = session.identified(current['result'])['pieces'], (session.positions if match else None)
            except Exception:  # e.g. fewer than 16 symbols of a colour before a match: no position labels
                pieces, positions = current['result']['pieces'], None
            image = label_image(current['image'], pieces, session.board if match else None, positions,
                                self._remove_square())
            self.panel.show_image(self.image_label, image)
        self.draw()

    def draw(self):
        session = self.panel.session
        board, match = session.board, session.match
        attacked = moves.attacked_pieces(board) if match else {True: [], False: []}
        draw_board(self.canvas, board, session.positions, match is not None, min_size=280, highlight_last=True,
                   attacked=set(attacked[True]) | set(attacked[False]), remove=self._remove_square())
        if match is None:
            self.captured.set('')
            return
        lost = moves.captured_pieces(board)
        check = ' · CHECK!' if board.is_check() else ''
        grave = ' '.join(f"{v['symbol']}{k}" for k, v in session.graveyard.items())
        self.captured.set(f"Captured – white: {' '.join(lost[True]) or '–'}   black: {' '.join(lost[False]) or '–'}\n"
                          f"Graveyard (robot): {grave or '–'}\nTo move: {'white' if board.turn else 'black'}{check}")
