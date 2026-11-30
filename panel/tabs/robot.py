"""Robot tab: robot status, bridge mode, manual camera view and single piece moves (plan, view, execute once),
gripper readout, clearing a held piece, bridge restart and STOP."""
import json
import subprocess
import tkinter as tk
from tkinter import messagebox, ttk

import backend
from tabs import GRASP_LABELS, grasp_mode

PLAN_KINDS = {'camera': 'camera view', 'move': 'piece move'}
NO_PLAN = 'Plan first, view the path, then tick the one-time real execution.'
# Bridge states in which no planning, execution or direct operation runs (motion_bridge/service.py).
BRIDGE_IDLE_STATES = ('idle', 'planned', 'completed', 'failed', 'cancelled')
RESTART_HARDWARE = ('real', 'mock')     # bridges that panel/lab.sh starts (not URSim)
RESTART_TIMEOUT_S = 600


def plan_for(stored, kind):
    """Plan id of the last plan if it is of `kind` ('camera' | 'move'): each execute button runs only its own kind."""
    if not stored:
        raise ValueError(NO_PLAN)
    if stored[0] != kind:
        raise ValueError(f'The last plan is a {PLAN_KINDS[stored[0]]}, not a {PLAN_KINDS[kind]}: execute it with its '
                         'own button, or plan again.')
    return stored[1]


class RobotTab:
    def __init__(self, panel, frame):
        self.panel, self.frame = panel, frame
        self.motion_mode = tk.StringVar(value='direct')
        self.execute_enabled = tk.BooleanVar(value=False)
        panel.one_shot_arms.append(self.execute_enabled)
        self.move_from, self.move_to, self.move_occupied = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.move_grasp = tk.StringVar(value=GRASP_LABELS[0])
        self.plan = None   # (kind, plan_id) of the last plan made on this tab
        self._layout()

    def _layout(self):
        panel, frame = self.panel, self.frame
        line = ttk.Frame(frame)
        line.pack(fill='x')
        ttk.Label(line, text='Robot IP:').pack(side='left')
        ttk.Entry(line, textvariable=panel.robot_host, width=20).pack(side='left', padx=8)
        panel.button(line, 'Robot status', self.robot_status).pack(side='left')
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=5)
        ttk.Label(line, text='Bridge mode:').pack(side='left')
        ttk.Combobox(line, textvariable=self.motion_mode, values=['direct', 'moveit'], state='readonly',
                     width=10).pack(side='left', padx=5)
        panel.button(line, 'Apply mode', self.set_motion_mode).pack(side='left', padx=5)
        panel.button(line, 'Plan camera view', self.plan_camera).pack(side='left', padx=5)
        panel.button(line, 'Execute viewed plan', self.execute_camera).pack(side='left', padx=5)
        panel.button(line, '⟳ Restart bridge', self.restart_bridge).pack(side='left', padx=(16, 5))
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=5)
        ttk.Label(line, text='Piece – from:').pack(side='left')
        ttk.Entry(line, textvariable=self.move_from, width=4).pack(side='left', padx=3)
        ttk.Label(line, text='to:').pack(side='left')
        ttk.Entry(line, textvariable=self.move_to, width=4).pack(side='left', padx=3)
        ttk.Label(line, text='occupied squares (empty: match position):').pack(side='left', padx=(8, 0))
        ttk.Entry(line, textvariable=self.move_occupied, width=24).pack(side='left', padx=3)
        ttk.Label(line, text='grasp:').pack(side='left', padx=(8, 0))
        ttk.Combobox(line, textvariable=self.move_grasp, values=GRASP_LABELS, state='readonly',
                     width=24).pack(side='left', padx=3)
        panel.button(line, 'Plan move', self.plan_move).pack(side='left', padx=5)
        panel.button(line, 'Execute viewed move', self.execute_move).pack(side='left', padx=5)
        grip = panel.session.config['gripper']
        ttk.Label(frame, text=f'Gripper: compute box {grip["url"]}, tool {grip["tool_index"]}. It is read through the '
                  'bridge (URScript sec program, no motion).').pack(anchor='w', pady=(14, 5))
        ttk.Checkbutton(frame, text='Real execution for the next operation – I am at the robot, the workspace is clear.',
                        variable=self.execute_enabled).pack(anchor='w', pady=6)
        line = ttk.Frame(frame)
        line.pack(fill='x', pady=8)
        panel.button(line, 'Read gripper (via bridge)', self.gripper_via_bridge).pack(side='left', padx=(0, 8))
        panel.button(line, 'Clear attached piece (bridge)…', self.clear_attached).pack(side='left', padx=(16, 8))
        ttk.Label(frame, text='"Clear attached piece": only when the gripper is empty and the piece stands on the board '
                  'or in the graveyard (until then the bridge refuses every plan).').pack(anchor='w')
        self.stop_button = panel.stop_button_in(frame, 'STOP · arm + forwarded gripper stop', size=12, pady=8, ipady=6)
        ttk.Label(frame, text='Without the tick the execute buttons start no motion. STOP is a network command, not an '
                  'emergency stop.').pack(anchor='w')
        ttk.Label(frame, text='Camera view and piece moves run on MoveIt plans only (an accepted board touch is '
                  'needed for piece moves).').pack(anchor='w', pady=6)
        self.detail = tk.Text(frame, height=16, wrap='word', font=('Consolas', 10), state='disabled')
        self.detail.pack(fill='both', expand=True, pady=5)

    def show(self, result):
        self.panel.set_text(self.detail, result)

    def robot_status(self):
        panel = self.panel
        panel.sync_hardware_config()
        panel.task('Robot status', panel.hardware.status, self.show)

    def set_motion_mode(self):
        mode = self.motion_mode.get()
        self.execute_enabled.set(False)
        panel = self.panel

        def run():
            result = panel.motion.request('/mode', {'mode': mode})
            panel.game.set_mode(result['mode'])
            self.plan = None
            panel.session.log('motion_mode', result)
            return result
        panel.task('Bridge mode', run, self.show)

    def plan_camera(self):
        self.execute_enabled.set(False)
        panel = self.panel

        def run():
            self.plan = None
            result = panel.game.plan('/plan-camera', {})
            self.plan = ('camera', result['plan_id'])
            backend.write_json(panel.session.folder('camera-view-plan')/'plan.json', panel.motion.request('/plan'))
            return result
        panel.task('Plan camera view; path in RViz', run, self.show)

    def execute_camera(self):
        enabled, stored = self.execute_enabled.get(), self.plan
        self.execute_enabled.set(False)
        panel = self.panel
        url = panel.base_url.get().strip()

        def run():
            if not enabled:
                raise ValueError(NO_PLAN)
            plan_id = plan_for(stored, 'camera')
            self.plan = None
            result = panel.game.execute(plan_id)
            # The joint readback does not establish that the board is visible: take a fresh image and check it.
            panel.game.check_cancel()
            session = panel.session
            session.current = None
            session.capture(url, panel.robot_reader() if session.handeye else None)
            detected = session.detect(True)
            result['fresh_board_visible'] = detected['board']['status'] == 'board_found'
            if session.match:
                # symbols: per-match IDs first (raw detections carry image-order IDs)
                result['geometry_check'] = backend.locate(session.identified(detected), session.match,
                                                          session.positions, session.match['match_id'])
            backend.write_json(session.folder('camera-view-check')/'result.json', result)
            return result

        def done(result):
            self.show(result)
            panel.camera_tab.show_current()
        panel.task('Execute camera view and check a fresh image', run, done, robot=True)

    def plan_move(self):
        self.execute_enabled.set(False)
        source, target, occupied = self.move_from.get(), self.move_to.get(), self.move_occupied.get()
        grasp = grasp_mode(self.move_grasp.get())
        panel = self.panel

        def run():
            self.plan = None
            request = panel.session.move_request(source, target, occupied, grasp)
            result = panel.game.plan('/plan-move', request)
            self.plan = ('move', result['plan_id'])
            plan = panel.motion.request('/plan')
            backend.write_json(panel.session.folder('piece-move-plan')/'plan.json', plan)
            return {'plan_id': plan['plan_id'], 'move': plan['move'], 'grasp_mode': plan['grasp_mode'],
                    'grasp': plan['grasp'], 'gripper': plan['gripper'], 'duration_seconds': plan['duration'],
                    'segments': [s['name'] for s in plan['segments']],
                    'next': 'View the path in RViz, tick the one-time real execution, then execute.'}
        panel.task('Plan piece move; path in RViz', run, self.show)

    def execute_move(self):
        enabled, stored = self.execute_enabled.get(), self.plan
        self.execute_enabled.set(False)
        panel = self.panel

        def run():
            if not enabled:
                raise ValueError(NO_PLAN)
            plan_id = plan_for(stored, 'move')
            self.plan = None
            result = panel.game.execute(plan_id)
            backend.write_json(panel.session.folder('piece-move-result')/'result.json', result)
            panel.session.record('piece-move', 'executed', json.dumps(result.get('move_result', {}).get('move')))
            result['next'] = 'Check: camera view (plan + execute), then "Saved image: check move" on the Match tab.'
            return result
        panel.task('Execute piece move', run, self.show, robot=True)

    def restart_bridge(self):
        """Restart an answering, idle bridge in the mode it runs (panel/lab.sh bridge restart checks both again)."""
        if not messagebox.askyesno('Restart bridge', 'Stops and restarts the MoveIt bridge (about 30–60 s) in the same '
                                   'mode. The robot does not move, but the External Control program restarts. '
                                   'Continue?'):
            return
        self.execute_enabled.set(False)
        panel = self.panel

        def run():
            try:
                before = panel.motion.request('/status')
            except Exception as error:
                raise RuntimeError(f'The bridge state is unknown ({error}); the panel does not restart it. From a '
                                   'terminal: panel/lab.sh bridge status, then if needed panel/lab.sh bridge down and '
                                   'bridge real|mock.') from error
            state, hardware = before.get('state'), before.get('hardware')
            if state not in BRIDGE_IDLE_STATES:
                raise RuntimeError(f'The bridge is busy ({state}); it is restarted only when idle.')
            if hardware not in RESTART_HARDWARE:
                raise RuntimeError(f'The panel does not restart a {hardware!r} bridge (only real/mock).')
            result = subprocess.run(['bash', str(backend.ROOT/'panel/lab.sh'), 'bridge', 'restart'], cwd=backend.ROOT,
                                    capture_output=True, text=True, timeout=RESTART_TIMEOUT_S)
            tail = '\n'.join((result.stdout+result.stderr).strip().splitlines()[-8:])
            out = [f'$ panel/lab.sh bridge restart ({hardware})  → {result.returncode}\n{tail}']
            if result.returncode:
                raise RuntimeError(out[0])
            self.plan = None
            if panel.game.mode == 'moveit':
                after = panel.motion.request('/mode', {'mode': 'moveit'})
                panel.game.set_mode(after.get('mode'))
                out.append(f"mode restored: {after.get('mode')}")
            panel.session.record('bridge-restart', hardware, out[0].splitlines()[0])
            return '\n\n'.join(out)
        panel.task('Restart bridge', run, self.show)

    def clear_attached(self):
        """POST /clear-attached: the bridge forgets a piece still attached after a failed move."""
        if not messagebox.askyesno('Clear attached piece',
                                   'The bridge still treats a piece as held by the gripper after a failed move and '
                                   'refuses planning until it is cleared.\n\nClear it ONLY if the gripper is empty and '
                                   'the piece stands on the board or in the graveyard (check the arm). Continue?'):
            return
        panel = self.panel

        def run():
            result = panel.motion.clear_attached()
            panel.session.record('clear-attached', 'done', json.dumps(result, ensure_ascii=False)[:300])
            return result
        panel.task('Clear attached piece (bridge)', run, self.show)

    def gripper_via_bridge(self):
        panel = self.panel
        panel.task('Read gripper via the bridge (sec program, read only)', lambda: panel.motion.request('/gripper'),
                   self.show)
