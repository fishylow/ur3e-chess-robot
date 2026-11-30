"""Tabs of the panel window. Each tab builds its widgets in the frame it gets and runs its operations through the
window shell (app.Panel.task: one operation at a time in a worker thread)."""
from backend import GRASP_MODES

# Same order as backend.GRASP_MODES: faces (0°/90°), edges (±45°), faces first.
GRASP_LABELS = ('faces (0°/90°)', '45° – on the edges (experimental)', 'faces, else 45°')


def grasp_mode(label):
    return GRASP_MODES[GRASP_LABELS.index(label)]
