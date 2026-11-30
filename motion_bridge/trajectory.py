"""Pure helpers on planned trajectories (plain dicts, no ROS): joint-travel guard, segment merging, comparisons.

A planned trajectory is the dict the adapter returns: 'start_joints', 'end_joints', 'duration' (s),
'joint_names' and 'trajectory_points' (each with 'positions' in 'joint_names' order), plus the ROS message under
'trajectory' that only the adapter reads.
"""
import math

import numpy as np

from scene import JOINT_NAMES

JOINTS = list(JOINT_NAMES)

# Safety: joint-travel guard for every planned trajectory. Travel = max − min over all trajectory points, so a
# detour counts even if the end is close to the start. Any joint may travel at most half a turn; the shoulder pan
# at most `max_pan_rad` (MAX_PAN_TRAVEL_RAD). A 2π-equivalent goal (a "wound" joint) would otherwise make the
# planner swing the arm a full turn around the base, through space the planning scene does not model.
MAX_JOINT_TRAVEL_RAD = math.pi
JOINT_SWEEP = 'Joint sweep refused'

# Never merged into the previous trajectory: the descent to the piece starts only after the gripper opening, which
# runs in parallel with the approach, has been confirmed.
SEPARATE_BEFORE = {'descend_pick'}


def near(a, b, tolerance=.002):
    """True if both are six finite joint values and no joint differs by more than `tolerance` (rad)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape == (6,) and np.isfinite(a).all() and np.isfinite(b).all() and bool(np.max(np.abs(a-b)) <= tolerance)


def trajectory_positions(plan, start=None):
    """Joint positions (JOINTS order) of every trajectory point; start/end only if the plan has no points."""
    names = list(plan.get('joint_names') or JOINTS)
    points = plan.get('trajectory_points') or []
    if points:
        index = [names.index(n) for n in JOINTS]
        return np.asarray([[p['positions'][i] for i in index] for p in points], float)
    first = plan.get('start_joints', start)
    return np.asarray([first if first is not None else plan['end_joints'], plan['end_joints']], float)


def check_joint_travel(plan, max_pan_rad, start=None):
    """Refuse a trajectory in which a joint travels more than half a turn, or the shoulder pan more than
    `max_pan_rad`; the message names the joint and the travel."""
    q = trajectory_positions(plan, start)
    low, high = q.min(axis=0), q.max(axis=0)
    for i, joint in enumerate(JOINTS):
        limit = max_pan_rad if i == 0 else MAX_JOINT_TRAVEL_RAD
        travel = float(high[i]-low[i])
        if not travel <= limit:
            raise RuntimeError(f'{JOINT_SWEEP}: {joint} would travel {travel:.2f} rad ({math.degrees(travel):.0f}°, '
                               f'{low[i]:.3f}…{high[i]:.3f} rad), limit {limit:.2f} rad ({math.degrees(limit):.0f}°)'
                               + (' (MAX_PAN_TRAVEL_RAD)' if i == 0 else ''))


def merge_trajectories(adapter, segments):
    """Consecutive trajectory segments (no gripper/scene action between them) → one segment named a+b+…, executed
    as one trajectory without a stop in between. The per-point collision re-check before execution then covers the
    whole merged path in the scene of that moment."""
    out, run = [], []

    def flush():
        if len(run) == 1:
            out.append(run[0])
        elif run:
            merged = adapter.concatenate(run)
            out.append(dict(merged, name='+'.join(s['name'] for s in run), type='trajectory',
                            parts=[s['name'] for s in run]))
        run.clear()
    for seg in segments:
        if seg['type'] == 'trajectory':
            if seg['name'] in SEPARATE_BEFORE:
                flush()
            run.append(seg)
        else:
            flush()
            out.append(seg)
    flush()
    return out


def differences(a, b, path=''):
    """Paths where two nested dict/list structures differ (planning-scene mismatch diagnosis)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                yield f'{path}/{k} (missing)'
            else:
                yield from differences(a[k], b[k], f'{path}/{k}')
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            yield f'{path} (length {len(a)} != {len(b)})'
        for i, (x, y) in enumerate(zip(a, b)):
            yield from differences(x, y, f'{path}[{i}]')
    elif a != b:
        yield f'{path}: {a!r} != {b!r}'
