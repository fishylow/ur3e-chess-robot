"""Parametric RG2-FT finger extension that replaces the stock fingertip.

Requires Python 3.12, CadQuery 2.5, NumPy and Matplotlib (versions used: build-env.txt).
Usage: python build_finger.py [OUTPUT_DIR]   (default: this script's directory)

Frame: origin at the centre of the stock fingertip's contact face; +X towards the opposite finger (closing
direction), +Z up (away from the board), Y across. The interface (Ø24 spigot, Ø28 flange, four radial M2 holes)
follows the OnRobot RG2-FT datasheet v1.0, p. 5; check it against the real fingertip before printing.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cadquery as cq
import numpy as np

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
NAME = 'rg2ft_finger_extension'
P = {
    # Interface to the finger cup: datasheet values minus a small print allowance (verify on the real part).
    'spigot_d': 23.9, 'spigot_len': 3.5, 'flange_d': 27.9, 'flange_t': 1.5,
    'screw_hole_d': 1.7, 'screw_hole_depth': 5.0, 'screw_angles_deg': [45, 135, 225, 315],
    # Gripping plate in front of the stock contact face.
    'plate_t': 5.0, 'plate_w': 14.0, 'plate_top': 8.0, 'plate_bottom': 52.0,
    # Proximity-sensor window: Ø7 hole, widened through the plate to the sensor's 40° cone (datasheet p. 5).
    'window_d': 7.0, 'window_half_angle_deg': 20.0,
    # Planner geometry: stock finger end radius (Ø30), contact-zone centre above the plate bottom.
    'finger_end_r': 15.0, 'contact_above_bottom': 12.0,
}


def build(p):
    """Spigot + flange (mounting interface) + gripping plate, minus screw holes and the sensor window."""
    x0 = -(p['flange_t']+p['spigot_len'])
    spigot = cq.Workplane('YZ', origin=(x0, 0, 0)).circle(p['spigot_d']/2).extrude(p['spigot_len'])
    flange = cq.Workplane('YZ', origin=(-p['flange_t'], 0, 0)).circle(p['flange_d']/2).extrude(p['flange_t'])
    height = p['plate_top']+p['plate_bottom']
    plate = (cq.Workplane('XY').box(p['plate_t'], p['plate_w'], height)
             .translate((p['plate_t']/2, 0, (p['plate_top']-p['plate_bottom'])/2)))
    body = spigot.union(flange).union(plate)
    # Radial screw holes, drilled inwards from the spigot surface at mid-length.
    centre_x = x0+p['spigot_len']/2
    for angle in p['screw_angles_deg']:
        a = math.radians(angle)
        direction = cq.Vector(0, math.cos(a), math.sin(a))
        start = cq.Vector(centre_x, 0, 0)+direction*(p['spigot_d']/2+.5)
        hole = cq.Solid.makeCylinder(p['screw_hole_d']/2, p['screw_hole_depth']+.5, start, -direction)
        body = body.cut(cq.Workplane().add(hole))
    # Sensor window: straight bore through spigot and flange, cone through the plate.
    r0 = p['window_d']/2
    r1 = r0+p['plate_t']*math.tan(math.radians(p['window_half_angle_deg']))
    bore = cq.Solid.makeCylinder(r0, -x0+.01, cq.Vector(x0-.005, 0, 0), cq.Vector(1, 0, 0))
    cone = cq.Solid.makeCone(r0, r1, p['plate_t']+.01, cq.Vector(0, 0, 0), cq.Vector(1, 0, 0))
    body = body.cut(cq.Workplane().add(bore)).cut(cq.Workplane().add(cone))
    return body.val()


def mesh(solid):
    """Tessellate, merge duplicate vertices, drop degenerate triangles; return mesh, watertightness and volume."""
    vv, ff = solid.tessellate(.02, .2)
    verts, lookup, remap = [], {}, []
    for v in vv:
        key = tuple(round(c, 7) for c in v.toTuple())
        if key not in lookup:
            lookup[key] = len(verts)
            verts.append(key)
        remap.append(lookup[key])
    v = np.array(verts)
    f = np.array([[remap[i] for i in face] for face in ff], dtype=int)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    # Watertight: every edge is shared by exactly two triangles.
    edges = Counter(tuple(sorted((int(a), int(b)))) for t in f for a, b in zip(t, np.roll(t, -1)))
    watertight = all(n == 2 for n in edges.values())
    t = v[f]
    volume = float(np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()/6)
    return v, f, watertight, volume


def preview(v, f, path, p):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(11, 5.2))
    views = [('Front view (from closing direction)', 0, 0), ('Side view', 0, -90), ('3D view', 22, -55)]
    for i, (title, elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 3, i+1, projection='3d')
        ax.add_collection3d(Poly3DCollection(v[f], facecolor='#9fb7c9', edgecolor='#3d5566', linewidths=.05))
        lo, hi = v.min(axis=0), v.max(axis=0)
        c, r = (lo+hi)/2, (hi-lo).max()/2
        ax.set_xlim(c[0]-r, c[0]+r); ax.set_ylim(c[1]-r, c[1]+r); ax.set_zlim(c[2]-r, c[2]+r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('X closing [mm]', fontsize=7); ax.set_ylabel('Y [mm]', fontsize=7); ax.set_zlabel('Z up [mm]', fontsize=7)
        ax.tick_params(labelsize=6)
    fig.suptitle(f"RG2-FT finger extension · plate {p['plate_t']:g} × {p['plate_w']:g} mm, "
                 f"reaching {p['plate_bottom']-p['finger_end_r']:g} mm below the stock finger end", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    solid = build(P)
    assert solid.isValid() and len(solid.Solids()) == 1
    cq.exporters.export(solid, str(OUT/f'{NAME}.step'))
    cq.exporters.export(solid, str(OUT/f'{NAME}.stl'), tolerance=.02, angularTolerance=.2)
    v, f, watertight, volume = mesh(solid)
    assert watertight and volume > 0
    preview(v, f, OUT/f'{NAME}_views.png', P)
    bb = solid.BoundingBox()
    # Gripper geometry for the motion planner's scene file (gripper_model), in metres.
    planner = {
        'finger_thickness_m': P['plate_t']/1000, 'finger_width_m': P['plate_w']/1000,
        'finger_height_m': (P['plate_bottom']-P['finger_end_r'])/1000,
        'pad_half_height_m': P['contact_above_bottom']/1000,
        'width_offset_m': 2*P['plate_t']/1000,
        'finger_body': {'bottom_above_tcp_m': (P['plate_bottom']-P['contact_above_bottom']-P['finger_end_r'])/1000},
        'tcp_below_old_contact_centre_m': (P['plate_bottom']-P['contact_above_bottom'])/1000,
    }
    report = {'parameters_mm': P, 'cadquery': cq.__version__, 'solid_valid': True, 'solids': 1,
              'volume_mm3_brep': solid.Volume(), 'volume_mm3_mesh': volume, 'mesh_watertight': watertight,
              'triangles': int(len(f)),
              'bounding_box_mm': {'x': [bb.xmin, bb.xmax], 'y': [bb.ymin, bb.ymax], 'z': [bb.zmin, bb.zmax]},
              'planner_geometry_matching_this_part': planner}
    (OUT/'validation.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
