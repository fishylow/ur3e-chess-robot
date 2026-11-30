# RG2-FT finger extension

A 3D-printable fingertip for the OnRobot RG2-FT gripper. It replaces the stock
fingertip and carries a thin plate that reaches below the stock finger end, so
that only the plate has to fit between neighbouring chess pieces while the
thicker finger body stays above the piece tops.

The stock fingertip (about 19 mm thick with a Ø30 mm end, according to the
datasheet drawing) is too wide for the gap of about 20 mm between neighbouring
25 mm pieces on the board.

![Views](rg2ft_finger_extension_views.png)

| File | Content |
|---|---|
| `build_finger.py` | Parametric CadQuery model; writes all files below |
| `rg2ft_finger_extension.step` | Editable CAD solid |
| `rg2ft_finger_extension.stl` | Printable mesh (mm) |
| `rg2ft_finger_extension_views.png` | Front, side and 3D preview |
| `validation.json` | Parameters, solid/mesh checks, bounding box and planner geometry |
| `build-env.txt` | Python and package versions used to generate the files |

## Geometry

Coordinate frame: origin at the centre of the stock fingertip's contact face,
+X towards the opposite finger (closing direction), +Z up (away from the
board), Y across.

| Parameter (`build_finger.py`) | Value | Notes |
|---|---|---|
| `spigot_d`, `spigot_len` | 23.9 mm, 3.5 mm | Datasheet: Ø24 g6 |
| `flange_d`, `flange_t` | 27.9 mm, 1.5 mm | Datasheet: Ø28 g6 |
| `screw_hole_d`, `screw_hole_depth`, `screw_angles_deg` | 1.7 mm, 5 mm, 45/135/225/315° | Four radial holes for the stock M2 screws |
| `plate_t` × `plate_w` | 5 × 14 mm | Gripping plate cross-section |
| `plate_top`, `plate_bottom` | 8 mm above, 52 mm below the origin | Plate is 60 mm tall |
| `window_d`, `window_half_angle_deg` | Ø7 mm, 20° | Proximity-sensor window, widened through the plate to a 40° cone |
| `finger_end_r` | 15 mm | Stock finger end radius (Ø30); the plate reaches 37 mm below it |
| `contact_above_bottom` | 12 mm | Centre of the contact zone above the plate bottom |

The interface dimensions come from the OnRobot RG2-FT datasheet v1.0, p. 5, and
were not measured on a real fingertip. Measure the stock fingertip with
calipers before printing and adjust the parameters if needed.

### Planner geometry

`validation.json` → `planner_geometry_matching_this_part` lists the values the
motion planner's `gripper_model` (see the scene files in `motion_bridge/`)
needs for this part:

| Key | Value | Meaning |
|---|---|---|
| `finger_thickness_m`, `finger_width_m` | 0.005, 0.014 | Plate cross-section |
| `finger_height_m` | 0.037 | Plate length below the stock finger end |
| `pad_half_height_m` | 0.012 | Contact-zone centre above the plate bottom |
| `width_offset_m` | 0.010 | Nominal: the gripper reports width for the stock fingertips, so the reported width is about 2 × `plate_t` larger than the real gap between the plates |
| `finger_body.bottom_above_tcp_m` | 0.025 | Bottom of the stock finger body above the TCP |
| `tcp_below_old_contact_centre_m` | 0.040 | TCP (between the plates, 12 mm above their bottom) relative to the stock contact centre |

With a grip height of 35 mm the finger body bottom is 60 mm above the board,
above the 55 mm piece tops. Measure the real width offset (plate gap versus
reported width at a few openings) and teach the TCP on the robot; the values
above are nominal.

## Regenerating

Edit `P` in `build_finger.py`, then run it with the package versions from
`build-env.txt`, for example in Docker from this directory:

```bash
docker run --rm -v "$PWD":/w python:3.12-slim bash -c \
  'apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0 libxrender1 >/dev/null &&
   pip install -q cadquery==2.5.2 cadquery-ocp==7.7.2 matplotlib==3.11.2 numpy==2.5.4 &&
   cd /tmp && python /w/build_finger.py /w'
```

The optional argument is the output directory (default: the script's
directory). Existing files are overwritten.

## Validation

`build_finger.py` stops with an error unless the checks pass. The recorded
results (`validation.json`, CadQuery 2.5.2):

- B-rep solid valid, exactly one solid;
- mesh watertight (every edge shared by exactly two triangles), 2196 triangles;
- volume 6139.9 mm³ (B-rep) vs. 6137.9 mm³ (mesh);
- bounding box X −5.03…5.03 mm, Y −13.95…13.97 mm, Z −52.00…13.96 mm.

These are geometric checks only. Not verified: the fit on a real fingertip,
plate stiffness and friction, grasp reliability, and proximity-sensor
behaviour with the extension.

## Printing and mounting

- PETG or ABS/ASA; print two identical parts.
- Place the front (gripping) face of the plate on the bed, so the flange and
  spigot point up and no supports are needed. 0.2 mm layers, at least
  6 perimeters or 100 % infill.
- Mount with the four M2 screws of the stock fingertip; do not overtighten
  screws cutting into plastic.
- Hand-calculated estimates at 5 N grip force (not measured): about 2 MPa
  bending stress at the plate root (14 × 5 mm section, 26 mm lever), about
  0.1 mm deflection (PETG, E ≈ 2 GPa), about 0.2 N·m torque on the F/T sensor
  (datasheet rating 0.7 N·m). Do not exceed 10 N.
- The gripper firmware cannot be told the fingertip thickness (datasheet,
  p. 6). Do not close below about 10 mm reported width, or the plates touch.
