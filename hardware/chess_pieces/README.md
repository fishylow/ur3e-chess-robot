# Chess pieces

All 32 pieces are identical square prisms. A piece's identity comes from a
paper insert placed in the recess on top, which the camera reads from above.

![Preview](chess_pieces_preview.png)

## Files

| File | Content |
|---|---|
| `build_models.py` | CadQuery generator for all model files, the preview and `validation.json` |
| `single_piece.step` | Editable CAD solid of one piece |
| `single_piece.stl` | One piece, for a test print or a replacement |
| `white_16_pieces.3mf`, `black_16_pieces.3mf` | Print layouts: 16 separate objects each, 4 × 4 grid |
| `white_16_pieces.stl`, `black_16_pieces.stl` | The same layout as a single mesh (the two files have identical geometry) |
| `chess_pieces_preview.png` | Rendered overview with dimensions |
| `validation.json` | Dimensions and the checks run by the generator |
| `chess_inserts_A4.pdf` | Printable A4 sheet of top inserts (ArUco markers and chess symbols) |

## Dimensions (mm)

| | |
|---|---|
| Piece | 25 × 25 × 55 |
| Open recess on top, centred | 20 × 20, 2 deep |
| Body below the recess | 53 |
| Wall around the recess | 2.5 |
| Volume per piece | 33 575 mm³ |
| Print layout | 4 × 4 pieces, 5 mm gaps, 115 × 115 overall |

Edges and corners are square; no chamfers, text or markers are modelled. The
white/black material in the 3MF files is a display colour only, not a filament
assignment, and the files contain no printer profile or G-code. The layouts
have no connecting base or raft.

## Printing

- Import a layout at 100 % scale and check that one piece measures
  25 × 25 × 55 mm. Assign the filament in the slicer.
- Print flat, recess facing up; no supports are needed.
- Infill is up to the slicer; the body does not need to be solid. Check the
  recess floor and top layers in the sliced preview.
- Print one test piece first. Shrinkage and first-layer effects are not
  compensated in the model.

## Top inserts (`chess_inserts_A4.pdf`)

Print on A4 at 100 % / actual size (disable "fit to page") and check the
50 mm reference line on each page. Thin matte paper is recommended. Each insert
is cut to 19.5 × 19.5 mm for the 20 × 20 mm recess (no fit clearance is
modelled in the recess, so trim if needed). An insert lies on the recess floor
2 mm below the rim; at oblique camera angles the walls can hide its edges.

- **Page 1 – ArUco markers, IDs 1–32**, dictionary `DICT_4X4_50`, black
  marker square 14.5 mm with a 2.5 mm white margin on every side (keep the full
  margin when cutting). For pose estimation use a marker length of 0.0145 m,
  not the insert width.
- **Page 2 – chess symbols**, four sets of 16 (king, queen, 2 rooks,
  2 bishops, 2 knights, 8 pawns): both armies on a light background, and both
  armies inverted (light glyph on a dark background).

### How the vision module uses them

The panel's `[vision] pieces` setting selects the mode.

- **Symbols (`pieces = "symbols"`, the shipped setting).** Use the inverted
  sets: white glyph on a black insert. `vision/symbol_detector.py` reads the
  colour from the glyph style (white army: outlined glyphs, black army: filled
  glyphs) and the piece type from the glyph shape, at any rotation. Detection
  is based on the glyph, so it also works on black pieces. Symbol inserts carry
  no per-piece ID; the match tracker assigns IDs per match.
- **ArUco (`pieces = "aruco"`, alternative).** Put one marker of IDs 1–32 on
  each piece; each ID must be used once. `vision/piece_detector.py` detects
  them. The IDs carry no piece type or colour: when a match is created from the
  standard starting position with all 32 IDs visible, each ID is bound to the
  piece on its starting square.

## Regenerating

```bash
python build_models.py
```

Requires CadQuery, NumPy and Matplotlib. The script writes all model files,
the preview and `validation.json` next to itself, overwriting the existing
ones. The exact package versions used for the committed files were not
recorded, so a regenerated file may differ byte for byte (for example, the
STEP header contains a timestamp). The insert PDF is not produced by this
script and no generator for it is included.

## Validation

The generator stops with an error unless these checks pass (`validation.json`):

- valid CAD solid with the exact expected volume (25 × 25 × 55 − 20 × 20 × 2 mm³);
- exported meshes closed (every edge shared by two triangles), consistently
  oriented, without degenerate triangles, with positive volume matching the
  solid;
- layout bounding box 115 × 115 × 55 mm;
- each 3MF package is a valid ZIP with 16 objects and 16 build items.

These are geometry and file-format checks only; `validation.json` records that
no printer profile is embedded and that the generator itself does not test a
physical print.
