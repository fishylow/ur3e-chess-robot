# Vision and chess tracking

Offline image analysis for the chess robot: finds the board, identifies the pieces, follows the match move by move
and asks Stockfish for a suggestion. It also holds the geometry used for camera and board calibration. Nothing here
commands the robot; every result carries `robot_ready: false`. The panel (`panel/backend.py`) is the main caller.

Requires Python >= 3.11 and the root `requirements.txt` (OpenCV 4.13, NumPy 2, Pillow, python-chess 1.11.2;
reportlab only for printing the calibration target).

## Modules

| Module | Purpose |
| --- | --- |
| `grid_detector.py` | Marker-free 8x8 grid detection; per-square geometry, annotated image and top view (`outputs`). |
| `symbol_detector.py` | Chess-symbol piece identity (army + type) on piece-top inserts (`[vision] pieces = "symbols"`). |
| `piece_detector.py` | Alternative identity: one ArUco marker (DICT_4X4_50, ID 1..32) per piece top (`pieces = "aruco"`). |
| `match_tracker.py` | Per-match IDs, registration, square assignment and move assessment. |
| `chess_state.py` | ID changes of a legal move (capture, castling, en passant). |
| `stockfish_advisor.py` | History replay and engine suggestion. |
| `metric_geometry.py` | Camera rays (librealsense model), board pose, piece feet, `board_a1` / `base` coordinates. |
| `handeye.py` | Eye-in-hand calibration with a ChArUco target. |
| `board_touch.py` | Board pose from TCP touches of the playing-area corners; shift, reach hint, camera comparison. |
| `homography.py`, `drawing.py`, `io_utils.py` | Shared projection, annotation and file helpers. |

`symbols/` holds the six glyph templates (see `symbols/README.md`), `printables/charuco/` the hand-eye target
(regenerate with `python handeye.py --print-target printables/charuco`), `realsense_rays_2.59.1.json` the SDK
reference rays written by `sdk_ray_reference.py`.

## Pipeline

1. **Grid detection** (`detect_grid`). The frame is downscaled to at most 1008 px. Square-like contours from several
   intensity cuts seed lattice homographies, which are pooled and refit with RANSAC. Each hypothesis is scored on all
   64 placements of an 8x8 checker window; if pieces cover too many cells, a per-sample vote is accepted only with
   subpixel inner-corner support. The result is image-relative (`board_found`, `board_not_found`,
   `board_partially_visible`); the chess orientation comes from `a1_corner`. Move tracking does not need the grid:
   it works on the piece tops.
2. **Piece identity.**
   - *Symbols* (`detect_symbols_fast`, or `detect_symbols` with `[vision] classifier = "full"`): bright glyph groups
     enclosed by a dark ring are searched in the image (black pieces) and in its inverse (white pieces), so the army
     is the polarity. The type is the best of six filled-glyph templates at any rotation; `type_margin` is the gap to
     the next type. Weak matches and weaker neighbours (non-maximum suppression) are dropped. `as_marker_pieces`
     returns marker-compatible records with temporary IDs.
   - *ArUco* (`detect_pieces`): markers 1..32 from two detector passes; a repeated ID is flagged `duplicate_id`.
3. **Per-match IDs.** `create_match` needs all 32 pieces of the standard starting position and the side white plays
   from. Symbol results first go through `select_start_symbols` (16 best-scoring detections per army). The four
   image rows become ranks 8, 7, 2, 1 (or the reverse), a homography from the reference top plane to the image is
   fitted, and the reference must locate itself. `symbol_type_check` compares the glyph types with the start. In
   later frames `assign_symbol_ids` gives symbol detections the per-match IDs:
   - registration first: pieces on the square of an expected same-colour piece give the systematic offset (camera or
     board moved), corrected by a similarity or translation;
   - per square and colour, the detection nearest the centre keeps the expected ID if within 0.25 square;
   - any other detection must be a clear glyph near a centre and takes an unseen ID of its colour (same type
     preferred). All valid assignments (up to 16) are returned as `symbol_alternatives`; chess legality decides.
   - `symbol_unreliable` (too large shift, many type conflicts, more clear candidates than free IDs) makes `locate`
     refuse the frame; rejected candidates that could be a missing piece are listed in `symbol_unexplained`.
4. **Registration and squares** (`locate`). With at least 8 visible active IDs and at most 2 missing, a RANSAC
   homography maps the reference piece tops to the frame. If that is underdetermined (few pieces or support without
   spread), symbol pieces fall back to the bootstrap reference corrected by the unmoved pieces (`registration`
   `reference_translation` / `reference_similarity`). Every piece is then snapped to a square.
5. **Move assessment** (`assess_move`). The change from the expected position must be explained by exactly one legal
   half-move, with every moved piece (both castling pieces) seen at its destination. The board is pushed only then.
   `commit_reference` stores the measured reference points of the moved IDs.
6. **Stockfish advisor** (`advise`). `replay` rebuilds the move stack from the recorded reports and rejects any
   inconsistency (FEN, changes, SAN, statuses after a halt); the engine analyses the last accepted position.

### Statuses

`locate` (`status`):

| Status | Meaning |
| --- | --- |
| `positions_observed` | Every visible active ID snapped to a distinct square. |
| `ambiguous_positions` | A piece between squares, two IDs on one square, a retired ID on the board, or `symbol_unreliable`. |
| `insufficient_observation` | Too few visible active IDs (more than 2 missing; marker IDs also need at least 8). |
| `registration_failed` | No consistent registration, or the shift exceeds 0.35 square. |

`assess_move` (`status`):

| Status | Meaning | Position updated |
| --- | --- | --- |
| `legal_move` | Exactly one legal half-move explains the frame. | yes |
| `legal_move_partial_observation` | As above, but some unmoved IDs were not seen (kept as hypotheses). | yes |
| `no_observed_move` | No visible change. | no |
| `uncertain_observation` | The observation (or an ID alternative) is not usable, or an unchanged board cannot be claimed because a rejected candidate stands where a missing piece could have moved. | no |
| `ambiguous_move` | More than one legal move fits (e.g. a missed same-type piece). | no |
| `illegal_move` | No legal move fits. | no |
| `unsupported_promotion` | A pawn reached the last rank; promotion is not tracked. | no |

`stockfish_advisor.ACCEPTED` holds the two accepting statuses. The `match_tracker` CLI also writes
`blocked_by_previous_frame` after a non-accepted frame.

### Warnings

`locate` and `assess_move` may return `warnings`, a list of short English strings for the operator, e.g.
`reference shift 0.20 squares` (unmoved pieces are systematically off their centres), `weak candidate e7 black pawn
ignored (score 0.60, margin 0.00)`, `ID assignment chosen by legality among 2 alternatives`. They never change the
status by themselves.

## Coordinate frames

| Frame | Origin and axes | Unit | Used by |
| --- | --- | --- | --- |
| Image | top-left pixel, x right, y down | px | all detectors (`*_px`) |
| Grid lattice | top-left board corner in the image (smallest x + y), x right, y down | square (mm in `H_board_mm_to_image_px`) | `grid_detector` |
| Reference top plane | outer a8 corner at piece-top height, x towards h8, y towards a1 | square | `match_tracker` (`H_reference_top_to_image`, `square_xy`) |
| `board_a1` | outer a1 corner on the board surface, +x towards h1, +y towards a8, +z up | m | `metric_geometry`, `board_touch`, motion bridge |
| `base` | UR robot base frame of the RTDE TCP pose | m | `T_base_board`, `centre_base_m`, `foot_robot_m` |
| Camera / `tool0` | camera optical frame; UR flange with zero TCP | m | `T_camera_board`, `T_flange_camera` |

`T_A_B` maps coordinates in B to A. The `board_a1` pose comes either from the camera chain
(`base <- tool0 <- camera <- board`, `metric_result`) or from TCP touches (`fit_board`); `compare_boards` checks one
against the other.

## Thresholds

| Name | Value | Module | Protects against |
| --- | --- | --- | --- |
| `MIN_PATTERN_SCORE` | 0.55 | grid | Accepting table texture or a partial pattern as the board. |
| `MIN_CELL_CONTRAST`, `MIN_AGREEMENT` | 35 gray levels, 75 % | grid | Low-contrast or half-matching hypotheses; a 7x8 patch completed with a row on the table. |
| `FAST_MIN_SCORE` | 0.58 | symbols | Shadows and wood grain on the board (<= 0.51 in recorded frames; real tops >= 0.65). |
| `MIN_SCORE` | 0.5 | symbols | Weak full-classifier matches. |
| `NMS_RADIUS` | 1.8 inserts | symbols | Reflections on the black prism sides next to a real glyph. |
| `FREE_SNAP_SQUARES` | 0.25 square | tracker | Shadow glyphs between pieces (0.29-0.39 square; real tops <= 0.18) taking an ID. |
| `UNEXPECTED_MIN_SCORE`, `UNEXPECTED_MIN_TYPE_MARGIN` | 0.65, 0.05 | tracker | A phantom on an unexpected square taking a missed piece's ID (phantoms <= 0.656 / 0.037). |
| `SHIFT_WARN_SQUARES`, `SHIFT_MAX_SQUARES` | 0.15, 0.35 square | tracker | Silent camera or board movement; correction beyond the point where pieces pair with neighbouring squares. |
| `MAX_ID_ALTERNATIVES` | 16 | tracker | Combinatorial blow-up of symbol ID assignments. |
| `SNAP_SQUARES`, `BOARD_MARGIN_SQUARES` | 0.25 square each | tracker | Pieces between squares counted on a square; graveyard pieces counted on the board. |
| `MIN_DENSE_PIECES`, `MAX_MISSING_PIECES` | 8, 2 | tracker | Homography fits on too few pieces; frames with a hand over the board. |
| `POSE_MAX_ERROR_PX`, `POSE_AMBIGUITY_PX` | 2 px, 0.25 px | metric | Wrong or mirrored (fronto-parallel) board poses. |
| `FIT_LIMIT_M`, `COMPARE_LIMIT_M` | 4 mm, 3 mm | touch | Bad touches; camera chain disagreeing with the touched board (defaults; the panel passes its `[calibration]` limits). |
| `MIN_FIT`, `MIN_CHECK`, `VALIDATION_LIMIT_*` | 5 + 3 samples, 3 mm, 0.02 rad | hand-eye | Calibrating on too few or too similar poses; accepting it without held-out agreement. |
| `REACH_MM` | 181-190 / 540-547 mm | touch | Placing the board where the outer squares are out of reach (advisory). |

The symbol and tracker values were calibrated on recorded sessions of one camera setup (the counts are in the code
comments). Re-check them for another camera, lighting or insert print.

## Known limitations

- One half-move per frame; promotion is reported as `unsupported_promotion`, not tracked.
- Positions come from the piece tops: all tops must be at the same height, upright and roughly centred on the piece.
- Captures are inferred from the legal transition; the captured piece's absence is `capture_evidence`
  `not_observed` (or `offboard_marker` when it is seen off the board).
- Symbol IDs exist only per match. A missed piece of the same type can leave two consistent moves
  (`ambiguous_move`); a misread type only lowers an assignment's preference.
- Marker-ID frames have no sparse fallback: endgames need at least 8 visible IDs with spread.
- The `match_tracker` CLI replays results that already carry IDs (markers, or symbols identified by the panel); it
  does not identify raw symbol detections.
- The grid is image-relative; square names and metric output need `a1_corner`, a camera calibration bound to the
  image (`camera_geometry_id`) and, for robot coordinates, a valid hand-eye calibration and a stationary robot sample.
- `piece_detector` reports only the projected top of a marker (`top_projected_to_board_mm`), not the piece base.

## Command line

```
python grid_detector.py IMAGE --output DIR [--square-mm 46] [--a1-corner bottom-left]
python piece_detector.py IMAGE --output DIR
python match_tracker.py --reference START/result.json --match-id ID --white-side bottom --frames F1/result.json ... --output DIR
python stockfish_advisor.py --sequence DIR/sequence.json --output suggestion.json [--engine PATH]
python handeye.py --print-target DIR | --samples DIR --output calibration.json
```

Output paths must not exist yet. Stockfish is found from `--engine`, `STOCKFISH_EXECUTABLE`, `stockfish` on
`PATH`, or a single executable under `<repo>/.cache/stockfish*/`.

## Tests

From the repository root:

```
python -X utf8 -m unittest discover -s vision -p "test_*.py"
```

Recorded fixtures are in `tests/fixtures/` (see its README). `test_real_engine_on_photo_history` runs only with
`STOCKFISH_TEST_ENGINE` set to a Stockfish executable.
