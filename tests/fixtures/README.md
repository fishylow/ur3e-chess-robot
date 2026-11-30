# Test fixtures

Recorded detection results and panel snapshots used as regression data. They are JSON outputs of the vision code and
the panel, not hand-written expectations; source images are not included (`input_sha256` / `image_sha256` identify
them), except `symbol_start_frame.png`. Paths inside the JSON files (`input`, `frame`, `used_frames`) are relative to the fixture set folder; absolute
and lab-local paths were removed before publication. Two free-text values written by an earlier, non-English panel
version were translated in `phantom_capture` (a graveyard label in `panel-state.json`, the metric `reason` in
`result.json`); no test depends on them. Everything else is as recorded.

## `start_position_photos/`

Still photos of the board with ArUco piece IDs (DICT_4X4_50), as `grid_detector` + `piece_detector` results.

- `IMG_1336` ... `IMG_1341`: the standard starting position (`IMG_1339` is the match reference).
- `IMG_1342`, `IMG_1343`, `IMG_1344`: after 1. e4 (one piece unseen), after 1... d6, and a frame with no legal
  explanation (`legal_move_partial_observation`, `legal_move`, `illegal_move`).
- `match/`: `match.json` and `sequence.json` of the replay of these frames (`frame` paths point to
  `IMG_*/result.json`).

Used by `vision/test_match_tracker.py`, `vision/test_stockfish_advisor.py` (with `STOCKFISH_TEST_ENGINE` only) and
`panel/test_session.py` / `panel/test_autoplay.py`.

## `lab_session_2026-10-26/`

One panel session with ArUco piece IDs from the robot camera. Each folder is one panel operation, numbered in order;
the names are the operation labels of the panel version that recorded them and are kept because the JSON fields
refer to them:

| Suffix | Operation | Files |
| --- | --- | --- |
| `kamera` | camera capture (images not included) | referenced as `NNNN-kamera/source.png` |
| `felismeres` | recognition | `result.json` |
| `uj-meccs` | new match | `match.json`, `panel-state.json` |
| `lepes` | move check | `observation.json`, `panel-state.json` |
| `helyreallitas` | recovery check | `observation.json`, `panel-state.json` |
| `stockfish` | engine suggestion | `panel-state.json` |

Three match references and seven move/recovery attempts; used by `vision/test_match_tracker.py`
(`LabReferenceTests`).

## `phantom_capture/`

A chess-symbol match after 1. e4 c5 2. d4 cxd4 (`match.json`, `sequence.json`, `panel-state.json`) and the next
recognition result (`result.json`, temporary symbol IDs): the white queen has captured on d4 while a persistent shadow
glyph stands between the rank-7 and rank-8 pieces. The tracker must accept 3. Qxd4 (`d1d4`). Used by
`panel/test_symbols.py` (`PhantomTests`).

## `symbol_start_frame.png`

One camera frame (1280×720) of the chess-symbol starting position, as taken from the robot's camera view. Everything
outside the board is masked with grey; the image size and the pixel coordinates are unchanged. Used by
`panel/test_symbols.py` (starting-position recognition, ID assignment, move checks).
