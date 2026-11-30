# Symbol templates

One template per piece type, loaded by `symbol_detector.py` as `<type>.png`:
`king`, `queen`, `rook`, `bishop`, `knight`, `pawn`.

- 128 x 128 px, 8-bit grayscale; a white **filled** glyph on black, spanning one insert edge.
- Both armies are matched against these filled glyphs: black pieces show a white glyph on a black insert, and white
  pieces (black glyph on a white insert) are matched in the inverted image. Only the filled shapes are needed.
- Rotation is handled in code (5 degree steps for the full classifier, 15 degree steps for the fast one).

## Source and regeneration

The templates are crops of the "BLACK ARMY / INVERTED" set on page 2 of
`hardware/chess_pieces/chess_inserts_A4.pdf` (the first king, queen, rook, bishop, knight and pawn of that set).
To regenerate: render that page at high resolution (the crops were about 460 px per insert), crop each insert
square on its outline, resize to 128 x 128 px with area interpolation and save as grayscale PNG under the type name.
If the insert artwork changes, regenerate all six and re-check the score thresholds in `symbol_detector.py` and
`match_tracker.py`.
